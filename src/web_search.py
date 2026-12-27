"""可选联网搜索增强：可插拔后端、查询清洗、超时与降级。

仅作为深度推理模式的补充召回；默认使用 ddgs，配置 API Key 后可选 Tavily 或 Bocha。
所有失败都在本模块收敛为“空结果 + 可展示原因”，绝不向上抛出网络异常。
"""

from __future__ import annotations

import json
import logging
import math
import queue
import re
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

import requests

from .config import (
    WEB_FALLBACK_NOTICE,
    WEB_SEARCH_MAX_LIMIT,
    WEB_SEARCH_MAX_RESULTS,
    WEB_SEARCH_PROVIDERS,
    WEB_SEARCH_TIMEOUT_SECONDS,
    get_config_value,
)
from .text_utils import clean_text


logger = logging.getLogger(__name__)

# 旧版 duckduckgo_search 的 HTML 后端键；新版 ddgs 9.x 将该 HTML 引擎键改名为 duckduckgo。
# 始终只使用 HTML 搜索页，不传 auto / lite；两代包名的适配见 resolve_ddgs_html_backend。
DDGS_HTML_BACKEND = "html"
DDGS9_HTML_ENGINE = "duckduckgo"
MAX_SEARCH_TIMEOUT_SECONDS = 8.0
BOCHA_PRIMARY_URL = "https://api.bochaai.com/v1/web-search"
BOCHA_FALLBACK_URL = "https://api.bocha.cn/v1/web-search"
BOCHA_TIMEOUT_SECONDS = 10.0
BOCHA_RESULT_COUNT = 5


class WebSearchError(RuntimeError):
    """单个网页搜索后端调用失败；可携带真实 HTTP 状态码与响应正文便于排查。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = str(response_body or "")


@dataclass(slots=True)
class WebSearchResult:
    """一条归一化后的网页搜索结果；只允许 http/https URL。"""

    title: str
    url: str
    snippet: str
    provider: str = ""
    rank: int = 0
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "provider": self.provider,
            "rank": int(self.rank),
            "source": self.source,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], provider: str = "", rank: int = 0) -> "WebSearchResult":
        return cls(
            title=str(raw.get("title") or "").strip(),
            url=str(raw.get("url") or "").strip(),
            snippet=str(raw.get("snippet") or "").strip(),
            provider=str(raw.get("provider") or provider).strip(),
            rank=int(raw.get("rank") or rank or 0),
            source=str(raw.get("source") or raw.get("siteName") or "").strip(),
        )


@dataclass(slots=True)
class WebSearchOutcome:
    """一次联网搜索的完整结果；空 results 即表示应回退本地课件。"""

    query: str
    provider: str = ""
    results: list[WebSearchResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    error: str = ""

    @property
    def used(self) -> bool:
        return bool(self.results)

    @property
    def notice(self) -> str:
        """失败/无结果时返回需求指定的固定提示。"""

        return "" if self.results else WEB_FALLBACK_NOTICE


# 只移除用户意图/客套成分；“最新、近期、目前、2026”等时效词必须保留给联网查询。
_INTENT_PHRASES = (
    "请结合课程PPT",
    "请结合课程ppt",
    "结合课程PPT",
    "结合课程ppt",
    "根据课程PPT",
    "根据课程ppt",
    "课程PPT中",
    "课程PPT里",
    "课程PPT",
    "课程ppt",
    "请帮我",
    "请你帮我",
    "麻烦帮我",
    "麻烦你",
    "帮我",
    "请你",
    "配图",
    "讲解一下",
    "讲解",
    "介绍一下",
    "告诉我",
    "查一下",
    "查一查",
    "搜一下",
    "搜索一下",
    "拓展一下",
    "补充一下",
    "总结一下",
    "一下",
    "给我",
)
_LEADING_PARTICLES_RE = re.compile(r"^(?:请|麻烦你?|关于|有关|对于|什么是|什么叫|何为|请问)\s*")
_EDGE_PUNCT_RE = re.compile(r"^[\s，,。；;：:、！!？?]+|[\s，,。；;：:、！!？?]+$")
_TRAILING_PARTICLES_RE = re.compile(r"(?:的|吗|呢|啊|吧|呀|么)+$")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_KEYS = ("href", "url", "link")
_TITLE_KEYS = ("title", "name")
_SNIPPET_KEYS = ("body", "snippet", "content", "description", "summary")
_SOURCE_KEYS = ("source", "siteName", "site_name")


def build_web_query(question: str, *, keep_image_intent: bool = False) -> str:
    """
    清洗联网检索查询：去掉“配图/讲解/请帮我”等意图词，保留最新/近期/2026 等时效词。

    返回的核心查询用于 web_search；当 keep_image_intent=True 时保留“配图”标记，
    供多轮上下文改写后的本地 PPT 检索使用。默认不改变其它既有调用行为。
    """

    original = _WHITESPACE_RE.sub(" ", clean_text(question)).strip()
    if not original:
        return ""
    cleaned = original
    for phrase in _INTENT_PHRASES:
        if keep_image_intent and phrase == "配图":
            continue
        cleaned = cleaned.replace(phrase, " ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    # 仅在句首清理客套/疑问引导词，避免误伤“可解释性”“请求”等技术词。
    for _ in range(3):
        updated = _LEADING_PARTICLES_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = _EDGE_PUNCT_RE.sub("", cleaned)
    cleaned = _TRAILING_PARTICLES_RE.sub("", cleaned).strip()
    cleaned = _EDGE_PUNCT_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    # 去掉残留的“的/中”等边缘连接词但不删除时效词与主题词。
    cleaned = re.sub(r"^(?:的|有关|关于)\s*", "", cleaned).strip()
    if not cleaned:
        return original[:200]
    return cleaned[:200]


def _clean_field(value: Any) -> str:
    return _WHITESPACE_RE.sub(" ", clean_text(str(value or ""))).strip()


def normalize_web_url(value: Any) -> str:
    """只接受 http/https URL，剔除空白与控制字符，避免伪造链接或脚本协议。"""

    raw = str(value or "").strip().strip("<>")
    if not raw or re.search(r"[\s\x00-\x1f]", raw):
        return ""
    try:
        parsed = urlparse(raw)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    return raw[:1000]


def _coerce_web_results(
    raw_items: Any,
    *,
    provider: str,
    limit: int,
) -> list[WebSearchResult]:
    """将各后端字段名归一化为 title/url/snippet，过滤非法 URL 并按 URL 去重。"""

    if raw_items is None:
        return []
    try:
        items = list(raw_items)
    except TypeError:
        return []
    results: list[WebSearchResult] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            continue
        url = ""
        for key in _URL_KEYS:
            url = normalize_web_url(item.get(key))
            if url:
                break
        if not url or url in seen:
            continue
        title = ""
        for key in _TITLE_KEYS:
            title = _clean_field(item.get(key))
            if title:
                break
        snippet = ""
        for key in _SNIPPET_KEYS:
            snippet = _clean_field(item.get(key))
            if snippet:
                break
        source = ""
        for key in _SOURCE_KEYS:
            source = _clean_field(item.get(key))
            if source:
                break
        title = title[:200] or url
        snippet = snippet[:700]
        results.append(
            WebSearchResult(
                title=title,
                url=url,
                snippet=snippet,
                provider=provider,
                rank=len(results) + 1,
                source=source[:160],
            )
        )
        seen.add(url)
        if len(results) >= limit:
            break
    return results


class SearchBackend(ABC):
    """可插拔网页搜索后端接口，返回归一化前/后的网页结果均可。"""

    name: str = "base"

    @abstractmethod
    def search(self, query: str, max_results: int, timeout: float) -> list[Any]:
        """执行一次搜索；失败时抛出 WebSearchError。"""


def resolve_ddgs_proxy(environ: Mapping[str, str] | None = None) -> str | None:
    """
    读取 ddgs 代理：优先 DDGS_PROXY，其次 HTTP_PROXY，最后 HTTPS_PROXY。

    同时兼容小写变量名；返回显式字符串供 DDGS(proxy=...) 使用。
    """

    for name in ("DDGS_PROXY", "ddgs_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        value = get_config_value(name, environ=environ)
        if value:
            return value
    return None


def resolve_ddgs_html_backend(
    ddgs_class: Any,
    explicit: str | None = None,
) -> str:
    """
    把后端固定到 DuckDuckGo HTML 搜索页，绝不返回 auto 或 lite。

    - 旧 duckduckgo_search：backend="html"；
    - 新版 ddgs 9.x：其 HTML 引擎键为 "duckduckgo"（内部 URL 仍是 html.duckduckgo.com/html/）；
    - 测试中的自定义元组/类按 HTML 处理，可显式传入 backend 以覆盖。
    """

    if explicit:
        return str(explicit)
    module_name = str(getattr(ddgs_class, "__module__", "") or "")
    if module_name.startswith("duckduckgo_search"):
        return DDGS_HTML_BACKEND
    if module_name.startswith("ddgs"):
        try:
            from ddgs import engines as ddgs_engines  # type: ignore[import-not-found]

            text_engines = getattr(ddgs_engines, "ENGINES", {}).get("text", {})
            if DDGS_HTML_BACKEND in text_engines:
                return DDGS_HTML_BACKEND
            if DDGS9_HTML_ENGINE in text_engines:
                return DDGS9_HTML_ENGINE
        except Exception:
            pass
        return DDGS9_HTML_ENGINE
    # fake loader / 未知版本按旧协议传 html；真实安装包由上面的模块名判断。
    return DDGS_HTML_BACKEND


class DuckDuckGoBackend(SearchBackend):
    """默认免费轻量后端：ddgs 新版优先、兼容 duckduckgo-search，固定 HTML 引擎。"""

    name = "ddgs"

    def __init__(
        self,
        ddgs_loader: Callable[[], Any] | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        text_backend: str | None = None,
    ) -> None:
        self._ddgs_loader = ddgs_loader
        self._environ = environ
        self._explicit_text_backend = text_backend
        self.text_backend: str | None = text_backend

    def _load_ddgs(self) -> Any:
        if self._ddgs_loader is not None:
            return self._ddgs_loader()
        try:
            from ddgs import DDGS  # type: ignore[import-not-found]
        except ImportError:
            try:
                from duckduckgo_search import DDGS  # type: ignore[import-not-found]
            except ImportError as exc:
                raise WebSearchError(
                    "未安装 ddgs 或 duckduckgo_search；请执行 pip install -r requirements.txt"
                ) from exc
        return DDGS

    def search(self, query: str, max_results: int, timeout: float) -> list[Any]:
        proxy = resolve_ddgs_proxy(self._environ)
        text_backend = self._explicit_text_backend or DDGS_HTML_BACKEND
        try:
            ddgs_class = self._load_ddgs()
            text_backend = resolve_ddgs_html_backend(ddgs_class, self._explicit_text_backend)
            self.text_backend = text_backend
            # ddgs 的 timeout 为整数秒；库层和 WebSearchService 守护线程双重保护。
            library_timeout = max(1, min(int(math.ceil(float(timeout))), int(MAX_SEARCH_TIMEOUT_SECONDS)))
            try:
                client = ddgs_class(timeout=library_timeout, proxy=proxy)
            except TypeError:
                client = ddgs_class(proxy=proxy)
            raw_results = client.text(
                query,
                max_results=max_results,
                safesearch="moderate",
                backend=text_backend,
            )
            if raw_results is None:
                raw_results = []
            return _coerce_web_results(raw_results, provider=self.name, limit=max_results)
        except WebSearchError:
            raise
        except Exception as exc:
            message = f"DuckDuckGo(HTML/{text_backend}) 搜索失败（{type(exc).__name__}：{str(exc)[:160]}）"
            logger.warning(
                "ddgs 搜索失败（backend=%s, proxy=%s, query=%r）：%s",
                text_backend,
                "on" if proxy else "off",
                str(query)[:120],
                message,
            )
            raise WebSearchError(message) from exc


class _HTTPJSONBackend(SearchBackend):
    """Tavily / Bocha 共用 JSON POST 请求、错误收敛与结果归一化。"""

    endpoint = ""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        post: Callable[..., Any] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self._post = post or requests.post
        self._environ = environ

    def _api_key(self, env_name: str) -> str:
        if self._explicit_api_key is not None:
            return str(self._explicit_api_key).strip()
        return get_config_value(env_name, environ=self._environ)

    def _post_json(
        self,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout: float,
        endpoint: str | None = None,
    ) -> Mapping[str, Any]:
        url = endpoint or self.endpoint
        try:
            response = self._post(
                url,
                headers=dict(headers),
                json=dict(payload),
                timeout=float(timeout),
            )
        except requests.RequestException as exc:
            detail = str(exc).replace("\n", " ")[:240]
            raise WebSearchError(
                f"{self.name} 网络请求失败（{type(exc).__name__}：{detail}）",
                response_body=detail,
            ) from exc
        except Exception as exc:
            detail = str(exc).replace("\n", " ")[:240]
            raise WebSearchError(
                f"{self.name} 搜索失败（{type(exc).__name__}：{detail}）",
                response_body=detail,
            ) from exc
        try:
            status_code = int(getattr(response, "status_code", 0) or 0)
        except (TypeError, ValueError):
            status_code = 0
        response_text = ""
        try:
            raw_text = getattr(response, "text", "")
            if isinstance(raw_text, str):
                response_text = raw_text[:2000]
        except Exception:
            response_text = ""
        if status_code and status_code >= 400:
            raise WebSearchError(
                f"{self.name} API 返回 HTTP {status_code}：{response_text[:200]}",
                status_code=status_code,
                response_body=response_text,
            )
        try:
            data = response.json()
        except (ValueError, TypeError, AttributeError) as exc:
            raise WebSearchError(
                f"{self.name} API 返回了非 JSON 响应（HTTP {status_code}）：{response_text[:200]}",
                status_code=status_code or None,
                response_body=response_text,
            ) from exc
        if not isinstance(data, Mapping):
            raise WebSearchError(
                f"{self.name} API 返回了无法识别的响应（HTTP {status_code}）：{response_text[:200]}",
                status_code=status_code or None,
                response_body=response_text,
            )
        return data


class TavilyBackend(_HTTPJSONBackend):
    """Tavily Search API（配置 TAVILY_API_KEY 并选择 tavily/auto 时启用）。"""

    name = "tavily"
    endpoint = "https://api.tavily.com/search"

    def search(self, query: str, max_results: int, timeout: float) -> list[Any]:
        api_key = self._api_key("TAVILY_API_KEY")
        if not api_key:
            raise WebSearchError("未配置 TAVILY_API_KEY")
        payload = {
            "api_key": api_key,
            "query": query,
            "max_results": int(max_results),
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }
        data = self._post_json(
            headers={"Content-Type": "application/json"},
            payload=payload,
            timeout=timeout,
        )
        return _coerce_web_results(data.get("results") or [], provider=self.name, limit=max_results)


def resolve_bocha_endpoints(environ: Mapping[str, str] | None = None) -> list[str]:
    """
    博查接口地址：BOCHA_API_URL 覆盖；未配置则为 [bochaai 主域名, bocha.cn 备用域名]。

    覆盖地址只使用覆盖值，不再自动尝试其它域名，便于测试/私有网关。
    """

    override = get_config_value("BOCHA_API_URL", environ=environ)
    if override:
        return [override]
    return [BOCHA_PRIMARY_URL, BOCHA_FALLBACK_URL]


def _extract_bocha_web_items(data: Mapping[str, Any]) -> list[Any]:
    """读取博查返回 JSON 的 data.webPages.value（也兼容顶层 webPages.value）。"""

    for container in (data.get("data"), data):
        if not isinstance(container, Mapping):
            continue
        web_pages = container.get("webPages") or container.get("webpages")
        if isinstance(web_pages, Mapping):
            value = web_pages.get("value")
            if isinstance(value, list):
                return value
        elif isinstance(web_pages, list):
            return web_pages
    return []


def _print_bocha_failure(endpoint: str, exc: WebSearchError) -> None:
    """把真实 HTTP 状态码、异常与响应片段打印到 stderr，便于终端排查（不含 Key）。"""

    status = str(exc.status_code) if exc.status_code is not None else "无 HTTP 响应"
    response_snippet = exc.response_body.replace("\n", " ")[:800]
    print(
        f"[web_search] 博查 API 请求失败：endpoint={endpoint}; "
        f"HTTP状态码={status}; 异常={exc}; 响应={response_snippet or '<空>'}",
        file=sys.stderr,
        flush=True,
    )


class BochaBackend(_HTTPJSONBackend):
    """博查 Web Search API：主域名失败自动尝试备用域名，最终失败抛出带诊断信息的错误。"""

    name = "bocha"
    endpoint = BOCHA_PRIMARY_URL

    def search(self, query: str, max_results: int, timeout: float) -> list[Any]:
        api_key = self._api_key("BOCHA_API_KEY")
        if not api_key:
            raise WebSearchError("未配置 BOCHA_API_KEY")
        # 按博查 API 约定：只发送 query/summary/count；核心检索词由 build_web_query 清洗。
        payload = {"query": query, "summary": True, "count": BOCHA_RESULT_COUNT}
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        request_timeout = max(0.05, min(float(timeout), BOCHA_TIMEOUT_SECONDS))
        endpoints = resolve_bocha_endpoints(self._environ)
        last_error: WebSearchError | None = None
        for endpoint in endpoints:
            try:
                data = self._post_json(
                    endpoint=endpoint,
                    headers=headers,
                    payload=payload,
                    timeout=request_timeout,
                )
                code = data.get("code")
                if code not in (None, 200, "200", 0, "0"):
                    message = _clean_field(data.get("msg") or data.get("message") or "")
                    response_text = json.dumps(data, ensure_ascii=False)[:1500]
                    raise WebSearchError(
                        f"bocha API 返回错误码 {code}：{message[:100]}",
                        status_code=200,
                        response_body=response_text,
                    )
                raw_items = _extract_bocha_web_items(data)
                return _coerce_web_results(raw_items, provider=self.name, limit=max_results)
            except WebSearchError as exc:
                last_error = exc
                _print_bocha_failure(endpoint, exc)
                continue
        if last_error is not None:
            raise last_error
        return []


def resolve_provider_name(
    provider: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """
    解析搜索提供方：博查优先；没有博查 Key 时回退 Tavily（若配置）或 ddgs。

    - 显式传入 provider 时尊重函数参数（例如测试/开发者强制 ddgs）；
    - 未显式传入时，只要环境变量/.env/Streamlit Secrets 有 BOCHA_API_KEY，即使旧配置仍写 SEARCH_PROVIDER=ddgs 也优先博查；
    - BOCHA_API_KEY 为空则按 SEARCH_PROVIDER / TAVILY_API_KEY 回退 ddgs 或 Tavily。
    """

    explicit = provider is not None
    raw_choice = provider if explicit else get_config_value("SEARCH_PROVIDER", environ=environ)
    choice = str(raw_choice or "auto").strip().lower()
    if choice not in WEB_SEARCH_PROVIDERS:
        choice = "auto"
    bocha_available = bool(get_config_value("BOCHA_API_KEY", environ=environ))
    tavily_available = bool(get_config_value("TAVILY_API_KEY", environ=environ))

    if choice == "ddgs":
        # 环境变量/.env/Streamlit Secrets 配置 BOCHA_API_KEY 时，将其作为联网首选后端。
        if not explicit and bocha_available:
            return "bocha"
        return "ddgs"
    if choice == "bocha":
        return "bocha" if bocha_available else "ddgs"
    if choice == "tavily":
        if tavily_available:
            return "tavily"
        return "bocha" if bocha_available else "ddgs"
    # auto：博查优先，其次 Tavily，最后 ddgs。
    if bocha_available:
        return "bocha"
    if tavily_available:
        return "tavily"
    return "ddgs"


def create_search_backend(
    provider: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    post: Callable[..., Any] | None = None,
    ddgs_loader: Callable[[], Any] | None = None,
) -> SearchBackend:
    name = resolve_provider_name(provider, environ=environ)
    if name == "tavily":
        return TavilyBackend(
            api_key=get_config_value("TAVILY_API_KEY", environ=environ),
            post=post,
            environ=environ,
        )
    if name == "bocha":
        return BochaBackend(
            api_key=get_config_value("BOCHA_API_KEY", environ=environ),
            post=post,
            environ=environ,
        )
    return DuckDuckGoBackend(ddgs_loader=ddgs_loader, environ=environ)


class WebSearchService:
    """统一搜索入口：硬超时、结果数量上限、异常收敛，search() 永不抛网络异常。"""

    def __init__(
        self,
        backend: SearchBackend | None = None,
        *,
        timeout: float | None = None,
        max_results: int = WEB_SEARCH_MAX_RESULTS,
    ) -> None:
        self.backend = backend or create_search_backend()
        # 博查超时 10 秒；ddgs/其它后端最多 8 秒；调用方显式传入更小值时尊重较小值。
        is_bocha = self.provider == "bocha"
        default_timeout = BOCHA_TIMEOUT_SECONDS if is_bocha else WEB_SEARCH_TIMEOUT_SECONDS
        max_timeout = BOCHA_TIMEOUT_SECONDS if is_bocha else MAX_SEARCH_TIMEOUT_SECONDS
        requested_timeout = default_timeout if timeout is None else float(timeout)
        self.timeout = max(0.05, min(requested_timeout, max_timeout))
        self.max_results = max(1, min(int(max_results), WEB_SEARCH_MAX_LIMIT))

    @property
    def provider(self) -> str:
        return str(getattr(self.backend, "name", "unknown"))

    def _run_with_timeout(
        self,
        query: str,
        max_results: int,
    ) -> tuple[list[Any], str]:
        """在守护线程中运行后端并硬超时；超时线程不会阻塞进程退出。"""

        result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                result_queue.put(("ok", self.backend.search(query, max_results, self.timeout)))
            except Exception as exc:  # 后端异常必须被收敛，由主线程转为降级结果
                result_queue.put(("error", exc))

        thread = threading.Thread(target=worker, name="web-search", daemon=True)
        thread.start()
        thread.join(self.timeout)
        if thread.is_alive():
            engine = getattr(self.backend, "text_backend", None) or "-"
            logger.warning(
                "联网搜索超时，已回退本地课件（provider=%s, backend=%s, timeout=%.2fs, query=%r）",
                self.provider,
                engine,
                self.timeout,
                query[:120],
            )
            return [], f"联网搜索超时（超过 {self.timeout:.0f} 秒）"
        try:
            status, payload = result_queue.get_nowait()
        except queue.Empty:
            return [], "联网搜索线程未返回结果"
        if status == "error":
            error = payload
            if isinstance(error, WebSearchError):
                message = str(error)[:220] or "联网搜索后端错误"
            else:
                message = f"联网搜索后端错误（{type(error).__name__}）"
            logger.warning(
                "联网搜索失败，已回退本地课件（provider=%s, query=%r）：%s",
                self.provider,
                query[:120],
                message,
            )
            return [], message
        try:
            return list(payload or []), ""
        except TypeError:
            logger.warning(
                "联网搜索返回了无法识别的结果，已回退本地课件（provider=%s, query=%r）",
                self.provider,
                query[:120],
            )
            return [], "联网搜索后端返回了无法识别的结果"

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
    ) -> WebSearchOutcome:
        """执行联网搜索；无论超时、限流、网络/后端错误或无结果都返回空结果，不抛出。"""

        clean_query = _WHITESPACE_RE.sub(" ", str(query or "")).strip()
        requested = self.max_results if max_results is None else int(max_results)
        requested = max(1, min(requested, WEB_SEARCH_MAX_LIMIT))
        if not clean_query:
            return WebSearchOutcome(
                query="",
                provider=self.provider,
                results=[],
                elapsed_seconds=0.0,
                error="联网检索词为空",
            )
        started = time.perf_counter()
        raw_items, error = self._run_with_timeout(clean_query, requested)
        elapsed = time.perf_counter() - started
        if error:
            return WebSearchOutcome(
                query=clean_query,
                provider=self.provider,
                results=[],
                elapsed_seconds=elapsed,
                error=error,
            )
        results: list[WebSearchResult] = []
        for item in raw_items:
            if isinstance(item, WebSearchResult):
                url = normalize_web_url(item.url)
                if not url:
                    continue
                results.append(
                    WebSearchResult(
                        title=_clean_field(item.title)[:200] or url,
                        url=url,
                        snippet=_clean_field(item.snippet)[:700],
                        provider=item.provider or self.provider,
                        rank=len(results) + 1,
                        source=_clean_field(item.source)[:160],
                    )
                )
            elif isinstance(item, Mapping):
                normalized = _coerce_web_results([item], provider=self.provider, limit=1)
                if normalized:
                    value = normalized[0]
                    value.rank = len(results) + 1
                    results.append(value)
            if len(results) >= requested:
                break
        if not results:
            if not error:
                logger.warning(
                    "联网搜索未返回可用结果，已回退本地课件（provider=%s, query=%r）",
                    self.provider,
                    clean_query[:120],
                )
            return WebSearchOutcome(
                query=clean_query,
                provider=self.provider,
                results=[],
                elapsed_seconds=elapsed,
                error="联网搜索未返回可用结果",
            )
        return WebSearchOutcome(
            query=clean_query,
            provider=self.provider,
            results=results,
            elapsed_seconds=elapsed,
            error="",
        )
