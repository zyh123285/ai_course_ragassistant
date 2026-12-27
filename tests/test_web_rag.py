"""Web-RAG 离线回归：mock 搜索后端、Prompt/引用隔离、RAG 降级与界面开关。"""

from __future__ import annotations

import io
import time
import unittest
import sys
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest

from src.answer_eval import evaluate_answer_modes
from src.answer_format import KNOWLEDGE_SECTION_TITLES, contains_source_trace
from src.config import (
    DEEPSEEK_MODEL,
    INDEX_DIR,
    MISSING_ANSWER,
    WEB_FALLBACK_NOTICE,
)
from src.embeddings import TfidfEmbeddingBackend
from src.generator import DeepSeekGenerator, GeneratedAnswer, build_messages, finalize_answer
from src.history import normalize_chat_message, normalize_recent_record
from src.index import KnowledgeIndex
from src.models import Chunk, RetrievalHit
from src.rag import RAGService
from src.web_search import (
    BOCHA_FALLBACK_URL,
    BOCHA_PRIMARY_URL,
    BochaBackend,
    DuckDuckGoBackend,
    TavilyBackend,
    WebSearchError,
    WebSearchOutcome,
    WebSearchResult,
    WebSearchService,
    build_web_query,
    create_search_backend,
    resolve_bocha_endpoints,
    resolve_ddgs_html_backend,
    resolve_ddgs_proxy,
    resolve_provider_name,
)


WEB_ITEMS = [
    {
        "title": "Transformer 2026 最新进展",
        "url": "https://example.org/transformer-2026",
        "snippet": "外部网页摘要：2026 年 Transformer 的工程进展。",
        "provider": "ddgs",
        "rank": 1,
        "source": "Example 站点",
    },
    {
        "title": "Attention 官方说明",
        "url": "https://example.org/attention",
        "snippet": "外部网页摘要：注意力机制的公开说明。",
        "provider": "ddgs",
        "rank": 2,
    },
]


def _chunk(chunk_id: str, page: int, text: str) -> Chunk:
    return Chunk(chunk_id, "lesson.pptx", page, f"第{page}页标题", text, [page])


def _hit(chunk: Chunk, rank: int = 1) -> RetrievalHit:
    return RetrievalHit(
        chunk.chunk_id,
        chunk.source_file,
        chunk.page,
        list(chunk.pages),
        chunk.title,
        chunk.text,
        1.0,
        rank,
        {"probe": 1.0},
    )


def _index() -> KnowledgeIndex:
    chunks = [
        _chunk("p1", 1, "梯度下降沿负梯度方向更新参数。"),
        _chunk("p2", 2, "鞍点是指梯度为零但既不是局部极大值也不是局部极小值点的点。"),
        _chunk("p3", 3, "随机梯度下降使用小批量估计梯度。"),
        _chunk("p4", 4, "动量法利用指数移动平均平滑梯度。"),
    ]
    backend = TfidfEmbeddingBackend().fit([chunk.text for chunk in chunks])
    embeddings = backend.embed_documents([chunk.text for chunk in chunks])
    return KnowledgeIndex(chunks, backend, embeddings, {"stats": {}}, image_map=[])


class WebQueryTests(unittest.TestCase):
    def test_query_clean_keeps_time_terms_and_drops_intent(self) -> None:
        cleaned = build_web_query("请配图讲解一下2026年最新的Transformer进展")
        self.assertIn("2026", cleaned)
        self.assertIn("最新", cleaned)
        self.assertIn("Transformer", cleaned)
        self.assertNotIn("配图", cleaned)
        self.assertNotIn("讲解", cleaned)
        self.assertNotIn("一下", cleaned)
        self.assertEqual(build_web_query("帮我讲解卷积神经网络的配图"), "卷积神经网络")
        recent = build_web_query("近期大模型微调有哪些新方法？")
        self.assertIn("近期", recent)
        self.assertIn("大模型微调", recent)
        self.assertEqual(build_web_query(""), "")


class WebSearchBackendTests(unittest.TestCase):
    def test_provider_resolution_and_factory(self) -> None:
        self.assertEqual(resolve_provider_name(environ={}), "ddgs")
        self.assertEqual(resolve_provider_name(environ={"TAVILY_API_KEY": "k"}), "tavily")
        self.assertEqual(resolve_provider_name(environ={"BOCHA_API_KEY": "k"}), "bocha")
        self.assertEqual(
            resolve_provider_name(
                environ={"TAVILY_API_KEY": "a", "BOCHA_API_KEY": "b"}
            ),
            "bocha",
        )
        self.assertEqual(
            resolve_provider_name(
                environ={"SEARCH_PROVIDER": "ddgs", "TAVILY_API_KEY": "a"}
            ),
            "ddgs",
        )
        self.assertEqual(
            resolve_provider_name(
                environ={"SEARCH_PROVIDER": "ddgs", "BOCHA_API_KEY": "b"}
            ),
            "bocha",
        )
        self.assertEqual(resolve_provider_name("ddgs", environ={"BOCHA_API_KEY": "b"}), "ddgs")
        self.assertEqual(
            create_search_backend("tavily", environ={"TAVILY_API_KEY": "a"}).name,
            "tavily",
        )
        self.assertEqual(create_search_backend("bocha", environ={}).name, "ddgs")
        self.assertEqual(
            create_search_backend("bocha", environ={"BOCHA_API_KEY": "b"}).name,
            "bocha",
        )

    def test_ddgs_adapter_maps_fields_and_filters_bad_urls(self) -> None:
        captured: dict = {}

        class FakeDDGS:
            def __init__(self, timeout: int | None = None, proxy: str | None = None) -> None:
                captured["constructor_timeout"] = timeout
                captured["proxy"] = proxy

            def text(self, query: str, **kwargs):
                captured.update({"query": query, **kwargs})
                return [
                    {"title": "示例网页", "href": "https://example.org/a", "body": "摘要 A"},
                    {"title": "非法链接", "href": "javascript:alert(1)", "body": "跳过"},
                    {"title": "重复链接", "href": "https://example.org/a", "body": "重复跳过"},
                    {"title": "", "url": "https://example.org/b", "snippet": "摘要 B"},
                ]

        backend = DuckDuckGoBackend(ddgs_loader=lambda: FakeDDGS)
        results = backend.search("Transformer", 3, 8.2)
        self.assertEqual([item.title for item in results], ["示例网页", "https://example.org/b"])
        self.assertEqual(results[0].url, "https://example.org/a")
        self.assertEqual(results[0].snippet, "摘要 A")
        self.assertEqual(captured["query"], "Transformer")
        self.assertEqual(captured["max_results"], 3)
        self.assertEqual(captured["safesearch"], "moderate")
        self.assertEqual(captured["backend"], "html")
        self.assertEqual(captured["constructor_timeout"], 8)
        self.assertIsNone(captured["proxy"])

    def test_proxy_precedence_and_ddgs_html_engine_mapping(self) -> None:
        self.assertEqual(
            resolve_ddgs_proxy({"DDGS_PROXY": "http://ddgs", "HTTP_PROXY": "http://http", "HTTPS_PROXY": "http://https"}),
            "http://ddgs",
        )
        self.assertEqual(
            resolve_ddgs_proxy({"HTTP_PROXY": "http://http", "HTTPS_PROXY": "http://https"}),
            "http://http",
        )
        self.assertEqual(resolve_ddgs_proxy({"HTTPS_PROXY": "http://https"}), "http://https")
        self.assertEqual(resolve_ddgs_proxy({"https_proxy": "http://lower"}), "http://lower")
        self.assertIsNone(resolve_ddgs_proxy({}))

        class LegacyDDGS:
            __module__ = "duckduckgo_search.duckduckgo_search"

        self.assertEqual(resolve_ddgs_html_backend(LegacyDDGS), "html")
        from ddgs import DDGS as InstalledDDGS

        installed_backend = resolve_ddgs_html_backend(InstalledDDGS)
        self.assertIn(installed_backend, {"html", "duckduckgo"})
        self.assertNotIn(installed_backend, {"auto", "lite"})

        captured: dict = {}

        class FakeDDGS:
            def __init__(self, timeout=None, proxy=None):
                captured.update({"timeout": timeout, "proxy": proxy})

            def text(self, query, **kwargs):
                captured.update(kwargs)
                return []

        backend = DuckDuckGoBackend(
            ddgs_loader=lambda: FakeDDGS,
            environ={"DDGS_PROXY": "http://proxy-d", "HTTP_PROXY": "http://proxy-h"},
        )
        self.assertEqual(backend.search("q", 2, 8.0), [])
        self.assertEqual(captured["proxy"], "http://proxy-d")
        self.assertEqual(captured["backend"], "html")
        self.assertEqual(captured["timeout"], 8)

    def test_ddgs_failure_is_logged_without_proxy_credentials(self) -> None:
        class FailingDDGS:
            def __init__(self, timeout=None, proxy=None):
                pass

            def text(self, query, **kwargs):
                raise RuntimeError("模拟网络失败")

        backend = DuckDuckGoBackend(
            ddgs_loader=lambda: FailingDDGS,
            environ={"DDGS_PROXY": "http://user:secret-pass@proxy.local:8080"},
        )
        with self.assertLogs("src.web_search", level="WARNING") as captured:
            with self.assertRaises(WebSearchError):
                backend.search("query", 3, 8.0)
        logs = "\n".join(captured.output)
        self.assertIn("ddgs 搜索失败", logs)
        self.assertIn("backend=html", logs)
        self.assertIn("proxy=on", logs)
        self.assertIn("模拟网络失败", logs)
        self.assertNotIn("secret-pass", logs)

    def test_tavily_and_bocha_parse_responses_without_network(self) -> None:
        calls: list[dict] = []

        class FakeResponse:
            def __init__(self, payload, status_code=200) -> None:
                self.payload = payload
                self.status_code = status_code

            def json(self):
                return self.payload

            @property
            def text(self):
                import json

                return json.dumps(self.payload, ensure_ascii=False)

        def fake_post(url, **kwargs):
            calls.append({"url": url, **kwargs})
            if "tavily" in url:
                return FakeResponse(
                    {
                        "results": [
                            {"title": "Tavily 结果", "url": "https://example.org/t", "content": "T 摘要"},
                            {"title": "非法", "url": "file:///c:/secret", "content": "skip"},
                        ]
                    }
                )
            return FakeResponse(
                {
                    "code": 200,
                    "data": {
                        "webPages": {
                            "value": [
                                {
                                    "name": "Bocha 结果",
                                    "url": "https://example.org/b",
                                    "summary": "B 摘要",
                                    "siteName": "博查站点",
                                }
                            ]
                        }
                    },
                }
            )

        tavily = TavilyBackend(api_key="tavily-secret", post=fake_post).search("query", 3, 9.0)
        self.assertEqual(len(tavily), 1)
        self.assertEqual((tavily[0].title, tavily[0].snippet), ("Tavily 结果", "T 摘要"))
        self.assertEqual(calls[0]["url"], "https://api.tavily.com/search")
        self.assertEqual(calls[0]["json"]["api_key"], "tavily-secret")
        self.assertEqual(calls[0]["json"]["max_results"], 3)
        self.assertEqual(calls[0]["timeout"], 9.0)

        bocha = BochaBackend(
            api_key="bocha-secret",
            post=fake_post,
            environ={},
        ).search("query", 2, 10.0)
        self.assertEqual(len(bocha), 1)
        self.assertEqual((bocha[0].title, bocha[0].snippet), ("Bocha 结果", "B 摘要"))
        self.assertEqual(bocha[0].source, "博查站点")
        self.assertEqual(calls[1]["url"], "https://api.bochaai.com/v1/web-search")
        self.assertEqual(calls[1]["headers"]["Authorization"], "Bearer bocha-secret")
        self.assertEqual(calls[1]["headers"]["Content-Type"], "application/json")
        self.assertEqual(calls[1]["json"], {"query": "query", "summary": True, "count": 5})
        self.assertEqual(calls[1]["timeout"], 10.0)
        with self.assertRaises(WebSearchError):
            TavilyBackend(api_key="", post=fake_post).search("query", 3, 9.0)

    def test_bocha_endpoint_override_fallback_and_stderr_diagnostics(self) -> None:
        self.assertEqual(resolve_bocha_endpoints({}), [BOCHA_PRIMARY_URL, BOCHA_FALLBACK_URL])
        self.assertEqual(
            resolve_bocha_endpoints({"BOCHA_API_URL": "https://custom.example/search"}),
            ["https://custom.example/search"],
        )

        class FakeResponse:
            def __init__(self, status_code: int, text: str, payload=None) -> None:
                self.status_code = status_code
                self.text = text
                self.payload = payload

            def json(self):
                if self.payload is None:
                    raise ValueError("not json")
                return self.payload

        calls: list[str] = []
        success_payload = {
            "code": 200,
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "备用域名结果",
                            "url": "https://example.org/fallback",
                            "summary": "备用域名摘要",
                            "siteName": "备用站点",
                        }
                    ]
                }
            },
        }

        def fallback_post(url, **kwargs):
            calls.append(url)
            if url == BOCHA_PRIMARY_URL:
                return FakeResponse(429, "rate limited by primary endpoint", {"message": "too many requests"})
            return FakeResponse(200, "ok", success_payload)

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            results = BochaBackend(api_key="key", post=fallback_post, environ={}).search("query", 5, 10.0)
        self.assertEqual(calls, [BOCHA_PRIMARY_URL, BOCHA_FALLBACK_URL])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "备用域名结果")
        self.assertEqual(results[0].source, "备用站点")
        diagnostics = stderr.getvalue()
        self.assertIn("HTTP状态码=429", diagnostics)
        self.assertIn("rate limited by primary endpoint", diagnostics)
        self.assertIn(BOCHA_PRIMARY_URL, diagnostics)

        def always_fail(url, **kwargs):
            return FakeResponse(503, "upstream unavailable", None)

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            with self.assertRaises(WebSearchError) as raised:
                BochaBackend(api_key="key", post=always_fail, environ={}).search("query", 5, 10.0)
        self.assertEqual(raised.exception.status_code, 503)
        diagnostics = stderr.getvalue()
        self.assertIn("HTTP状态码=503", diagnostics)
        self.assertIn("upstream unavailable", diagnostics)
        self.assertIn(BOCHA_FALLBACK_URL, diagnostics)

        override_calls: list[str] = []

        def override_post(url, **kwargs):
            override_calls.append(url)
            return FakeResponse(200, "ok", success_payload)

        override = BochaBackend(
            api_key="key",
            post=override_post,
            environ={"BOCHA_API_URL": "https://custom.example/search"},
        ).search("query", 5, 10.0)
        self.assertEqual(len(override), 1)
        self.assertEqual(override_calls, ["https://custom.example/search"])

    def test_bocha_service_timeout_is_ten_seconds(self) -> None:
        class FakeResponse:
            status_code = 200
            text = "{}"

            def json(self):
                return {"code": 200, "data": {"webPages": {"value": []}}}

        backend = BochaBackend(api_key="key", post=lambda *args, **kwargs: FakeResponse(), environ={})
        self.assertEqual(WebSearchService(backend).timeout, 10.0)
        self.assertEqual(WebSearchService(backend, timeout=30).timeout, 10.0)


class _ResultBackend:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def search(self, query: str, max_results: int, timeout: float):
        self.calls.append((query, max_results, timeout))
        return [
            WebSearchResult("One", "https://example.org/1", "S1", "fake", 1),
            WebSearchResult("Two", "https://example.org/2", "S2", "fake", 2),
            WebSearchResult("Three", "https://example.org/3", "S3", "fake", 3),
            WebSearchResult("Four", "https://example.org/4", "S4", "fake", 4),
            WebSearchResult("Five", "https://example.org/5", "S5", "fake", 5),
            WebSearchResult("Six", "https://example.org/6", "S6", "fake", 6),
        ]


class _SlowBackend:
    name = "slow"

    def search(self, query: str, max_results: int, timeout: float):
        time.sleep(0.3)
        return [WebSearchResult("Late", "https://example.org/late", "late")]


class _EmptyBackend:
    name = "empty"

    def search(self, query: str, max_results: int, timeout: float):
        return []


class _ErrorBackend:
    name = "broken"

    def search(self, query: str, max_results: int, timeout: float):
        raise WebSearchError("模拟限流")


class WebSearchServiceTests(unittest.TestCase):
    def test_service_clamps_limit_and_ranks_results(self) -> None:
        backend = _ResultBackend()
        service = WebSearchService(backend, timeout=1.0, max_results=4)
        outcome = service.search("Transformer", max_results=10)
        self.assertTrue(outcome.used)
        self.assertEqual(len(outcome.results), 5)
        self.assertEqual([item.rank for item in outcome.results], [1, 2, 3, 4, 5])
        self.assertEqual(backend.calls[0][1], 5)
        self.assertEqual(backend.calls[0][2], 1.0)
        self.assertEqual(outcome.notice, "")
        self.assertEqual(WebSearchService(backend, timeout=30).timeout, 8.0)

    def test_error_timeout_and_empty_never_raise(self) -> None:
        error_outcome = WebSearchService(_ErrorBackend(), timeout=0.5).search("q")
        self.assertFalse(error_outcome.used)
        self.assertIn("模拟限流", error_outcome.error)
        self.assertEqual(error_outcome.notice, WEB_FALLBACK_NOTICE)

        with self.assertLogs("src.web_search", level="WARNING") as captured:
            logged_failure = WebSearchService(_ErrorBackend(), timeout=0.5).search("q")
        self.assertFalse(logged_failure.used)
        logs = "\n".join(captured.output)
        self.assertIn("联网搜索失败，已回退本地课件", logs)
        self.assertIn("模拟限流", logs)
        self.assertEqual(error_outcome.results, [])

        empty_outcome = WebSearchService(_EmptyBackend(), timeout=0.5).search("q")
        self.assertFalse(empty_outcome.used)
        self.assertTrue(empty_outcome.error)
        self.assertEqual(empty_outcome.notice, WEB_FALLBACK_NOTICE)

        started = time.perf_counter()
        timeout_outcome = WebSearchService(_SlowBackend(), timeout=0.05, max_results=3).search("q")
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 0.25)
        self.assertFalse(timeout_outcome.used)
        self.assertIn("超时", timeout_outcome.error)
        self.assertEqual(timeout_outcome.notice, WEB_FALLBACK_NOTICE)


class WebKnowledgePromptTests(unittest.TestCase):
    def _hit(self) -> RetrievalHit:
        return _hit(_chunk("p2", 2, "鞍点是指梯度为零但既不是极大值也不是极小值点的点。"))

    def test_prompt_uses_internal_blocks_without_source_metadata_or_citation_instructions(self) -> None:
        hits = [self._hit()]
        messages = build_messages(
            "详细讲讲鞍点是什么？有什么最新进展？",
            hits,
            answer_mode="deep",
            web_results=WEB_ITEMS,
        )
        system, user = messages[0]["content"], messages[1]["content"]
        self.assertIn("【课程检索内容】", user)
        self.assertIn("【补充检索内容】", user)
        self.assertIn("外部网页摘要", user)
        self.assertNotIn("https://example.org", user)
        self.assertNotIn("Transformer 2026 最新进展", user)
        self.assertNotIn("来源站点", user)
        self.assertIn("【本题粒度：总体/宏观】", system)
        for dimension in (
            "基本思想与核心概念",
            "数学原理与公式推导",
            "算法步骤/流程",
            "主要变体/类型",
            "优势与不足",
            "典型应用/常见误区",
        ):
            self.assertIn(dimension, system)
        self.assertIn("【数学公式与 LaTeX 要求】", system)
        self.assertIn(r"\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)", system)
        self.assertNotIn("【课件依据】", system)
        self.assertNotIn("【联网补充】", system)
        self.assertNotIn("【底层原理解析/知识拓展】", system)
        self.assertIn("优先依据", system)
        self.assertIn("不得编造", system)
        self.assertIn("不得输出", system)
        self.assertNotIn("[来源n]", system)
        self.assertNotIn("[联网n]", system)
        self.assertNotIn("引用来源", system)
        with self.assertRaises(ValueError):
            build_messages("鞍点是什么？", hits, answer_mode="quick", web_results=WEB_ITEMS)

    def test_finalize_strips_ppt_and_web_source_traces_and_keeps_structure(self) -> None:
        hits = [self._hit()]
        raw = (
            "## 基本思想与核心概念\n根据课件，鞍点是梯度为零的驻点[来源1]。\n\n"
            "## 数学原理与推导过程（或算法步骤）\n梯度为零是驻点的条件[来源1]。\n\n"
            "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n\n"
            "## 对比与拓展 / 常见误区\n外部资料给出最新进展[联网1]，"
            "参考网页 https://example.org/transformer-2026（Transformer 2026 最新进展）。\n\n"
            "引用来源：\n[来源1] 《lesson.pptx》第2页\n[联网1] Transformer 2026 最新进展 — https://example.org/transformer-2026"
        )
        answer = finalize_answer(raw, hits, WEB_ITEMS, answer_mode="deep")
        for title in KNOWLEDGE_SECTION_TITLES:
            self.assertIn(f"## {title}", answer)
        self.assertIn("鞍点是梯度为零的驻点", answer)
        for forbidden in (
            "[来源1]", "[联网1]", "引用来源", "根据课件", "参考网页",
            "lesson.pptx", "第2页", "https://example.org", "Transformer 2026 最新进展",
        ):
            self.assertNotIn(forbidden, answer)
        self.assertFalse(contains_source_trace(answer))

        only_web = finalize_answer("## 基本思想与核心概念\n外部补充[联网2]。", [], WEB_ITEMS, answer_mode="deep")
        self.assertIn("外部补充", only_web)
        self.assertNotIn("[联网2]", only_web)
        self.assertNotIn("https://example.org", only_web)
        self.assertNotIn("Attention 官方说明", only_web)
        self.assertFalse(contains_source_trace(only_web))
        mislabeled = finalize_answer("外部补充[来源1][联网1]。", [], WEB_ITEMS, answer_mode="deep")
        self.assertNotIn("[来源1]", mislabeled)
        self.assertNotIn("[联网1]", mislabeled)
        self.assertNotIn("Transformer 2026 最新进展", mislabeled)
        self.assertFalse(contains_source_trace(mislabeled))

        with_fake = finalize_answer(
            raw + "\n\n联网来源：\n- https://fabricated.example",
            hits,
            WEB_ITEMS,
            answer_mode="deep",
        )
        self.assertNotIn("fabricated.example", with_fake)
        self.assertEqual(finalize_answer(MISSING_ANSWER, hits, WEB_ITEMS), MISSING_ANSWER)
        no_marker = finalize_answer("概括性回答。", hits, WEB_ITEMS, answer_mode="deep")
        self.assertIn("概括性回答", no_marker)
        self.assertNotIn("lesson.pptx", no_marker)
        self.assertNotIn("https://example.org", no_marker)
        self.assertFalse(contains_source_trace(no_marker))

    def test_generator_passes_web_context_and_returns_clean_structured_answer(self) -> None:
        captured: dict = {}

        class Completions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content=(
                                    "## 基本思想与核心概念\n鞍点是梯度为零的驻点[来源1]。\n\n"
                                    "## 数学原理与推导过程（或算法步骤）\n梯度为零是必要条件[来源1]。\n\n"
                                    "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n\n"
                                    "## 对比与拓展 / 常见误区\n最新工程进展补充[联网1]。"
                                )
                            )
                        )
                    ]
                )

        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        generator = DeepSeekGenerator(client=client)
        detailed = generator.generate_detailed(
            "鞍点有什么最新进展？",
            [self._hit()],
            answer_mode="deep",
            model=DEEPSEEK_MODEL,
            web_results=WEB_ITEMS,
        )
        prompt = captured["messages"][1]["content"]
        self.assertIn("【补充检索内容】", prompt)
        self.assertIn("外部网页摘要", prompt)
        self.assertNotIn("https://example.org", prompt)
        self.assertNotIn("Transformer 2026 最新进展", prompt)
        self.assertIn("## 基本思想与核心概念", detailed.answer)
        self.assertIn("最新工程进展补充", detailed.answer)
        self.assertNotIn("[来源1]", detailed.answer)
        self.assertNotIn("[联网1]", detailed.answer)
        self.assertNotIn("https://example.org", detailed.answer)
        self.assertNotIn("lesson.pptx", detailed.answer)
        self.assertFalse(contains_source_trace(detailed.answer))


def _web_outcome(results=None, error="") -> WebSearchOutcome:
    return WebSearchOutcome(
        query="鞍点 最新",
        provider="fake",
        results=list(results or []),
        elapsed_seconds=0.01,
        error=error,
    )


def _web_results() -> list[WebSearchResult]:
    return [
        WebSearchResult("外部网页一", "https://example.org/1", "网页摘要一", "fake", 1),
        WebSearchResult("外部网页二", "https://example.org/2", "网页摘要二", "fake", 2),
    ]


class _FakeWebService:
    provider = "fake"

    def __init__(self, results=None, error="") -> None:
        self.calls: list[tuple] = []
        self.results = _web_results() if results is None else list(results)
        self.error = error

    def search(self, query: str, *, max_results: int = 5) -> WebSearchOutcome:
        self.calls.append((query, max_results))
        return _web_outcome(self.results, error=self.error)


class _FlexibleGenerator:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate_subqueries(self, question: str, *, model: str) -> list[str]:
        return ["鞍点 定义", "鞍点 梯度"]

    def generate_detailed(self, question, hits, *, answer_mode, model, web_results=None) -> GeneratedAnswer:
        self.calls.append(
            {
                "answer_mode": answer_mode,
                "model": model,
                "hit_count": len(hits),
                "web_count": len(web_results or []),
            }
        )
        if web_results and hits:
            content = (
                "## 基本思想与核心概念\n鞍点[来源1]。\n\n"
                "## 数学原理与推导过程（或算法步骤）\n梯度为零的条件[来源1]。\n\n"
                "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n\n"
                "## 对比与拓展 / 常见误区\n外部最新进展补充[联网1]。"
            )
            answer = finalize_answer(content, hits, web_results, answer_mode="deep")
        elif web_results:
            answer = finalize_answer(
                "## 基本思想与核心概念\n外部最新进展补充[联网1]。",
                [],
                web_results,
                answer_mode="deep",
            )
        else:
            answer = finalize_answer(
                "## 基本思想与核心概念\n鞍点[来源1]。",
                hits,
                answer_mode="deep" if answer_mode == "deep" else "quick",
            )
        return GeneratedAnswer(answer=answer, reasoning_content="", model=model)


class _EmptyPipeline:
    def search(self, query: str, mode: str, top_k: int):
        return []


class RAGWebIntegrationTests(unittest.TestCase):
    def test_web_disabled_or_quick_never_calls_search_and_keeps_flags_false(self) -> None:
        index = _index()
        web_service = _FakeWebService()
        generator = _FlexibleGenerator()
        service = RAGService(index, generator=generator, web_search_service=web_service)

        deep_off = service.answer("鞍点是什么？", mode="tfidf", top_k=1, answer_mode="deep", enable_web=False)
        self.assertFalse(deep_off.web_enabled)
        self.assertFalse(deep_off.web_used)
        self.assertEqual(web_service.calls, [])
        self.assertEqual(generator.calls[-1]["web_count"], 0)

        quick_on = service.answer("鞍点是什么？", mode="tfidf", top_k=1, answer_mode="quick", enable_web=True)
        self.assertFalse(quick_on.web_enabled)
        self.assertFalse(quick_on.web_used)
        self.assertEqual(web_service.calls, [])
        self.assertEqual(generator.calls[-1]["answer_mode"], "quick")
        self.assertEqual(generator.calls[-1]["web_count"], 0)

    def test_web_enabled_uses_cleaned_query_and_local_hits_but_hides_sources(self) -> None:
        web_service = _FakeWebService()
        generator = _FlexibleGenerator()
        service = RAGService(_index(), generator=generator, web_search_service=web_service)
        result = service.answer(
            "请配图讲解一下2026年最新的鞍点研究进展",
            mode="tfidf",
            top_k=1,
            answer_mode="deep",
            enable_web=True,
        )
        self.assertTrue(result.web_enabled)
        self.assertTrue(result.web_used)
        self.assertEqual(len(result.web_results), 2)
        self.assertGreater(result.retrieval_seconds, 0.0)
        self.assertGreaterEqual(result.web_search_seconds, 0.0)
        self.assertGreater(result.total_seconds, result.web_search_seconds)
        self.assertIn("2026", result.web_query)
        self.assertIn("最新", result.web_query)
        self.assertNotIn("配图", result.web_query)
        self.assertNotIn("讲解", result.web_query)
        self.assertEqual(web_service.calls[-1][0], result.web_query)
        self.assertEqual(generator.calls[-1]["web_count"], 2)
        self.assertGreater(len(result.hits), 1)
        self.assertIn("## 基本思想与核心概念", result.answer)
        self.assertIn("## 对比与拓展 / 常见误区", result.answer)
        self.assertIn("外部最新进展补充", result.answer)
        for forbidden in ("[联网1]", "[来源1]", "《lesson.pptx》", "https://example.org", "外部网页一"):
            self.assertNotIn(forbidden, result.answer)
        self.assertFalse(contains_source_trace(result.answer))

    def test_web_failure_falls_back_to_local_with_notice(self) -> None:
        failing = _FakeWebService(results=[], error="模拟网络不可用")
        generator = _FlexibleGenerator()
        service = RAGService(_index(), generator=generator, web_search_service=failing)
        result = service.answer("鞍点是什么？", mode="tfidf", top_k=1, answer_mode="deep", enable_web=True)
        self.assertTrue(result.web_enabled)
        self.assertFalse(result.web_used)
        self.assertEqual(result.web_results, [])
        self.assertIn("模拟网络不可用", result.web_error)
        self.assertEqual(_web_outcome([], "模拟网络不可用").notice, WEB_FALLBACK_NOTICE)
        self.assertEqual(generator.calls[-1]["web_count"], 0)
        self.assertGreater(len(result.hits), 0)
        self.assertIn("鞍点", result.answer)
        self.assertNotIn("《lesson.pptx》", result.answer)
        self.assertNotIn("lesson.pptx", result.answer)
        self.assertNotIn("[联网1]", result.answer)
        self.assertFalse(contains_source_trace(result.answer))

    def test_web_can_answer_when_local_has_no_hits(self) -> None:
        generator = _FlexibleGenerator()
        web_service = _FakeWebService()
        service = RAGService(
            _index(),
            generator=generator,
            pipeline=_EmptyPipeline(),
            web_search_service=web_service,
        )
        result = service.answer("2026年最新外部进展", mode="hybrid_rrf", top_k=2, answer_mode="deep", enable_web=True)
        self.assertTrue(result.web_used)
        self.assertEqual(result.hits, [])
        self.assertEqual(len(result.web_results), 2)
        self.assertEqual(generator.calls[-1]["web_count"], 2)
        self.assertNotEqual(result.answer, MISSING_ANSWER)
        self.assertIn("外部最新进展补充", result.answer)
        self.assertNotIn("[联网1]", result.answer)
        self.assertNotIn("[来源1]", result.answer)
        self.assertNotIn("https://example.org", result.answer)
        self.assertFalse(contains_source_trace(result.answer))

    def test_web_fields_survive_history_normalization(self) -> None:
        message = normalize_chat_message(
            {
                "role": "assistant",
                "content": "回答",
                "answer_mode": "deep",
                "web_enabled": True,
                "web_used": True,
                "web_query": "鞍点 最新",
                "web_search_seconds": 0.45,
                "web_provider": "fake",
                "web_error": "",
                "web_results": WEB_ITEMS,
            }
        )
        self.assertTrue(message["web_enabled"])
        self.assertTrue(message["web_used"])
        self.assertEqual(message["web_query"], "鞍点 最新")
        self.assertEqual(len(message["web_results"]), 2)
        self.assertEqual(message["web_results"][0]["url"], "https://example.org/transformer-2026")
        self.assertEqual(message["web_results"][0]["source"], "Example 站点")
        legacy = normalize_chat_message({"role": "assistant", "content": "旧回答"})
        self.assertFalse(legacy["web_enabled"])
        self.assertEqual(legacy["web_results"], [])
        recent = normalize_recent_record(
            {"question": "q", "status": "ok", "web_enabled": True, "web_used": True, "web_result_count": 2}
        )
        self.assertTrue(recent["web_enabled"])
        self.assertTrue(recent["web_used"])
        self.assertEqual(recent["web_result_count"], 2)

    def test_evaluate_answer_modes_can_enable_web(self) -> None:
        index = _index()
        questions = [
            {"id": "q1", "chapter": "测试", "question": "鞍点是什么？", "source_file": "lesson.pptx", "pages": [2]}
        ]
        summary, details = evaluate_answer_modes(
            index,
            questions,
            limit=1,
            retrieval_mode="tfidf",
            top_k=1,
            deep_model=DEEPSEEK_MODEL,
            generator=_FlexibleGenerator(),
            web_search_service=_FakeWebService(),
            enable_web=True,
        )
        self.assertTrue({"avg_web_search_seconds", "web_used_rate", "avg_web_results"} <= set(summary.columns))
        quick = summary[summary["answer_mode"] == "quick"].iloc[0]
        deep = summary[summary["answer_mode"] == "deep"].iloc[0]
        self.assertEqual(quick["web_used_rate"], 0.0)
        self.assertEqual(deep["web_used_rate"], 1.0)
        self.assertEqual(deep["avg_web_results"], 2.0)
        self.assertEqual(int(details[details["answer_mode"] == "deep"].iloc[0]["web_used"]), 1)


@unittest.skipUnless((INDEX_DIR / "metadata.json").exists(), "需要先运行 build_index.py")
class WebUIRegressionTests(unittest.TestCase):
    def test_sidebar_web_toggle_is_disabled_in_quick_and_default_off(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        toggle = next(item for item in app.toggle if item.label == "启用联网搜索增强（可选）")
        self.assertFalse(toggle.value)
        self.assertTrue(toggle.disabled)
        answer_box = next(item for item in app.selectbox if item.label == "回答模式")
        answer_box.set_value("deep").run()
        toggle = next(item for item in app.toggle if item.label == "启用联网搜索增强（可选）")
        self.assertFalse(toggle.value)
        self.assertFalse(toggle.disabled)
        toggle.set_value(True).run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertTrue(next(item for item in app.toggle if item.label == "启用联网搜索增强（可选）").value)

    def test_web_sources_are_not_rendered_and_fallback_is_shown(self) -> None:
        base = {
            "role": "assistant",
            "mode": "hybrid_rrf",
            "answer_mode": "deep",
            "model": DEEPSEEK_MODEL,
            "top_k": 3,
            "timings": {"retrieval_seconds": 0.1, "generation_seconds": 1.0, "total_seconds": 1.4},
            "used_llm": True,
            "error": False,
            "hits": [],
        }
        with_web = {
            **base,
            "content": (
                "## 基本思想与核心概念\n鞍点与驻点的关系。\n\n"
                "## 数学原理与推导过程（或算法步骤）\n梯度为零是驻点的必要条件。\n\n"
                "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n\n"
                "## 对比与拓展 / 常见误区\n外部最新进展可作为补充。"
            ),
            "web_enabled": True,
            "web_used": True,
            "web_query": "鞍点 最新",
            "web_search_seconds": 0.42,
            "web_provider": "ddgs",
            "web_results": WEB_ITEMS,
        }
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        app.session_state["messages"] = [{"role": "user", "content": "鞍点有什么最新资料？"}, with_web]
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        labels = [item.label for item in app.expander]
        self.assertFalse(any("联网搜索来源" in label for label in labels))
        self.assertFalse(any("引用原文片段与分数" in label for label in labels))
        self.assertFalse(any("联网检索不可用" in str(item.value) for item in app.warning))
        captions = "\n".join(str(item.value) for item in app.caption)
        self.assertIn("联网增强：ddgs · 联网耗时 420.0 ms", captions)
        self.assertNotIn("来源站点", captions)
        codes = "\n".join(str(item.value) for item in app.code)
        self.assertNotIn("https://example.org", codes)
        all_markdown = "\n".join(str(item.value) for item in app.markdown)
        self.assertNotIn("https://example.org", all_markdown)
        self.assertNotIn("Example 站点", all_markdown)
        self.assertNotIn("[联网1]", all_markdown)
        self.assertNotIn("引用来源", all_markdown)
        self.assertFalse(any("example.org" in str(item.value) for item in app.caption))

        failed = {
            **base,
            "content": "## 基本思想与核心概念\n鞍点的定义。",
            "web_enabled": True,
            "web_used": False,
            "web_query": "鞍点 最新",
            "web_search_seconds": 0.18,
            "web_provider": "ddgs",
            "web_error": "模拟超时",
            "web_results": [],
        }
        app2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        app2.session_state["messages"] = [{"role": "user", "content": "鞍点最新？"}, failed]
        app2.run()
        self.assertEqual([item.message for item in app2.exception], [])
        self.assertTrue(any(WEB_FALLBACK_NOTICE in str(item.value) for item in app2.warning))
        self.assertFalse(any("🌐 联网搜索来源" in item.label for item in app2.expander))
        self.assertFalse(any("引用原文片段与分数" in item.label for item in app2.expander))


if __name__ == "__main__":
    unittest.main()
