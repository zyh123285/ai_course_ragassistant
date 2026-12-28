"""项目级配置：路径、切块参数、检索模式与 DeepSeek 固定配置。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import dotenv_values


# 所有相对路径都以项目根目录为基准，避免从 PyCharm 或任意终端目录启动时失配。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
COURSE_PPT_DIR = PROJECT_ROOT / "data" / "course_ppts"
COURSE_BOOK_DIR = PROJECT_ROOT / "data" / "course_books"
COURSE_BOOK_RAW_DIR = PROJECT_ROOT / "data" / "course_books_raw"
INDEX_DIR = PROJECT_ROOT / "storage" / "index"
RESULTS_DIR = PROJECT_ROOT / "results"
QUERY_LOG_PATH = PROJECT_ROOT / "storage" / "query_log.jsonl"
IMAGE_DIR = PROJECT_ROOT / "storage" / "images"
IMAGE_MAP_PATH = PROJECT_ROOT / "storage" / "image_map.json"
ENV_PATH = PROJECT_ROOT / ".env"

# 电子书处理：原始大 PDF 备份目录不参与扫描/提交；抽取后的 Markdown 每卷不得超过 5MB。
MAX_BOOK_TEXT_BYTES = 5 * 1024 * 1024
BOOK_TEXT_SUFFIXES = {".md", ".txt"}
PDF_BOOK_SUFFIX = ".pdf"

# 切块目标：约 450 字一块，相邻块重叠约 50 字，最大不超过 500 字。
CHUNK_SIZE = 450
CHUNK_OVERLAP = 50
MIN_CHUNK_CHARS = 300
MAX_CHUNK_CHARS = 500
INDEX_VERSION = 2

# PPT 配图提取门槛与展示上限（位图支持 png / jpg / jpeg）。
MIN_IMAGE_SIDE_PX = 100
MIN_IMAGE_BYTES = 5 * 1024
IMAGE_LOOKUP_TOP_HITS = 3
IMAGE_NEIGHBOR_PAGE_WINDOW = 1
IMAGE_MAX_PER_PAGE = 2
IMAGE_MAX_TOTAL = 6

# 混合检索（分数融合）中 BM25 的权重，TF-IDF 权重为 1 - 该值。
HYBRID_BM25_WEIGHT = 0.5
RRF_K = 60
RRF_CANDIDATE_MULTIPLIER = 3
RRF_MIN_CANDIDATES = 20
DEFAULT_TOP_K = 5
MAX_TOP_K = 10

# DeepSeek 的调用参数集中管理；API Key 通过 get_config_value 读取：
# 环境变量（含本地根目录 .env）优先，其次 Streamlit Cloud st.secrets，代码中不保存任何密钥。
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_REASONER_MODEL = "deepseek-reasoner"
DEEPSEEK_ALLOWED_MODELS: tuple[str, ...] = (DEEPSEEK_MODEL, DEEPSEEK_REASONER_MODEL)
DEEPSEEK_TEMPERATURE = 0.2
DEEPSEEK_TIMEOUT_SECONDS = 90.0
DEEPSEEK_MAX_TOKENS = 900
DEEPSEEK_DEEP_MAX_TOKENS = 1700
DEEPSEEK_REASONER_MAX_TOKENS = 2200
DEEPSEEK_REWRITE_MAX_TOKENS = 500
# 多轮记忆：保留最近 5 轮；上下文查询改写使用短超时，失败自动回退原问题。
DEEPSEEK_CONTEXT_REWRITE_MAX_TOKENS = 180
CONTEXT_REWRITE_TIMEOUT_SECONDS = 15.0
CONVERSATION_MEMORY_ROUNDS = 5
CONVERSATION_SUMMARY_MAX_CHARS = 260
RECENT_HISTORY_LIMIT = 10
MISSING_ANSWER = "课程PPT中未找到相关内容"

DEFAULT_BGE_MODEL = "BAAI/bge-small-zh-v1.5"

# 四种检索模式的稳定键与界面显示名。
RETRIEVAL_MODES: dict[str, str] = {
    "bm25": "BM25 关键词检索",
    "tfidf": "TF-IDF 向量检索",
    "hybrid": "混合检索（分数融合）",
    "hybrid_rrf": "混合检索 + RRF 重排",
}
MODE_SHORT_LABELS: dict[str, str] = {
    "bm25": "BM25",
    "tfidf": "TF-IDF",
    "hybrid": "混合",
    "hybrid_rrf": "混合+RRF",
}
DEFAULT_MODE = "hybrid_rrf"

# 混合知识源配置：有 PPT 命中时至少保留约 60% 的结果给老师课件，电子书最多约 40%；
# 如果只有单一来源有命中（如电子书独有主题），则自动回退到该来源的结果。
KNOWLEDGE_SOURCE_SCOPES: dict[str, str] = {
    "all": "全部知识源",
    "ppt": "仅课程 PPT",
    "book": "仅电子书",
}
DEFAULT_SOURCE_SCOPE = "all"
PPT_SOURCE_MIN_SHARE = 0.6

# 回答模式：quick 保持原有单路检索 + 简洁 Prompt；deep 启用多查询、邻页扩展与结构化 Prompt。
ANSWER_MODES: dict[str, str] = {
    "quick": "快速模式",
    "deep": "深度推理模式",
}
ANSWER_MODE_HINTS: dict[str, str] = {
    "quick": "沿用现有单路检索与简洁回答，速度优先。",
    "deep": "先用 LLM 拆解 2–3 个子查询并合并，再补充命中页 ±1 页上下文，最后按三段结构回答。",
}
DEFAULT_ANSWER_MODE = "quick"

# 深度模式的上下文邻页扩展参数：前 3 条命中扩展到同文件 p-1 / p / p+1 页，最多新增 8 块。
DEEP_NEIGHBOR_HIT_LIMIT = 3
DEEP_NEIGHBOR_PAGE_WINDOW = 1
DEEP_MAX_NEIGHBOR_CHUNKS = 8
DEEP_MULTI_QUERY_TOP_K_MULTIPLIER = 1

# 可选联网搜索增强（仅深度模式）：默认关闭；单次硬超时 8 秒，最多保留 5 条结果。
WEB_SEARCH_TIMEOUT_SECONDS = 8.0
WEB_SEARCH_MAX_RESULTS = 5
WEB_SEARCH_MAX_LIMIT = 5
WEB_SEARCH_PROVIDERS = ("auto", "ddgs", "tavily", "bocha")
WEB_FALLBACK_NOTICE = "联网检索不可用，已回退本地课件回答"


def load_environment() -> bool:
    """解析项目根目录的 .env（仅作最后兜底）；不把它伪装成 os.environ。

    Streamlit Community Cloud 不提交 .env，而是通过 st.secrets 提供密钥；
    具体配置读取统一走 get_config_value：环境变量 > st.secrets > .env > 默认值。
    """

    return bool(_read_dotenv_values())


def _read_dotenv_values() -> dict[str, str]:
    """读取本地 .env，但不写入 os.environ（避免抢占 st.secrets 的优先级）。"""

    try:
        raw_values = dotenv_values(dotenv_path=ENV_PATH, encoding="utf-8")
    except Exception:
        return {}
    values: dict[str, str] = {}
    for key, value in raw_values.items():
        if key and value is not None and str(value).strip():
            values[str(key).strip()] = str(value).strip()
    return values


def _streamlit_secret(name: str) -> str:
    """在 Streamlit 运行时读取 st.secrets；无 secrets.toml 或非运行时安静返回空。"""

    try:
        import streamlit as st

        secrets = st.secrets
        if name not in secrets:
            return ""
        value: Any = secrets[name]
    except Exception:
        # 本地无 .streamlit/secrets.toml、裸脚本或测试环境都可能抛异常，不应阻断启动。
        return ""
    if value is None:
        return ""
    return str(value).strip()


def get_config_value(
    name: str,
    default: str = "",
    *,
    environ: Mapping[str, str] | None = None,
) -> str:
    """
    读取配置的统一入口：os.getenv / 进程环境变量 → Streamlit st.secrets[name]
    → 本地项目根目录 .env → default。.env 不再注入 os.environ，确保 Secrets 在其之前生效。

    显式传入 environ 时只读取该映射（供测试/调用方隔离）；不访问 st.secrets。
    """

    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is not None and str(raw).strip():
        return str(raw).strip()
    if environ is None:
        secret = _streamlit_secret(name)
        if secret:
            return secret
        dotenv_value = _read_dotenv_values().get(name, "")
        if dotenv_value:
            return dotenv_value
    return default


def _env_flag(name: str) -> bool:
    return get_config_value(name, "false").strip().lower() in {"1", "true", "yes", "on"}


def bge_enabled() -> bool:
    """读取 BGE 开关；默认关闭，因此默认环境完全不依赖 torch。"""

    return _env_flag("ENABLE_BGE")


def desired_embedding_backend() -> str:
    """返回当前 .env 希望使用的向量后端名称。"""

    return "bge" if bge_enabled() else "tfidf"


def bge_model_name() -> str:
    """读取可选 BGE 模型名，未配置时使用轻量中文小模型。"""

    return get_config_value("BGE_MODEL_NAME") or DEFAULT_BGE_MODEL


def bge_device() -> str:
    """BGE 默认在 CPU 上运行，有可用 GPU 时也可显式改写环境变量。"""

    return get_config_value("BGE_DEVICE", "cpu") or "cpu"


def deepseek_default_model() -> str:
    """深度模式默认模型；可用 DEEPSEEK_DEEP_MODEL 指定 chat 或 reasoner。"""

    configured = get_config_value("DEEPSEEK_DEEP_MODEL")
    return configured if configured in DEEPSEEK_ALLOWED_MODELS else DEEPSEEK_MODEL


def web_search_default_enabled() -> bool:
    """读取 .env 的 ENABLE_WEB_SEARCH 作为深度模式开关的初始值；默认 false。"""

    return _env_flag("ENABLE_WEB_SEARCH")
