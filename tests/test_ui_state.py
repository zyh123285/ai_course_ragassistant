"""界面历史数据与引用面板回归测试（不访问 DeepSeek API）。"""

from __future__ import annotations

import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest

from src.config import INDEX_DIR
from src.history import (
    normalize_chat_history,
    normalize_chat_message,
    normalize_hit,
    normalize_recent_history,
    normalize_recent_record,
)
from src.query_log import load_recent_queries


APP_PATH = PROJECT_ROOT / "app.py"


@contextmanager
def _temporary_directory():
    """在项目 .tmp 下创建普通目录，兼容当前 Windows 沙箱的临时目录限制。"""

    temp_root = PROJECT_ROOT / ".tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    temporary = temp_root / f"test-ui-{uuid.uuid4().hex[:10]}"
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        yield temporary
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


class HistoryNormalizationTests(unittest.TestCase):
    def test_legacy_chat_history_is_rebuilt_before_rendering(self) -> None:
        raw = {
            "history": [
                {"role": "user", "content": "旧问题"},
                {
                    "type": "ai",
                    "message": "旧回答",
                    "mode": "bm25",
                    "top_k": "2",
                    "retrieval_seconds": 0.1,
                    "generation_seconds": 0.2,
                    "total_seconds": 0.3,
                    "hits": [
                        {
                            "id": "legacy-1",
                            "file": "旧课件.pptx",
                            "title": "旧标题",
                            "snippet": "旧片段",
                            "score": "0.7",
                            # 旧记录只有 pages、没有 page：不能直接索引 hit["page"]。
                            "pages": "2,3",
                        },
                        {
                            "source_file": "second.pptx",
                            "text": "第二条片段",
                            "page": 5,
                            "score_details": None,
                        },
                    ],
                },
                "not-a-message",
                {"role": "tool", "content": "应被忽略"},
            ]
        }
        messages = normalize_chat_history(raw)
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        assistant = messages[1]
        self.assertEqual(assistant["content"], "旧回答")
        self.assertEqual(assistant["top_k"], 2)
        self.assertEqual(assistant["timings"]["total_seconds"], 0.3)
        self.assertEqual(len(assistant["hits"]), 2)

        first = assistant["hits"][0]
        self.assertEqual(first["chunk_id"], "legacy-1")
        self.assertEqual(first["source_file"], "旧课件.pptx")
        self.assertEqual(first["page"], 2)
        self.assertEqual(first["pages"], [2, 3])
        self.assertEqual(first["text"], "旧片段")
        self.assertEqual(first["score"], 0.7)
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["score_details"], {})
        self.assertEqual(
            set(first),
            {
                "chunk_id",
                "source_file",
                "page",
                "pages",
                "title",
                "text",
                "score",
                "rank",
                "score_details",
            },
        )
        second = assistant["hits"][1]
        self.assertEqual(second["page"], 5)
        self.assertEqual(second["pages"], [5])
        self.assertEqual(second["rank"], 2)

    def test_history_normalizers_tolerate_malformed_and_partial_data(self) -> None:
        for raw in (None, "", 123, {"messages": "not-a-list"}, {"other": []}):
            self.assertEqual(normalize_chat_history(raw), [])
        self.assertIsNone(normalize_chat_message("bad"))
        self.assertIsNone(normalize_hit("bad"))
        self.assertEqual(normalize_hit({"source_file": "x"}, fallback_rank=0)["rank"], 1)
        self.assertEqual(normalize_chat_history([{"role": "user", "content": None}]), [{"role": "user", "content": ""}])
        self.assertEqual(
            normalize_chat_history({"messages": [{"role": "assistant", "content": "无元数据"}]})[0]["hits"],
            [],
        )

        raw_recent = [
            None,
            "not-a-dict",
            {"question": None, "elapsed": "bad", "status": "unknown"},
            {
                "question": "有效问题",
                "mode": "bm25",
                "total_seconds": "1.25",
                "status": "ok",
            },
            {"question": "失败问题", "mode_label": None, "status": "failed"},
        ]
        recent = normalize_recent_history(raw_recent, limit=3)
        self.assertEqual([record["question"] for record in recent], ["（问题内容未记录）", "有效问题", "失败问题"])
        self.assertEqual(recent[1]["mode_label"], "BM25 关键词检索")
        self.assertEqual(recent[1]["total_seconds"], 1.25)
        self.assertEqual(recent[1]["status"], "ok")
        self.assertEqual(recent[2]["mode_label"], "未知模式")
        self.assertEqual(recent[2]["status"], "error")
        for record in recent:
            self.assertTrue({"timestamp", "question", "mode", "mode_label", "status", "total_seconds"} <= set(record))
        self.assertIsNone(normalize_recent_record("bad"))

    def test_query_log_reader_normalizes_legacy_records(self) -> None:
        with _temporary_directory() as temporary:
            log_path = Path(temporary) / "query_log.jsonl"
            log_path.write_text(
                "\n".join(
                    [
                        "{not-json}",
                        '{"question": "旧问题", "total_seconds": null, "status": "ok"}',
                        '{"question": "旧失败问题", "mode": "tfidf", "status": "failed"}',
                        '["not", "a", "record"]',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            recent = load_recent_queries(limit=5, log_path=log_path)
            self.assertEqual([record["question"] for record in recent], ["旧问题", "旧失败问题"])
            self.assertEqual(recent[0]["total_seconds"], 0.0)
            self.assertEqual(recent[0]["mode_label"], "未知模式")
            self.assertEqual(recent[1]["status"], "error")
            self.assertEqual(recent[1]["mode_label"], "TF-IDF 向量检索")


@unittest.skipUnless((INDEX_DIR / "metadata.json").exists(), "需要先运行 build_index.py")
class AppStateRenderingTests(unittest.TestCase):
    def test_legacy_history_renders_without_source_traces_or_keyerror(self) -> None:
        source = APP_PATH.read_text(encoding="utf-8")
        self.assertNotIn("<details", source.lower())
        self.assertNotIn("<summary", source.lower())
        self.assertNotIn("引用原文片段与分数", source)
        self.assertNotIn("联网搜索来源", source)

        app = AppTest.from_file(str(APP_PATH), default_timeout=90)
        # 模拟热重载后仍留在 session_state 里的旧版/缺字段结构。
        app.session_state["messages"] = {
            "history": [
                {"role": "user", "content": "旧问题"},
                {
                    "role": "assistant",
                    "content": "旧回答[来源1]。\n\n引用来源：\n[来源1] 《旧课件.pptx》第2-3页",
                    "mode": "bm25",
                    "hits": [
                        {
                            "chunk_id": "legacy-without-page",
                            "source_file": "旧课件.pptx",
                            "title": "旧标题",
                            "text": "旧片段原文",
                            "score": 0.7,
                            "rank": 1,
                            "pages": [2, 3],
                        },
                        {
                            "chunk_id": "legacy-partial",
                            "text": "缺少来源字段的旧片段",
                        },
                    ],
                },
            ]
        }
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertFalse(app.error)

        normalized = app.session_state["messages"]
        self.assertIsInstance(normalized, list)
        self.assertEqual(len(normalized), 2)
        self.assertEqual(normalized[1]["timings"]["total_seconds"], 0.0)
        self.assertEqual(normalized[1]["hits"][0]["page"], 2)
        self.assertEqual(normalized[1]["hits"][0]["pages"], [2, 3])
        self.assertIn("score_details", normalized[1]["hits"][1])
        self.assertIn("旧回答", normalized[1]["content"])
        self.assertFalse(normalized[1]["content"].startswith("## 基本思想与核心概念"))
        for forbidden in ("[来源1]", "引用来源", "旧课件.pptx", "第2-3页"):
            self.assertNotIn(forbidden, normalized[1]["content"])

        expander_labels = [item.label for item in app.expander]
        self.assertFalse(any("引用原文片段与分数" in label for label in expander_labels))
        self.assertFalse(any("联网搜索来源" in label for label in expander_labels))
        markdown_text = "\n".join(str(item.value) for item in app.markdown)
        self.assertNotIn("<details", markdown_text.lower())
        self.assertNotIn("<summary", markdown_text.lower())
        self.assertNotIn("</summary>", markdown_text.lower())
        rendered = markdown_text + "\n" + "\n".join(str(item.value) for item in app.text)
        self.assertIn("旧回答", rendered)
        for forbidden in ("[来源1]", "引用来源", "旧课件.pptx", "旧片段原文", "第2-3页"):
            self.assertNotIn(forbidden, rendered)


if __name__ == "__main__":
    unittest.main()
