"""JSONL 问答日志：最近提问摘要 + 可回放的完整回答快照（不保存 API Key/Prompt）。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .config import QUERY_LOG_PATH
from .history import normalize_history_entry, normalize_recent_record


def append_query_record(
    record: Mapping[str, Any],
    log_path: Path | str = QUERY_LOG_PATH,
) -> None:
    """追加一条 UTF-8 JSON 记录；snapshot 用于侧栏历史回放且永不重新调用模型。"""

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **dict(record),
    }
    snapshot = payload.get("snapshot")
    if isinstance(snapshot, Mapping):
        snapshot_copy = dict(snapshot)
        snapshot_copy.setdefault("timestamp", payload["timestamp"])
        snapshot_copy.setdefault("question", payload.get("question", ""))
        payload["snapshot"] = snapshot_copy
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_recent_queries(
    limit: int = 6,
    log_path: Path | str = QUERY_LOG_PATH,
) -> list[dict[str, Any]]:
    """读取最近若干条合法记录；损坏行会被跳过，不影响应用启动。"""

    path = Path(log_path)
    if limit <= 0 or not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        normalized = normalize_recent_record(record)
        if normalized is not None:
            # 补齐旧日志缺失的 mode_label / status / total_seconds，侧栏不再直接信任原始 JSON。
            records.append(normalized)
        if len(records) >= limit:
            break
    records.reverse()
    return records


def load_recent_history_entries(
    limit: int = 10,
    log_path: Path | str = QUERY_LOG_PATH,
) -> list[dict[str, Any]]:
    """读取最近若干条可回放快照（旧格式条目也返回，但 is_complete=False）。"""

    path = Path(log_path)
    if limit <= 0 or not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        entry = normalize_history_entry(raw, entry_id=f"log-{line_number:06d}")
        if entry is not None:
            entries.append(entry)
    return entries[-limit:]
