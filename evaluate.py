"""离线检索评估：25 道人工智能课程题，对比四种模式的 Hit Rate@K、MRR 与平均检索耗时。"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from src.answer_eval import evaluate_answer_modes
from src.config import (
    DEFAULT_MODE,
    DEFAULT_TOP_K,
    DEEPSEEK_ALLOWED_MODELS,
    DEEPSEEK_MODEL,
    INDEX_DIR,
    MODE_SHORT_LABELS,
    PROJECT_ROOT,
    RESULTS_DIR,
    RETRIEVAL_MODES,
    load_environment,
)
from src.generator import DeepSeekGenerator, GenerationError, MissingAPIKeyError
from src.index import IndexLoadError, KnowledgeIndex
from src.models import RetrievalHit
from src.retrieval import RetrievalPipeline


QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "questions.json"
SUMMARY_FILENAME = "eval_results.csv"
DETAILS_FILENAME = "eval_details.csv"
CHART_FILENAME = "eval_results.png"
ANSWER_SUMMARY_FILENAME = "answer_mode_results.csv"
ANSWER_DETAILS_FILENAME = "answer_mode_details.csv"
DEFAULT_REPEATS = 3

CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "Arial Unicode MS",
]


def _prepare_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def load_questions(path: Path | str = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """读取内置题库并做基本结构检查，避免错误的真值文件静默影响评估。"""

    questions_path = Path(path)
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not (20 <= len(data) <= 30):
        raise ValueError("评估题库必须是包含 20–30 道题的 JSON 数组")
    required = {"id", "question", "source_file", "pages"}
    seen_ids: set[str] = set()
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"评估题库第 {index} 条缺少必要字段：{sorted(required)}")
        question_id = str(item["id"])
        if question_id in seen_ids:
            raise ValueError(f"评估题库存在重复 id：{question_id}")
        seen_ids.add(question_id)
        pages = item["pages"]
        if not isinstance(pages, list) or not pages or not all(isinstance(p, int) and p > 0 for p in pages):
            raise ValueError(f"评估题 {question_id} 的 pages 必须为正整数列表")
    return data


def is_relevant(hit: RetrievalHit, question: dict[str, Any]) -> bool:
    """同一来源文件且切块覆盖任一标注相关页码，即视为该题命中相关证据。"""

    return hit.source_file == str(question["source_file"]) and bool(
        set(hit.pages) & {int(page) for page in question["pages"]}
    )


def evaluate_retrieval(
    index: KnowledgeIndex,
    questions: Sequence[dict[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
    repeats: int = DEFAULT_REPEATS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """运行四模式评估并返回 (汇总表, 逐题明细表)。"""

    if top_k <= 0:
        raise ValueError("top_k 必须为正整数")
    if repeats <= 0:
        raise ValueError("repeats 必须为正整数")

    pipeline = RetrievalPipeline(index.chunks, index.embedding_backend, index.embeddings)
    # 预热：先让 jieba 查询分词、向量器及各类缓存就绪，再开始正式计时。
    warmup_question = str(questions[0]["question"])
    for mode in RETRIEVAL_MODES:
        pipeline.search(warmup_question, mode=mode, top_k=top_k)

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for mode, mode_label in RETRIEVAL_MODES.items():
        hit_total = 0.0
        reciprocal_total = 0.0
        latency_samples: list[float] = []
        for question in questions:
            text = str(question["question"])
            hits: list[RetrievalHit] = []
            elapsed_runs: list[float] = []
            for _ in range(repeats):
                started = time.perf_counter_ns()
                hits = pipeline.search(text, mode=mode, top_k=top_k)
                elapsed_runs.append((time.perf_counter_ns() - started) / 1_000_000.0)
            elapsed_ms = statistics.mean(elapsed_runs)
            latency_samples.append(elapsed_ms)

            relevant_ranks = [
                rank for rank, hit in enumerate(hits, start=1) if is_relevant(hit, question)
            ]
            is_hit = 1.0 if relevant_ranks else 0.0
            reciprocal_rank = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
            hit_total += is_hit
            reciprocal_total += reciprocal_rank

            detail_rows.append(
                {
                    "mode": mode,
                    "mode_label": mode_label,
                    "question_id": question["id"],
                    "chapter": question.get("chapter", ""),
                    "question": text,
                    "expected_source_file": question["source_file"],
                    "expected_pages": ",".join(str(page) for page in question["pages"]),
                    "hit": int(is_hit),
                    "first_relevant_rank": relevant_ranks[0] if relevant_ranks else "",
                    "reciprocal_rank": round(reciprocal_rank, 6),
                    "elapsed_ms": round(elapsed_ms, 4),
                    "retrieved": " ; ".join(
                        f"{hit.source_file} | pages={','.join(str(p) for p in hit.pages)} | score={hit.score:.6f}"
                        for hit in hits
                    ),
                }
            )

        count = len(questions)
        summary_rows.append(
            {
                "mode": mode,
                "mode_label": mode_label,
                "top_k": int(top_k),
                "question_count": count,
                "hit_rate_at_k": round(hit_total / count, 6),
                "mrr": round(reciprocal_total / count, 6),
                "avg_response_time_ms": round(statistics.mean(latency_samples), 4),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def _chinese_font_name() -> str | None:
    """选择可用的中文字体；Windows 常见字体缺失时动态注册字体文件。"""

    installed = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in CHINESE_FONT_CANDIDATES:
        if candidate in installed:
            return candidate
    if sys.platform.startswith("win") and os.environ.get("WINDIR"):
        windows_fonts = Path(os.environ["WINDIR"]) / "Fonts"
        for filename in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc"):
            font_path = windows_fonts / filename
            if font_path.exists():
                try:
                    font_manager.fontManager.addfont(str(font_path))
                except Exception:
                    continue
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in CHINESE_FONT_CANDIDATES:
        if candidate in installed:
            return candidate
    return None


def plot_results(
    summary: pd.DataFrame,
    output_path: Path | str,
    *,
    top_k: int,
    question_count: int,
    repeats: int,
) -> Path:
    """绘制三联柱状图：Hit Rate@K、MRR、平均检索响应时间（毫秒）。"""

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    chinese_font = _chinese_font_name()
    has_chinese = chinese_font is not None
    if chinese_font:
        plt.rcParams["font.sans-serif"] = [chinese_font, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    modes = list(summary["mode"])
    x = np.arange(len(modes))
    colors = ["#4F8EE8", "#32A98A", "#F0A33A", "#8664DD"]
    mode_names = (
        [MODE_SHORT_LABELS[mode] for mode in modes]
        if has_chinese
        else ["BM25", "TF-IDF", "Hybrid", "Hybrid+RRF"]
    )
    metrics = [
        ("hit_rate_at_k", "Hit Rate@K", "{:.3f}"),
        ("mrr", "MRR", "{:.3f}"),
        (
            "avg_response_time_ms",
            "平均检索响应时间（ms）" if has_chinese else "Avg Latency (ms)",
            "{:.2f}",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.55))
    fig.patch.set_facecolor("#F7F9FD")
    for axis, (column, title, value_format) in zip(axes, metrics):
        values = summary[column].astype(float).tolist()
        bars = axis.bar(
            x,
            values,
            width=0.62,
            color=colors[: len(modes)],
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )
        axis.set_facecolor("#FFFFFF")
        axis.set_title(title, fontsize=13, fontweight="bold", color="#1B2E50", pad=14)
        axis.set_xticks(x, mode_names, fontsize=10.5)
        axis.grid(axis="y", color="#E5ECF7", linewidth=0.9, zorder=0)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#CDD8EA")
        axis.spines["bottom"].set_color("#CDD8EA")
        axis.tick_params(colors="#53627B", labelsize=10)

        if column == "avg_response_time_ms":
            axis.set_ylabel("毫秒 (ms)" if has_chinese else "Milliseconds (ms)", color="#63728A", fontsize=10)
            top = max(values) if values else 1.0
            axis.set_ylim(0, max(top * 1.24, 0.1))
        else:
            axis.set_ylabel("比例（0–1）" if has_chinese else "Ratio (0-1)", color="#63728A", fontsize=10)
            axis.set_ylim(0, 1.13)
            axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.025 if column != "avg_response_time_ms" else max(values, default=1.0) * 0.025),
                value_format.format(value),
                ha="center",
                va="bottom",
                fontsize=10.2,
                fontweight="bold",
                color="#263A59",
            )

    if has_chinese:
        super_title = f"四种检索模式离线评估 · Top-K = {top_k} · {question_count} 道课程题"
        footnote = (
            f"口径：仅统计本地检索（每题预热后重复 {repeats} 次取平均，不调用 DeepSeek API）；"
            "同文件且切块覆盖任一标注相关页码即记为命中。"
        )
    else:
        super_title = f"Retrieval Offline Evaluation · Top-K = {top_k} · {question_count} Questions"
        footnote = (
            f"Scope: local retrieval only ({repeats} repeats per question after warm-up; no LLM API). "
            "A hit requires the expected file and at least one labeled page in the chunk."
        )
    fig.suptitle(super_title, fontsize=17, fontweight="bold", color="#13284C", y=0.975)
    fig.text(0.5, 0.028, footnote, ha="center", va="bottom", fontsize=8.9, color="#6C7B92")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.205, wspace=0.24)
    fig.savefig(target, dpi=190, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return target


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="对比 BM25 / TF-IDF / 混合检索 / 混合+RRF 的 Hit Rate@K、MRR 与平均检索耗时"
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="评估使用的 Top-K，默认 5")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="每题计时重复次数，默认 3")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR, help="已构建索引目录")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH, help="评估题库 JSON 路径")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR, help="CSV 与 PNG 输出目录")
    parser.add_argument(
        "--compare-answer-modes",
        action="store_true",
        help="额外调用真实 DeepSeek API 对比快速/深度问答模式（消耗 Token；默认关闭）",
    )
    parser.add_argument(
        "--answer-eval-count",
        type=int,
        default=5,
        help="问答模式对比抽样题数，默认 5",
    )
    parser.add_argument(
        "--answer-eval-model",
        choices=list(DEEPSEEK_ALLOWED_MODELS),
        default=DEEPSEEK_MODEL,
        help="深度模式对比所用的模型：deepseek-chat 或 deepseek-reasoner",
    )
    parser.add_argument(
        "--enable-web",
        action="store_true",
        help="仅在 --compare-answer-modes 时生效：让深度模式使用可选联网搜索增强（快速模式仍纯本地 PPT）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _prepare_console()
    load_environment()
    args = _build_parser().parse_args(argv)
    if args.top_k <= 0 or args.repeats <= 0 or args.answer_eval_count <= 0:
        print("[错误] --top-k、--repeats 与 --answer-eval-count 必须为正整数")
        return 1
    if args.enable_web and not args.compare_answer_modes:
        print("[提示] --enable-web 仅与 --compare-answer-modes 一起生效；本次只运行离线检索评估。")

    try:
        questions = load_questions(args.questions)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[错误] 无法读取评估题库：{exc}")
        return 1
    try:
        index = KnowledgeIndex.load(args.index_dir)
    except (IndexLoadError, OSError) as exc:
        print(f"[错误] 无法加载索引：{exc}")
        print("请先运行：python build_index.py")
        return 1

    # 真值页码必须真实存在于已解析知识库，防止题库与课件版本错位。
    source_page_max: dict[str, int] = {}
    for chunk in index.chunks:
        source_page_max[chunk.source_file] = max(
            source_page_max.get(chunk.source_file, 0), max(chunk.pages)
        )
    for question in questions:
        source_file = str(question["source_file"])
        if source_file not in source_page_max:
            print(f"[错误] 题库 {question['id']} 指定的来源文件不在索引中：{source_file}")
            return 1
        if any(int(page) > source_page_max[source_file] for page in question["pages"]):
            print(f"[错误] 题库 {question['id']} 的相关页码超出该文件页数范围")
            return 1

    summary, details = evaluate_retrieval(
        index,
        questions,
        top_k=args.top_k,
        repeats=args.repeats,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / SUMMARY_FILENAME
    details_path = output_dir / DETAILS_FILENAME
    chart_path = output_dir / CHART_FILENAME
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    details.to_csv(details_path, index=False, encoding="utf-8-sig")
    plot_results(
        summary,
        chart_path,
        top_k=args.top_k,
        question_count=len(questions),
        repeats=args.repeats,
    )

    print("=" * 82)
    print(f"课程 RAG 离线检索评估 · Top-K={args.top_k} · {len(questions)} 题 · 每题计时 {args.repeats} 次")
    print(f"向量后端：{index.embedding_backend.name.upper()} · 知识库：{index.stats.get('page_count', 0)} 页 / {len(index.chunks)} 切块")
    print("=" * 82)
    display = summary.rename(
        columns={
            "mode_label": "检索模式",
            "hit_rate_at_k": "Hit Rate@K",
            "mrr": "MRR",
            "avg_response_time_ms": "平均检索耗时(ms)",
        }
    )[["检索模式", "Hit Rate@K", "MRR", "平均检索耗时(ms)"]]
    print(display.to_string(index=False))
    print("-" * 82)
    print("说明：Hit Rate@K 与 MRR 基于标注文件/页码；耗时仅为本地检索平均响应时间，不含 DeepSeek API 生成，也不消耗 Token。")
    print(f"汇总 CSV：{summary_path}")
    print(f"逐题明细：{details_path}")
    print(f"柱状图：  {chart_path}")

    if args.compare_answer_modes:
        generator = DeepSeekGenerator()
        if not generator.is_configured:
            print("[错误] 已请求 --compare-answer-modes，但未配置 DEEPSEEK_API_KEY；未发起真实问答评估。")
            return 1
        compare_count = min(args.answer_eval_count, len(questions))
        print("-" * 82)
        print(
            f"[真实 API 对比] 快速模式 vs 深度推理模式 · {compare_count} 题 · "
            f"检索={DEFAULT_MODE} / Top-{args.top_k} / 深度模型={args.answer_eval_model} / "
            f"联网增强={'开启（仅深度）' if args.enable_web else '关闭'}"
        )
        print(
            "注意：本阶段会真实调用 DeepSeek，每题快速 1 次、深度至少 2 次，消耗 Token 并耗时更长；"
            "开启 --enable-web 时深度模式还会发起联网搜索。"
        )
        try:
            answer_summary, answer_details = evaluate_answer_modes(
                index,
                questions,
                limit=compare_count,
                retrieval_mode=DEFAULT_MODE,
                top_k=args.top_k,
                deep_model=args.answer_eval_model,
                generator=generator,
                enable_web=args.enable_web,
            )
        except (MissingAPIKeyError, GenerationError, ValueError) as exc:
            print(f"[错误] 快速/深度模式对比失败：{exc}")
            return 1
        except Exception as exc:
            print(f"[错误] 快速/深度模式对比未预期失败（{type(exc).__name__}）：{exc}")
            return 1

        answer_summary_path = output_dir / ANSWER_SUMMARY_FILENAME
        answer_details_path = output_dir / ANSWER_DETAILS_FILENAME
        answer_summary.to_csv(answer_summary_path, index=False, encoding="utf-8-sig")
        answer_details.to_csv(answer_details_path, index=False, encoding="utf-8-sig")
        display_answer = answer_summary.rename(
            columns={
                "answer_mode_label": "回答模式",
                "model": "模型",
                "question_count": "题数",
                "avg_total_seconds": "平均总耗时(s)",
                "avg_query_rewrite_seconds": "平均查询改写(s)",
                "avg_retrieval_seconds": "平均检索(s)",
                "avg_generation_seconds": "平均生成(s)",
                "avg_web_search_seconds": "平均联网耗时(s)",
                "web_used_rate": "联网使用率",
                "avg_web_results": "平均联网条数",
                "evidence_hit_rate": "检索证据命中率",
                "source_free_rate": "无来源痕迹率",
                "structured_answer_rate": "自适应结构合规率",
                "refusal_rate": "拒答率",
            }
        )[
            [
                "回答模式",
                "模型",
                "题数",
                "平均总耗时(s)",
                "平均查询改写(s)",
                "平均检索(s)",
                "平均生成(s)",
                "平均联网耗时(s)",
                "联网使用率",
                "平均联网条数",
                "证据命中率",
                "无来源痕迹率",
                "自适应结构合规率",
                "拒答率",
            ]
        ]
        print(display_answer.to_string(index=False))
        print(
            "说明：无来源痕迹率检查最终回答不含引用编号、文件名、页码、URL 或来源说明；"
            "自适应结构合规率仅统计非拒答回答（总体/宏观问题需有清晰多小节结构，局部问题不得附带无关的总体/优缺点/延伸小节，普通具体问题不强制固定模板）；"
            "检索证据命中率仍按后端 hits 是否覆盖期望文件/页码计算，仅用于评估、不展示给用户；"
            "联网使用率/平均联网条数在关闭联网时均为 0；"
            "更细的耗时、图片数、上下文块数、联网降级信息与回答预览见明细 CSV。"
        )
        print(f"问答模式汇总：{answer_summary_path}")
        print(f"问答模式明细：{answer_details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
