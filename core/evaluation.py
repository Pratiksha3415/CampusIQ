"""Evaluation engine for CampusIQ RAG pipeline.

Supports:
- 25-question test suite (10 easy, 10 difficult, 5 unanswerable)
- Real generation via local Ollama (zero fake metrics)
- Actual latency (seconds) and memory (psutil RSS MB & system %)
- Transparent keyword/refusal-based accuracy scoring
- Hallucination tracking for both answerable and unanswerable questions
- Before-and-after single-variable experiment (e.g., chunk size)
- Excel and CSV export of full evaluation results
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence
import json
import re

import pandas as pd

from core.llm_engine import DEFAULT_MODEL, DEFAULT_OLLAMA_HOST, NOT_FOUND_MESSAGE, generate_grounded_answer
from core.metrics import get_memory_snapshot
from core.pdf_processor import ProcessedDocument, chunk_document
from core.retriever import TFIDFRetriever

EVAL_DIR = Path(__file__).resolve().parent.parent / "evaluation"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


@dataclass
class EvalQuestion:
    """One question in the 25-question evaluation suite."""

    id: str
    category: str  # "easy" | "difficult" | "unanswerable"
    question: str
    expected_answer: str
    expected_keywords: List[str] = field(default_factory=list)
    expected_page: Optional[int] = None
    notes: str = ""


@dataclass
class EvalItemResult:
    """Measured outcome for a single evaluation question."""

    id: str
    category: str
    question: str
    expected_answer: str
    expected_page: Optional[int]
    model_answer: str
    retrieved_pages: List[int]
    top_similarity_score: float
    found_in_document: bool
    accuracy_score: float  # 0.0 to 1.0
    is_correct: bool
    hallucination_flag: bool
    latency_seconds: float
    process_rss_mb: float
    system_ram_percent: float
    error: Optional[str] = None
    failure_reason: str = ""


def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"\b[a-z0-9]{3,}\b", (text or "").lower()))


def score_answer(question_item: EvalQuestion, answer: str, found_in_document: bool, retrieved_pages: List[int]) -> tuple[float, bool, bool, str]:
    """Score a single model answer transparently.

    Returns:
        (accuracy_score, is_correct, hallucination_flag, failure_reason)
    """
    ans_lower = (answer or "").strip().lower()
    is_refusal = (
        not found_in_document
        or "i could not find this information in the uploaded document" in ans_lower
    )

    if question_item.category == "unanswerable":
        if is_refusal:
            return 1.0, True, False, ""
        return (
            0.0,
            False,
            True,
            "Hallucinated an answer for an unanswerable question instead of refusing.",
        )

    # Answerable (easy or difficult)
    if is_refusal:
        reason = "False refusal: model did not find an answer that should be in the document."
        if question_item.expected_page and question_item.expected_page not in retrieved_pages:
            reason += f" Expected page {question_item.expected_page} was not retrieved (got {retrieved_pages or 'none'})."
        return 0.0, False, False, reason

    # Check keyword coverage against expected_keywords (or fallback to expected_answer tokens)
    keywords = [k.strip().lower() for k in question_item.expected_keywords if k.strip()]
    if not keywords:
        stopwords = {
            "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
            "have", "has", "not", "but", "what", "which", "how", "when", "where", "does",
            "into", "about", "using", "based", "their", "they", "will", "should", "must",
        }
        keywords = sorted(_tokenize_words(question_item.expected_answer) - stopwords)[:6]

    if not keywords:
        return 0.5, False, False, "No reference keywords defined for automated scoring."

    matched = [kw for kw in keywords if kw in ans_lower]
    kw_score = len(matched) / len(keywords)

    page_bonus = 0.0
    if question_item.expected_page is not None:
        if question_item.expected_page in retrieved_pages:
            page_bonus = 0.1
    final_score = round(min(1.0, kw_score * 0.9 + page_bonus if question_item.expected_page else kw_score), 3)

    is_correct = kw_score >= 0.5
    # Heuristic hallucination flag: very low overlap with expected terms on an answerable Q
    hallucination_flag = kw_score < 0.25 and not is_refusal

    failure_reason = ""
    if not is_correct:
        missing = [kw for kw in keywords if kw not in matched]
        if hallucination_flag:
            failure_reason = (
                f"Low factual alignment ({int(kw_score*100)}% keyword match). "
                f"Missing key concepts: {', '.join(missing[:5])}."
            )
        else:
            failure_reason = (
                f"Partial answer ({int(kw_score*100)}% keyword match). "
                f"Missing: {', '.join(missing[:5])}."
            )
        if question_item.expected_page and question_item.expected_page not in retrieved_pages:
            failure_reason += f" Retrieval missed target page {question_item.expected_page}."

    return final_score, is_correct, hallucination_flag, failure_reason


def load_question_suite(path: Optional[Path] = None) -> List[EvalQuestion]:
    """Load the 25-question evaluation suite from JSON."""
    target = path or (EVAL_DIR / "question_suite.json")
    if not target.exists():
        return []
    raw = json.loads(target.read_text(encoding="utf-8"))
    items: List[EvalQuestion] = []
    for row in raw:
        items.append(
            EvalQuestion(
                id=str(row["id"]),
                category=str(row["category"]).lower(),
                question=str(row["question"]),
                expected_answer=str(row.get("expected_answer", "")),
                expected_keywords=list(row.get("expected_keywords", [])),
                expected_page=row.get("expected_page"),
                notes=str(row.get("notes", "")),
            )
        )
    return items


def save_question_suite(questions: Sequence[EvalQuestion], path: Optional[Path] = None) -> Path:
    """Persist the question suite to JSON."""
    target = path or (EVAL_DIR / "question_suite.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps([asdict(q) for q in questions], indent=2), encoding="utf-8")
    return target


def summarize_results(results: Sequence[EvalItemResult], config: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Compute aggregate real evaluation metrics."""
    if not results:
        return {
            "measured": False,
            "total_questions": 0,
            "accuracy_pct": None,
            "avg_latency_s": None,
            "peak_rss_mb": None,
            "avg_ram_pct": None,
            "hallucination_count": None,
            "hallucination_rate_pct": None,
            "error_count": None,
            "by_category": {},
            "config": config or {},
        }

    total = len(results)
    correct = sum(1 for r in results if r.is_correct)
    hallucinations = sum(1 for r in results if r.hallucination_flag)
    errors = sum(1 for r in results if r.error)
    latencies = [r.latency_seconds for r in results if r.latency_seconds >= 0]
    rss_vals = [r.process_rss_mb for r in results if r.process_rss_mb > 0]
    ram_vals = [r.system_ram_percent for r in results if r.system_ram_percent > 0]

    by_category: Dict[str, dict] = {}
    for cat in ("easy", "difficult", "unanswerable"):
        cat_rows = [r for r in results if r.category == cat]
        if cat_rows:
            by_category[cat] = {
                "count": len(cat_rows),
                "correct": sum(1 for r in cat_rows if r.is_correct),
                "accuracy_pct": round(100 * sum(1 for r in cat_rows if r.is_correct) / len(cat_rows), 1),
                "avg_score": round(sum(r.accuracy_score for r in cat_rows) / len(cat_rows), 3),
                "hallucinations": sum(1 for r in cat_rows if r.hallucination_flag),
                "avg_latency_s": round(sum(r.latency_seconds for r in cat_rows) / len(cat_rows), 2),
            }

    return {
        "measured": True,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_questions": total,
        "correct_count": correct,
        "accuracy_pct": round(100.0 * correct / total, 1),
        "mean_score": round(sum(r.accuracy_score for r in results) / total, 3),
        "avg_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "peak_rss_mb": round(max(rss_vals), 2) if rss_vals else 0.0,
        "avg_ram_pct": round(sum(ram_vals) / len(ram_vals), 1) if ram_vals else 0.0,
        "hallucination_count": hallucinations,
        "hallucination_rate_pct": round(100.0 * hallucinations / total, 1),
        "error_count": errors,
        "by_category": by_category,
        "config": config or {},
    }


def get_worst_failures(results: Sequence[EvalItemResult], top_n: int = 3) -> List[EvalItemResult]:
    """Identify the worst-performing evaluation items for diagnostic review."""
    failures = [r for r in results if not r.is_correct or r.hallucination_flag or r.error]
    failures.sort(
        key=lambda r: (
            0 if r.hallucination_flag else (1 if r.error else 2),
            r.accuracy_score,
            -r.latency_seconds,
        )
    )
    return failures[:top_n]


def run_evaluation(
    document: ProcessedDocument,
    questions: Sequence[EvalQuestion],
    model_name: str = DEFAULT_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    top_k: int = 4,
    min_score: float = 0.08,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> tuple[List[EvalItemResult], Dict[str, object]]:
    """Run the full evaluation pipeline against a real uploaded PDF and local Ollama."""
    chunks = chunk_document(document, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    retriever = TFIDFRetriever(chunks)
    results: List[EvalItemResult] = []
    total = len(questions)

    for idx, q in enumerate(questions, start=1):
        if progress_callback:
            progress_callback(idx, total, q.question)

        retrieved = retriever.retrieve(q.question, top_k=top_k, min_score=min_score)
        retrieved_pages = sorted({r.chunk.page_number for r in retrieved})

        ans = generate_grounded_answer(
            question=q.question,
            retrieved_results=retrieved,
            model_name=model_name,
            host=host,
            min_relevance_score=min_score,
        )

        if ans.error:
            acc, ok, hall, reason = 0.0, False, False, f"Execution error: {ans.error}"
        else:
            acc, ok, hall, reason = score_answer(q, ans.answer, ans.found_in_document, retrieved_pages)

        mem = get_memory_snapshot()
        results.append(
            EvalItemResult(
                id=q.id,
                category=q.category,
                question=q.question,
                expected_answer=q.expected_answer,
                expected_page=q.expected_page,
                model_answer=ans.answer if ans.answer else NOT_FOUND_MESSAGE,
                retrieved_pages=retrieved_pages,
                top_similarity_score=ans.top_similarity_score,
                found_in_document=ans.found_in_document,
                accuracy_score=acc,
                is_correct=ok,
                hallucination_flag=hall,
                latency_seconds=ans.latency_seconds,
                process_rss_mb=max(ans.process_rss_mb, mem.process_rss_mb),
                system_ram_percent=ans.system_ram_percent,
                error=ans.error,
                failure_reason=reason,
            )
        )

    config = {
        "document": document.filename,
        "page_count": document.page_count,
        "model": model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "min_similarity_score": min_score,
        "num_chunks": len(chunks),
    }
    summary = summarize_results(results, config=config)
    return results, summary


def results_to_dataframe(results: Sequence[EvalItemResult]) -> pd.DataFrame:
    """Convert evaluation results into a flat Pandas DataFrame."""
    rows = []
    for r in results:
        rows.append(
            {
                "ID": r.id,
                "Category": r.category.title(),
                "Question": r.question,
                "Expected Answer": r.expected_answer,
                "Expected Page": r.expected_page if r.expected_page is not None else "N/A",
                "Model Answer": r.model_answer,
                "Retrieved Pages": ", ".join(str(p) for p in r.retrieved_pages) if r.retrieved_pages else "None",
                "Top Similarity": r.top_similarity_score,
                "Found in Doc": "Yes" if r.found_in_document else "No",
                "Accuracy Score": r.accuracy_score,
                "Correct": "Yes" if r.is_correct else "No",
                "Hallucination": "Yes" if r.hallucination_flag else "No",
                "Latency (s)": r.latency_seconds,
                "Process RSS (MB)": r.process_rss_mb,
                "System RAM (%)": r.system_ram_percent,
                "Failure Reason": r.failure_reason,
                "Error": r.error or "",
            }
        )
    return pd.DataFrame(rows)


def save_eval_run(
    results: Sequence[EvalItemResult],
    summary: Dict[str, object],
    run_label: str = "baseline",
) -> Path:
    """Save an evaluation run JSON file to evaluation/runs/."""
    runs_dir = EVAL_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / f"{run_label}.json"
    payload = {
        "run_label": run_label,
        "summary": summary,
        "results": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_eval_run(run_label: str = "baseline") -> Optional[dict]:
    path = EVAL_DIR / "runs" / f"{run_label}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def export_evaluation_excel(
    results: Sequence[EvalItemResult],
    summary: Dict[str, object],
    comparison_df: Optional[pd.DataFrame] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Export evaluation summary, question-level results, and optional A/B table to Excel."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (OUTPUTS_DIR / "campusiq_evaluation_results.xlsx")

    df_results = results_to_dataframe(results)
    summary_rows = [
        {"Metric": "Measured", "Value": "Yes" if summary.get("measured") else "Not measured"},
        {"Metric": "Timestamp", "Value": summary.get("timestamp", "Not measured")},
        {"Metric": "Total Questions", "Value": summary.get("total_questions", 0)},
        {"Metric": "Accuracy (%)", "Value": summary.get("accuracy_pct", "Not measured")},
        {"Metric": "Mean Score (0-1)", "Value": summary.get("mean_score", "Not measured")},
        {"Metric": "Average Latency (s)", "Value": summary.get("avg_latency_s", "Not measured")},
        {"Metric": "Peak Process RSS (MB)", "Value": summary.get("peak_rss_mb", "Not measured")},
        {"Metric": "Average System RAM (%)", "Value": summary.get("avg_ram_pct", "Not measured")},
        {"Metric": "Hallucination Count", "Value": summary.get("hallucination_count", "Not measured")},
        {"Metric": "Hallucination Rate (%)", "Value": summary.get("hallucination_rate_pct", "Not measured")},
        {"Metric": "Execution Errors", "Value": summary.get("error_count", "Not measured")},
    ]
    for k, v in (summary.get("config") or {}).items():
        summary_rows.append({"Metric": f"Config: {k}", "Value": v})
    df_summary = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        df_results.to_excel(writer, sheet_name="Question Results", index=False)
        if comparison_df is not None and not comparison_df.empty:
            comparison_df.to_excel(writer, sheet_name="Experiment Comparison", index=False)
        for ws in writer.sheets.values():
            for col in ws.columns:
                max_len = max((len(str(cell.value or "")) for cell in col), default=12)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 55)

    return target
