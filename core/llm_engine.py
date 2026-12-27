"""Local Ollama LLM engine for CampusIQ.

Strictly local-only: communicates ONLY with localhost Ollama (127.0.0.1:11434).
Never falls back to Gemini, OpenAI, Claude, or any external cloud API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import re
import shutil

import requests

from core.metrics import LatencyTimer, get_memory_snapshot
from core.retriever import RetrievalResult

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:1.5b"
RECOMMENDED_MODELS = [
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "llama3.2:1b",
    "llama3.2:3b",
    "gemma2:2b",
    "phi3:mini",
]
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document."


@dataclass
class OllamaStatus:
    """Health check result for local Ollama installation, service, and model."""

    ollama_cli_found: bool
    service_running: bool
    available_models: List[str] = field(default_factory=list)
    selected_model: str = DEFAULT_MODEL
    model_available: bool = False
    error: Optional[str] = None
    instructions: Optional[str] = None


@dataclass
class AnswerResult:
    """Structured grounded answer returned by the local RAG pipeline."""

    question: str
    answer: str
    sources: List[Dict[str, object]]
    found_in_document: bool
    model_used: str
    latency_seconds: float
    process_rss_mb: float
    system_ram_percent: float
    top_similarity_score: float
    error: Optional[str] = None


def check_ollama_status(
    host: str = DEFAULT_OLLAMA_HOST,
    model_name: str = DEFAULT_MODEL,
    timeout: float = 2.5,
) -> OllamaStatus:
    """Verify Ollama CLI presence, local daemon reachability, and model availability."""
    cli_found = shutil.which("ollama") is not None
    url = f"{host.rstrip('/')}/api/tags"

    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
    except requests.ConnectionError:
        instructions = (
            "1. Download and install Ollama from https://ollama.com/download\n"
            "2. Start Ollama (it runs locally on http://127.0.0.1:11434).\n"
            f"3. Pull a lightweight model under 4B parameters: `ollama pull {model_name}`"
        )
        return OllamaStatus(
            ollama_cli_found=cli_found,
            service_running=False,
            available_models=[],
            selected_model=model_name,
            model_available=False,
            error="Ollama local service is not running at http://127.0.0.1:11434.",
            instructions=instructions,
        )
    except Exception as exc:
        return OllamaStatus(
            ollama_cli_found=cli_found,
            service_running=False,
            available_models=[],
            selected_model=model_name,
            model_available=False,
            error=f"Could not query local Ollama service: {exc}",
            instructions=f"Ensure Ollama is running locally, then run `ollama pull {model_name}`.",
        )

    # Match exact or tag-normalized model names (e.g. qwen2.5:1.5b)
    target = model_name.strip().lower()
    model_available = any(
        m.lower() == target or m.lower().split(":")[0] == target.split(":")[0] and ":" not in target
        for m in models
    )

    instructions = None
    error = None
    if not model_available:
        error = f"Model '{model_name}' is not downloaded locally in Ollama."
        instructions = (
            f"Run this command in your terminal to download the model locally:\n"
            f"`ollama pull {model_name}`\n\n"
            "Tip for 8 GB RAM laptops: `qwen2.5:1.5b` (~1.0 GB download) is recommended."
        )

    return OllamaStatus(
        ollama_cli_found=cli_found,
        service_running=True,
        available_models=models,
        selected_model=model_name,
        model_available=model_available,
        error=error,
        instructions=instructions,
    )


def _format_context(results: Sequence[RetrievalResult], max_context_chars: int = 3800) -> str:
    """Build a compact, page-labeled context block suitable for small local LLMs."""
    parts: List[str] = []
    used_chars = 0
    for r in results:
        snippet = r.chunk.text.strip()
        block = f"[SOURCE PAGE {r.chunk.page_number} | Relevance: {r.score:.3f}]\n{snippet}"
        if used_chars + len(block) > max_context_chars and parts:
            remaining = max_context_chars - used_chars
            if remaining > 220:
                parts.append(block[:remaining] + "...")
            break
        parts.append(block)
        used_chars += len(block) + 2
    return "\n\n".join(parts)


def _build_rag_prompt(question: str, context: str) -> str:
    return (
        "You are CampusIQ, a strict, privacy-first university document assistant.\n"
        "RULES:\n"
        "1. Answer the user's question ONLY using facts explicitly stated in the provided CONTEXT below.\n"
        "2. Do NOT use outside knowledge, guess, or invent facts, numbers, dates, or page numbers.\n"
        f"3. If the answer is NOT directly supported by the CONTEXT, reply with this exact sentence:\n"
        f"   {NOT_FOUND_MESSAGE}\n"
        "4. When you answer, keep it concise, clear, and cite the source page number(s) like (Page X).\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def _normalize_not_found(text: str) -> tuple[str, bool]:
    """Detect whether the model returned an unsupported/not-found response."""
    cleaned = (text or "").strip()
    if not cleaned:
        return NOT_FOUND_MESSAGE, False

    lowered = cleaned.lower()
    refusal_markers = [
        "i could not find this information in the uploaded document",
        "could not find this information",
        "not mentioned in the provided context",
        "not available in the uploaded document",
        "cannot find this information in the document",
        "not explicitly stated in the context",
        "no information about this in the provided context",
        "does not contain information about",
        "context does not mention",
    ]
    if any(marker in lowered for marker in refusal_markers):
        return NOT_FOUND_MESSAGE, False

    return cleaned, True


def _serialize_sources(results: Sequence[RetrievalResult]) -> List[Dict[str, object]]:
    sources: List[Dict[str, object]] = []
    for r in results:
        excerpt = r.chunk.text.strip().replace("\n", " ")
        if len(excerpt) > 360:
            excerpt = excerpt[:357] + "..."
        sources.append(
            {
                "rank": r.rank,
                "page_number": r.chunk.page_number,
                "score": r.score,
                "chunk_id": r.chunk.chunk_id,
                "excerpt": excerpt,
                "full_text": r.chunk.text,
            }
        )
    return sources


def generate_grounded_answer(
    question: str,
    retrieved_results: Sequence[RetrievalResult],
    model_name: str = DEFAULT_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    min_relevance_score: float = 0.08,
    temperature: float = 0.1,
    max_tokens: int = 320,
    timeout: float = 120.0,
) -> AnswerResult:
    """Generate a strictly grounded answer from retrieved chunks via local Ollama.

    If retrieval finds no relevant chunks above threshold, returns NOT_FOUND_MESSAGE
    immediately without hallucinating or even needing to call the LLM.
    """
    valid_results = [r for r in retrieved_results if r.score >= min_relevance_score]
    top_score = max((r.score for r in valid_results), default=0.0)

    if not valid_results:
        mem = get_memory_snapshot()
        return AnswerResult(
            question=question,
            answer=NOT_FOUND_MESSAGE,
            sources=[],
            found_in_document=False,
            model_used=model_name,
            latency_seconds=0.0,
            process_rss_mb=mem.process_rss_mb,
            system_ram_percent=mem.system_percent,
            top_similarity_score=0.0,
        )

    context = _format_context(valid_results)
    prompt = _build_rag_prompt(question, context)
    sources = _serialize_sources(valid_results)

    url = f"{host.rstrip('/')}/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 2048,
        },
    }

    with LatencyTimer() as timer:
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            raw_answer = data.get("response", "")
        except requests.ConnectionError:
            mem = get_memory_snapshot()
            return AnswerResult(
                question=question,
                answer="",
                sources=sources,
                found_in_document=False,
                model_used=model_name,
                latency_seconds=timer.elapsed_seconds,
                process_rss_mb=mem.process_rss_mb,
                system_ram_percent=mem.system_percent,
                top_similarity_score=top_score,
                error=(
                    "Cannot connect to local Ollama at http://127.0.0.1:11434. "
                    "Please start Ollama and ensure no cloud fallback is expected."
                ),
            )
        except requests.HTTPError as exc:
            mem = get_memory_snapshot()
            detail = ""
            try:
                detail = resp.json().get("error", "")
            except Exception:
                detail = resp.text[:200]
            return AnswerResult(
                question=question,
                answer="",
                sources=sources,
                found_in_document=False,
                model_used=model_name,
                latency_seconds=timer.elapsed_seconds,
                process_rss_mb=mem.process_rss_mb,
                system_ram_percent=mem.system_percent,
                top_similarity_score=top_score,
                error=f"Ollama HTTP error: {detail or exc}. Verify `{model_name}` is pulled locally.",
            )
        except Exception as exc:
            mem = get_memory_snapshot()
            return AnswerResult(
                question=question,
                answer="",
                sources=sources,
                found_in_document=False,
                model_used=model_name,
                latency_seconds=timer.elapsed_seconds,
                process_rss_mb=mem.process_rss_mb,
                system_ram_percent=mem.system_percent,
                top_similarity_score=top_score,
                error=f"Local model generation failed: {exc}",
            )

    mem = get_memory_snapshot()
    cleaned_answer, found = _normalize_not_found(raw_answer)

    # Filter out any bogus page citation not present in retrieved pages
    if found:
        valid_pages = {r.chunk.page_number for r in valid_results}
        cited_pages = [int(p) for p in re.findall(r"\b[Pp]age\s+(\d+)\b", cleaned_answer)]
        bad_pages = [p for p in cited_pages if p not in valid_pages]
        if bad_pages:
            cleaned_answer += (
                f"\n\n*Verification note: Retrieved source pages are "
                f"{', '.join(f'Page {p}' for p in sorted(valid_pages))}.*"
            )

    return AnswerResult(
        question=question,
        answer=cleaned_answer,
        sources=sources if found else sources[:2],
        found_in_document=found,
        model_used=model_name,
        latency_seconds=timer.elapsed_seconds,
        process_rss_mb=mem.process_rss_mb,
        system_ram_percent=mem.system_percent,
        top_similarity_score=top_score,
    )
