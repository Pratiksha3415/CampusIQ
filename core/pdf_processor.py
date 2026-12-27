"""PDF extraction and page-aware chunking using PyMuPDF (fitz).

Handles invalid PDFs, empty documents, scanned (image-only) PDFs,
and preserves exact 1-based page numbers for grounded citations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, List, Optional, Tuple
import hashlib
import io

import fitz  # PyMuPDF


@dataclass
class PageText:
    """Extracted text for a single PDF page."""

    page_number: int  # 1-based
    text: str
    char_count: int
    is_likely_scanned: bool = False


@dataclass
class Chunk:
    """A page-aware text chunk used for retrieval and citation."""

    chunk_id: str
    doc_name: str
    page_number: int  # 1-based primary page
    page_end: int  # 1-based end page (usually same as page_number)
    chunk_index: int
    text: str
    char_count: int
    word_count: int


@dataclass
class ProcessedDocument:
    """Result of extracting and processing a PDF document."""

    doc_id: str
    filename: str
    page_count: int
    pages: List[PageText] = field(default_factory=list)
    total_chars: int = 0
    total_words: int = 0
    scanned_pages: List[int] = field(default_factory=list)
    is_mostly_scanned: bool = False
    is_empty: bool = False
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    file_size_bytes: int = 0


def _compute_doc_id(data: bytes, filename: str) -> str:
    h = hashlib.sha256(data[:65536] + filename.encode("utf-8", errors="ignore")).hexdigest()
    return h[:12]


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph structure."""
    if not text:
        return ""
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    cleaned_lines: List[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                cleaned_lines.append("")
        else:
            blank_count = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def extract_pdf(
    source: str | Path | bytes | BinaryIO,
    filename: Optional[str] = None,
    min_chars_per_page_for_text: int = 40,
) -> ProcessedDocument:
    """Extract text page by page from a PDF file path, bytes, or file-like object.

    Never crashes on invalid, corrupted, encrypted, empty, or scanned PDFs.
    Returns a ProcessedDocument with clear `error` and `warnings` fields.
    """
    raw_bytes: bytes = b""
    resolved_name = filename or "document.pdf"

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            resolved_name = filename or path.name
            if not path.exists():
                return ProcessedDocument(
                    doc_id="error",
                    filename=resolved_name,
                    page_count=0,
                    error=f"File not found: {path}",
                )
            raw_bytes = path.read_bytes()
        elif isinstance(source, bytes):
            raw_bytes = source
        elif hasattr(source, "read"):
            pos = source.tell() if hasattr(source, "tell") else None
            raw_bytes = source.read()
            if pos is not None and hasattr(source, "seek"):
                try:
                    source.seek(pos)
                except Exception:
                    pass
            if not filename and hasattr(source, "name"):
                resolved_name = Path(str(source.name)).name
        else:
            return ProcessedDocument(
                doc_id="error",
                filename=resolved_name,
                page_count=0,
                error="Unsupported PDF source type.",
            )
    except Exception as exc:
        return ProcessedDocument(
            doc_id="error",
            filename=resolved_name,
            page_count=0,
            error=f"Could not read file bytes: {exc}",
        )

    if not raw_bytes:
        return ProcessedDocument(
            doc_id="empty",
            filename=resolved_name,
            page_count=0,
            is_empty=True,
            error="The uploaded file is empty (0 bytes).",
        )

    if not raw_bytes.lstrip().startswith(b"%PDF"):
        return ProcessedDocument(
            doc_id="invalid",
            filename=resolved_name,
            page_count=0,
            error="This file does not appear to be a valid PDF document (missing %PDF header).",
        )

    doc_id = _compute_doc_id(raw_bytes, resolved_name)
    warnings: List[str] = []

    try:
        pdf = fitz.open(stream=io.BytesIO(raw_bytes), filetype="pdf")
    except Exception as exc:
        return ProcessedDocument(
            doc_id=doc_id,
            filename=resolved_name,
            page_count=0,
            file_size_bytes=len(raw_bytes),
            error=f"PyMuPDF could not open this PDF (it may be corrupted or unsupported): {exc}",
        )

    try:
        if pdf.is_encrypted:
            authenticated = False
            try:
                authenticated = bool(pdf.authenticate(""))
            except Exception:
                authenticated = False
            if not authenticated:
                return ProcessedDocument(
                    doc_id=doc_id,
                    filename=resolved_name,
                    page_count=0,
                    file_size_bytes=len(raw_bytes),
                    error="This PDF is password-protected. Please upload an unlocked academic PDF.",
                )

        page_count = pdf.page_count
        if page_count == 0:
            return ProcessedDocument(
                doc_id=doc_id,
                filename=resolved_name,
                page_count=0,
                is_empty=True,
                file_size_bytes=len(raw_bytes),
                error="This PDF contains 0 pages.",
            )

        pages: List[PageText] = []
        scanned_pages: List[int] = []
        total_chars = 0
        total_words = 0

        for idx in range(page_count):
            page_num = idx + 1
            try:
                page = pdf.load_page(idx)
                raw_text = page.get_text("text") or ""
                cleaned = _clean_text(raw_text)
            except Exception:
                cleaned = ""
                warnings.append(f"Failed to extract text from page {page_num}.")

            char_count = len(cleaned)
            is_scanned = char_count < min_chars_per_page_for_text
            if is_scanned:
                scanned_pages.append(page_num)

            total_chars += char_count
            total_words += len(cleaned.split())
            pages.append(
                PageText(
                    page_number=page_num,
                    text=cleaned,
                    char_count=char_count,
                    is_likely_scanned=is_scanned,
                )
            )
    finally:
        pdf.close()

    is_empty = total_chars == 0
    is_mostly_scanned = len(scanned_pages) >= max(1, int(page_count * 0.7))

    if page_count < 40:
        warnings.append(
            f"Document has {page_count} page(s). The assignment recommends a public academic PDF of at least 40 pages."
        )

    if is_empty:
        return ProcessedDocument(
            doc_id=doc_id,
            filename=resolved_name,
            page_count=page_count,
            pages=pages,
            total_chars=0,
            total_words=0,
            scanned_pages=scanned_pages,
            is_mostly_scanned=True,
            is_empty=True,
            file_size_bytes=len(raw_bytes),
            warnings=warnings,
            error=(
                "No extractable text was found in this PDF. It appears to be a scanned/image-only document. "
                "Please upload a text-selectable PDF (or run OCR first)."
            ),
        )

    if is_mostly_scanned:
        warnings.append(
            f"{len(scanned_pages)} of {page_count} pages have very little selectable text and may be scanned images. "
            "Answers from scanned pages cannot be retrieved without OCR."
        )

    return ProcessedDocument(
        doc_id=doc_id,
        filename=resolved_name,
        page_count=page_count,
        pages=pages,
        total_chars=total_chars,
        total_words=total_words,
        scanned_pages=scanned_pages,
        is_mostly_scanned=is_mostly_scanned,
        is_empty=False,
        file_size_bytes=len(raw_bytes),
        warnings=warnings,
    )


def chunk_document(
    document: ProcessedDocument,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    min_chunk_chars: int = 40,
) -> List[Chunk]:
    """Split extracted pages into overlapping, page-aware chunks.

    Each chunk stays anchored to a single page so every citation maps cleanly
    to an exact PDF page number (never hallucinating page ranges).
    """
    if document.error or document.is_empty or not document.pages:
        return []

    chunk_size = max(150, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))
    step = max(50, chunk_size - chunk_overlap)

    chunks: List[Chunk] = []
    chunk_index = 0

    for page in document.pages:
        text = page.text
        if not text or len(text) < min_chunk_chars:
            continue

        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(text_len, start + chunk_size)

            # Try to break cleanly at a sentence or word boundary when not at EOF
            if end < text_len:
                window = text[start:end]
                break_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
                if break_at > int(chunk_size * 0.55):
                    end = start + break_at + 1
                else:
                    space_at = window.rfind(" ")
                    if space_at > int(chunk_size * 0.6):
                        end = start + space_at

            piece = text[start:end].strip()
            if len(piece) >= min_chunk_chars:
                chunk_index += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}-p{page.page_number}-c{chunk_index}",
                        doc_name=document.filename,
                        page_number=page.page_number,
                        page_end=page.page_number,
                        chunk_index=chunk_index,
                        text=piece,
                        char_count=len(piece),
                        word_count=len(piece.split()),
                    )
                )

            if end >= text_len:
                break

            next_start = max(start + 1, end - chunk_overlap)
            # Snap forward to avoid cutting mid-word
            if next_start < text_len and next_start > 0 and text[next_start - 1] not in (" ", "\n"):
                space_fwd = text.find(" ", next_start, min(text_len, next_start + 40))
                if space_fwd != -1:
                    next_start = space_fwd + 1
            start = next_start

    return chunks


def get_document_summary(document: ProcessedDocument, chunks: Optional[List[Chunk]] = None) -> dict:
    """Return a JSON-serializable summary dict for dashboard display."""
    return {
        "doc_id": document.doc_id,
        "filename": document.filename,
        "page_count": document.page_count,
        "total_chars": document.total_chars,
        "total_words": document.total_words,
        "scanned_page_count": len(document.scanned_pages),
        "is_mostly_scanned": document.is_mostly_scanned,
        "is_empty": document.is_empty,
        "file_size_kb": round(document.file_size_bytes / 1024, 1),
        "chunk_count": len(chunks) if chunks is not None else 0,
        "warnings": document.warnings,
        "error": document.error,
        "meets_40_page_target": document.page_count >= 40,
    }
