"""Local document library manager stored under data/library/.

Stores uploaded PDFs strictly on-device with lightweight JSON metadata.
No data leaves the user's machine.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import json
import re

LIBRARY_DIR = Path(__file__).resolve().parent.parent / "data" / "library"
META_FILE = LIBRARY_DIR / "library_index.json"


def _ensure_dir() -> None:
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)


def _safe_filename(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip())
    return clean or "document.pdf"


def load_library_index() -> List[Dict[str, object]]:
    _ensure_dir()
    if not META_FILE.exists():
        return []
    try:
        return json.loads(META_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_library_index(entries: List[Dict[str, object]]) -> None:
    _ensure_dir()
    META_FILE.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def save_uploaded_pdf(raw_bytes: bytes, original_filename: str, summary: dict) -> Path:
    """Save an uploaded PDF locally and update library metadata."""
    _ensure_dir()
    safe_name = f"{summary.get('doc_id', 'doc')}_{_safe_filename(original_filename)}"
    file_path = LIBRARY_DIR / safe_name
    file_path.write_bytes(raw_bytes)

    entries = load_library_index()
    entries = [e for e in entries if e.get("doc_id") != summary.get("doc_id")]
    entries.insert(
        0,
        {
            "doc_id": summary.get("doc_id"),
            "filename": original_filename,
            "stored_path": str(file_path),
            "page_count": summary.get("page_count", 0),
            "total_words": summary.get("total_words", 0),
            "chunk_count": summary.get("chunk_count", 0),
            "file_size_kb": summary.get("file_size_kb", 0),
            "meets_40_page_target": summary.get("meets_40_page_target", False),
            "status": "Error" if summary.get("error") else ("Warning (Scanned)" if summary.get("is_mostly_scanned") else "Ready"),
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
    )
    _save_library_index(entries)
    return file_path


def delete_library_document(doc_id: str) -> bool:
    """Remove a PDF and its metadata record from the local library."""
    entries = load_library_index()
    remaining = []
    removed = False
    for entry in entries:
        if entry.get("doc_id") == doc_id:
            removed = True
            p = Path(str(entry.get("stored_path", "")))
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass
        else:
            remaining.append(entry)
    if removed:
        _save_library_index(remaining)
    return removed


def get_document_path(doc_id: str) -> Optional[Path]:
    for entry in load_library_index():
        if entry.get("doc_id") == doc_id:
            p = Path(str(entry.get("stored_path", "")))
            return p if p.exists() else None
    return None
