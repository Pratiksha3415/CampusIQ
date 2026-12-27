"""Page 2: Document Library — Manage locally stored academic PDFs."""

from pathlib import Path
import pandas as pd
import streamlit as st

from core.document_store import delete_library_document, get_document_path, load_library_index
from core.pdf_processor import chunk_document, extract_pdf, get_document_summary
from core.retriever import TFIDFRetriever
from core.state import init_session_state, render_sidebar
from core.ui_theme import apply_custom_theme, render_hero

st.set_page_config(page_title="Document Library • CampusIQ", page_icon="📚", layout="wide")
apply_custom_theme()
init_session_state()
render_sidebar()

render_hero(
    title="Document Library",
    subtitle="Inspect, activate, or remove locally stored PDFs. All files remain inside your local `data/library/` folder.",
    badge_text="Local Storage Only",
)

entries = load_library_index()

if not entries:
    st.info("No documents stored locally yet. Upload an academic PDF in **AI Document Assistant** to add it here.")
else:
    df = pd.DataFrame(
        [
            {
                "Doc ID": e.get("doc_id"),
                "Filename": e.get("filename"),
                "Pages": e.get("page_count"),
                "40+ Target": "Yes" if e.get("meets_40_page_target") else "No",
                "Words": e.get("total_words"),
                "Chunks": e.get("chunk_count"),
                "Size (KB)": e.get("file_size_kb"),
                "Status": e.get("status"),
                "Uploaded": e.get("uploaded_at"),
            }
            for e in entries
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Manage Stored Documents")
    for entry in entries:
        doc_id = str(entry.get("doc_id"))
        c1, c2, c3, c4 = st.columns([3.5, 1.2, 1.1, 1.0])
        with c1:
            st.markdown(
                f"**{entry.get('filename')}** — {entry.get('page_count')} pages • "
                f"{entry.get('status')} • Uploaded {entry.get('uploaded_at')}"
            )
        with c2:
            if st.button("Set Active", key=f"act_{doc_id}", use_container_width=True):
                path = get_document_path(doc_id)
                if path and Path(path).exists():
                    with st.spinner("Loading and indexing document..."):
                        doc = extract_pdf(path, filename=str(entry.get("filename")))
                        if doc.error:
                            st.error(doc.error)
                        else:
                            chunks = chunk_document(
                                doc,
                                chunk_size=st.session_state["chunk_size"],
                                chunk_overlap=st.session_state["chunk_overlap"],
                            )
                            st.session_state["active_doc"] = doc
                            st.session_state["active_chunks"] = chunks
                            st.session_state["active_retriever"] = TFIDFRetriever(chunks)
                            st.session_state["active_doc_summary"] = get_document_summary(doc, chunks)
                            st.session_state["chat_history"] = []
                            st.success(f"Activated **{doc.filename}** ({doc.page_count} pages).")
                            st.rerun()
                else:
                    st.error("Stored file not found on disk.")
        with c3:
            is_active = (
                st.session_state.get("active_doc_summary") is not None
                and st.session_state["active_doc_summary"].get("doc_id") == doc_id
            )
            st.caption("🟢 Active" if is_active else "⚪ Stored")
        with c4:
            if st.button("Delete", key=f"del_{doc_id}", use_container_width=True):
                if delete_library_document(doc_id):
                    if (
                        st.session_state.get("active_doc_summary")
                        and st.session_state["active_doc_summary"].get("doc_id") == doc_id
                    ):
                        st.session_state["active_doc"] = None
                        st.session_state["active_chunks"] = []
                        st.session_state["active_retriever"] = None
                        st.session_state["active_doc_summary"] = None
                    st.success("Deleted locally.")
                    st.rerun()

# Page-level preview for active document
active_doc = st.session_state.get("active_doc")
if active_doc and active_doc.pages:
    st.divider()
    st.markdown(f"### Page Extraction Preview — `{active_doc.filename}`")
    max_p = active_doc.page_count
    page_num = st.number_input("Inspect page number", min_value=1, max_value=max_p, value=1, step=1)
    page_obj = active_doc.pages[int(page_num) - 1]
    st.caption(
        f"Characters: {page_obj.char_count} • "
        f"Likely scanned: {'Yes' if page_obj.is_likely_scanned else 'No'}"
    )
    st.text_area("Extracted Text", value=page_obj.text or "(No selectable text on this page)", height=260, disabled=True)
