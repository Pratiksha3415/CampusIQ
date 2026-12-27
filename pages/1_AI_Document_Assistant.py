"""Page 1: AI Document Assistant — Local PDF upload and grounded RAG chat."""

import streamlit as st

from core.document_store import save_uploaded_pdf
from core.llm_engine import NOT_FOUND_MESSAGE, generate_grounded_answer
from core.pdf_processor import chunk_document, extract_pdf, get_document_summary
from core.retriever import TFIDFRetriever
from core.state import init_session_state, render_sidebar
from core.ui_theme import apply_custom_theme, render_hero

st.set_page_config(page_title="AI Document Assistant • CampusIQ", page_icon="💬", layout="wide")
apply_custom_theme()
init_session_state()
ollama_status = render_sidebar()

render_hero(
    title="AI Document Assistant",
    subtitle="Upload a public academic PDF (40+ pages recommended), ask questions locally, and verify every answer against exact source page passages.",
    badge_text="Local RAG • Exact Page Citations",
)

# File uploader
uploaded = st.file_uploader(
    "Upload Academic PDF",
    type=["pdf"],
    help="Processed 100% locally via PyMuPDF. Scanned/image-only and invalid PDFs are handled gracefully.",
)

if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    current_doc = st.session_state.get("active_doc")
    need_process = (
        current_doc is None
        or current_doc.filename != uploaded.name
        or current_doc.file_size_bytes != len(raw_bytes)
    )
    if need_process:
        with st.spinner(f"Extracting text page by page from {uploaded.name}..."):
            doc = extract_pdf(raw_bytes, filename=uploaded.name)
            if doc.error:
                st.error(doc.error)
                summary = get_document_summary(doc, [])
                save_uploaded_pdf(raw_bytes, uploaded.name, summary)
            else:
                chunks = chunk_document(
                    doc,
                    chunk_size=st.session_state["chunk_size"],
                    chunk_overlap=st.session_state["chunk_overlap"],
                )
                retriever = TFIDFRetriever(chunks)
                summary = get_document_summary(doc, chunks)
                save_uploaded_pdf(raw_bytes, uploaded.name, summary)

                st.session_state["active_doc"] = doc
                st.session_state["active_chunks"] = chunks
                st.session_state["active_retriever"] = retriever
                st.session_state["active_doc_summary"] = summary
                st.session_state["chat_history"] = []
                st.success(f"Processed **{uploaded.name}** ({doc.page_count} pages, {len(chunks)} chunks).")

# Re-chunk option if user changes sidebar parameters
active_doc = st.session_state.get("active_doc")
active_summary = st.session_state.get("active_doc_summary")
active_retriever = st.session_state.get("active_retriever")

if active_doc and active_summary:
    c1, c2, c3, c4, c5 = st.columns([1.6, 0.8, 0.8, 0.8, 1.0])
    c1.metric("Document", active_summary["filename"][:26] + ("…" if len(active_summary["filename"]) > 26 else ""))
    c2.metric("Pages", active_summary["page_count"])
    c3.metric("Words", f"{active_summary['total_words']:,}")
    c4.metric("Chunks", active_summary["chunk_count"])
    with c5:
        if st.button("Re-index Chunks", use_container_width=True, help="Rebuild TF-IDF index with current sidebar chunk size/overlap."):
            chunks = chunk_document(
                active_doc,
                chunk_size=st.session_state["chunk_size"],
                chunk_overlap=st.session_state["chunk_overlap"],
            )
            st.session_state["active_chunks"] = chunks
            st.session_state["active_retriever"] = TFIDFRetriever(chunks)
            st.session_state["active_doc_summary"] = get_document_summary(active_doc, chunks)
            st.success(f"Re-indexed into {len(chunks)} chunks (size={st.session_state['chunk_size']}).")
            st.rerun()

    for w in active_summary.get("warnings", []):
        st.warning(w)
else:
    st.info("Upload a PDF above (or activate one from **Document Library**) to start asking questions.")

# Ollama readiness warning
if not ollama_status.service_running:
    st.error(
        f"**Local Ollama is offline.** Start Ollama locally to generate answers.\n\n{ollama_status.instructions or ''}"
    )
elif not ollama_status.model_available:
    st.warning(
        f"**Model `{ollama_status.selected_model}` is not available locally.** "
        f"Run `ollama pull {ollama_status.selected_model}` in your terminal."
    )

# Conversation controls
col_chat_hdr, col_clear = st.columns([4, 1])
with col_chat_hdr:
    st.markdown("### Document Q&A")
with col_clear:
    if st.button("Clear Chat", use_container_width=True):
        st.session_state["chat_history"] = []
        st.rerun()

# Render history
for msg in st.session_state.get("chat_history", []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            meta = msg.get("meta", {})
            if meta:
                st.caption(
                    f"Model: `{meta.get('model_used', 'local')}` • "
                    f"Latency: {meta.get('latency_seconds', 0):.2f}s • "
                    f"RSS: {meta.get('process_rss_mb', 0):.1f} MB • "
                    f"Top similarity: {meta.get('top_similarity_score', 0):.3f}"
                )
            sources = msg.get("sources", [])
            if sources:
                with st.expander(f"Source Passages ({len(sources)})", expanded=False):
                    for s in sources:
                        st.markdown(
                            f"""
                            <div class="ciq-source">
                                <strong>Page {s['page_number']}</strong> &nbsp;•&nbsp;
                                Similarity: <code>{s['score']:.3f}</code><br/>
                                {s['excerpt']}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

# Chat input
prompt = st.chat_input(
    "Ask a question about the uploaded academic PDF...",
    disabled=(active_retriever is None),
)

if prompt and active_retriever is not None:
    st.session_state["chat_history"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving passages & generating local answer via Ollama..."):
            retrieved = active_retriever.retrieve(
                prompt,
                top_k=int(st.session_state["top_k"]),
                min_score=float(st.session_state["min_similarity"]),
            )
            result = generate_grounded_answer(
                question=prompt,
                retrieved_results=retrieved,
                model_name=st.session_state["selected_model"],
                host=st.session_state["ollama_host"],
                min_relevance_score=float(st.session_state["min_similarity"]),
            )

        if result.error:
            st.error(result.error)
            answer_text = f"Error: {result.error}"
        else:
            answer_text = result.answer
            if answer_text.strip() == NOT_FOUND_MESSAGE:
                st.warning(answer_text)
            else:
                st.markdown(answer_text)

        st.caption(
            f"Model: `{result.model_used}` • "
            f"Latency: {result.latency_seconds:.2f}s • "
            f"RSS: {result.process_rss_mb:.1f} MB • "
            f"Top similarity: {result.top_similarity_score:.3f}"
        )

        if result.sources:
            with st.expander(f"Source Passages ({len(result.sources)})", expanded=True):
                for s in result.sources:
                    st.markdown(
                        f"""
                        <div class="ciq-source">
                            <strong>Page {s['page_number']}</strong> &nbsp;•&nbsp;
                            Similarity: <code>{s['score']:.3f}</code><br/>
                            {s['excerpt']}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.session_state["chat_history"].append(
        {
            "role": "assistant",
            "content": answer_text,
            "sources": result.sources,
            "meta": {
                "model_used": result.model_used,
                "latency_seconds": result.latency_seconds,
                "process_rss_mb": result.process_rss_mb,
                "top_similarity_score": result.top_similarity_score,
            },
        }
    )
