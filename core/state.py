"""Shared Streamlit session state and sidebar controls for CampusIQ."""

from __future__ import annotations

import streamlit as st

from core.llm_engine import DEFAULT_MODEL, DEFAULT_OLLAMA_HOST, RECOMMENDED_MODELS, check_ollama_status


def init_session_state() -> None:
    defaults = {
        "ollama_host": DEFAULT_OLLAMA_HOST,
        "selected_model": DEFAULT_MODEL,
        "active_doc": None,
        "active_chunks": [],
        "active_retriever": None,
        "active_doc_summary": None,
        "chunk_size": 800,
        "chunk_overlap": 150,
        "top_k": 4,
        "min_similarity": 0.08,
        "chat_history": [],
        "eval_results": None,
        "eval_summary": None,
        "eval_experiment_a": None,
        "eval_experiment_b": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar():
    """Render shared sidebar settings and live Ollama health badge."""
    init_session_state()
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div style="font-size:1.35rem;font-weight:800;
                     background:linear-gradient(90deg,#C4B5FD,#38BDF8);
                     -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                    CampusIQ
                </div>
                <div style="font-size:0.78rem;color:#94A3B8;">
                    Private On-Device University AI
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Local Engine")
        model_choice = st.selectbox(
            "Ollama Model (<4B params)",
            options=RECOMMENDED_MODELS,
            index=RECOMMENDED_MODELS.index(st.session_state["selected_model"])
            if st.session_state["selected_model"] in RECOMMENDED_MODELS
            else 0,
            help="Strictly local models via Ollama. No cloud API fallback.",
        )
        st.session_state["selected_model"] = model_choice

        custom_model = st.text_input(
            "Or custom local tag",
            value="",
            placeholder="e.g. qwen2.5:1.5b",
            help="Optional exact model name from `ollama list`.",
        ).strip()
        if custom_model:
            st.session_state["selected_model"] = custom_model

        status = check_ollama_status(
            host=st.session_state["ollama_host"],
            model_name=st.session_state["selected_model"],
        )

        if status.service_running and status.model_available:
            st.success(f"Ollama ready • {status.selected_model}")
        elif status.service_running and not status.model_available:
            st.warning(f"Ollama running • Model missing")
            st.caption(f"Run: `ollama pull {status.selected_model}`")
        else:
            st.error("Ollama offline (127.0.0.1:11434)")
            st.caption("Local-only mode. No cloud fallback.")

        st.divider()
        st.markdown("#### RAG Parameters")
        st.session_state["chunk_size"] = st.slider(
            "Chunk size (chars)", 300, 1600, int(st.session_state["chunk_size"]), 50
        )
        st.session_state["chunk_overlap"] = st.slider(
            "Chunk overlap (chars)", 0, 400, int(st.session_state["chunk_overlap"]), 25
        )
        st.session_state["top_k"] = st.slider(
            "Retrieved passages (top-k)", 1, 8, int(st.session_state["top_k"]), 1
        )
        st.session_state["min_similarity"] = st.slider(
            "Min similarity threshold", 0.02, 0.35, float(st.session_state["min_similarity"]), 0.01
        )

        if st.session_state.get("active_doc_summary"):
            s = st.session_state["active_doc_summary"]
            st.divider()
            st.markdown("#### Active Document")
            st.caption(f"**{s['filename']}**")
            st.caption(f"{s['page_count']} pages • {s['chunk_count']} chunks")

        st.divider()
        st.caption("🔒 Zero external AI API calls. All documents & inference stay on this machine.")

    return status
