"""Page 6: About CampusIQ — Architecture, privacy, stack, and product relevance."""

import streamlit as st

from core.state import init_session_state, render_sidebar
from core.ui_theme import apply_custom_theme, render_hero, render_metric_card

st.set_page_config(page_title="About CampusIQ", page_icon="ℹ️", layout="wide")
apply_custom_theme()
init_session_state()
render_sidebar()

render_hero(
    title="About CampusIQ",
    subtitle="Independent internship prototype demonstrating private, on-device academic AI tailored for resource-constrained laptops (8 GB RAM).",
    badge_text="Architecture • Privacy • Product Fit",
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">System Architecture</div>
            <p style="color:#CBD5E1;font-size:0.92rem;line-height:1.65;">
                <code>PDF Upload</code> → <code>core/pdf_processor.py</code> (PyMuPDF page extraction &amp; page-anchored chunking)
                → <code>core/retriever.py</code> (Scikit-learn TF-IDF + cosine similarity)
                → <code>core/llm_engine.py</code> (Local Ollama HTTP API at <code>127.0.0.1:11434</code>)
                → Grounded answer with exact source page citations (or honest refusal).
            </p>
            <p style="color:#94A3B8;font-size:0.86rem;">
                Telemetry via <code>core/metrics.py</code> (psutil RSS &amp; monotonic timers).
                Automated benchmarking via <code>core/evaluation.py</code> (25-question suite + Excel exports).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">Why On-Device AI Matters for Privacy</div>
            <ul style="color:#CBD5E1;font-size:0.92rem;line-height:1.7;">
                <li><strong>Zero data egress:</strong> Syllabi, internal policies, faculty drafts, and student records never leave the university's device or network.</li>
                <li><strong>Predictable cost:</strong> No per-token cloud API bills or vendor lock-in.</li>
                <li><strong>Offline resilience:</strong> Works in labs, hostels, and exam halls without stable internet.</li>
                <li><strong>Auditability:</strong> Every answer cites exact source page numbers, reducing blind trust.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### Technology Stack (Lightweight for 8 GB RAM)")
st.table(
    [
        {"Layer": "UI Dashboard", "Technology": "Streamlit", "Why Selected": "Fast, clean multipage Python UI with low memory footprint"},
        {"Layer": "Local LLM Runtime", "Technology": "Ollama + Qwen2.5 1.5B (<4B)", "Why Selected": "Simple local serving, ~1.0 GB download, runs on CPU/8 GB RAM"},
        {"Layer": "PDF Parsing", "Technology": "PyMuPDF (fitz)", "Why Selected": "Fast page-by-page extraction with scanned/invalid PDF checks"},
        {"Layer": "Retrieval", "Technology": "Scikit-learn TF-IDF + Cosine", "Why Selected": "Zero heavy embedding models, instant indexing, transparent scores"},
        {"Layer": "Evaluation & Data", "Technology": "Pandas + OpenPyXL", "Why Selected": "Structured scoring sheets and downloadable Excel reports"},
        {"Layer": "Telemetry", "Technology": "psutil + time.perf_counter", "Why Selected": "Real process memory (RSS) and latency measurements"},
        {"Layer": "Visualization", "Technology": "Matplotlib", "Why Selected": "Clean dark-themed comparison and breakdown charts"},
    ]
)

st.markdown("### Product Relevance (Independent Prototype)")
r1, r2 = st.columns(2)
with r1:
    render_metric_card(
        title="Relevance to Coding Pro",
        value="AI-Enabled Campuses",
        subtitle=(
            "Demonstrates practical student & faculty document assistance, structured evaluation, "
            "and institutional AI readiness scoring across 25 Indian private universities."
        ),
        badge="Conceptual Fit",
        badge_kind="violet",
    )
with r2:
    render_metric_card(
        title="Relevance to Planto.ai",
        value="On-Device Private AI",
        subtitle=(
            "Proves local-first inference with a sub-4B open-source model, zero cloud API fallback, "
            "transparent latency/memory profiling, and strict source-grounded answers."
        ),
        badge="Conceptual Fit",
        badge_kind="info",
    )

st.info(
    "**Disclaimer:** CampusIQ is an independent prototype built for the Reducate.ai AI & Data Science Internship Assignment. "
    "It is not officially endorsed by, affiliated with, or integrated with Coding Pro or Planto.ai."
)
