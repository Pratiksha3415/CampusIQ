"""CampusIQ — Private On-Device AI Assistant for Universities.

Overview Dashboard (Home Page).
"""

import streamlit as st

from core.evaluation import load_eval_run
from core.metrics import get_system_info
from core.state import init_session_state, render_sidebar
from core.ui_theme import apply_custom_theme, render_hero, render_metric_card
from core.university_data import get_university_stats, load_universities_df

st.set_page_config(
    page_title="CampusIQ — Overview Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
init_session_state()
ollama_status = render_sidebar()

render_hero(
    title="CampusIQ — Private On-Device AI Assistant",
    subtitle=(
        "A lightweight, privacy-first RAG prototype enabling universities to search academic PDFs "
        "and answer student/faculty questions locally using Ollama and open-source models under 4B parameters — "
        "with zero cloud AI API calls."
    ),
    badge_text="Reducate.ai AI & Data Science Internship Prototype • Local-Only",
)

# Live status row
sys_info = get_system_info()
doc_summary = st.session_state.get("active_doc_summary")
eval_summary = st.session_state.get("eval_summary")
if not eval_summary:
    saved_baseline = load_eval_run("baseline")
    if saved_baseline:
        eval_summary = saved_baseline.get("summary")

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card(
        title="Ollama Connection",
        value="Online" if ollama_status.service_running else "Offline",
        subtitle="http://127.0.0.1:11434",
        badge="Connected" if ollama_status.service_running else "Not Running",
        badge_kind="ok" if ollama_status.service_running else "err",
    )
with c2:
    render_metric_card(
        title="Local AI Model",
        value=ollama_status.selected_model,
        subtitle="Open-source (<4B params)",
        badge="Available" if ollama_status.model_available else "Pull Required",
        badge_kind="ok" if ollama_status.model_available else "warn",
    )
with c3:
    if doc_summary:
        render_metric_card(
            title="Uploaded Document",
            value=f"{doc_summary['page_count']} pages",
            subtitle=doc_summary["filename"][:28] + ("…" if len(doc_summary["filename"]) > 28 else ""),
            badge="40+ target met" if doc_summary["meets_40_page_target"] else "Below 40p",
            badge_kind="ok" if doc_summary["meets_40_page_target"] else "warn",
        )
    else:
        render_metric_card(
            title="Uploaded Document",
            value="None",
            subtitle="Upload a PDF in AI Document Assistant",
            badge="Pending",
            badge_kind="info",
        )
with c4:
    if eval_summary and eval_summary.get("measured"):
        render_metric_card(
            title="Evaluation Status",
            value=f"{eval_summary['accuracy_pct']}% Acc",
            subtitle=f"{eval_summary['avg_latency_s']}s avg • {eval_summary['hallucination_count']} hall.",
            badge="Measured",
            badge_kind="ok",
        )
    else:
        render_metric_card(
            title="Evaluation Status",
            value="Not measured",
            subtitle="Run real tests in Evaluation Lab",
            badge="Unrun",
            badge_kind="info",
        )

# Setup warning if Ollama or model is missing
if not ollama_status.service_running:
    st.warning(
        f"**Ollama is not running locally.** {ollama_status.error or ''}\n\n"
        f"{ollama_status.instructions or ''}"
    )
elif not ollama_status.model_available:
    st.warning(
        f"**Local model not found:** `{ollama_status.selected_model}`\n\n"
        f"{ollama_status.instructions or ''}"
    )

st.markdown("### System & Privacy Snapshot")
col_left, col_right = st.columns([1.25, 1])

with col_left:
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">Privacy-First On-Device Architecture</div>
            <p style="color:#CBD5E1;line-height:1.65;font-size:0.93rem;margin-top:0.4rem;">
                Every step of CampusIQ runs locally on the laptop — built to stay lightweight on <strong>8 GB RAM</strong>:
            </p>
            <ol style="color:#CBD5E1;line-height:1.75;font-size:0.92rem;">
                <li><strong>PyMuPDF Extraction:</strong> Reads academic PDFs page by page inside local memory.</li>
                <li><strong>Page-Aware Chunking:</strong> Splits text while anchoring every passage to an exact PDF page number.</li>
                <li><strong>TF-IDF + Cosine Retrieval:</strong> Lightweight Scikit-learn index finds relevant passages with zero heavy embedding models.</li>
                <li><strong>Strict Local Generation:</strong> Sends only the top-k passages to <code>localhost:11434</code> (Ollama) with strict grounding rules.</li>
                <li><strong>Honest Refusal Guardrail:</strong> If evidence is missing or below threshold, CampusIQ refuses to guess and outputs:<br/>
                <em>"I could not find this information in the uploaded document."</em></li>
            </ol>
            <span class="ciq-badge ciq-badge-ok">Zero Cloud APIs</span>
            <span class="ciq-badge ciq-badge-info">No External Telemetry</span>
            <span class="ciq-badge ciq-badge-violet">Verifiable Citations</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_right:
    uni_stats = get_university_stats(load_universities_df())
    render_metric_card(
        title="Host Hardware (Measured via psutil)",
        value=f"{sys_info['total_ram_gb']} GB RAM",
        subtitle=(
            f"Available: {sys_info['available_ram_gb']} GB • "
            f"CPU cores: {sys_info['cpu_cores_physical']} physical / {sys_info['cpu_cores_logical']} logical • "
            f"App RSS: {sys_info['process_rss_mb']} MB"
        ),
        badge=f"{sys_info['ram_percent_used']}% in use",
        badge_kind="warn" if sys_info["ram_percent_used"] > 85 else "ok",
    )
    render_metric_card(
        title="University Intelligence Dataset",
        value=f"{uni_stats['count']} Universities",
        subtitle=(
            f"Top: {uni_stats['top_university']} ({uni_stats['top_score']}/100) • "
            f"Avg: {uni_stats['avg_score']}/100 across {uni_stats.get('states_covered', 0)} states"
            if uni_stats["count"] > 0
            else "Dataset not yet loaded."
        ),
        badge="Researched",
        badge_kind="violet",
    )

st.markdown("### Navigate CampusIQ")
n1, n2, n3 = st.columns(3)
with n1:
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">1 • AI Document Assistant</div>
            <p style="color:#CBD5E1;font-size:0.9rem;">Upload a 40+ page academic PDF, chat locally with Ollama, and inspect exact source page citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">2 • Document Library</div>
            <p style="color:#CBD5E1;font-size:0.9rem;">Manage locally stored PDFs, page counts, chunk stats, and scanned-page diagnostics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with n2:
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">3 • Evaluation Lab</div>
            <p style="color:#CBD5E1;font-size:0.9rem;">Run the 25-question suite (10 easy, 10 hard, 5 unanswerable), measure real latency/RAM, and run A/B chunk experiments.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">4 • University Intelligence</div>
            <p style="color:#CBD5E1;font-size:0.9rem;">Explore 25 real private universities in India ranked with transparent 100-point criteria and evidence links.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with n3:
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">5 • Insights & Reports</div>
            <p style="color:#CBD5E1;font-size:0.9rem;">Download evaluation Excel workbooks, university CSV/Excel sheets, and review diagnostic findings.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="ciq-card">
            <div class="ciq-card-title">6 • About CampusIQ</div>
            <p style="color:#CBD5E1;font-size:0.9rem;">Full architecture, stack, privacy rationale, and conceptual relevance to Coding Pro and Planto.ai.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.caption(
    "Disclaimer: CampusIQ is an independent internship assignment prototype created for demonstration. "
    "It is not officially affiliated with or integrated into Coding Pro or Planto.ai."
)
