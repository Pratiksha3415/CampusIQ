"""Page 5: Insights & Reports — Downloadable CSV/Excel reports and summary docs."""

from pathlib import Path
import streamlit as st

from core.evaluation import export_evaluation_excel, load_eval_run
from core.state import init_session_state, render_sidebar
from core.ui_theme import apply_custom_theme, render_hero, render_metric_card
from core.university_data import UNIVERSITIES_CSV, export_universities_excel, load_universities_df

st.set_page_config(page_title="Insights & Reports • CampusIQ", page_icon="📊", layout="wide")
apply_custom_theme()
init_session_state()
render_sidebar()

render_hero(
    title="Insights & Reports",
    subtitle="Export verifiable CSV and Excel deliverables for the evaluation suite, university rankings, and documentation.",
    badge_text="Deliverables & Exports",
)

docs_dir = Path(__file__).resolve().parent.parent / "docs"
df_uni = load_universities_df()
saved_eval = st.session_state.get("eval_experiment_a") or load_eval_run("baseline")

c1, c2 = st.columns(2)
with c1:
    st.markdown("### 1. University AI Readiness Report")
    render_metric_card(
        title="Dataset Status",
        value=f"{len(df_uni)} Universities",
        subtitle="Transparent 100-point rubric with evidence & source links.",
        badge="Ready",
        badge_kind="ok",
    )
    if not df_uni.empty:
        csv_bytes = df_uni.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download University Rankings (CSV)",
            data=csv_bytes,
            file_name="india_private_universities_ai_readiness.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if st.button("Build & Download University Excel (.xlsx)", use_container_width=True):
            xlsx_path = export_universities_excel()
            st.download_button(
                "Click to Download .xlsx",
                data=xlsx_path.read_bytes(),
                file_name=xlsx_path.name,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

with c2:
    st.markdown("### 2. Evaluation Benchmark Report")
    if saved_eval and saved_eval.get("summary", {}).get("measured"):
        s = saved_eval["summary"]
        render_metric_card(
            title="Latest Measured Run",
            value=f"{s['accuracy_pct']}% Acc",
            subtitle=f"{s['total_questions']} Qs • {s['avg_latency_s']}s avg • {s['hallucination_count']} hall.",
            badge="Measured",
            badge_kind="ok",
        )
        # Build downloadable Excel from active results if present
        active_res = st.session_state.get("eval_results")
        if active_res:
            out_path = export_evaluation_excel(active_res, s)
            st.download_button(
                "Download Evaluation Report (Excel)",
                data=out_path.read_bytes(),
                file_name=out_path.name,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
    else:
        render_metric_card(
            title="Evaluation Status",
            value="Not measured",
            subtitle="Run the 25-question suite in Evaluation Lab to generate real results.",
            badge="Unrun",
            badge_kind="info",
        )
        st.caption("No fake metrics are exported. Run Evaluation Lab with Ollama active first.")

st.divider()
st.markdown("### 3. Submission Documents Preview")
doc_tabs = st.tabs(["3-Min Demo & Pitch Script", "Tools & Time-Spent Report", "Setup Guide"])

with doc_tabs[0]:
    p = docs_dir / "pitch_and_demo_script.md"
    if p.exists():
        st.markdown(p.read_text(encoding="utf-8"))
    else:
        st.info("`docs/pitch_and_demo_script.md` will appear here once generated.")

with doc_tabs[1]:
    p = docs_dir / "tools_and_time_report.md"
    if p.exists():
        st.markdown(p.read_text(encoding="utf-8"))
    else:
        st.info("`docs/tools_and_time_report.md` will appear here once generated.")

with doc_tabs[2]:
    p = Path(__file__).resolve().parent.parent / "README.md"
    if p.exists():
        st.markdown(p.read_text(encoding="utf-8"))
    else:
        st.info("`README.md` not found.")
