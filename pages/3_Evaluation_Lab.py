"""Page 3: Evaluation Lab — 25-question suite, real metrics, A/B experiment, failures."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.evaluation import (
    export_evaluation_excel,
    get_worst_failures,
    load_eval_run,
    load_question_suite,
    results_to_dataframe,
    run_evaluation,
    save_eval_run,
)
from core.state import init_session_state, render_sidebar
from core.ui_theme import COLORS, apply_custom_theme, render_hero, render_metric_card, style_matplotlib_axes

st.set_page_config(page_title="Evaluation Lab • CampusIQ", page_icon="🧪", layout="wide")
apply_custom_theme()
init_session_state()
ollama_status = render_sidebar()

render_hero(
    title="Evaluation Lab",
    subtitle="Measure REAL local RAG performance across 10 easy, 10 difficult, and 5 unanswerable questions. Metrics always show 'Not measured' until actual Ollama tests execute.",
    badge_text="Zero Fake Metrics • Live Benchmarking",
)

questions = load_question_suite()
if not questions:
    st.error("Evaluation question suite not found at `evaluation/question_suite.json`.")
    st.stop()

# Show category counts
easy_n = sum(1 for q in questions if q.category == "easy")
hard_n = sum(1 for q in questions if q.category == "difficult")
unans_n = sum(1 for q in questions if q.category == "unanswerable")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Test Questions", len(questions))
m2.metric("Easy", easy_n)
m3.metric("Difficult", hard_n)
m4.metric("Unanswerable", unans_n)

with st.expander("View / Inspect 25-Question Evaluation Suite", expanded=False):
    st.caption(
        "Tip: Customize `evaluation/question_suite.json` to match the exact 40+ page PDF you upload "
        "so automated expected-page & keyword scoring reflects your chosen document."
    )
    suite_df = pd.DataFrame(
        [
            {
                "ID": q.id,
                "Category": q.category.title(),
                "Question": q.question,
                "Expected Answer": q.expected_answer,
                "Expected Page": q.expected_page if q.expected_page is not None else "N/A",
            }
            for q in questions
        ]
    )
    st.dataframe(suite_df, use_container_width=True, hide_index=True)

active_doc = st.session_state.get("active_doc")
can_run = (active_doc is not None) and ollama_status.service_running and ollama_status.model_available

if not active_doc:
    st.info("Upload or activate a PDF first to run the live evaluation suite.")
elif not ollama_status.service_running:
    st.warning("Ollama is offline. Start Ollama locally to run real evaluation metrics.")
elif not ollama_status.model_available:
    st.warning(f"Model `{ollama_status.selected_model}` is not pulled locally (`ollama pull {ollama_status.selected_model}`).")

st.divider()
st.markdown("### Run Single-Variable Before/After Experiment")
st.caption("Compare baseline vs. modified **chunk size** (holding model, overlap, top-k, and questions constant).")

cfg1, cfg2, cfg3 = st.columns(3)
with cfg1:
    baseline_chunk = st.number_input("Baseline Chunk Size (Before)", min_value=250, max_value=2000, value=600, step=100)
with cfg2:
    tuned_chunk = st.number_input("Experiment Chunk Size (After)", min_value=250, max_value=2000, value=1200, step=100)
with cfg3:
    subset_mode = st.selectbox(
        "Run Scope",
        options=["Full Suite (25 questions)", "Quick Smoke Test (6 questions)"],
        index=0,
    )

selected_questions = (
    questions
    if subset_mode.startswith("Full")
    else (
        [q for q in questions if q.category == "easy"][:2]
        + [q for q in questions if q.category == "difficult"][:2]
        + [q for q in questions if q.category == "unanswerable"][:2]
    )
)

b1, b2, b3 = st.columns(3)
run_before = b1.button("▶ Run Baseline (Before)", type="primary", disabled=not can_run, use_container_width=True)
run_after = b2.button("▶ Run Experiment (After)", disabled=not can_run, use_container_width=True)
load_saved = b3.button("Load Saved Runs (if any)", use_container_width=True)

if load_saved:
    s_a = load_eval_run("baseline")
    s_b = load_eval_run("experiment_after")
    if s_a:
        st.session_state["eval_experiment_a"] = s_a
        st.session_state["eval_summary"] = s_a["summary"]
    if s_b:
        st.session_state["eval_experiment_b"] = s_b
    if not s_a and not s_b:
        st.info("No saved evaluation runs found in `evaluation/runs/`.")

if run_before and can_run:
    bar = st.progress(0.0, text="Running baseline evaluation...")

    def _cb_a(i, total, qtext):
        bar.progress(i / total, text=f"Baseline [{i}/{total}]: {qtext[:60]}...")

    res_a, sum_a = run_evaluation(
        document=active_doc,
        questions=selected_questions,
        model_name=st.session_state["selected_model"],
        host=st.session_state["ollama_host"],
        chunk_size=int(baseline_chunk),
        chunk_overlap=int(st.session_state["chunk_overlap"]),
        top_k=int(st.session_state["top_k"]),
        min_score=float(st.session_state["min_similarity"]),
        progress_callback=_cb_a,
    )
    bar.empty()
    save_eval_run(res_a, sum_a, run_label="baseline")
    st.session_state["eval_results"] = res_a
    st.session_state["eval_summary"] = sum_a
    st.session_state["eval_experiment_a"] = {"summary": sum_a, "results": [r.__dict__ for r in res_a]}
    st.success(f"Baseline complete: Accuracy {sum_a['accuracy_pct']}%, Avg Latency {sum_a['avg_latency_s']}s.")

if run_after and can_run:
    bar = st.progress(0.0, text="Running after-experiment evaluation...")

    def _cb_b(i, total, qtext):
        bar.progress(i / total, text=f"Experiment [{i}/{total}]: {qtext[:60]}...")

    res_b, sum_b = run_evaluation(
        document=active_doc,
        questions=selected_questions,
        model_name=st.session_state["selected_model"],
        host=st.session_state["ollama_host"],
        chunk_size=int(tuned_chunk),
        chunk_overlap=int(st.session_state["chunk_overlap"]),
        top_k=int(st.session_state["top_k"]),
        min_score=float(st.session_state["min_similarity"]),
        progress_callback=_cb_b,
    )
    bar.empty()
    save_eval_run(res_b, sum_b, run_label="experiment_after")
    st.session_state["eval_experiment_b"] = {"summary": sum_b, "results": [r.__dict__ for r in res_b]}
    st.success(f"Experiment complete: Accuracy {sum_b['accuracy_pct']}%, Avg Latency {sum_b['avg_latency_s']}s.")

# Display Metrics (honest "Not measured" if unrun)
exp_a = st.session_state.get("eval_experiment_a")
exp_b = st.session_state.get("eval_experiment_b")
active_sum = (exp_a or {}).get("summary") or st.session_state.get("eval_summary")

st.divider()
st.markdown("### Measured Evaluation Summary")

k1, k2, k3, k4 = st.columns(4)
if active_sum and active_sum.get("measured"):
    with k1:
        render_metric_card("Accuracy", f"{active_sum['accuracy_pct']}%", f"{active_sum['correct_count']}/{active_sum['total_questions']} passed", "Measured", "ok")
    with k2:
        render_metric_card("Avg Latency", f"{active_sum['avg_latency_s']} s", "Wall-clock per query", "Measured", "info")
    with k3:
        render_metric_card("Peak Process RSS", f"{active_sum['peak_rss_mb']} MB", f"Avg RAM: {active_sum['avg_ram_pct']}%", "psutil", "violet")
    with k4:
        h_cnt = active_sum["hallucination_count"]
        render_metric_card(
            "Hallucinations",
            f"{h_cnt} ({active_sum['hallucination_rate_pct']}%)",
            "Unverified / false answers",
            "Low" if h_cnt == 0 else "Review",
            "ok" if h_cnt == 0 else "warn",
        )
else:
    with k1:
        render_metric_card("Accuracy", "Not measured", "Run evaluation to measure", "Unrun", "info")
    with k2:
        render_metric_card("Avg Latency", "Not measured", "Wall-clock per query", "Unrun", "info")
    with k3:
        render_metric_card("Peak Process RSS", "Not measured", "Measured via psutil", "Unrun", "info")
    with k4:
        render_metric_card("Hallucinations", "Not measured", "Tracked automatically", "Unrun", "info")

# Before vs After Comparison Table & Chart
comparison_df = pd.DataFrame()
if exp_a and exp_b:
    sa, sb = exp_a["summary"], exp_b["summary"]
    comparison_df = pd.DataFrame(
        [
            {
                "Metric": "Chunk Size (chars)",
                "Before (Baseline)": sa["config"].get("chunk_size"),
                "After (Experiment)": sb["config"].get("chunk_size"),
                "Delta": (sb["config"].get("chunk_size", 0) - sa["config"].get("chunk_size", 0)),
            },
            {
                "Metric": "Number of Chunks",
                "Before (Baseline)": sa["config"].get("num_chunks"),
                "After (Experiment)": sb["config"].get("num_chunks"),
                "Delta": (sb["config"].get("num_chunks", 0) - sa["config"].get("num_chunks", 0)),
            },
            {
                "Metric": "Accuracy (%)",
                "Before (Baseline)": sa["accuracy_pct"],
                "After (Experiment)": sb["accuracy_pct"],
                "Delta": round(sb["accuracy_pct"] - sa["accuracy_pct"], 1),
            },
            {
                "Metric": "Avg Latency (s)",
                "Before (Baseline)": sa["avg_latency_s"],
                "After (Experiment)": sb["avg_latency_s"],
                "Delta": round(sb["avg_latency_s"] - sa["avg_latency_s"], 2),
            },
            {
                "Metric": "Hallucination Rate (%)",
                "Before (Baseline)": sa["hallucination_rate_pct"],
                "After (Experiment)": sb["hallucination_rate_pct"],
                "Delta": round(sb["hallucination_rate_pct"] - sa["hallucination_rate_pct"], 1),
            },
            {
                "Metric": "Peak Process RSS (MB)",
                "Before (Baseline)": sa["peak_rss_mb"],
                "After (Experiment)": sb["peak_rss_mb"],
                "Delta": round(sb["peak_rss_mb"] - sa["peak_rss_mb"], 2),
            },
        ]
    )
    st.markdown("### Before-and-After Experiment Comparison")
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = ["Before", "After"]
    acc_vals = [sa["accuracy_pct"], sb["accuracy_pct"]]
    lat_vals = [sa["avg_latency_s"], sb["avg_latency_s"]]

    axes[0].bar(labels, acc_vals, color=[COLORS["violet"], COLORS["blue"]], width=0.55)
    axes[0].set_title("Accuracy (%) — Higher is Better")
    axes[0].set_ylim(0, 105)
    style_matplotlib_axes(fig, axes[0])

    axes[1].bar(labels, lat_vals, color=[COLORS["amber"], COLORS["emerald"]], width=0.55)
    axes[1].set_title("Avg Latency (s) — Lower is Better")
    style_matplotlib_axes(fig, axes[1])

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Detailed results table & 3 worst failures
active_results = st.session_state.get("eval_results")
if active_results:
    st.markdown("### Question-Level Results")
    df_res = results_to_dataframe(active_results)
    st.dataframe(df_res, use_container_width=True, hide_index=True)

    worst = get_worst_failures(active_results, top_n=3)
    st.markdown("### Three Worst Failures & Improvement Ideas")
    if not worst:
        st.success("No failures recorded in the active evaluation run.")
    else:
        for i, item in enumerate(worst, start=1):
            st.markdown(
                f"""
                <div class="ciq-card">
                    <div class="ciq-card-title">Failure #{i} • {item.id} ({item.category.title()})</div>
                    <p style="color:#F1F5F9;margin:0.2rem 0;"><strong>Q:</strong> {item.question}</p>
                    <p style="color:#CBD5E1;font-size:0.88rem;margin:0.2rem 0;">
                        <strong>Model Answer:</strong> {item.model_answer}
                    </p>
                    <p style="color:#FCA5A5;font-size:0.86rem;margin:0.2rem 0;">
                        <strong>Why it failed:</strong> {item.failure_reason or 'Low keyword/grounding score.'}
                    </p>
                    <p style="color:#7DD3FC;font-size:0.86rem;margin:0.2rem 0;">
                        <strong>Proposed Improvement:</strong> Tune chunk size/overlap, increase <code>top_k</code>, or add lightweight hybrid BM25 + TF-IDF scoring / query expansion for paraphrased terms.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.button("Export Evaluation Results to Excel", use_container_width=False):
        out_path = export_evaluation_excel(active_results, active_sum, comparison_df if not comparison_df.empty else None)
        st.success(f"Exported Excel report to `{out_path}`")
        with open(out_path, "rb") as f:
            st.download_button(
                "Download campusiq_evaluation_results.xlsx",
                data=f.read(),
                file_name=out_path.name,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
