"""Page 4: University Intelligence — 25 real private universities in India."""

import matplotlib.pyplot as plt
import streamlit as st

from core.state import init_session_state, render_sidebar
from core.ui_theme import COLORS, apply_custom_theme, render_hero, render_metric_card, style_matplotlib_axes
from core.university_data import SCORE_COLUMNS, export_universities_excel, get_university_stats, load_universities_df

st.set_page_config(page_title="University Intelligence • CampusIQ", page_icon="🏫", layout="wide")
apply_custom_theme()
init_session_state()
render_sidebar()

render_hero(
    title="University Intelligence",
    subtitle="Transparent AI-enabled campus readiness assessment of 25 real private universities in India using publicly available information.",
    badge_text="25 Private Indian Universities • 100-Point Rubric",
)

df = load_universities_df()
if df.empty:
    st.error("University dataset not found at `data/india_private_universities_ai_readiness.csv`.")
    st.stop()

stats = get_university_stats(df)
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card("Universities Scored", str(stats["count"]), "Real private institutions", "Verified", "violet")
with c2:
    render_metric_card("Top Ranked", stats["top_university"][:22], f"Score: {stats['top_score']}/100", "#1", "ok")
with c3:
    render_metric_card("Average Score", f"{stats['avg_score']}/100", "Across all 5 criteria", "Mean", "info")
with c4:
    render_metric_card("States Covered", str(stats["states_covered"]), "Pan-India sample", "Public Info", "info")

with st.expander("Transparent Scoring Rubric (100 Points Total)", expanded=False):
    st.markdown(
        """
        - **AI and Data Science academic programs (25 pts):** Dedicated degrees, specializations, AI schools/centers.
        - **Technology infrastructure and digital learning (20 pts):** AI/GPU/HPC labs, smart campuses, LMS/digital learning visibility.
        - **Research and innovation (20 pts):** AI research labs, incubation centers, R&D output and innovation centers.
        - **Industry partnerships and placement ecosystem (20 pts):** Publicly disclosed industry MoUs, centers of excellence, recruiter ecosystem.
        - **Campus readiness and scale (15 pts):** Multi-disciplinary scale, UGC/NAAC/NIRF standing, institutional maturity.
        
        *Honesty note:* Where granular campus metrics (e.g., exact GPU counts, internal LMS adoption rates) are not publicly disclosed, scores reflect conservative estimates and gaps are explicitly noted in `Data_Availability_Notes`.
        """
    )

# Filters
f1, f2 = st.columns([2, 1])
with f1:
    search = st.text_input("Search university or city", value="", placeholder="e.g. BITS, VIT, Bengaluru, Pune...")
with f2:
    states = ["All States"] + sorted(df["State"].dropna().unique().tolist())
    state_filter = st.selectbox("Filter by State", options=states)

filtered = df.copy()
if state_filter != "All States":
    filtered = filtered[filtered["State"] == state_filter]
if search.strip():
    q = search.strip().lower()
    filtered = filtered[
        filtered["University"].str.lower().str.contains(q, na=False)
        | filtered["Location"].str.lower().str.contains(q, na=False)
        | filtered["State"].str.lower().str.contains(q, na=False)
    ]

st.markdown(f"### Ranked Directory ({len(filtered)} shown)")
display_cols = [
    "Rank", "University", "Location", "State",
    "AI_Programs_25", "Tech_Infra_20", "Research_Innovation_20",
    "Industry_Placements_20", "Campus_Scale_15", "Total_Score_100",
    "Evidence_Summary", "Data_Availability_Notes", "Source_URL",
]
st.dataframe(
    filtered[[c for c in display_cols if c in filtered.columns]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "Source_URL": st.column_config.LinkColumn("Official / Source URL"),
        "Total_Score_100": st.column_config.ProgressColumn("Total (100)", min_value=0, max_value=100, format="%d"),
    },
)

st.divider()
st.markdown("### Why the Top 5 Are at the Top")
top5 = df.head(5)
for _, row in top5.iterrows():
    st.markdown(
        f"""
        <div class="ciq-card">
            <div class="ciq-card-title">Rank #{int(row['Rank'])} • {row['Location']}, {row['State']} • {int(row['Total_Score_100'])}/100</div>
            <p style="color:#F1F5F9;font-weight:600;margin:0.15rem 0;">{row['University']}</p>
            <p style="color:#CBD5E1;font-size:0.88rem;margin:0.15rem 0;">{row['Evidence_Summary']}</p>
            <p style="color:#94A3B8;font-size:0.8rem;margin:0.15rem 0;">
                Breakdown: AI Programs {int(row['AI_Programs_25'])}/25 • Tech Infra {int(row['Tech_Infra_20'])}/20 •
                Research {int(row['Research_Innovation_20'])}/20 • Industry {int(row['Industry_Placements_20'])}/20 •
                Scale {int(row['Campus_Scale_15'])}/15
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.markdown("### Comparison Charts")
ch1, ch2 = st.columns(2)

with ch1:
    top12 = df.head(12).iloc[::-1]
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.barh(top12["University"], top12["Total_Score_100"], color=COLORS["violet"])
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Total AI Readiness Score (out of 100)")
    ax1.set_title("Top 12 Private Universities by AI Readiness")
    style_matplotlib_axes(fig1, ax1)
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

with ch2:
    score_means = {
        "AI Programs\n(/25)": df["AI_Programs_25"].mean(),
        "Tech Infra\n(/20)": df["Tech_Infra_20"].mean(),
        "Research\n(/20)": df["Research_Innovation_20"].mean(),
        "Industry\n(/20)": df["Industry_Placements_20"].mean(),
        "Scale\n(/15)": df["Campus_Scale_15"].mean(),
    }
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.bar(list(score_means.keys()), list(score_means.values()), color=[COLORS["blue"], COLORS["violet"], COLORS["emerald"], COLORS["amber"], "#EC4899"])
    ax2.set_ylabel("Average Points")
    ax2.set_title("Average Score Breakdown Across All 25 Universities")
    style_matplotlib_axes(fig2, ax2)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

# Stacked breakdown for top 10
st.markdown("### Stacked Score Composition (Top 10)")
top10 = df.head(10).iloc[::-1]
fig3, ax3 = plt.subplots(figsize=(11, 4.8))
left = top10["AI_Programs_25"] * 0
palette = [COLORS["violet"], COLORS["blue"], COLORS["emerald"], COLORS["amber"], "#EC4899"]
labels = ["AI Programs (25)", "Tech Infra (20)", "Research (20)", "Industry (20)", "Scale (15)"]
for col_name, color, lbl in zip(SCORE_COLUMNS.keys(), palette, labels):
    vals = top10[col_name]
    ax3.barh(top10["University"], vals, left=left, color=color, label=lbl)
    left = left + vals
ax3.set_xlim(0, 105)
ax3.set_xlabel("Score (out of 100)")
ax3.legend(loc="lower right", frameon=True, facecolor=COLORS["bg_surface"], edgecolor=COLORS["border"], labelcolor=COLORS["text"], fontsize=8)
style_matplotlib_axes(fig3, ax3)
plt.tight_layout()
st.pyplot(fig3)
plt.close(fig3)

if st.button("Generate / Download University Excel Workbook"):
    path = export_universities_excel()
    with open(path, "rb") as f:
        st.download_button(
            "Download campusiq_university_ai_readiness.xlsx",
            data=f.read(),
            file_name=path.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
