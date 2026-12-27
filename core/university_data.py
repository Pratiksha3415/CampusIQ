"""University Intelligence data loader, validator, and exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Dict
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"
UNIVERSITIES_CSV = DATA_DIR / "india_private_universities_ai_readiness.csv"

SCORE_COLUMNS = {
    "AI_Programs_25": 25,
    "Tech_Infra_20": 20,
    "Research_Innovation_20": 20,
    "Industry_Placements_20": 20,
    "Campus_Scale_15": 15,
}


def load_universities_df() -> pd.DataFrame:
    """Load the 25 private Indian universities dataset and verify computed totals/ranks."""
    if not UNIVERSITIES_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(UNIVERSITIES_CSV)
    if df.empty:
        return df

    score_cols = list(SCORE_COLUMNS.keys())
    for col in score_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["Total_Score_100"] = df[score_cols].sum(axis=1)
    df = df.sort_values(by=["Total_Score_100", "AI_Programs_25", "Research_Innovation_20"], ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1
    ordered_cols = ["Rank", "University", "Location", "State"] + score_cols + [
        "Total_Score_100",
        "Evidence_Summary",
        "Data_Availability_Notes",
        "Source_URL",
    ]
    existing_ordered = [c for c in ordered_cols if c in df.columns]
    extras = [c for c in df.columns if c not in existing_ordered]
    return df[existing_ordered + extras]


def export_universities_excel(output_path: Path | None = None) -> Path:
    """Export the ranked university table + scoring rubric to an Excel workbook."""
    df = load_universities_df()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or (OUTPUTS_DIR / "campusiq_university_ai_readiness.xlsx")

    rubric = pd.DataFrame(
        [
            {"Criterion": "AI and Data Science academic programs", "Max Points": 25, "What Was Assessed": "Dedicated B.Tech/M.Tech/BS/MS degrees, specializations, minors, and AI schools/centers."},
            {"Criterion": "Technology infrastructure and digital learning", "Max Points": 20, "What Was Assessed": "GPU/HPC/AI labs, LMS, smart classrooms, cloud/edge computing facilities (if publicly disclosed)."},
            {"Criterion": "Research and innovation", "Max Points": 20, "What Was Assessed": "Dedicated AI research labs, incubation centers, patents/publications, funded R&D visibility."},
            {"Criterion": "Industry partnerships and placement ecosystem", "Max Points": 20, "What Was Assessed": "Publicly documented industry-academia labs/MoUs, recruiter ecosystem, internship programs."},
            {"Criterion": "Campus readiness and scale", "Max Points": 15, "What Was Assessed": "Multi-disciplinary campus scale, NAAC/UGC/NIRF visibility, established digital governance."},
        ]
    )

    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="University Rankings", index=False)
        rubric.to_excel(writer, sheet_name="Scoring Rubric", index=False)
        for ws in writer.sheets.values():
            for col in ws.columns:
                max_len = max((len(str(cell.value or "")) for cell in col), default=12)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 55)

    return target


def get_university_stats(df: pd.DataFrame) -> Dict[str, object]:
    if df.empty:
        return {"count": 0, "avg_score": None, "top_university": "N/A", "top_score": None}
    return {
        "count": len(df),
        "avg_score": round(float(df["Total_Score_100"].mean()), 1),
        "top_university": str(df.iloc[0]["University"]),
        "top_score": int(df.iloc[0]["Total_Score_100"]),
        "states_covered": int(df["State"].nunique()) if "State" in df.columns else 0,
    }
