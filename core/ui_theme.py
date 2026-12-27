"""Shared dark-navy SaaS UI theme, reusable card components, and Matplotlib styling."""

from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

COLORS = {
    "bg_dark": "#0B1120",
    "bg_surface": "#11192E",
    "bg_card": "#16213A",
    "border": "#263556",
    "violet": "#8B5CF6",
    "blue": "#38BDF8",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}


def apply_custom_theme() -> None:
    """Inject modern dark navy/charcoal CSS with violet and electric-blue accents."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at 12% 8%, #162242 0%, {COLORS['bg_dark']} 45%, #070B14 100%);
            color: {COLORS['text']};
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0D1528 0%, #090E1A 100%);
            border-right: 1px solid {COLORS['border']};
        }}
        h1, h2, h3 {{
            letter-spacing: -0.02em;
            color: {COLORS['text']} !important;
        }}
        .ciq-hero {{
            background: linear-gradient(135deg, rgba(139,92,246,0.18) 0%, rgba(56,189,248,0.10) 100%);
            border: 1px solid rgba(139,92,246,0.35);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
        }}
        .ciq-hero h1 {{
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #F8FAFC 0%, #C4B5FD 55%, #7DD3FC 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .ciq-hero p {{
            margin: 0;
            color: {COLORS['muted']};
            font-size: 0.98rem;
            line-height: 1.55;
        }}
        .ciq-card {{
            background: rgba(22, 33, 58, 0.88);
            border: 1px solid {COLORS['border']};
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        }}
        .ciq-card-title {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {COLORS['muted']};
            margin-bottom: 0.35rem;
            font-weight: 600;
        }}
        .ciq-card-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {COLORS['text']};
            line-height: 1.2;
        }}
        .ciq-card-sub {{
            font-size: 0.82rem;
            color: {COLORS['muted']};
            margin-top: 0.3rem;
        }}
        .ciq-badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            margin-right: 0.35rem;
        }}
        .ciq-badge-ok {{ background: rgba(16,185,129,0.18); color: #6EE7B7; border: 1px solid rgba(16,185,129,0.45); }}
        .ciq-badge-warn {{ background: rgba(245,158,11,0.18); color: #FCD34D; border: 1px solid rgba(245,158,11,0.45); }}
        .ciq-badge-err {{ background: rgba(244,63,94,0.18); color: #FDA4AF; border: 1px solid rgba(244,63,94,0.45); }}
        .ciq-badge-info {{ background: rgba(56,189,248,0.16); color: #7DD3FC; border: 1px solid rgba(56,189,248,0.4); }}
        .ciq-badge-violet {{ background: rgba(139,92,246,0.18); color: #C4B5FD; border: 1px solid rgba(139,92,246,0.45); }}
        .ciq-source {{
            background: rgba(11,17,32,0.85);
            border-left: 3px solid {COLORS['blue']};
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            margin-top: 0.45rem;
            font-size: 0.86rem;
            color: #CBD5E1;
        }}
        .stButton > button {{
            border-radius: 10px;
            border: 1px solid rgba(139,92,246,0.45);
            font-weight: 600;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #7C3AED 0%, #2563EB 100%);
            border: none;
            color: white;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badge_text: str = "100% Local • Privacy-First") -> None:
    st.markdown(
        f"""
        <div class="ciq-hero">
            <span class="ciq-badge ciq-badge-violet">{badge_text}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, value: str, subtitle: str = "", badge: str = "", badge_kind: str = "info") -> None:
    badge_html = f'<span class="ciq-badge ciq-badge-{badge_kind}">{badge}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="ciq-card">
            <div class="ciq-card-title">{title}</div>
            <div class="ciq-card-value">{value}</div>
            <div class="ciq-card-sub">{badge_html}{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_matplotlib_axes(fig, ax) -> None:
    """Apply consistent dark navy styling to Matplotlib charts."""
    fig.patch.set_facecolor(COLORS["bg_surface"])
    ax.set_facecolor(COLORS["bg_card"])
    ax.tick_params(colors=COLORS["muted"], labelsize=9)
    ax.xaxis.label.set_color(COLORS["text"])
    ax.yaxis.label.set_color(COLORS["text"])
    ax.title.set_color(COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color(COLORS["border"])
    ax.grid(color=COLORS["border"], linestyle="--", linewidth=0.6, alpha=0.55)
