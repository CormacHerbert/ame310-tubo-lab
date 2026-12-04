"""Global CSS. The accent glow follows the current operating point: the cold end
of the page takes the colour of the ambient air and the hot end the colour of the
exhaust, using the same temperature ramp as the diagram and the plots."""

from __future__ import annotations

import streamlit as st

from turbolab.viz.theme import (BLACK, MUTED, NAVY, ORANGE, PANEL, PINK, PURPLE, TEXT, VIOLET, YELLOW, temp_color)


def inject(T_cold: float = 288.15, T_hot: float = 1033.0) -> None:
    cold = temp_color(T_cold)
    hot = temp_color(T_hot)
    cold_a = temp_color(T_cold, 0.22)
    hot_a = temp_color(T_hot, 0.20)
    st.markdown(f"""
<style>
:root {{ --tl-cold: {cold}; --tl-hot: {hot}; }}
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(1100px 520px at 0% 0%, {cold_a}, transparent 60%),
    radial-gradient(1000px 600px at 100% 100%, {hot_a}, transparent 60%),
    linear-gradient(160deg, {BLACK} 0%, {NAVY} 55%, #120a2e 100%);
  background-attachment: fixed;
}}
[data-testid="stHeader"] {{ background: rgba(5, 5, 15, 0.86); backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px); }}
div[class*="mixpresets"] button {{ padding: 0.25rem 0.3rem !important; }}
div[class*="mixpresets"] button p {{ font-size: 0.82rem !important; }}
[data-testid="stHeader"]::after {{
  content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 3px;
  background: linear-gradient(90deg, {cold}, {PURPLE}, {PINK}, {hot});
}}
[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #0a0a26 0%, #0d0b30 100%);
  border-right: 1px solid rgba(155, 92, 255, 0.25);
}}
h1, h2, h3 {{ letter-spacing: 0.2px; }}
h1 {{ background: linear-gradient(90deg, {YELLOW}, {ORANGE} 35%, {PINK} 70%, {VIOLET});
      -webkit-background-clip: text; background-clip: text; color: transparent !important; }}
[data-testid="stMetric"] {{
  background: linear-gradient(145deg, rgba(19, 19, 63, 0.85), rgba(12, 10, 40, 0.85));
  border: 1px solid rgba(155, 92, 255, 0.28); border-radius: 12px; padding: 10px 12px 8px;
  box-shadow: inset 0 0 18px rgba(108, 43, 217, 0.12);
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED} !important; font-size: 0.80rem !important; }}
[data-testid="stMetricValue"] {{ color: {TEXT}; font-size: 1.45rem !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{
  background: rgba(19, 19, 63, 0.7); border-radius: 10px 10px 0 0; padding: 6px 14px;
  border: 1px solid rgba(155, 92, 255, 0.2); border-bottom: none;
}}
.stTabs [aria-selected="true"] {{ background: linear-gradient(180deg, rgba(255,140,26,0.22), rgba(19,19,63,0.7)); }}
div[data-testid="stExpander"] details {{ border: 1px solid rgba(155, 92, 255, 0.28); border-radius: 12px;
  background: rgba(12, 10, 40, 0.55); }}
.tl-hero {{ padding: 22px 26px; border-radius: 18px; margin-bottom: 14px;
  background: linear-gradient(120deg, rgba(108,43,217,0.30), rgba(11,11,43,0.85) 45%, rgba(255,62,154,0.18));
  border: 1px solid rgba(155, 92, 255, 0.35); }}
.tl-hero h1 {{ margin: 0 0 6px 0; font-size: 2.3rem; }}
.tl-hero p {{ color: #d6d3f0; margin: 0; font-size: 1.02rem; }}
.tl-card {{ padding: 16px 18px; border-radius: 14px; height: 100%;
  background: linear-gradient(150deg, rgba(19,19,63,0.92), rgba(10,9,34,0.92));
  border: 1px solid rgba(155, 92, 255, 0.3); }}
.tl-card h4 {{ margin: 0 0 6px 0; color: {YELLOW}; }}
.tl-card p {{ margin: 0; color: #cfcbea; font-size: 0.93rem; }}
.tl-pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
  border: 1px solid rgba(255,140,26,0.6); color: {ORANGE}; margin-right: 6px; }}
.tl-grade {{ font-size: 2.6rem; font-weight: 800; background: linear-gradient(90deg, {YELLOW}, {PINK});
  -webkit-background-clip: text; background-clip: text; color: transparent; }}
.tl-muted {{ color: {MUTED}; font-size: 0.9rem; }}
.tl-band {{ height: 10px; border-radius: 6px; margin: 4px 0 14px 0;
  background: linear-gradient(90deg, {cold}, {PURPLE}, {PINK}, {ORANGE}, {hot}); opacity: 0.9; }}
</style>
""", unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="tl-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="tl-card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def heat_band() -> None:
    st.markdown('<div class="tl-band"></div>', unsafe_allow_html=True)


__all__ = ["inject", "hero", "card", "heat_band", "PANEL"]
