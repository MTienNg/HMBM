# -*- coding: utf-8 -*-
"""Theme & CSS cho web demo — theo spec FE: cyber-industrial dark mode.

Nền #0a0a0b, accent cyan #38bdf8, glassmorphism, semantic:
Emerald #10b981 (benign) / Amber #f59e0b (cảnh báo) / Red #ef4444 (anomaly).
"""
import os

BG = "#0a0a0b"
SURFACE = "#121214"
CYAN = "#38bdf8"
TEXT = "#f9f9f9"
EMERALD = "#10b981"
AMBER = "#f59e0b"
RED = "#ef4444"

# Google Fonts chỉ chạy khi có mạng; thiếu thì fallback sans-serif.
GOOGLE_FONTS = "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Plus+Jakarta+Sans:wght@300;500;600;800&display=swap"

CSS = f"""
<style>
@import url('{GOOGLE_FONTS}');

:root {{
  --bg: {BG};
  --surface: {SURFACE};
  --cyan: {CYAN};
  --text: {TEXT};
}}
/* App background */
.stApp {{
  background: {BG};
  color: {TEXT};
  font-family: 'Plus Jakarta Sans', sans-serif;
}}
/* Hero */
.hero {{
  text-align: center;
  padding: 28px 12px 8px 12px;
}}
.hero h1 {{
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700;
  letter-spacing: -0.05em;
  font-size: 3.2rem;
  line-height: 0.9;
  color: {TEXT};
  text-shadow: 0 0 24px rgba(56, 189, 248, 0.45);
  margin-bottom: 8px;
}}
.hero p {{
  color: rgba(249, 249, 249, 0.65);
  font-weight: 300;
  font-size: 1.05rem;
}}
.hero .accent {{ color: {CYAN}; font-weight: 600; }}
.badge-row {{
  display: flex; gap: 10px; justify-content: center; flex-wrap: wrap;
  margin-top: 14px;
}}
.badge {{
  font-size: 10px; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; color: rgba(249,249,249,0.75);
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(18,18,20,0.65);
  padding: 6px 12px; border-radius: 999px;
}}
.badge b {{ color: {CYAN}; }}

/* Glass card */
.glass {{
  background: rgba(18, 18, 20, 0.65);
  backdrop-filter: blur(24px);
  border: 1px solid rgba(255, 255, 255, 0.05);
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
  border-radius: 14px;
  padding: 18px 20px;
}}
.metric-row {{ display: flex; gap: 14px; flex-wrap: wrap; margin: 6px 0 18px 0; }}
.metric-card {{
  flex: 1; min-width: 150px;
  background: rgba(18, 18, 20, 0.65);
  backdrop-filter: blur(24px);
  border: 1px solid rgba(255, 255, 255, 0.05);
  border-left: 4px solid var(--accent, {CYAN});
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
  border-radius: 12px;
  padding: 16px 18px;
}}
.metric-card .value {{
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700; font-size: 2.1rem; letter-spacing: -0.03em;
  color: {TEXT}; line-height: 1.1;
}}
.metric-card .label {{
  font-size: 10px; font-weight: 700; letter-spacing: 0.18em;
  text-transform: uppercase; color: rgba(249,249,249,0.55);
  margin-top: 6px;
}}

/* Verdict banner */
.verdict {{
  border-radius: 14px; padding: 20px 24px; margin: 4px 0 16px 0;
  border: 1px solid rgba(255,255,255,0.06);
  background: rgba(18,18,20,0.65);
  backdrop-filter: blur(24px);
}}
.verdict .big {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.7rem; font-weight: 700; letter-spacing: -0.02em;
}}
.verdict .sub {{ color: rgba(249,249,249,0.6); font-size: 0.92rem; margin-top: 4px; }}
.v-clean  {{ border-top: 3px solid {EMERALD}; }}
.v-clean .big  {{ color: {EMERALD}; }}
.v-alert {{ border-top: 3px solid {RED}; }}
.v-alert .big  {{ color: {RED}; }}

/* Section title */
.sec {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.25rem; font-weight: 700; letter-spacing: -0.02em;
  margin: 18px 0 6px 0;
}}
.sec .tick {{ color: {CYAN}; }}

/* Streamlit control tweaks */
div[data-testid="stTabs"] button {{
  font-size: 11px !important; font-weight: 700 !important;
  letter-spacing: 0.14em; text-transform: uppercase;
}}
div[data-testid="stTabs"] button[aria-selected="true"] {{
  color: {CYAN} !important;
  border-bottom: 2px solid {CYAN} !important;
}}
div[data-baseweb="radio"] label {{ font-size: 0.92rem; }}
div[data-testid="stSidebar"] * {{ color: {TEXT}; }}
hr {{ border: none; border-top: 1px solid rgba(255,255,255,0.06); }}
.block-container {{ padding-top: 1.2rem; }}
</style>
"""


def metric_card(label: str, value: str, accent: str) -> str:
    """Một glass card số liệu với thanh accent bên trái."""
    return (
        f'<div class="metric-card" style="--accent:{accent}">'
        f'<div class="value">{value}</div><div class="label">{label}</div></div>'
    )


def metric_row(items: list) -> str:
    """items: list tuple (label, value, accent) — dựng chuỗi card trực tiếp."""
    cards = "".join(
        f'<div class="metric-card" style="--accent:{accent}">'
        f'<div class="value">{value}</div><div class="label">{label}</div></div>'
        for label, value, accent in items
    )
    return '<div class="metric-row">' + cards + "</div>"
