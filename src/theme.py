# -*- coding: utf-8 -*-
# Theme tokens and CSS for the dark cyber-industrial UI (spec: final/FE).

BG = "#0a0a0b"
SURFACE = "#121214"
CYAN = "#38bdf8"
TEXT = "#f9f9f9"
EMERALD = "#10b981"
AMBER = "#f59e0b"
RED = "#ef4444"
GRAY = "#9ca3af"

GOOGLE_FONTS = "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Plus+Jakarta+Sans:wght@300;500;600;800&display=swap"

CSS = f"""
<style>
@import url('{GOOGLE_FONTS}');

.stApp {{
  background: {BG};
  color: {TEXT};
  font-family: 'Plus Jakarta Sans', sans-serif;
}}
.block-container {{ padding-top: 1.6rem; max-width: 1200px; }}

/* Top bar: 80px, dual-stack brand per FE spec */
.app-header {{
  display: flex; align-items: center; gap: 14px;
  height: 80px; padding: 0 4px;
  border-bottom: 1px solid rgba(255,255,255,0.08);
  margin-bottom: 18px;
}}
.brand-title {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 24px; font-weight: 700; letter-spacing: -0.02em; line-height: 1;
}}
.brand-sub {{
  font-size: 8px; font-weight: 700; letter-spacing: 0.5em;
  text-transform: uppercase; color: rgba(249,249,249,0.55); margin-top: 3px;
}}

/* Metric card: 8px left accent border, bold value, 10px uppercase label */
.metric-row {{ display: flex; gap: 14px; flex-wrap: wrap; margin: 2px 0 16px 0; }}
.metric-card {{
  flex: 1; min-width: 150px;
  background: rgba(18, 18, 20, 0.65);
  backdrop-filter: blur(24px);
  border: 1px solid rgba(255, 255, 255, 0.05);
  border-left: 8px solid var(--accent, {CYAN});
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
  border-radius: 10px;
  padding: 16px 18px;
}}
.metric-card .value {{
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700; font-size: 2.2rem; letter-spacing: -0.03em;
  color: {TEXT}; line-height: 1;
}}
.metric-card .label {{
  font-size: 10px; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; color: rgba(249,249,249,0.5);
  margin-top: 8px;
}}

/* Verdict card: 8px top border, status top right, italic description 1.8 */
.verdict {{
  background: rgba(18, 18, 20, 0.65);
  backdrop-filter: blur(24px);
  border: 1px solid rgba(255, 255, 255, 0.05);
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
  border-radius: 12px;
  padding: 20px 24px 16px 24px;
  margin: 2px 0 16px 0;
}}
.verdict .main {{
  display: flex; justify-content: space-between; align-items: baseline;
  gap: 16px; flex-wrap: wrap;
}}
.verdict .number {{
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700; font-size: 3rem; letter-spacing: -0.03em; line-height: 0.9;
}}
.verdict .number .unit {{
  font-size: 0.95rem; font-weight: 500; letter-spacing: 0;
  color: rgba(249,249,249,0.55); margin-left: 8px;
}}
.verdict .status {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.15rem; font-weight: 700; letter-spacing: 0.08em;
  text-transform: uppercase; white-space: nowrap;
}}
.verdict .desc {{
  font-style: italic; line-height: 1.8; font-weight: 300;
  color: rgba(249,249,249,0.65); font-size: 0.92rem; margin-top: 10px;
}}
.st-ok    {{ border-top: 8px solid {EMERALD}; }}
.st-ok .status    {{ color: {EMERALD}; }}
.st-warn  {{ border-top: 8px solid {AMBER}; }}
.st-warn .status  {{ color: {AMBER}; }}
.st-alert {{ border-top: 8px solid {RED}; }}
.st-alert .status {{ color: {RED}; }}

/* Section heading, plain */
.sec {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.15rem; font-weight: 700; letter-spacing: -0.01em;
  margin: 20px 0 8px 0;
}}

/* Tabs: 10px caps links, cyan underline when active */
div[data-testid="stTabs"] button {{
  font-size: 10px !important; font-weight: 700 !important;
  letter-spacing: 0.2em; text-transform: uppercase;
  color: rgba(249,249,249,0.5) !important;
}}
div[data-testid="stTabs"] button:hover {{ color: {CYAN} !important; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{
  color: {TEXT} !important;
  border-bottom: 2px solid {CYAN} !important;
}}

/* Sidebar */
div[data-testid="stSidebar"] hr {{
  border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 14px 0;
}}
.readout {{
  font-size: 11px; line-height: 1.7; color: rgba(249,249,249,0.6);
  font-weight: 300;
}}
.readout b {{ color: {TEXT}; font-weight: 600; }}
</style>
"""


def metric_row(items: list) -> str:
    # items: list of (label, value, accent) tuples
    cards = "".join(
        f'<div class="metric-card" style="--accent:{accent}">'
        f'<div class="value">{value}</div><div class="label">{label}</div></div>'
        for label, value, accent in items
    )
    return '<div class="metric-row">' + cards + "</div>"


def verdict_card(state: str, number: str, unit: str, status: str, desc: str) -> str:
    # state: st-ok / st-warn / st-alert
    return (
        f'<div class="verdict {state}"><div class="main">'
        f'<div class="number">{number}<span class="unit">{unit}</span></div>'
        f'<div class="status">{status}</div></div>'
        f'<div class="desc">{desc}</div></div>'
    )
