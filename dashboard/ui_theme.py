"""Design system tokens, dark operations CSS, safe HTML rendering, and reusable UI chrome."""
from __future__ import annotations

import html
import pandas as pd
import streamlit as st

PALETTE = {
    "bg_canvas": "#080D16",
    "bg_sidebar": "#0B1421",
    "surface": "#111C2B",
    "elevated": "#162337",
    "border": "#243349",
    "cyan": "#18D5E8",
    "blue": "#4285F4",
    "amber": "#F5B942",
    "red": "#F04452",
    "green": "#22C58B",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}

CROSSGUARD_LOGO_SVG = (
    '<svg width="30" height="30" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="1.5" y="1.5" width="33" height="33" rx="8" fill="#0B1421" stroke="#18D5E8" stroke-width="1.6"/>'
    '<path d="M9.5 26L14.5 10.5H21.5L26.5 26" stroke="#4285F4" stroke-width="1.8" stroke-linecap="round"/>'
    '<rect x="12.5" y="19.5" width="11" height="2.2" rx="1" fill="#18D5E8"/>'
    '<rect x="14" y="15" width="8" height="2.2" rx="1" fill="#18D5E8" fill-opacity="0.75"/>'
    '<circle cx="18" cy="9.5" r="2.2" fill="#F5B942"/>'
    '</svg>'
)

_TONE_STYLES = {
    "cyan": ("rgba(24, 213, 232, 0.13)", "#18D5E8", "rgba(24, 213, 232, 0.36)"),
    "blue": ("rgba(66, 133, 244, 0.15)", "#7BAEF9", "rgba(66, 133, 244, 0.38)"),
    "amber": ("rgba(245, 185, 66, 0.15)", "#F5B942", "rgba(245, 185, 66, 0.42)"),
    "red": ("rgba(240, 68, 82, 0.17)", "#F87171", "rgba(240, 68, 82, 0.50)"),
    "green": ("rgba(34, 197, 139, 0.15)", "#22C58B", "rgba(34, 197, 139, 0.38)"),
    "slate": ("rgba(148, 163, 184, 0.12)", "#CBD5E1", "rgba(148, 163, 184, 0.25)"),
}


def render_html(markup: str) -> None:
    """Render HTML via st.markdown without CommonMark 4-space code-block or blank-line traps."""
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    if cleaned:
        st.markdown(cleaned, unsafe_allow_html=True)


def status_tone(status: str) -> str:
    s = (status or "").upper()
    if s in {"READY", "VALID", "OBSERVED", "MEASURED"}:
        return "green"
    if s in {"RUNNING", "ACTIVE"}:
        return "cyan"
    if s in {"WARNING", "STAGE_A", "APPROXIMATE", "SIMULATED", "DEGRADED"}:
        return "amber"
    if s in {"FAILURE", "STAGE_B", "INVALID", "DANGER"}:
        return "red"
    return "slate"


def status_icon(status: str) -> str:
    s = (status or "").upper()
    if s in {"READY", "VALID", "CLEARED"}:
        return "✓"
    if s in {"RUNNING", "ACTIVE"}:
        return "◉"
    if s in {"WARNING", "STAGE_A", "APPROXIMATE", "DEGRADED"}:
        return "⚠"
    if s in {"FAILURE", "STAGE_B", "INVALID", "DANGER"}:
        return "⛔"
    if s in {"NOT CONFIGURED", "UNKNOWN", "UNEVALUABLE", "UNAVAILABLE"}:
        return "◌"
    return "•"


def inject_theme_css() -> None:
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --cg-bg: #080D16;
            --cg-sidebar: #0B1421;
            --cg-surface: #111C2B;
            --cg-elevated: #162337;
            --cg-border: #243349;
            --cg-cyan: #18D5E8;
            --cg-blue: #4285F4;
            --cg-amber: #F5B942;
            --cg-red: #F04452;
            --cg-green: #22C58B;
            --cg-text: #F1F5F9;
            --cg-muted: #94A3B8;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--cg-text);
        }

        .stApp {
            background-color: var(--cg-bg);
        }

        .block-container {
            max-width: 1440px;
            padding-top: 1.05rem;
            padding-bottom: 1.35rem;
            padding-left: 1.25rem;
            padding-right: 1.25rem;
        }

        #MainMenu, footer, [data-testid="stDeployButton"], .stAppDeployButton {
            visibility: hidden;
            display: none !important;
        }

        header[data-testid="stHeader"] {
            background: transparent;
            min-height: 2.75rem;
            height: 2.75rem;
            border-bottom: none;
        }

        section[data-testid="stSidebar"] {
            background-color: var(--cg-sidebar);
            border-right: 1px solid var(--cg-border);
        }

        @media (min-width: 768px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 240px !important;
                min-width: 240px !important;
                max-width: 240px !important;
            }

            /* Leave collapsed sizing to Streamlit so the native reopen control
               remains reachable and the main pane can reclaim the sidebar width. */
            section[data-testid="stSidebar"][aria-expanded="false"] {
                min-width: 0 !important;
                max-width: 0 !important;
            }
        }

        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0.75rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }

        /* Compact sidebar navigation radio pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 3px;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background: transparent;
            border: 1px solid transparent;
            border-left: 3px solid transparent;
            border-radius: 6px;
            padding: 6px 9px;
            margin: 0;
            cursor: pointer;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(22, 35, 55, 0.7);
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: rgba(24, 213, 232, 0.12);
            border-color: rgba(24, 213, 232, 0.25);
            border-left: 3px solid var(--cg-cyan);
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: 0.84rem;
            font-weight: 500;
            color: #CBD5E1;
            margin: 0;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: #F8FAFC;
            font-weight: 600;
        }

        .cg-mono {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
            font-variant-numeric: tabular-nums;
        }

        .cg-sidebar-brand {
            display: flex;
            align-items: center;
            gap: 9px;
            padding: 2px 2px 10px 2px;
            border-bottom: 1px solid var(--cg-border);
            margin-bottom: 10px;
        }

        .cg-sidebar-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.02em;
            line-height: 1.15;
        }

        .cg-sidebar-sub {
            font-size: 0.64rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            color: var(--cg-cyan);
            margin-top: 2px;
        }

        .cg-sidebar-section {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #64748B;
            margin: 10px 0 5px 2px;
        }

        .cg-conn-box {
            background: var(--cg-surface);
            border: 1px solid var(--cg-border);
            border-radius: 7px;
            padding: 8px 10px;
            margin-top: 10px;
        }

        .cg-conn-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.74rem;
            color: #CBD5E1;
            margin-top: 4px;
        }

        .cg-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background: var(--cg-surface);
            border: 1px solid var(--cg-border);
            border-radius: 8px;
            padding: 8px 14px;
            margin-bottom: 8px;
        }

        .cg-header-left {
            min-width: 220px;
        }

        .cg-header-title {
            font-size: 1.04rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }

        .cg-header-sub {
            font-size: 0.77rem;
            color: var(--cg-muted);
            margin-top: 2px;
        }

        .cg-header-right {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 6px;
        }

        .cg-badge {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 2px 7px;
            border-radius: 5px;
            font-size: 0.69rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            white-space: nowrap;
        }

        .cg-sim-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            background: rgba(245, 185, 66, 0.10);
            border: 1px solid rgba(245, 185, 66, 0.40);
            border-left: 3px solid var(--cg-amber);
            color: #FDE68A;
            border-radius: 6px;
            padding: 5px 12px;
            margin-bottom: 8px;
            font-size: 0.75rem;
            font-weight: 600;
        }

        .cg-kpi {
            background: var(--cg-surface);
            border: 1px solid var(--cg-border);
            border-radius: 8px;
            padding: 9px 11px;
            min-height: 88px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }

        .cg-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            margin-bottom: 4px;
        }

        .cg-kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--cg-muted);
            display: flex;
            align-items: center;
            gap: 4px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .cg-kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.38rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
            margin-bottom: 2px;
        }

        .cg-kpi-sub {
            font-size: 0.70rem;
            color: var(--cg-muted);
            line-height: 1.25;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .cg-sec-hdr {
            font-size: 0.80rem;
            font-weight: 700;
            color: #E2E8F0;
            padding-bottom: 5px;
            margin: 2px 0 8px 0;
            border-bottom: 1px solid var(--cg-border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }

        .cg-panel {
            background: var(--cg-surface);
            border: 1px solid var(--cg-border);
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }

        .cg-viewport-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            background: var(--cg-elevated);
            border: 1px solid var(--cg-border);
            border-bottom: none;
            border-radius: 8px 8px 0 0;
            padding: 6px 12px;
            font-size: 0.74rem;
            color: #CBD5E1;
        }

        .cg-viewport-body {
            background: #060A11;
            border: 1px solid var(--cg-border);
            border-radius: 0 0 8px 8px;
            padding: 8px;
            margin-bottom: 6px;
        }

        .cg-alert-box {
            border-radius: 8px;
            padding: 11px 13px;
            margin-bottom: 8px;
        }

        .cg-alert-stage-b {
            background: rgba(240, 68, 82, 0.14);
            border: 1px solid rgba(240, 68, 82, 0.50);
            border-left: 4px solid var(--cg-red);
        }

        .cg-alert-stage-a {
            background: rgba(245, 185, 66, 0.13);
            border: 1px solid rgba(245, 185, 66, 0.45);
            border-left: 4px solid var(--cg-amber);
        }

        .cg-alert-unevaluable {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid var(--cg-border);
            border-left: 4px solid #64748B;
        }

        .cg-alert-standby {
            background: rgba(66, 133, 244, 0.11);
            border: 1px solid rgba(66, 133, 244, 0.35);
            border-left: 4px solid var(--cg-blue);
        }

        .cg-alert-title {
            font-size: 0.94rem;
            font-weight: 700;
            margin-bottom: 4px;
        }

        .cg-alert-meta {
            font-size: 0.79rem;
            color: #CBD5E1;
            line-height: 1.45;
        }

        .cg-kv-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
        }

        .cg-kv {
            background: var(--cg-sidebar);
            border: 1px solid var(--cg-border);
            border-radius: 6px;
            padding: 8px 10px;
        }

        .cg-kv-label {
            font-size: 0.69rem;
            font-weight: 600;
            color: var(--cg-muted);
            margin-bottom: 2px;
        }

        .cg-kv-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.92rem;
            font-weight: 600;
            color: #F1F5F9;
        }

        .cg-kv-sub {
            font-size: 0.69rem;
            color: var(--cg-muted);
            margin-top: 2px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .cg-health-row {
            display: grid;
            grid-template-columns: repeat(8, minmax(0, 1fr));
            gap: 6px;
        }

        @media (max-width: 1280px) {
            .cg-health-row {
                grid-template-columns: repeat(4, minmax(0, 1fr));
            }
        }

        @media (max-width: 720px) {
            .cg-health-row, .cg-kv-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        .cg-health-chip {
            background: var(--cg-surface);
            border: 1px solid var(--cg-border);
            border-radius: 6px;
            padding: 7px 8px;
        }

        .cg-health-name {
            font-size: 0.71rem;
            font-weight: 600;
            color: #E2E8F0;
            margin-bottom: 4px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .cg-health-detail {
            font-size: 0.67rem;
            color: var(--cg-muted);
            margin-top: 4px;
            line-height: 1.25;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }

        .cg-footer-note {
            border-top: 1px solid var(--cg-border);
            padding-top: 10px;
            margin-top: 14px;
            font-size: 0.74rem;
            color: var(--cg-muted);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 8px;
        }

        div[data-testid="stMetric"] {
            background: var(--cg-surface);
            border: 1px solid var(--cg-border);
            border-radius: 8px;
            padding: 10px 12px;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid var(--cg-border);
        }

        .stTabs [data-baseweb="tab"] {
            background: var(--cg-sidebar);
            border: 1px solid var(--cg-border);
            border-radius: 6px 6px 0 0;
            padding: 6px 12px;
            color: var(--cg-muted);
            font-size: 0.82rem;
        }

        .stTabs [aria-selected="true"] {
            background: var(--cg-elevated) !important;
            border-color: var(--cg-cyan) !important;
            color: #F8FAFC !important;
        }

        .cg-table-wrap {
            background: var(--cg-sidebar);
            border: 1px solid var(--cg-border);
            border-radius: 8px;
            overflow: auto;
            max-height: 340px;
            margin-bottom: 8px;
        }

        .cg-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.75rem;
        }

        .cg-table thead th {
            position: sticky;
            top: 0;
            background: var(--cg-surface);
            color: var(--cg-muted);
            font-size: 0.68rem;
            font-weight: 700;
            text-align: left;
            padding: 7px 8px;
            border-bottom: 1px solid var(--cg-border);
            white-space: nowrap;
        }

        .cg-table tbody td {
            padding: 6px 8px;
            border-bottom: 1px solid rgba(36, 51, 73, 0.55);
            color: #E2E8F0;
            vertical-align: middle;
            white-space: nowrap;
        }

        .cg-table tbody tr:hover {
            background: var(--cg-elevated);
        }
        </style>
        """
    )


def render_badge(label: str, tone: str = "slate", icon: str = "") -> str:
    bg, fg, border = _TONE_STYLES.get(tone, _TONE_STYLES["slate"])
    icon_html = f"<span>{html.escape(icon)}</span>" if icon else ""
    return (
        f'<span class="cg-badge" style="background:{bg};color:{fg};border:1px solid {border};">'
        f"{icon_html}<span>{html.escape(label)}</span></span>"
    )


def render_kpi_card(
    title: str,
    value: str,
    subtitle: str,
    *,
    accent: str = "cyan",
    icon: str = "",
    badge_label: str | None = None,
    badge_tone: str = "slate",
) -> str:
    accent_color = PALETTE.get(accent, PALETTE["cyan"])
    badge_html = render_badge(badge_label, tone=badge_tone) if badge_label else ""
    icon_html = f'<span style="color:{accent_color};">{html.escape(icon)}</span>' if icon else ""
    return (
        f'<div class="cg-kpi" style="border-top:2px solid {accent_color};">'
        f'<div class="cg-kpi-top"><span class="cg-kpi-label">{icon_html}{html.escape(title)}</span>{badge_html}</div>'
        f'<div class="cg-kpi-value">{html.escape(value)}</div>'
        f'<div class="cg-kpi-sub" title="{html.escape(subtitle)}">{html.escape(subtitle)}</div>'
        f"</div>"
    )


def render_command_header(
    page_title: str,
    page_subtitle: str,
    *,
    demo_mode: bool,
    overall_status: str,
    last_updated_utc: str,
) -> None:
    mode_badge = (
        render_badge("Mode: Simulation", tone="amber", icon="⚠")
        if demo_mode
        else render_badge("Mode: Recorded Video", tone="blue", icon="◉")
    )
    status_badge = render_badge(
        f"System: {overall_status}",
        tone=status_tone(overall_status),
        icon=status_icon(overall_status),
    )
    time_badge = render_badge(f"UTC {last_updated_utc}", tone="slate")
    render_html(
        f"""
        <div class="cg-header">
          <div class="cg-header-left">
            <div class="cg-header-title">{html.escape(page_title)}</div>
            <div class="cg-header-sub">{html.escape(page_subtitle)}</div>
          </div>
          <div class="cg-header-right">
            {mode_badge}
            {status_badge}
            {time_badge}
          </div>
        </div>
        """
    )


def render_safety_footer() -> None:
    render_html(
        """
        <div class="cg-footer-note">
          <span><strong>Prototype Boundary:</strong> CROSSGUARD AI is an evaluation and demonstration prototype. No warning is not evidence of safety, and CROSSGUARD never issues a "SAFE TO CROSS" message.</span>
          <span class="cg-mono">M1–M8 Backend · SQLite Provenance Separation</span>
        </div>
        """
    )


def _format_cell(col: str, val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return '<span style="color:#64748B;">—</span>'
    col_l = col.lower()
    sval = str(val)
    if col_l in {"source", "provenance", "classification"}:
        tone = status_tone(sval)
        return render_badge(sval.upper(), tone=tone, icon=status_icon(sval))
    if col_l in {"conflict_stage", "stage", "status"}:
        tone = status_tone(sval)
        return render_badge(sval.upper(), tone=tone, icon=status_icon(sval))
    if col_l == "late_warning":
        if val is True or sval.lower() == "true":
            return render_badge("LATE (<5s)", tone="red", icon="⚠")
        if val is False or sval.lower() == "false":
            return render_badge("≥ 5s", tone="slate")
        return '<span style="color:#64748B;">—</span>'
    if isinstance(val, (int, float)) or col_l in {
        "id",
        "track_id",
        "object_id",
        "vehicle_track_id",
        "pedestrian_track_id",
        "timestamp_utc",
        "speed_mps",
        "eta_seconds",
        "numerator",
        "denominator",
        "value",
    }:
        if isinstance(val, float):
            sval = f"{val:.3f}" if abs(val) < 1000 else f"{val:,.2f}"
        return f'<span class="cg-mono">{html.escape(sval)}</span>'
    return html.escape(sval)


def render_ops_table(
    data: pd.DataFrame | list[dict],
    columns: list[str] | None = None,
    *,
    max_rows: int = 200,
    empty_message: str = "No records available.",
) -> None:
    """Render a dark operations table without PyArrow dependencies."""
    rows = data.to_dict(orient="records") if isinstance(data, pd.DataFrame) else list(data)
    if not rows:
        st.caption(empty_message)
        return
    cols = columns or list(rows[0].keys())
    shown = rows[:max_rows]
    head_html = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body_rows = []
    for row in shown:
        cells = "".join(f"<td>{_format_cell(str(c), row.get(c))}</td>" for c in cols)
        body_rows.append(f"<tr>{cells}</tr>")
    render_html(
        f'<div class="cg-table-wrap"><table class="cg-table">'
        f"<thead><tr>{head_html}</tr></thead>"
        f'<tbody>{"".join(body_rows)}</tbody>'
        f"</table></div>"
    )
    if len(rows) > max_rows:
        st.caption(f"Showing first {max_rows} of {len(rows)} rows.")
