"""Event History — SQLite operational event log, filtering, inspection, and CSV export."""
from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from ui_theme import render_badge, render_html, render_ops_table
from ui_visuals import render_event_timeline_svg


def render_events(*, events: list[dict], db_error: str | None) -> None:
    if db_error:
        st.error(f"SQLite event database error: {db_error}. Events cannot be queried or exported.")
        return

    if not events:
        render_html(
            """
            <div class="cg-panel" style="padding:26px;text-align:center;">
              <div style="font-size:1.0rem;font-weight:700;color:#E2E8F0;margin-bottom:6px;">No Events Recorded Yet</div>
              <div style="font-size:0.84rem;color:#94A3B8;max-width:500px;margin:0 auto;line-height:1.45;">
                Step through the Demo Walkthrough (for example, Scenario 1 steps 1–3) to persist simulated
                Stage A / Stage B events to SQLite with <code>source='simulated'</code>.
              </div>
            </div>
            """
        )
        return

    df = pd.DataFrame(events)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    df["date_utc"] = df["timestamp_dt"].dt.date

    # --- Compact Filter Bar ---
    render_html('<div class="cg-sec-hdr"><span>Event Log Filters</span></div>')
    fc1, fc2, fc3, fc4, fc5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.2], gap="small")

    valid_dates = sorted(d for d in df["date_utc"].dropna().unique())
    date_opts = ["All dates"] + [str(d) for d in valid_dates]
    sel_date = fc1.selectbox("UTC Date", date_opts, key="ev_date")

    type_opts = ["All"] + sorted(df["event_type"].dropna().unique().tolist())
    sel_type = fc2.selectbox("Event Type", type_opts, key="ev_type")

    stage_opts = ["All"] + sorted(df["conflict_stage"].dropna().unique().tolist())
    sel_stage = fc3.selectbox("Severity / Stage", stage_opts, key="ev_stage")

    sel_prov = fc4.selectbox("Provenance", ["All", "Real (observed)", "Simulated only"], key="ev_prov")
    search_id = fc5.text_input("Search ID / Reference", placeholder="e.g. 202, 101, scenario", key="ev_search").strip()

    filtered = df.copy()
    if sel_date != "All dates":
        filtered = filtered[filtered["date_utc"].astype(str) == sel_date]
    if sel_type != "All":
        filtered = filtered[filtered["event_type"] == sel_type]
    if sel_stage != "All":
        filtered = filtered[filtered["conflict_stage"] == sel_stage]
    if sel_prov == "Real (observed)":
        filtered = filtered[filtered["source"] == "observed"]
    elif sel_prov == "Simulated only":
        filtered = filtered[filtered["source"] == "simulated"]
    if search_id:
        mask = (
            filtered["vehicle_track_id"].astype(str).str.contains(search_id, na=False)
            | filtered["pedestrian_track_id"].astype(str).str.contains(search_id, na=False)
            | filtered["video_reference"].astype(str).str.contains(search_id, case=False, na=False)
        )
        filtered = filtered[mask]

    # Compact summary + export row
    bar_l, bar_r = st.columns([3.2, 1.0])
    obs_n = int((filtered["source"] == "observed").sum())
    sim_n = int((filtered["source"] == "simulated").sum())
    late_n = int(filtered["late_warning"].fillna(False).astype(bool).sum())
    with bar_l:
        render_html(
            f'<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding-top:4px;">'
            f'{render_badge(f"Matching: {len(filtered)}", tone="cyan")}'
            f'{render_badge(f"Observed: {obs_n}", tone="green")}'
            f'{render_badge(f"Simulated: {sim_n}", tone="amber")}'
            f'{render_badge(f"Late (<5s): {late_n}", tone="red" if late_n else "slate")}'
            f'</div>'
        )
    if not filtered.empty:
        export_df = filtered.drop(columns=["timestamp_dt", "date_utc"], errors="ignore")
        bar_r.download_button(
            "⬇ Export Filtered CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="crossguard_events_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if not filtered.empty:
        render_html(render_event_timeline_svg(filtered.to_dict(orient="records")))

    display_cols = [
        "id",
        "timestamp_utc",
        "event_type",
        "conflict_stage",
        "vehicle_track_id",
        "pedestrian_track_id",
        "speed_mps",
        "eta_seconds",
        "late_warning",
        "source",
    ]
    available_cols = [c for c in display_cols if c in filtered.columns]
    render_ops_table(filtered, columns=available_cols)
    st.caption("Simulated rows carry source='simulated' and remain strictly separated from observed road events.")

    # Individual Event Inspector
    if not filtered.empty:
        render_html('<div class="cg-sec-hdr" style="margin-top:8px;"><span>Individual Event Inspector</span></div>')
        event_ids = filtered["id"].tolist()
        sel_id = st.selectbox("Select Event ID to Inspect", event_ids, key="ev_inspect_id")
        record = filtered[filtered["id"] == sel_id].iloc[0].to_dict()
        is_sim = record.get("source") == "simulated"
        prov_badge = render_badge("SIMULATED EVENT" if is_sim else "OBSERVED EVENT", tone="amber" if is_sim else "green", icon="⚠" if is_sim else "✓")
        stage_str = str(record.get("conflict_stage") or "N/A")
        stage_badge = render_badge(stage_str, tone="red" if stage_str == "STAGE_B" else ("amber" if stage_str == "STAGE_A" else "slate"))

        render_html(f'<div style="display:flex;gap:6px;margin-bottom:8px;">{prov_badge}{stage_badge}</div>')
        ic1, ic2 = st.columns(2, gap="medium")
        with ic1:
            render_html(
                f"""
                <div class="cg-panel">
                  <div class="cg-sec-hdr"><span>Event Payload (#{html.escape(str(record.get('id')))})</span></div>
                  <div style="font-size:0.81rem;color:#CBD5E1;line-height:1.6;">
                    <strong>Timestamp (UTC):</strong> <span class="cg-mono">{html.escape(str(record.get('timestamp_utc')))}</span><br>
                    <strong>Event Type:</strong> <span class="cg-mono">{html.escape(str(record.get('event_type')))}</span><br>
                    <strong>Vehicle ID / Class:</strong> <span class="cg-mono">{html.escape(str(record.get('vehicle_track_id')))} / {html.escape(str(record.get('vehicle_category')))}</span><br>
                    <strong>Pedestrian ID:</strong> <span class="cg-mono">{html.escape(str(record.get('pedestrian_track_id')))}</span><br>
                    <strong>Speed (m/s):</strong> <span class="cg-mono">{html.escape(str(record.get('speed_mps')))}</span> &nbsp;|&nbsp;
                    <strong>ETA (s):</strong> <span class="cg-mono">{html.escape(str(record.get('eta_seconds')))}</span><br>
                    <strong>Late Warning:</strong> <span class="cg-mono">{html.escape(str(record.get('late_warning')))}</span>
                  </div>
                </div>
                """
            )
        with ic2:
            render_html(
                f"""
                <div class="cg-panel">
                  <div class="cg-sec-hdr"><span>Provenance & Configuration</span></div>
                  <div style="font-size:0.81rem;color:#CBD5E1;line-height:1.6;">
                    <strong>Source Provenance:</strong> <span class="cg-mono">{html.escape(str(record.get('source')))}</span><br>
                    <strong>Calibration Provenance:</strong> <span class="cg-mono">{html.escape(str(record.get('calibration_provenance')))}</span><br>
                    <strong>Config Version:</strong> <span class="cg-mono">{html.escape(str(record.get('configuration_version')))}</span><br>
                    <strong>Video / Scenario Ref:</strong> <span class="cg-mono">{html.escape(str(record.get('video_reference')))}</span>
                  </div>
                </div>
                """
            )
            st.json({"quality": record.get("quality")})
