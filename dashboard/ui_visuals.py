"""Tactical SVG scene/conflict visualizers and responsive dark SVG charts."""
from __future__ import annotations

import html
import pandas as pd

from crossguard.conflict_engine.engine import ConflictStage
from crossguard.demo import DemoFrame
from crossguard.evaluation.metrics import EvaluationReport


def _svg_card(svg_inner: str, view_w: int, view_h: int) -> str:
    return (
        '<div style="background:#111C2B;border:1px solid #243349;border-radius:8px;padding:8px 10px;margin-bottom:6px;">'
        f'<svg viewBox="0 0 {view_w} {view_h}" width="100%" preserveAspectRatio="xMidYMid meet" style="display:block;">{svg_inner}</svg>'
        '</div>'
    )


def render_demo_scene_svg(frame: DemoFrame) -> str:
    """Render an overhead tactical SVG crossing scene driven strictly by DemoFrame backend state."""
    stage = frame.decision.stage
    health_set = set(frame.health)
    camera_or_model_down = bool({"CAMERA FAILURE", "MODEL FAILURE"} & health_set)
    track_lost = "TRACKING DEGRADED" in health_set
    cal_missing = "CALIBRATION REQUIRED" in health_set or frame.calibration_status == "MISSING"

    dist_m = (
        frame.arrival_estimate.distance_to_crossing_m
        if getattr(frame.arrival_estimate, "available", False)
        and frame.arrival_estimate.distance_to_crossing_m is not None
        else None
    )
    if dist_m is not None:
        clamped_d = max(0.0, min(180.0, float(dist_m)))
        veh_x = 270 + (clamped_d / 180.0) * 465
    elif frame.vehicle_state == "moving away":
        veh_x = 640
    else:
        veh_x = 505

    ped_state = frame.pedestrian_state
    if ped_state == "WAITING":
        ped_x, ped_y, ped_color = 210, 232, "#F5B942"
    elif ped_state == "CROSSING":
        ped_x, ped_y, ped_color = 210, 146, "#F04452" if stage is ConflictStage.STAGE_B else "#18D5E8"
    elif ped_state == "CLEARED":
        ped_x, ped_y, ped_color = 210, 52, "#22C58B"
    else:
        ped_x, ped_y, ped_color = 210, 236, "#94A3B8"

    if stage is ConflictStage.STAGE_B:
        zone_stroke, zone_fill = "#F04452", "rgba(240,68,82,0.18)"
        banner_text = "STAGE B · DANGER — POTENTIAL CONFLICT"
        banner_color = "#F87171"
    elif stage is ConflictStage.STAGE_A:
        zone_stroke, zone_fill = "#F5B942", "rgba(245,185,66,0.16)"
        banner_text = "STAGE A · WAIT — VEHICLE APPROACHING"
        banner_color = "#F5B942"
    elif stage is ConflictStage.UNEVALUABLE:
        zone_stroke, zone_fill = "#64748B", "rgba(100,116,139,0.10)"
        banner_text = f"UNEVALUABLE · {frame.decision.reason or 'PREREQUISITES MISSING'}"
        banner_color = "#94A3B8"
    else:
        zone_stroke, zone_fill = "#4285F4", "rgba(66,133,244,0.10)"
        banner_text = "MONITORING · NO QUALIFYING CONFLICT"
        banner_color = "#7BAEF9"

    speed_txt = f"{frame.speed_kmh:.1f} km/h" if frame.speed_kmh is not None else "UNKNOWN"
    eta_txt = f"ETA {frame.eta_seconds:.1f}s" if frame.eta_seconds is not None else "ETA N/A"
    dist_txt = f"{dist_m:.0f}m" if dist_m is not None else "DIST N/A"

    if camera_or_model_down:
        vehicle_svg = (
            '<rect x="440" y="108" width="160" height="44" rx="6" fill="rgba(240,68,82,0.15)" '
            'stroke="#F04452" stroke-dasharray="5 4" stroke-width="1.5"/>'
            '<text x="520" y="134" text-anchor="middle" fill="#F87171" font-size="11" font-family="JetBrains Mono, monospace">NO DETECTIONS</text>'
        )
    elif track_lost:
        vehicle_svg = (
            f'<rect x="{veh_x - 38:.0f}" y="108" width="80" height="42" rx="6" fill="rgba(245,185,66,0.10)" '
            'stroke="#F5B942" stroke-dasharray="4 4" stroke-width="1.5"/>'
            f'<text x="{veh_x + 2:.0f}" y="133" text-anchor="middle" fill="#F5B942" font-size="10" font-family="JetBrains Mono, monospace">ID 202 LOST</text>'
        )
    else:
        arrow_line = (
            f'<line x1="{veh_x - 42:.0f}" y1="129" x2="{veh_x - 86:.0f}" y2="129" stroke="#18D5E8" stroke-width="2" stroke-dasharray="4 3"/>'
            f'<polygon points="{veh_x - 92:.0f},129 {veh_x - 82:.0f},124 {veh_x - 82:.0f},134" fill="#18D5E8"/>'
            if frame.vehicle_state == "approaching"
            else f'<line x1="{veh_x + 42:.0f}" y1="129" x2="{veh_x + 86:.0f}" y2="129" stroke="#64748B" stroke-width="2" stroke-dasharray="4 3"/>'
            f'<polygon points="{veh_x + 92:.0f},129 {veh_x + 82:.0f},124 {veh_x + 82:.0f},134" fill="#64748B"/>'
        )
        v_color = "#F04452" if stage is ConflictStage.STAGE_B else ("#F5B942" if stage is ConflictStage.STAGE_A else "#4285F4")
        vehicle_svg = (
            f"{arrow_line}"
            f'<g><title>Vehicle V202 · {html.escape(speed_txt)} · {html.escape(eta_txt)}</title>'
            f'<rect x="{veh_x - 38:.0f}" y="109" width="76" height="40" rx="6" fill="#162337" stroke="{v_color}" stroke-width="2"/>'
            f'<rect x="{veh_x - 24:.0f}" y="115" width="18" height="28" rx="3" fill="rgba(24,213,232,0.22)"/>'
            f'<text x="{veh_x + 8:.0f}" y="133" text-anchor="middle" fill="#F1F5F9" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">V202</text>'
            f'<rect x="{veh_x - 66:.0f}" y="68" width="132" height="32" rx="5" fill="#080D16" stroke="{v_color}" stroke-opacity="0.8" stroke-width="1"/>'
            f'<text x="{veh_x:.0f}" y="82" text-anchor="middle" fill="#F1F5F9" font-size="10" font-weight="600" font-family="JetBrains Mono, monospace">{html.escape(speed_txt)}</text>'
            f'<text x="{veh_x:.0f}" y="94" text-anchor="middle" fill="#18D5E8" font-size="9.5" font-family="JetBrains Mono, monospace">{html.escape(eta_txt)} · {html.escape(dist_txt)}</text></g>'
        )

    if (ped_state == "UNKNOWN" and frame.scenario == "no_pedestrian") or camera_or_model_down:
        ped_svg = (
            '<circle cx="210" cy="238" r="14" fill="rgba(100,116,139,0.12)" stroke="#64748B" stroke-dasharray="3 3" stroke-width="1.5"/>'
            '<text x="210" y="242" text-anchor="middle" fill="#94A3B8" font-size="10" font-family="JetBrains Mono, monospace">NO PED</text>'
        )
    else:
        ped_svg = (
            f'<g><title>Pedestrian P101 · State: {html.escape(ped_state)}</title>'
            f'<circle cx="{ped_x}" cy="{ped_y}" r="16" fill="{ped_color}" fill-opacity="0.18" stroke="{ped_color}" stroke-width="2"/>'
            f'<circle cx="{ped_x}" cy="{ped_y}" r="6.5" fill="{ped_color}"/>'
            f'<rect x="{ped_x + 22}" y="{ped_y - 14}" width="128" height="28" rx="5" fill="#080D16" stroke="{ped_color}" stroke-width="1"/>'
            f'<text x="{ped_x + 86}" y="{ped_y - 2}" text-anchor="middle" fill="#F1F5F9" font-size="10" font-weight="600" font-family="JetBrains Mono, monospace">P101 · {html.escape(ped_state)}</text>'
            f'<text x="{ped_x + 86}" y="{ped_y + 9}" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="JetBrains Mono, monospace">SIMULATED TRACK</text></g>'
        )

    cal_overlay = (
        '<rect x="16" y="34" width="190" height="21" rx="4" fill="rgba(245,185,66,0.16)" stroke="#F5B942" stroke-width="1"/>'
        '<text x="111" y="48" text-anchor="middle" fill="#F5B942" font-size="9.5" font-weight="600" font-family="JetBrains Mono, monospace">CALIBRATION MISSING</text>'
        if cal_missing
        else '<text x="16" y="47" fill="#64748B" font-size="9.5" font-family="JetBrains Mono, monospace">SIMULATED GROUND PLANE (m) · NON-SITE</text>'
    )

    return (
        '<svg viewBox="0 0 820 315" width="100%" preserveAspectRatio="xMidYMid meet" style="display:block;border-radius:6px;background:#080D16;">'
        '<defs><pattern id="cg-grid" width="40" height="40" patternUnits="userSpaceOnUse">'
        '<path d="M 40 0 L 0 0 0 40" fill="none" stroke="#131F33" stroke-width="1"/></pattern></defs>'
        '<rect width="820" height="315" fill="url(#cg-grid)"/>'
        '<rect x="0" y="0" width="820" height="28" fill="#0B1421"/>'
        f'<text x="16" y="18" fill="{banner_color}" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">{html.escape(banner_text)}</text>'
        '<text x="804" y="18" text-anchor="end" fill="#F5B942" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace">SIMULATED SCENE · NOT LIVE CAMERA</text>'
        f'{cal_overlay}'
        '<rect x="20" y="84" width="780" height="120" rx="5" fill="#111C2B" stroke="#243349" stroke-width="1.5"/>'
        '<line x1="20" y1="144" x2="800" y2="144" stroke="#334155" stroke-width="2" stroke-dasharray="18 14"/>'
        f'<rect x="170" y="84" width="80" height="120" fill="{zone_fill}" stroke="{zone_stroke}" stroke-width="1.8"/>'
        '<rect x="180" y="92" width="60" height="11" rx="2" fill="rgba(226,232,240,0.22)"/>'
        '<rect x="180" y="111" width="60" height="11" rx="2" fill="rgba(226,232,240,0.22)"/>'
        '<rect x="180" y="130" width="60" height="11" rx="2" fill="rgba(226,232,240,0.22)"/>'
        '<rect x="180" y="149" width="60" height="11" rx="2" fill="rgba(226,232,240,0.22)"/>'
        '<rect x="180" y="168" width="60" height="11" rx="2" fill="rgba(226,232,240,0.22)"/>'
        '<rect x="180" y="187" width="60" height="10" rx="2" fill="rgba(226,232,240,0.22)"/>'
        '<text x="210" y="75" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="JetBrains Mono, monospace">CROSSING ZONE</text>'
        '<rect x="165" y="214" width="90" height="48" rx="5" fill="rgba(245,185,66,0.08)" stroke="#F5B942" stroke-opacity="0.5" stroke-dasharray="4 3"/>'
        '<text x="210" y="282" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="JetBrains Mono, monospace">WAITING ZONE</text>'
        '<text x="270" y="224" fill="#64748B" font-size="9" font-family="JetBrains Mono, monospace">0m</text>'
        '<text x="425" y="224" fill="#64748B" font-size="9" font-family="JetBrains Mono, monospace">60m</text>'
        '<text x="580" y="224" fill="#64748B" font-size="9" font-family="JetBrains Mono, monospace">120m</text>'
        '<text x="735" y="224" fill="#64748B" font-size="9" font-family="JetBrains Mono, monospace">180m</text>'
        f'{vehicle_svg}{ped_svg}'
        '</svg>'
    )


def render_conflict_pair_svg(frame: DemoFrame) -> str:
    """Render temporal margin comparison bar for ETA vs Clearance + Safety Margin."""
    eta = frame.eta_seconds
    clearance = frame.clearance_seconds
    margin = 1.0
    max_scale = 20.0

    if eta is None:
        return (
            '<div class="cg-panel" style="border-left:4px solid #64748B;">'
            '<div class="cg-sec-hdr"><span>Temporal Margin Visualizer</span><span class="cg-mono" style="color:#94A3B8;">UNEVALUABLE</span></div>'
            '<div style="color:#94A3B8;font-size:0.84rem;">Vehicle ETA or prerequisite telemetry is unavailable — temporal conflict margin cannot be plotted.</div>'
            '</div>'
        )

    eta_pct = max(2.0, min(98.0, (eta / max_scale) * 100.0))
    prev_pct = min(98.0, (12.0 / max_scale) * 100.0)
    late_pct = min(98.0, (5.0 / max_scale) * 100.0)

    if clearance is not None:
        total_req = clearance + margin
        req_pct = max(2.0, min(98.0, (total_req / max_scale) * 100.0))
        clr_color = "#F04452" if eta <= total_req else "#18D5E8"
        clr_block = (
            f'<rect x="20" y="68" width="{req_pct * 7.4:.1f}" height="16" rx="4" fill="{clr_color}" fill-opacity="0.8"/>'
            f'<text x="20" y="62" fill="#CBD5E1" font-size="10.5" font-family="JetBrains Mono, monospace">Clearance ({clearance:.2f}s) + Margin ({margin:.1f}s) = {total_req:.2f}s</text>'
        )
    else:
        clr_block = (
            '<rect x="20" y="68" width="180" height="16" rx="4" fill="rgba(100,116,139,0.22)" stroke="#64748B" stroke-dasharray="4 3"/>'
            '<text x="20" y="62" fill="#94A3B8" font-size="10.5" font-family="JetBrains Mono, monospace">Pedestrian Clearance: N/A (not in crossing or unavailable)</text>'
        )

    eta_color = "#F04452" if eta < 5.0 else ("#F5B942" if eta <= 12.0 else "#4285F4")
    inner = (
        f'<text x="20" y="18" fill="#CBD5E1" font-size="10.5" font-family="JetBrains Mono, monospace">Vehicle V202 ETA = {eta:.2f}s (0–20s scale)</text>'
        '<rect x="20" y="25" width="740" height="16" rx="4" fill="#162337"/>'
        f'<rect x="20" y="25" width="{eta_pct * 7.4:.1f}" height="16" rx="4" fill="{eta_color}"/>'
        f'{clr_block}'
        f'<line x1="{20 + late_pct * 7.4:.1f}" y1="20" x2="{20 + late_pct * 7.4:.1f}" y2="96" stroke="#F04452" stroke-dasharray="3 3" stroke-width="1.3"/>'
        f'<text x="{20 + late_pct * 7.4:.1f}" y="112" text-anchor="middle" fill="#F87171" font-size="9.5" font-family="JetBrains Mono, monospace">5.0s Late Threshold</text>'
        f'<line x1="{20 + prev_pct * 7.4:.1f}" y1="20" x2="{20 + prev_pct * 7.4:.1f}" y2="96" stroke="#F5B942" stroke-dasharray="3 3" stroke-width="1.3"/>'
        f'<text x="{20 + prev_pct * 7.4:.1f}" y="112" text-anchor="middle" fill="#F5B942" font-size="9.5" font-family="JetBrains Mono, monospace">12.0s Preventive Window</text>'
    )
    return _svg_card(inner, 780, 126)


def render_detection_activity_svg(detections_df: pd.DataFrame) -> str:
    grouped = (
        detections_df.groupby("frame_number", as_index=False)
        .agg(detections=("track_id", "count"), unique_tracks=("track_id", "nunique"))
        .sort_values("frame_number")
    )
    if grouped.empty:
        return ""
    if len(grouped) > 120:
        idx = [int(i * (len(grouped) - 1) / 119) for i in range(120)]
        grouped = grouped.iloc[idx]

    w, h = 640, 195
    pad_l, pad_r, pad_t, pad_b = 42, 18, 28, 28
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    min_f, max_f = float(grouped["frame_number"].min()), float(grouped["frame_number"].max())
    max_y = max(1.0, float(grouped["detections"].max()))
    f_span = max(1.0, max_f - min_f)

    det_pts, trk_pts, dots = [], [], []
    for _, row in grouped.iterrows():
        x = pad_l + ((float(row["frame_number"]) - min_f) / f_span) * pw
        y_det = pad_t + ph - (float(row["detections"]) / max_y) * ph
        y_trk = pad_t + ph - (float(row["unique_tracks"]) / max_y) * ph
        det_pts.append(f"{x:.1f},{y_det:.1f}")
        trk_pts.append(f"{x:.1f},{y_trk:.1f}")
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y_det:.1f}" r="2.6" fill="#18D5E8">'
            f'<title>Frame {int(row["frame_number"])}: {int(row["detections"])} detections, {int(row["unique_tracks"])} tracks</title></circle>'
        )

    grid = []
    for frac in (0.0, 0.5, 1.0):
        gy = pad_t + ph - frac * ph
        val = int(round(frac * max_y))
        grid.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#243349" stroke-width="1"/>')
        grid.append(f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#94A3B8" font-size="9.5" font-family="JetBrains Mono, monospace">{val}</text>')

    inner = (
        f'<text x="{pad_l}" y="15" fill="#F1F5F9" font-size="10.5" font-weight="600">Per-Frame Detections &amp; Unique Tracks</text>'
        '<circle cx="430" cy="11" r="4" fill="#18D5E8"/><text x="438" y="15" fill="#94A3B8" font-size="9.5">Detections</text>'
        '<circle cx="520" cy="11" r="4" fill="#4285F4"/><text x="528" y="15" fill="#94A3B8" font-size="9.5">Unique Tracks</text>'
        + "".join(grid)
        + f'<polyline fill="none" stroke="#4285F4" stroke-width="2" points="{" ".join(trk_pts)}"/>'
        + f'<polyline fill="none" stroke="#18D5E8" stroke-width="2.2" points="{" ".join(det_pts)}"/>'
        + "".join(dots)
        + f'<text x="{pad_l}" y="{h - 7}" fill="#64748B" font-size="9.5" font-family="JetBrains Mono, monospace">Frame {int(min_f)}</text>'
        + f'<text x="{w - pad_r}" y="{h - 7}" text-anchor="end" fill="#64748B" font-size="9.5" font-family="JetBrains Mono, monospace">Frame {int(max_f)}</text>'
    )
    return _svg_card(inner, w, h)


def render_vehicle_classification_svg(counts_by_class: dict[str, int]) -> str:
    items = sorted(counts_by_class.items(), key=lambda kv: kv[1], reverse=True)
    if not items:
        return ""
    colors = {"person": "#18D5E8", "car": "#4285F4", "motorcycle": "#F5B942", "bus": "#22C58B", "truck": "#8B5CF6"}
    w, h = 640, max(145, 34 + len(items) * 30)
    max_v = max(1, max(int(v) for _, v in items))
    bar_x, bar_max_w = 120, 440
    parts = ['<text x="14" y="18" fill="#F1F5F9" font-size="10.5" font-weight="600">Road-User Class Distribution</text>']
    for idx, (cls_name, count) in enumerate(items):
        y = 32 + idx * 30
        bw = (int(count) / max_v) * bar_max_w if max_v > 0 else 0
        col = colors.get(cls_name, "#4285F4")
        parts.append(
            f'<g><title>{html.escape(cls_name)}: {int(count):,}</title>'
            f'<text x="{bar_x - 10}" y="{y + 14}" text-anchor="end" fill="#CBD5E1" font-size="10.5" font-family="JetBrains Mono, monospace">{html.escape(cls_name)}</text>'
            f'<rect x="{bar_x}" y="{y + 3}" width="{bar_max_w}" height="14" rx="3" fill="#0B1421"/>'
            f'<rect x="{bar_x}" y="{y + 3}" width="{max(2.0, bw):.1f}" height="14" rx="3" fill="{col}"/>'
            f'<text x="{bar_x + bar_max_w + 10}" y="{y + 14}" fill="#F1F5F9" font-size="10.5" font-weight="600" font-family="JetBrains Mono, monospace">{int(count):,}</text></g>'
        )
    return _svg_card("".join(parts), w, h)


def render_demo_timeline_svg(frames: list[DemoFrame]) -> str:
    w, h = 640, 190
    pad_l, pad_r, pad_t, pad_b = 44, 24, 28, 28
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    vals = [v for f in frames for v in (f.eta_seconds, f.clearance_seconds) if v is not None]
    if not vals:
        return ""
    max_y = max(14.0, max(vals) * 1.15)
    n = max(1, len(frames) - 1)

    def _xy(idx: int, val: float) -> tuple[float, float]:
        x = pad_l + (idx / n) * pw if len(frames) > 1 else pad_l + pw * 0.5
        y = pad_t + ph - (val / max_y) * ph
        return x, y

    grid = []
    for tick in (0, 5, 10, 15, 20):
        if tick > max_y:
            continue
        gy = pad_t + ph - (tick / max_y) * ph
        stroke = "#F04452" if tick == 5 else ("#F5B942" if tick == 12 else "#243349")
        dash = 'stroke-dasharray="4 3"' if tick in (5, 12) else ""
        grid.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="{stroke}" stroke-opacity="0.7" {dash}/>')
        grid.append(f'<text x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end" fill="#94A3B8" font-size="9.5" font-family="JetBrains Mono, monospace">{tick}s</text>')

    eta_pts, clr_pts, markers = [], [], []
    for i, f in enumerate(frames):
        sx, _ = _xy(i, 0)
        markers.append(f'<text x="{sx:.1f}" y="{h - 8}" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="JetBrains Mono, monospace">Step {f.step}</text>')
        if f.eta_seconds is not None:
            ex, ey = _xy(i, f.eta_seconds)
            eta_pts.append(f"{ex:.1f},{ey:.1f}")
            markers.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4.5" fill="#F5B942"><title>Step {f.step} ETA: {f.eta_seconds:.2f}s ({f.decision.stage.value})</title></circle>')
        if f.clearance_seconds is not None:
            cx, cy = _xy(i, f.clearance_seconds)
            clr_pts.append(f"{cx:.1f},{cy:.1f}")
            markers.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#18D5E8"><title>Step {f.step} Clearance: {f.clearance_seconds:.2f}s</title></circle>')

    inner = (
        f'<text x="{pad_l}" y="15" fill="#F1F5F9" font-size="10.5" font-weight="600">Simulated Scenario Telemetry (ETA vs Clearance)</text>'
        '<circle cx="430" cy="11" r="4" fill="#F5B942"/><text x="438" y="15" fill="#94A3B8" font-size="9.5">ETA (s)</text>'
        '<circle cx="505" cy="11" r="4" fill="#18D5E8"/><text x="513" y="15" fill="#94A3B8" font-size="9.5">Clearance (s)</text>'
        + "".join(grid)
        + (f'<polyline fill="none" stroke="#F5B942" stroke-width="2.2" points="{" ".join(eta_pts)}"/>' if len(eta_pts) > 1 else "")
        + (f'<polyline fill="none" stroke="#18D5E8" stroke-width="2.2" points="{" ".join(clr_pts)}"/>' if len(clr_pts) > 1 else "")
        + "".join(markers)
    )
    return _svg_card(inner, w, h)


def render_track_continuity_svg(tracks_df: pd.DataFrame) -> str:
    top = tracks_df.sort_values("observations", ascending=False).head(15)
    if top.empty:
        return ""
    w, h = 640, 230
    pad_l, pad_r, pad_t, pad_b = 42, 16, 30, 34
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_y = max(1, int((top["observations"] + top["missed_frames"]).max()))
    bw = max(12.0, min(28.0, (pw / max(1, len(top))) * 0.65))
    step = pw / max(1, len(top))
    bars = []
    for i, (_, row) in enumerate(top.iterrows()):
        obs = int(row["observations"])
        mis = int(row["missed_frames"])
        x = pad_l + i * step + (step - bw) / 2
        oh = (obs / max_y) * ph
        mh = (mis / max_y) * ph
        y_obs = pad_t + ph - oh
        y_mis = y_obs - mh
        tid = int(row["track_id"])
        bars.append(
            f'<g><title>Track ID {tid}: {obs} obs, {mis} missed ({row["direction"]})</title>'
            f'<rect x="{x:.1f}" y="{y_obs:.1f}" width="{bw:.1f}" height="{oh:.1f}" rx="2" fill="#18D5E8"/>'
            f'<rect x="{x:.1f}" y="{y_mis:.1f}" width="{bw:.1f}" height="{mh:.1f}" rx="2" fill="#F04452"/>'
            f'<text x="{x + bw / 2:.1f}" y="{h - 12}" text-anchor="middle" fill="#94A3B8" font-size="9" font-family="JetBrains Mono, monospace">{tid}</text></g>'
        )
    inner = (
        f'<text x="{pad_l}" y="16" fill="#F1F5F9" font-size="10.5" font-weight="600">Top Tracks: Observations vs Missed Frames</text>'
        '<rect x="430" y="8" width="8" height="8" fill="#18D5E8"/><text x="442" y="16" fill="#94A3B8" font-size="9.5">Observations</text>'
        '<rect x="530" y="8" width="8" height="8" fill="#F04452"/><text x="542" y="16" fill="#94A3B8" font-size="9.5">Missed</text>'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#243349"/>'
        + "".join(bars)
    )
    return _svg_card(inner, w, h)


def render_track_trajectory_svg(detections_df: pd.DataFrame, track_id: int) -> str:
    sub = detections_df[detections_df["track_id"] == track_id].sort_values("frame_number")
    if sub.empty:
        return ""
    w, h = 640, 260
    pad = 36
    pw, ph = w - 2 * pad, h - 2 * pad
    min_x, max_x = float(sub["center_x"].min()), float(sub["center_x"].max())
    min_y, max_y = float(sub["center_y"].min()), float(sub["center_y"].max())
    span_x = max(10.0, max_x - min_x)
    span_y = max(10.0, max_y - min_y)

    pts, dots = [], []
    n = len(sub)
    for idx, (_, row) in enumerate(sub.iterrows()):
        px = pad + ((float(row["center_x"]) - min_x) / span_x) * pw
        py = pad + ((float(row["center_y"]) - min_y) / span_y) * ph
        pts.append(f"{px:.1f},{py:.1f}")
        col = "#22C58B" if idx == 0 else ("#F04452" if idx == n - 1 else "#18D5E8")
        r = "4.5" if idx in (0, n - 1) else "2.5"
        dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}"><title>Frame {int(row["frame_number"])}: ({row["center_x"]:.1f}, {row["center_y"]:.1f})</title></circle>')

    inner = (
        f'<text x="{pad}" y="18" fill="#F1F5F9" font-size="10.5" font-weight="600">Track #{track_id} Image-Plane Trajectory (px)</text>'
        '<circle cx="445" cy="14" r="4" fill="#22C58B"/><text x="453" y="18" fill="#94A3B8" font-size="9.5">Start</text>'
        '<circle cx="510" cy="14" r="4" fill="#F04452"/><text x="518" y="18" fill="#94A3B8" font-size="9.5">End</text>'
        f'<rect x="{pad}" y="{pad}" width="{pw}" height="{ph}" fill="#080D16" stroke="#243349" rx="6"/>'
        + f'<polyline fill="none" stroke="#4285F4" stroke-width="2" points="{" ".join(pts)}"/>'
        + "".join(dots)
    )
    return _svg_card(inner, w, h)


def render_event_timeline_svg(events: list[dict]) -> str:
    if not events:
        return ""
    w, h = 760, 165
    pad_l, pad_r, pad_t, pad_b = 145, 24, 28, 22
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ordered = sorted(events, key=lambda r: int(r.get("id", 0)))
    types = sorted({str(r.get("event_type", "unknown")) for r in ordered})
    n = max(1, len(ordered) - 1)

    rows_bg = []
    for idx, t in enumerate(types):
        y = pad_t + (idx + 0.5) * (ph / max(1, len(types)))
        rows_bg.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#243349"/>')
        rows_bg.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#CBD5E1" font-size="10" font-family="JetBrains Mono, monospace">{html.escape(t)}</text>')

    pts = []
    for i, ev in enumerate(ordered):
        x = pad_l + (i / n) * pw if len(ordered) > 1 else pad_l + pw * 0.5
        t_idx = types.index(str(ev.get("event_type", "unknown")))
        y = pad_t + (t_idx + 0.5) * (ph / max(1, len(types)))
        src = ev.get("source", "observed")
        stage = ev.get("conflict_stage", "")
        col = "#F04452" if stage == "STAGE_B" else ("#F5B942" if src == "simulated" else "#22C58B")
        pts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{col}" stroke="#080D16" stroke-width="1.2">'
            f'<title>#{ev.get("id")} · {ev.get("event_type")} ({stage}) · {src} · {ev.get("timestamp_utc")}</title></circle>'
        )

    inner = (
        '<text x="16" y="16" fill="#F1F5F9" font-size="10.5" font-weight="600">SQLite Event Sequence Timeline</text>'
        '<circle cx="470" cy="12" r="4" fill="#22C58B"/><text x="478" y="16" fill="#94A3B8" font-size="9.5">Observed</text>'
        '<circle cx="555" cy="12" r="4" fill="#F5B942"/><text x="563" y="16" fill="#94A3B8" font-size="9.5">Simulated (Stage A)</text>'
        '<circle cx="675" cy="12" r="4" fill="#F04452"/><text x="683" y="16" fill="#94A3B8" font-size="9.5">Stage B</text>'
        + "".join(rows_bg)
        + "".join(pts)
    )
    return _svg_card(inner, w, h)


def render_evaluation_metrics_svg(report: EvaluationReport) -> str | None:
    ratio_metrics = {
        "detection_recall",
        "tracking_continuity",
        "correct_warnings",
        "false_warnings",
        "warning_recall",
        "missed_annotated_conflicts",
        "late_warnings",
        "degraded_unavailable_decisions",
    }
    valid = [m for m in report.metrics if m.name in ratio_metrics and m.value is not None]
    if not valid:
        return None
    w, h = 720, max(150, 36 + len(valid) * 28)
    bar_x, bar_max_w = 220, 400
    parts = ['<text x="16" y="18" fill="#F1F5F9" font-size="10.5" font-weight="600">Available Evaluation Metrics (%)</text>']
    for idx, m in enumerate(valid):
        y = 32 + idx * 28
        pct = max(0.0, min(100.0, m.value * 100.0))
        bw = (pct / 100.0) * bar_max_w
        parts.append(
            f'<g><title>{m.name}: {pct:.1f}% ({m.numerator}/{m.denominator})</title>'
            f'<text x="{bar_x - 10}" y="{y + 14}" text-anchor="end" fill="#CBD5E1" font-size="10" font-family="JetBrains Mono, monospace">{html.escape(m.name)}</text>'
            f'<rect x="{bar_x}" y="{y + 2}" width="{bar_max_w}" height="14" rx="3" fill="#0B1421"/>'
            f'<rect x="{bar_x}" y="{y + 2}" width="{max(2.0, bw):.1f}" height="14" rx="3" fill="#18D5E8"/>'
            f'<text x="{bar_x + bar_max_w + 10}" y="{y + 14}" fill="#F1F5F9" font-size="10" font-family="JetBrains Mono, monospace">{pct:.1f}% ({m.numerator}/{m.denominator})</text></g>'
        )
    return _svg_card("".join(parts), w, h)


def render_distance_bin_recall_svg(distance_rows: list[dict]) -> str | None:
    valid = [r for r in distance_rows if r.get("recall") is not None]
    if not valid:
        return None
    w, h = 720, max(150, 36 + len(valid) * 28)
    bar_x, bar_max_w = 240, 370
    parts = ['<text x="16" y="18" fill="#F1F5F9" font-size="10.5" font-weight="600">Distance-Bin Recall (Separated by Provenance)</text>']
    for idx, r in enumerate(valid):
        y = 32 + idx * 28
        pct = max(0.0, min(100.0, float(r["recall"]) * 100.0))
        bw = (pct / 100.0) * bar_max_w
        src = r["distance_source"]
        col = "#22C58B" if src == "measured" else "#F5B942"
        label = f"{r['class_name']} · {int(r['bin_center_m'])}m [{src.upper()}]"
        parts.append(
            f'<g><title>{label}: {pct:.1f}% ({r["numerator_true_positives"]}/{r["denominator_annotated_visible_instances"]})</title>'
            f'<text x="{bar_x - 10}" y="{y + 14}" text-anchor="end" fill="#CBD5E1" font-size="10" font-family="JetBrains Mono, monospace">{html.escape(label)}</text>'
            f'<rect x="{bar_x}" y="{y + 2}" width="{bar_max_w}" height="14" rx="3" fill="#0B1421"/>'
            f'<rect x="{bar_x}" y="{y + 2}" width="{max(2.0, bw):.1f}" height="14" rx="3" fill="{col}"/>'
            f'<text x="{bar_x + bar_max_w + 10}" y="{y + 14}" fill="#F1F5F9" font-size="10" font-family="JetBrains Mono, monospace">{pct:.1f}% ({r["numerator_true_positives"]}/{r["denominator_annotated_visible_instances"]})</text></g>'
        )
    return _svg_card("".join(parts), w, h)
