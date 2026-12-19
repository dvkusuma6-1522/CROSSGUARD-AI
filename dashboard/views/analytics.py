"""Analytics — Provenance-aware M8 & M2 distance-bin evaluation."""
from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from crossguard.calibration.evaluation import (
    AnnotationDistanceSource,
    DetectionRecord,
    GroundTruthRecord,
    evaluate_detection_recall,
)
from crossguard.evaluation.metrics import evaluate_annotations
from ui_services import list_workspace_files, load_json_records
from ui_theme import render_badge, render_html, render_ops_table
from ui_visuals import render_distance_bin_recall_svg, render_evaluation_metrics_svg

_METRIC_EXPLANATIONS = {
    "detection_recall": ("Detection Recall", "Matched GT boxes / Total GT boxes (one-to-one class+frame IoU matching). Raw counts are never accuracy."),
    "tracking_continuity": ("Tracking Continuity", "Adjacent GT observation pairs retaining the same tracker ID / Eligible adjacent GT pairs."),
    "id_switches": ("ID Switches", "Adjacent matched GT pairs where tracker ID changed / Eligible adjacent GT pairs."),
    "fragmentation": ("Fragmentation", "Extra tracker segments beyond 1 per GT track / Annotated GT tracks."),
    "speed_estimation_error_mps": ("Speed Error (m/s)", "Mean |predicted_speed - gt_speed| across matched speed-labelled objects."),
    "eta_error_seconds": ("ETA Error (s)", "Mean |predicted_eta - gt_eta| across matched ETA-labelled objects."),
    "correct_warnings": ("Warning Precision", "First matching warning per GT conflict episode / Total predicted warnings."),
    "false_warnings": ("False Warnings", "Duplicate or unmatched warnings / Total predicted warnings."),
    "warning_recall": ("Warning Recall", "Matched GT conflict episodes / Total GT conflict episodes."),
    "missed_annotated_conflicts": ("Missed Conflicts", "Unmatched GT conflict episodes / Total GT conflict episodes."),
    "late_warnings": ("Late Warnings (<5s)", "Warnings with finite ETA strictly < 5.0 s / Warnings with valid ETA."),
    "warning_lead_time_seconds": ("Warning Lead Time (s)", "Mean (conflict_timestamp_s - first_matched_warning_timestamp_s)."),
    "degraded_unavailable_decisions": ("Degraded Decisions", "Unavailable conflict decisions / Total observed decision records."),
}


def _classification_badge(metric_value, provenance: str) -> tuple[str, str]:
    if metric_value is None or provenance == "unavailable":
        return "UNAVAILABLE", "slate"
    if "approximate" in provenance.lower():
        return "APPROXIMATE", "amber"
    return "MEASURED", "green"


def render_analytics() -> None:
    render_html(
        f"""
        <div class="cg-panel" style="padding:10px 14px;border-left:3px solid #18D5E8;">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
            <div style="font-size:0.81rem;color:#CBD5E1;">
              <strong>Evaluation Integrity Policy:</strong> Simulated records are automatically excluded
              (<code>excludes_simulated=True</code>). Every metric preserves its numerator, denominator,
              and evaluation scope. Missing ground truth yields <code>Unavailable</code>, never <code>0%</code>.
            </div>
            <div style="display:flex;gap:5px;">
              {render_badge("MEASURED", tone="green", icon="✓")}
              {render_badge("APPROXIMATE", tone="amber", icon="⚠")}
              {render_badge("UNAVAILABLE", tone="slate", icon="◌")}
            </div>
          </div>
        </div>
        """
    )

    with st.expander("Dataset & Annotation Input (Ground Truth & Prediction Records)", expanded=False):
        workspace_json = list_workspace_files("data/annotations", (".json",))
        c1, c2 = st.columns(2)
        gt_file = c1.file_uploader("Ground-Truth Annotations (.json)", type=["json"], key="eval_gt_upload")
        pred_file = c2.file_uploader("Observed Prediction Records (.json)", type=["json"], key="eval_pred_upload")

        ws_gt_choice = None
        if workspace_json:
            ws_gt_choice = st.selectbox(
                "Or select workspace annotation file (data/annotations/)",
                ["None"] + [p.name for p in workspace_json],
                key="eval_ws_gt",
            )

        c3, c4, c5 = st.columns(3)
        scope_input = c3.text_input(
            "Annotation Scope Label",
            value="Manual ground-truth evaluation" if (gt_file or (ws_gt_choice and ws_gt_choice != "None")) else "No ground-truth annotations supplied",
        )
        iou_thr = c4.slider("Matching IoU Threshold", 0.1, 0.95, 0.5, 0.05)
        max_gap = c5.number_input("Max Track Gap (frames)", min_value=1, max_value=30, value=1, step=1)

    gt_records = None
    pred_records = None
    load_error = None
    try:
        if gt_file is not None:
            gt_records = load_json_records(bytes(gt_file.getbuffer()))
        elif ws_gt_choice and ws_gt_choice != "None":
            match = next(p for p in workspace_json if p.name == ws_gt_choice)
            gt_records = load_json_records(match.read_bytes())

        if pred_file is not None:
            pred_records = load_json_records(bytes(pred_file.getbuffer()))
    except Exception as exc:
        load_error = str(exc)

    if load_error:
        st.error(f"Annotation JSON parse error: {load_error}")

    try:
        report = evaluate_annotations(
            gt_records,
            pred_records,
            annotation_scope=scope_input,
            iou_threshold=float(iou_thr),
            max_track_gap_frames=int(max_gap),
        )
    except Exception as exc:
        st.error(f"Evaluation error: {exc}")
        return

    avail_count = sum(1 for m in report.metrics if m.value is not None)
    unavail_count = len(report.metrics) - avail_count

    from ui_theme import render_kpi_card

    s1, s2, s3, s4 = st.columns(4, gap="small")
    with s1:
        render_html(render_kpi_card("Evaluation Scope", "None" if "No ground-truth" in report.annotation_scope else "Loaded", report.annotation_scope, accent="blue"))
    with s2:
        render_html(render_kpi_card("Available Metrics", f"{avail_count} / {len(report.metrics)}", "Measured / approximate metrics", accent="cyan"))
    with s3:
        render_html(render_kpi_card("Unavailable Metrics", f"{unavail_count} / {len(report.metrics)}", "Requires ground-truth annotations", accent="slate"))
    with s4:
        render_html(render_kpi_card("Simulated Records", "EXCLUDED" if report.excludes_simulated else "INCLUDED", "Separated from evaluation", accent="green"))

    metric_rows = []
    for m in report.metrics:
        label, _ = _METRIC_EXPLANATIONS.get(m.name, (m.name, ""))
        tier, _ = _classification_badge(m.value, m.provenance)
        if m.value is None:
            formatted_val = "Unavailable"
        elif m.name in {"speed_estimation_error_mps", "eta_error_seconds", "warning_lead_time_seconds"}:
            formatted_val = f"{m.value:.3f}"
        else:
            formatted_val = f"{m.value * 100:.1f}%"
        metric_rows.append(
            {
                "Metric": label,
                "Key": m.name,
                "Classification": tier,
                "Value": formatted_val,
                "Numerator": m.numerator if m.numerator is not None else "—",
                "Denominator": m.denominator,
                "Scope / Rule": m.provenance,
                "Evaluation Scope": m.scope,
                "Unavailable Reason": m.reason_unavailable or "—",
            }
        )

    tab_m8, tab_bins, tab_guide = st.tabs(["M8 Metrics & Comparison", "Distance-Bin Recall (M2)", "Metric Definitions & Schema"])

    with tab_m8:
        eval_svg = render_evaluation_metrics_svg(report)
        if eval_svg is not None:
            render_html('<div class="cg-sec-hdr"><span>Measured Ratio Metrics (Numerator / Denominator Preserved)</span></div>')
            render_html(eval_svg)
        else:
            st.info(
                "No ground-truth evaluation metrics are currently available. Upload ground-truth and prediction JSON records above to compute measured recall, continuity, and warning metrics."
            )
        render_ops_table(metric_rows)

    with tab_bins:
        render_html(
            """
            <div class="cg-panel" style="padding:10px 14px;">
              <div style="font-size:0.81rem;color:#CBD5E1;">
                <strong>Distance-Bin Recall Separation:</strong> <code>measured</code> and <code>approximate</code>
                distance annotations are evaluated in separate bins (30m, 50m, 80m, 100m, 112m, 130m, 150m ±5m)
                and never merged into a single blended score.
              </div>
            </div>
            """
        )
        gt_bin_items: list[GroundTruthRecord] = []
        pred_bin_items: list[DetectionRecord] = []
        bin_parse_errors: list[str] = []
        if gt_records:
            for row in gt_records:
                if str(row.get("source", "observed")).lower() == "simulated":
                    continue
                if row.get("record_type", "detection") == "detection" and row.get("bbox") is not None:
                    d_val = row.get("distance_m")
                    d_src_raw = str(row.get("distance_source", "unknown")).lower()
                    d_src = (
                        AnnotationDistanceSource.MEASURED
                        if d_src_raw == "measured" and d_val is not None
                        else (
                            AnnotationDistanceSource.APPROXIMATE
                            if d_src_raw == "approximate" and d_val is not None
                            else AnnotationDistanceSource.UNKNOWN
                        )
                    )
                    try:
                        gt_bin_items.append(
                            GroundTruthRecord(
                                frame_number=int(row["frame_index"]),
                                class_name=str(row.get("class_name", row.get("class_id"))),
                                bbox=tuple(map(float, row["bbox"])),
                                distance_m=float(d_val) if d_src is not AnnotationDistanceSource.UNKNOWN else None,
                                distance_source=d_src,
                                track_id=str(row["track_id"]) if row.get("track_id") is not None else None,
                            )
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        bin_parse_errors.append(f"ground truth frame {row.get('frame_index', '?')}: {exc}")
        if pred_records:
            for row in pred_records:
                if str(row.get("source", "observed")).lower() == "simulated":
                    continue
                if row.get("record_type", "detection") == "detection" and row.get("bbox") is not None:
                    try:
                        pred_bin_items.append(
                            DetectionRecord(
                                frame_number=int(row["frame_index"]),
                                class_name=str(row.get("class_name", row.get("class_id"))),
                                bbox=tuple(map(float, row["bbox"])),
                                confidence=float(row.get("confidence", 1.0)),
                                track_id=int(row["tracker_id"]) if row.get("tracker_id") is not None else None,
                            )
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        bin_parse_errors.append(f"prediction frame {row.get('frame_index', '?')}: {exc}")

        if bin_parse_errors:
            examples = "; ".join(bin_parse_errors[:3])
            st.warning(
                f"Skipped {len(bin_parse_errors)} malformed distance-bin record(s). "
                f"Review the uploaded JSON schema. Examples: {examples}"
            )

        bin_res = evaluate_detection_recall(gt_bin_items, pred_bin_items, iou_threshold=float(iou_thr))
        dist_rows = bin_res["distance_recall"]
        bin_svg = render_distance_bin_recall_svg(dist_rows)
        if bin_svg is not None:
            render_html(bin_svg)
        else:
            st.info(
                "No distance-labelled ground-truth annotations loaded. Displaying baseline bin structure (empty denominators remain unavailable)."
            )

        df_bins = pd.DataFrame(dist_rows)
        if not df_bins.empty:
            non_empty = df_bins[df_bins["denominator_annotated_visible_instances"] > 0]
            render_ops_table(non_empty if not non_empty.empty else df_bins.head(14))

    with tab_guide:
        render_html('<div class="cg-sec-hdr"><span>Supported Metric Definitions</span></div>')
        guide_rows = [{"Metric Key": k, "Name": v[0], "Definition & Denominator": v[1]} for k, v in _METRIC_EXPLANATIONS.items()]
        render_ops_table(guide_rows)

        render_html('<div class="cg-sec-hdr" style="margin-top:8px;"><span>Expected Annotation JSON Schema Example</span></div>')
        st.code(
            json.dumps(
                [
                    {
                        "record_type": "detection",
                        "video_id": "clip_01",
                        "frame_index": 0,
                        "class_name": "car",
                        "bbox": [120, 200, 260, 310],
                        "track_id": 1,
                        "distance_m": 50.0,
                        "distance_source": "measured",
                        "speed_mps": 11.2,
                    },
                    {
                        "record_type": "conflict_episode",
                        "episode_id": "ep_01",
                        "conflict_timestamp_s": 12.5,
                    },
                ],
                indent=2,
            ),
            language="json",
        )
