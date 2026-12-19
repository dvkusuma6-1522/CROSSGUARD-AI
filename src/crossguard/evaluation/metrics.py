from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence
from crossguard.provenance import normalize_provenance

@dataclass(frozen=True)
class MetricResult:
    name:str; value:float|None; numerator:float|int|None; denominator:float|int
    scope:str; provenance:str; reason_unavailable:str|None=None

@dataclass(frozen=True)
class EvaluationReport:
    metrics:tuple[MetricResult,...]; annotation_scope:str; excludes_simulated:bool=True
    def to_dict(self): return {"annotation_scope":self.annotation_scope,"excludes_simulated":self.excludes_simulated,"metrics":[asdict(m) for m in self.metrics]}

METRIC_NAMES=("detection_recall","tracking_continuity","id_switches","fragmentation","speed_estimation_error_mps",
 "eta_error_seconds","correct_warnings","false_warnings","warning_recall","missed_annotated_conflicts","late_warnings",
 "warning_lead_time_seconds","degraded_unavailable_decisions")

def _real(records):
    return [row for row in (records or ()) if normalize_provenance(row.get("source","observed")) is not None
            and normalize_provenance(row.get("source","observed")).value!="simulated"]

def _unavailable(name,scope,reason,denominator=0):
    return MetricResult(name,None,None,denominator,scope,"unavailable",reason)

def _unique_episode_ids(episodes):
    """Return labelled episode IDs, rejecting duplicate or unhashable identities."""
    identifiers=[row["episode_id"] for row in episodes]
    try:
        unique=set(identifiers)
    except TypeError as exc:
        raise ValueError("ground-truth conflict episode_id values must be hashable") from exc
    if len(unique)!=len(identifiers):
        raise ValueError("ground-truth conflict episode_id values must be unique")
    return unique

def _iou(a,b):
    try:
        if len(a)!=4 or len(b)!=4: return 0.0
        ax1,ay1,ax2,ay2=map(float,a); bx1,by1,bx2,by2=map(float,b)
    except (TypeError,ValueError): return 0.0
    if not all(math.isfinite(v) for v in (ax1,ay1,ax2,by1,bx2,by2)) or ax2<=ax1 or ay2<=ay1 or bx2<=bx1 or by2<=by1: return 0.0
    iw=max(0.0,min(ax2,bx2)-max(ax1,bx1)); ih=max(0.0,min(ay2,by2)-max(ay1,by1))
    inter=iw*ih; union=(ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/union if union>0 else 0.0

def _class(row): return row.get("class_id",row.get("class_name"))
def _frame(row): return (row.get("video_id","video"),row.get("frame_index"))

def _match_boxes(gt,pred,iou_threshold):
    pairs=[]
    groups={}
    for gi,g in enumerate(gt):
        if g.get("bbox") is not None: groups.setdefault((_frame(g),_class(g)),[[],[]])[0].append((gi,g))
    for pi,p in enumerate(pred):
        if p.get("bbox") is not None: groups.setdefault((_frame(p),_class(p)),[[],[]])[1].append((pi,p))
    for truths,outputs in groups.values():
        candidates=sorted(((_iou(g["bbox"],p["bbox"]),gi,pi) for gi,g in truths for pi,p in outputs),reverse=True)
        used_g=set();used_p=set()
        for score,gi,pi in candidates:
            if score>=iou_threshold and gi not in used_g and pi not in used_p:
                pairs.append((gi,pi));used_g.add(gi);used_p.add(pi)
    return pairs

def evaluate_annotations(annotations:Sequence[Mapping]|None,observations:Sequence[Mapping]|None,*,
                         annotation_scope:str="unspecified",iou_threshold:float=0.5,
                         max_track_gap_frames:int=1)->EvaluationReport:
    """Compare prediction rows to GT rows using one-to-one class/frame IoU matching.

    GT detection schema: video_id, frame_index, class_id or class_name, bbox.
    Prediction schema adds tracker_id and optional speed_mps/eta_seconds. Conflict GT rows use
    record_type='conflict_episode', episode_id, conflict_timestamp_s; event predictions use
    record_type='warning', event_type, episode_id, timestamp_s, eta_seconds. Labelled conflict
    episode IDs must be unique; duplicate or unhashable IDs raise ValueError.
    """
    if not math.isfinite(iou_threshold) or not 0<iou_threshold<=1 or max_track_gap_frames<1:
        raise ValueError("IoU threshold must be (0,1] and max track gap positive")
    gt=_real(annotations); pred=_real(observations)
    if not gt:
        return EvaluationReport(tuple(_unavailable(n,annotation_scope,"ground_truth_annotations_absent") for n in METRIC_NAMES),annotation_scope)
    metrics=[]
    box_gt=[r for r in gt if r.get("record_type","detection")=="detection"]
    box_pred=[r for r in pred if r.get("record_type","detection")=="detection"]
    if box_gt and all(all(k in row for k in ("frame_index","bbox")) and _class(row) is not None for row in box_gt):
        pairs=_match_boxes(box_gt,box_pred,iou_threshold)
        matches={gi:pi for gi,pi in pairs}
        metrics.append(MetricResult("detection_recall",len(matches)/len(box_gt),len(matches),len(box_gt),annotation_scope,
                                    f"manual_ground_truth+predictions_iou_{iou_threshold:g}"))
    else:
        matches={}
        metrics.append(_unavailable("detection_recall",annotation_scope,"ground_truth_box_schema_incomplete",len(box_gt)))

    tracks=[r for r in box_gt if r.get("track_id") is not None]
    if len(tracks)==len(box_gt) and tracks:
        match_map={}
        for gi,pi in matches.items():
            g=box_gt[gi];p=box_pred[pi]
            match_map[(g.get("video_id","video"),g["track_id"],g["frame_index"])]=p.get("tracker_id")
        grouped={}
        for row in tracks: grouped.setdefault((row.get("video_id","video"),row["track_id"]),[]).append(row)
        adjacent=[]; switches=0; track_count=len(grouped); fragments=0
        for key,rows in grouped.items():
            rows.sort(key=lambda r:r["frame_index"])
            flags=[]
            for r in rows:
                flags.append(match_map.get((key[0],key[1],r["frame_index"])))
            seen_match=False;in_gap=False;segments=0
            for value in flags:
                if value is None: in_gap=True
                else:
                    if not seen_match or in_gap: segments+=1
                    seen_match=True;in_gap=False
            fragments+=max(0,segments-1)
            for pair_index,(left,right) in enumerate(zip(rows,rows[1:])):
                gap=right["frame_index"]-left["frame_index"]
                if 1<=gap<=max_track_gap_frames:
                    adjacent.append((flags[pair_index],flags[pair_index+1]))
        matched_adj=[x for x in adjacent if x[0] is not None and x[1] is not None]
        switches=sum(a!=b for a,b in matched_adj)
        continuity=sum(a==b for a,b in matched_adj)
        metrics.extend((
            MetricResult("tracking_continuity",continuity/len(adjacent) if adjacent else None,continuity,len(adjacent),annotation_scope,"eligible_ground_truth_track_pairs",None if adjacent else "no_eligible_adjacent_track_pairs"),
            MetricResult("id_switches",switches/len(adjacent) if adjacent else None,switches,len(adjacent),annotation_scope,"matched_ground_truth_track_pairs",None if adjacent else "no_eligible_adjacent_pairs"),
            MetricResult("fragmentation",fragments/track_count,fragments,track_count,annotation_scope,"ground_truth_tracks")))
    else:
        for n in ("tracking_continuity","id_switches","fragmentation"):
            metrics.append(_unavailable(n,annotation_scope,"ground_truth_track_ids_absent"))

    # Metric-specific comparisons use matched GT/predicted objects; incomplete labels stay unavailable.
    for metric,field in (("speed_estimation_error_mps","speed_mps"),("eta_error_seconds","eta_seconds")):
        labelled=[i for i,row in enumerate(box_gt) if row.get(field) is not None]
        errors=[]
        invalid_reference=False
        for gi in labelled:
            pi=matches.get(gi)
            if pi is not None and box_pred[pi].get(field) is not None:
                try:
                    reference=float(box_gt[gi][field]); prediction=float(box_pred[pi][field])
                    if not math.isfinite(reference) or not math.isfinite(prediction): raise ValueError
                    errors.append(abs(prediction-reference))
                except (TypeError,ValueError): invalid_reference=True
        if labelled and len(errors)==len(labelled) and not invalid_reference: metrics.append(MetricResult(metric,sum(errors)/len(errors),sum(errors),len(errors),annotation_scope,"matched_ground_truth_and_predictions"))
        else: metrics.append(_unavailable(metric,annotation_scope,"complete_matched_reference_and_prediction_values_required",len(labelled)))

    episodes=[r for r in gt if r.get("record_type")=="conflict_episode" and r.get("episode_id") is not None]
    warnings=[r for r in pred if r.get("record_type")=="warning" and r.get("event_type") in {"preventive_warning","potential_conflict"}]
    # Episode IDs identify individual labels and must be unique. Validate even if
    # other warning fields are incomplete so malformed labels are never silently merged.
    episode_ids=_unique_episode_ids(episodes)
    if episodes and all("conflict_timestamp_s" in row for row in episodes) and all("episode_id" in row for row in warnings):
        matched_ids=set()
        matched_warning_indices=set()
        # Warning input order is the deterministic tie breaker: the first warning
        # referencing a labelled, unmatched episode claims that episode. Later
        # warnings for it (and warnings for unknown IDs) remain false warnings.
        for warning_index, warning in enumerate(warnings):
            episode_id=warning["episode_id"]
            if episode_id in episode_ids and episode_id not in matched_ids:
                matched_ids.add(episode_id)
                matched_warning_indices.add(warning_index)
        correct=len(matched_warning_indices)
        false=len(warnings)-correct
        missed=len(episode_ids-matched_ids)
        metrics.extend((MetricResult("correct_warnings",correct/len(warnings) if warnings else None,correct,len(warnings),annotation_scope,"one_to_one_episode_matched_warnings",None if warnings else "no_warning_episodes"),
            MetricResult("false_warnings",false/len(warnings) if warnings else None,false,len(warnings),annotation_scope,"one_to_one_episode_matched_warnings",None if warnings else "no_warning_episodes"),
            MetricResult("warning_recall",correct/len(episode_ids),correct,len(episode_ids),annotation_scope,"one_to_one_episode_matched_warnings"),
            MetricResult("missed_annotated_conflicts",missed/len(episode_ids),missed,len(episode_ids),annotation_scope,"annotated_conflict_episodes")))
        late_rows=[]
        for row in warnings:
            try:
                eta=float(row["eta_seconds"])
                if math.isfinite(eta) and eta>=0: late_rows.append(eta)
            except (KeyError,TypeError,ValueError): pass
        late_count=sum(eta<5.0 for eta in late_rows)
        metrics.append(MetricResult("late_warnings",late_count/len(late_rows) if late_rows else None,late_count if late_rows else None,len(late_rows),annotation_scope,"warning_eta_strictly_less_than_5_seconds",None if late_rows else "finite_warning_eta_values_required"))
        leads=[]
        episode_by_id={r["episode_id"]:r for r in episodes}
        for warning_index,w in enumerate(warnings):
            if warning_index in matched_warning_indices and w.get("timestamp_s") is not None:
                leads.append(float(episode_by_id[w["episode_id"]]["conflict_timestamp_s"])-float(w["timestamp_s"]))
        metrics.append(MetricResult("warning_lead_time_seconds",sum(leads)/len(leads) if leads else None,sum(leads) if leads else None,len(leads),annotation_scope,"matched_warning_and_conflict_timestamps",None if leads else "matched_warning_timestamps_absent"))
    else:
        for n in ("correct_warnings","false_warnings","warning_recall","missed_annotated_conflicts","late_warnings","warning_lead_time_seconds"):
            metrics.append(_unavailable(n,annotation_scope,"annotated_conflict_episodes_and_warning_events_required"))
    degraded=[r for r in pred if r.get("record_type")=="decision" and r.get("available") is False]
    metrics.append(MetricResult("degraded_unavailable_decisions",len(degraded)/len([r for r in pred if r.get("record_type")=="decision"]) if any(r.get("record_type")=="decision" for r in pred) else None,
        len(degraded),len([r for r in pred if r.get("record_type")=="decision"]),annotation_scope,"observed_decision_records",None if any(r.get("record_type")=="decision" for r in pred) else "decision_records_absent"))
    return EvaluationReport(tuple(metrics),annotation_scope)
