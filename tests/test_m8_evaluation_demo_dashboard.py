import ast
from pathlib import Path
from crossguard.demo import DemoRunner,SCENARIOS
from crossguard.evaluation.metrics import evaluate_annotations
from crossguard.conflict_engine import ConflictStage
from crossguard.provenance import EvidenceProvenance as P
from crossguard.event_logger.sqlite import LogResult
from crossguard.dashboard_state import (has_inference_failure, mark_inference_failed,
                                        mark_inference_succeeded)

def test_empty_ground_truth_reports_unavailable_not_zero():
    report=evaluate_annotations([],[],annotation_scope="empty")
    assert all(m.value is None and m.denominator==0 and m.reason_unavailable for m in report.metrics)

def test_prediction_ground_truth_iou_matching_and_simulated_exclusion():
    gt=[{"frame_index":0,"class_name":"person","bbox":[0,0,10,10]},
        {"frame_index":0,"class_name":"car","bbox":[20,20,30,30]},
        {"frame_index":1,"class_name":"person","bbox":[0,0,10,10],"source":"SIMULATED"}]
    pred=[{"frame_index":0,"class_name":"person","bbox":[1,1,9,9],"source":"OBSERVED"},
          {"frame_index":0,"class_name":"car","bbox":[50,50,60,60],"source":"observed"},
          {"frame_index":1,"class_name":"person","bbox":[0,0,10,10],"source":"SIMULATED"}]
    report=evaluate_annotations(gt,pred,annotation_scope="manual clip A")
    recall=next(m for m in report.metrics if m.name=="detection_recall")
    assert recall.value==0.5 and recall.numerator==1 and recall.denominator==2
    assert report.excludes_simulated

def test_tracking_and_speed_metrics_use_matched_track_observations():
    gt=[{"video_id":"v","frame_index":0,"class_id":2,"bbox":[0,0,10,10],"track_id":7,"speed_mps":4.0},
        {"video_id":"v","frame_index":1,"class_id":2,"bbox":[1,0,11,10],"track_id":7,"speed_mps":4.0}]
    pred=[{"video_id":"v","frame_index":0,"class_id":2,"bbox":[0,0,10,10],"tracker_id":9,"speed_mps":3.0},
          {"video_id":"v","frame_index":1,"class_id":2,"bbox":[1,0,11,10],"tracker_id":9,"speed_mps":5.0}]
    report=evaluate_annotations(gt,pred,annotation_scope="known trajectory")
    values={m.name:m for m in report.metrics}
    assert values["tracking_continuity"].numerator==1 and values["tracking_continuity"].denominator==1
    assert values["speed_estimation_error_mps"].numerator==2 and values["speed_estimation_error_mps"].denominator==2

def test_track_switch_and_fragmentation_denominators():
    gt=[{"frame_index":i,"class_id":2,"bbox":[i,0,i+10,10],"track_id":1} for i in range(3)]
    pred=[{"frame_index":0,"class_id":2,"bbox":[0,0,10,10],"tracker_id":4},
          {"frame_index":2,"class_id":2,"bbox":[2,0,12,10],"tracker_id":8}]
    report=evaluate_annotations(gt,pred,annotation_scope="fragmented")
    values={m.name:m for m in report.metrics}
    assert values["id_switches"].numerator==0 and values["id_switches"].denominator==2
    assert values["fragmentation"].numerator==1 and values["fragmentation"].denominator==1

def test_warning_metrics_require_episode_labels_and_use_prediction_events():
    gt=[{"record_type":"conflict_episode","episode_id":"c1","conflict_timestamp_s":10.0}]
    pred=[{"record_type":"warning","event_type":"potential_conflict","episode_id":"c1","timestamp_s":7.0,"eta_seconds":4.99}]
    metrics={m.name:m for m in evaluate_annotations(gt,pred,annotation_scope="events").metrics}
    assert metrics["correct_warnings"].numerator==1 and metrics["correct_warnings"].denominator==1
    assert metrics["missed_annotated_conflicts"].numerator==0 and metrics["missed_annotated_conflicts"].denominator==1
    assert metrics["warning_lead_time_seconds"].value==3
    assert metrics["false_warnings"].value==0 and metrics["late_warnings"].value==1

def warning_metrics(episode_ids, warning_episode_ids):
    annotations=[{"record_type":"conflict_episode","episode_id":episode_id,
                  "conflict_timestamp_s":10.0} for episode_id in episode_ids]
    warnings=[{"record_type":"warning","event_type":"potential_conflict",
               "episode_id":episode_id,"timestamp_s":index+1,"eta_seconds":6.0}
              for index,episode_id in enumerate(warning_episode_ids)]
    return {metric.name:metric for metric in evaluate_annotations(
        annotations,warnings,annotation_scope="warning matching").metrics}

def test_warning_matching_one_episode_one_warning_counts_once():
    metrics=warning_metrics(["e1"],["e1"])
    assert (metrics["correct_warnings"].numerator,metrics["false_warnings"].numerator)==(1,0)
    assert metrics["correct_warnings"].value==1.0
    assert metrics["warning_recall"].numerator==1 and metrics["warning_recall"].denominator==1
    assert metrics["warning_recall"].value==1.0

def test_warning_matching_duplicate_for_one_episode_is_false_and_does_not_inflate_recall():
    metrics=warning_metrics(["e1"],["e1","e1"])
    assert (metrics["correct_warnings"].numerator,metrics["false_warnings"].numerator)==(1,1)
    assert metrics["correct_warnings"].value==0.5
    assert metrics["false_warnings"].value==0.5
    assert metrics["warning_recall"].value==1.0

def test_warning_matching_two_episodes_two_warnings_is_one_to_one():
    metrics=warning_metrics(["e1","e2"],["e1","e2"])
    assert (metrics["correct_warnings"].numerator,metrics["false_warnings"].numerator)==(2,0)
    assert metrics["correct_warnings"].value==1.0 and metrics["warning_recall"].value==1.0

def test_warning_matching_duplicate_episode_does_not_consume_other_episode():
    metrics=warning_metrics(["e1","e2"],["e1","e1","e2"])
    assert (metrics["correct_warnings"].numerator,metrics["false_warnings"].numerator)==(2,1)
    assert metrics["correct_warnings"].value==2/3
    assert metrics["warning_recall"].numerator==2 and metrics["warning_recall"].denominator==2
    assert metrics["warning_recall"].value==1.0

def test_warning_matching_unknown_episode_ids_are_false_warnings():
    metrics=warning_metrics(["e1"],["unknown"])
    assert (metrics["correct_warnings"].numerator,metrics["false_warnings"].numerator)==(0,1)
    assert metrics["correct_warnings"].value==0.0 and metrics["false_warnings"].value==1.0
    assert metrics["warning_recall"].value==0.0

def test_warning_metrics_are_unavailable_without_labelled_episodes():
    annotations=[{"record_type":"detection","frame_index":0,"class_id":0,"bbox":[0,0,1,1]}]
    warnings=[{"record_type":"warning","event_type":"potential_conflict","episode_id":"e1"}]
    metrics={metric.name:metric for metric in evaluate_annotations(annotations,warnings).metrics}
    for name in ("correct_warnings","false_warnings","warning_recall"):
        assert metrics[name].value is None
        assert metrics[name].reason_unavailable=="annotated_conflict_episodes_and_warning_events_required"

def test_warning_metrics_with_no_warnings_have_undefined_precision_and_zero_recall():
    metrics=warning_metrics(["e1"],[])
    assert metrics["correct_warnings"].numerator==0 and metrics["correct_warnings"].value is None
    assert metrics["false_warnings"].numerator==0 and metrics["false_warnings"].value is None
    assert metrics["warning_recall"].numerator==0 and metrics["warning_recall"].value==0.0
    assert metrics["missed_annotated_conflicts"].numerator==1

def test_duplicate_warning_timestamps_only_use_first_warning_for_lead_time():
    annotations=[{"record_type":"conflict_episode","episode_id":"e1","conflict_timestamp_s":10.0}]
    warnings=[{"record_type":"warning","event_type":"potential_conflict","episode_id":"e1","timestamp_s":3.0},
              {"record_type":"warning","event_type":"potential_conflict","episode_id":"e1","timestamp_s":9.0}]
    metrics={metric.name:metric for metric in evaluate_annotations(annotations,warnings).metrics}
    assert metrics["correct_warnings"].numerator==1 and metrics["false_warnings"].numerator==1
    assert metrics["warning_lead_time_seconds"].numerator==7.0
    assert metrics["warning_lead_time_seconds"].denominator==1

def test_unique_ground_truth_episode_ids_are_accepted():
    metrics=warning_metrics(["e1","e2"],["e1","e2"])
    assert metrics["correct_warnings"].numerator==2
    assert metrics["warning_recall"].value==1.0

def test_duplicate_ground_truth_episode_ids_raise_clear_error():
    import pytest
    with pytest.raises(ValueError,match="episode_id values must be unique"):
        warning_metrics(["e1","e1"],["e1"])

def test_recorded_failure_does_not_follow_changed_video_or_inference_settings():
    session={}
    failed_selection=("video-a-sha","yolov8n.pt",640)
    changed_video=("video-b-sha","yolov8n.pt",640)
    changed_model=("video-a-sha","yolov8s.pt",640)
    changed_resolution=("video-a-sha","yolov8n.pt",960)
    mark_inference_failed(session,failed_selection)
    assert has_inference_failure(session,failed_selection,demo_mode=False)
    assert not has_inference_failure(session,changed_video,demo_mode=False)
    assert not has_inference_failure(session,changed_model,demo_mode=False)
    assert not has_inference_failure(session,changed_resolution,demo_mode=False)

def test_success_clears_failure_for_same_recorded_selection():
    session={}
    selection=("video-a-sha","yolov8n.pt",640)
    mark_inference_failed(session,selection)
    mark_inference_succeeded(session,selection)
    assert not has_inference_failure(session,selection,demo_mode=False)

def test_returning_to_a_previously_failed_selection_restores_its_failure_status():
    session={}
    failed_selection=("video-a-sha","yolov8n.pt",640)
    other_selection=("video-b-sha","yolov8n.pt",640)
    mark_inference_failed(session,failed_selection)
    assert not has_inference_failure(session,other_selection,demo_mode=False)
    assert has_inference_failure(session,failed_selection,demo_mode=False)

def test_demo_mode_ignores_recorded_inference_failure_state():
    session={}
    selection=("video-a-sha","yolov8n.pt",640)
    mark_inference_failed(session,selection)
    assert not has_inference_failure(session,selection,demo_mode=True)

def test_late_warning_uses_strict_five_second_eta_boundary_not_supplied_boolean():
    gt=[{"record_type":"conflict_episode","episode_id":"c1","conflict_timestamp_s":10.0}]
    pred=[{"record_type":"warning","event_type":"potential_conflict","episode_id":"c1","timestamp_s":5.0,"eta_seconds":5.0,"late":True},
          {"record_type":"warning","event_type":"potential_conflict","episode_id":"c1","timestamp_s":6.0,"eta_seconds":4.99,"late":False}]
    late=next(m for m in evaluate_annotations(gt,pred,annotation_scope="late boundary").metrics if m.name=="late_warnings")
    assert late.numerator==1 and late.denominator==2 and late.value==0.5

def test_demo_full_stage_a_stage_b_sqlite_and_other_scenarios(tmp_path):
    runner=DemoRunner(tmp_path/"demo.sqlite3")
    frames=[runner.step("approach_and_conflict",i) for i in range(4)]
    assert frames[0].decision.stage is ConflictStage.UNEVALUABLE
    assert frames[1].decision.stage is ConflictStage.STAGE_A
    assert frames[2].decision.stage is ConflictStage.NONE
    assert frames[3].decision.stage is ConflictStage.STAGE_B and frames[3].decision.buzzer_active
    assert all(f.speed_estimate.available and f.speed_estimate.speed_mps==10 for f in frames)
    assert frames[1].arrival_estimate.available and frames[1].arrival_estimate.eta_seconds==10
    assert frames[1].state_update.state.value=="WAITING"
    assert frames[2].state_update.state.value=="CROSSING" and frames[2].clearance_estimate.available
    assert frames[3].clearance_estimate.provenance is P.SIMULATED
    assert frames[3].alert.buzzer_active and frames[3].decision.provenance is P.SIMULATED
    assert frames[3].log_result.saved
    rows=runner.logger.history(source="simulated")
    assert len(rows)==2 and {r["event_type"] for r in rows}=={"preventive_warning","potential_conflict"}
    assert all(r["source"]=="simulated" for r in rows)
    assert set(SCENARIOS)=={"approach_and_conflict","vehicle_moving_away","no_pedestrian","pedestrian_cleared","missing_calibration","lost_vehicle_track","missing_clearance","camera_model_failure"}
    assert not runner.step("missing_calibration",0).decision.available
    assert not runner.step("missing_clearance",0).decision.available
    assert not runner.step("missing_calibration",0).speed_estimate.available

def test_dashboard_is_importable_domain_composition_and_never_loads_model_directly():
    path=Path("dashboard/app.py")
    tree=ast.parse(path.read_text())
    imported={alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names}
    imported|={node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)}
    assert "streamlit" in imported and "crossguard.demo" in imported
    assert "ultralytics" not in imported and "cv2" not in imported
    assert "DEMO MODE — SIMULATED DATA" in path.read_text()

def test_demo_retries_failed_persistence_without_false_already_saved_state(tmp_path):
    runner=DemoRunner(tmp_path/"retry.sqlite3")
    actual=runner.logger.log
    attempts={"count":0}
    def fail_once(event):
        attempts["count"]+=1
        if attempts["count"]==1: return LogResult(False,None,"simulated disk failure")
        return actual(event)
    runner.logger.log=fail_once
    first=runner.step("approach_and_conflict",1)
    assert first.log_result is not None and not first.log_result.saved
    retry=runner.step("approach_and_conflict",1)
    assert retry.log_result is not None and retry.log_result.saved
    assert attempts["count"]==2 and len(runner.logger.history(source="simulated"))==1
    replay=runner.step("approach_and_conflict",1)
    assert replay.log_result is None and len(runner.logger.history(source="simulated"))==1
