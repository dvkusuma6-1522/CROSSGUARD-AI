# Conflict Detection and Warning Specification

**Status:** Implemented in `src/crossguard/conflict_engine/engine.py` and unit-tested. Threshold suitability and real-scene behavior remain unvalidated.

## Inputs and validity gates
For each pedestrian/vehicle pair provide: pedestrian state and zone proximity; vehicle approach direction; valid track age/continuity; calibrated distance along path to conflict line; positive vehicle speed in m/s; ETA; pedestrian clearance time; configuration thresholds; and upstream health/quality. IDs pair tracks only for the current scene/time and do not establish intent. Reject stale, non-finite, uncalibrated or direction-ambiguous inputs. Unknown prerequisites make the decision `UNEVALUABLE` and may activate a relevant degraded/system message; they do not mean safe.

## Stage A — preventive warning
If a pedestrian is `WAITING` in/near the configured waiting region and a valid vehicle is approaching, and `0 <= T_vehicle <= preventive_warning_window`, issue pedestrian message:

`WAIT — VEHICLE APPROACHING`

Window is operator-configured and versioned with configuration. Out-of-window or invalid ETA does not create an ETA-based preventive warning. It must not yield “safe” messaging.

## Stage B — active potential conflict
Define:

```text
potential_conflict = (
    pedestrian_is_crossing
    and vehicle_is_approaching
    and vehicle_time_to_arrival <= pedestrian_clearance_time + safety_margin
)
```

All terms must be valid: ETA is calibrated, nonnegative and current; clearance time is positive and has a documented source/quality; safety margin is configured nonnegative. When true, issue driver `SLOW DOWN`, pedestrian `DANGER — POTENTIAL CONFLICT`, activate simulated buzzer and record an event. Do not collapse multiple pairs into a weighted score. Pair selection and duplicate suppression/cooldown are implementation details to specify and test before M5; they must not suppress a distinct active conflict.

Implementation evaluates one pair per call. Cooldown identity is `(pedestrian_track_id, vehicle_track_id, stage)`; a different pair is not suppressed. Cooldown suppresses duplicate event persistence only: an active qualifying decision continues to return warning messages and buzzer state until its predicate ceases. Cooldown is a prototype duplicate filter, not a safety mechanism. Missing or contradictory provenance, clearance provenance inconsistent with the decision source, calibration, crossing geometry, ETA, track freshness or direction makes the decision unevaluable and produces no conflict or safe message. Any simulated required input marks the resulting decision simulated.

## Late warning
If a warning is issued with estimated vehicle arrival strictly less than 5 seconds, label it late; ETA exactly 5 seconds is not late. Five seconds is a prototype reporting threshold only, not a universal reaction, braking or stopping-time guarantee. Keep warning lead time (time from first warning to annotated conflict point/event) as a separate evaluation measure.

## State/health behavior
`WAITING`, `CROSSING`, `CLEARED` are trajectory/zone-derived. Debounce state transitions. If a pedestrian becomes `CLEARED`, remove that pedestrian from active pair decisions after configured persistence. Loss of a track, camera/model failure, poor tracking, missing calibration or missing clearance must invalidate dependent logic and be shown as degraded/failure. Recovery requires fresh valid observations; stale cached alert inputs cannot reactivate decisions.

## Output constraints and audit
Allowed display copy is restricted to specified warnings/system health. Prohibited: “Safe to cross”, “Crossing guaranteed safe”, “No accident risk”, or equivalent implication. No warning means only that no qualifying conflict was computed from available observations. Log timestamp, pair IDs, vehicle category, speed/ETA when valid, stage, late flag, confidence/quality, video reference and configuration version. Distinguish simulated warnings from real-world control; no physical signal or actuator is in scope.

## Assumptions and limitations
Constant speed to the crossing is approximate; vehicles may brake, accelerate, turn, be occluded or change lane. Image boxes and trajectories can be wrong. Pedestrian speed/clearance varies; zone state can lag actual intent. The current predicate checks temporal overlap and does not establish physical collision geometry. Configuration thresholds and 5-second late classification require evaluation; none is safety-certified. System cannot assert that any crossing is safe or prevent all accidents.
