# CROSSGUARD AI — 3-minute demonstration

## Before reviewers arrive

- Launch the published app, or run `PYTHONPATH=src streamlit run dashboard/app.py` locally.
- Confirm **Demo Simulation** is selected in the sidebar and the banner reads **SIMULATION MODE — NOT LIVE ROAD DATA**.
- Open Event History in a second browser tab if the presentation machine supports it, or navigate there at 2:00.
- Do not switch to Recorded Video mode during the timed demonstration. The demo uses deterministic synthetic inputs; no camera or YOLO model is needed.

## Script

### 0:00–0:30 — Problem

“People crossing unsignalised rural highways can be difficult for drivers to anticipate, especially where no signal or protected crossing exists. CROSSGUARD explores whether roadside perception and time-based conflict checks can support earlier awareness. It is a research prototype, not a safety-certified warning system.”

Show Overview and the compact project introduction. Point out that the live-looking scene is explicitly marked simulated.

### 0:30–1:00 — System architecture

“The M1 pipeline uses YOLOv8 for person and vehicle detections and ByteTrack for identity continuity. M2 maps image points to a road plane using camera-specific calibration. M3 estimates speed and arrival time from timestamped calibrated tracks. M4 tracks pedestrian state and crossing-clearance time. M5 evaluates preventive Stage A and active Stage B conditions. M6 maps alerts and persists events. M7 presents the system and M8 evaluates labelled evidence.”

“Only the deterministic software flow is exercised here. Camera calibration and real-video ground-truth evaluation remain pending.”

### 1:00–2:00 — Software demonstration

1. On Overview, leave **approach and conflict** selected and click **▶ RUN FULL DEMONSTRATION**.
2. Call attention to the progress indicator and the computed pedestrian/vehicle state.
3. When Stage A appears, say: “The backend reports WAIT — VEHICLE APPROACHING for the waiting pedestrian and approaching vehicle.”
4. Continue to the Stage B beat: “The simulated pedestrian enters the crossing while the vehicle ETA overlaps the estimated clearance interval. The conflict engine produces DANGER — POTENTIAL CONFLICT and the alert component maps SLOW DOWN.”
5. Point to the visible simulated buzzer state and **DEMONSTRATION COMPLETED**. Do not describe these as live detections or a physical roadside alert.

### 2:00–2:30 — Technical differentiation

“The system uses two-sided warnings and explicit timing predicates instead of a blended risk score. Ground-plane geometry is camera-specific. Missing calibration, stale tracks, or unavailable clearance produce an unavailable/degraded decision rather than an implicit safe result. Simulated and observed records are separated by provenance.”

Open Event History and show the Stage A and Stage B rows labelled simulated. Explain that SQLite records are local to this app instance.

### 2:30–3:00 — Limitations and next work

“Real-world validation is pending. We do not yet have authorized local videos with reviewed ground-truth detections and tracks, or measured camera-specific calibration points. M1 detection precision/recall and tracking ID-switch/fragmentation metrics are therefore not established. The demo inputs are synthetic and the current cloud filesystem may not retain event history across restarts. The next milestone is human-reviewed recorded-video evaluation followed by measured calibration feasibility.”

Finish with the displayed simulation disclaimer. Do not claim safety validation, detection range, measured speed/ETA, or field reliability.
