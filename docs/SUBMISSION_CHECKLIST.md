# Hackathon submission checklist

Mark items complete only after verifying the actual deliverable.

## Submission identity

- [ ] Public demo URL: ______________________________
- [ ] GitHub repository URL: _________________________
- [ ] Branch and commit deployed: ____________________
- [ ] Project description reviewed for simulation and validation disclosures.

## Presentation assets

- [ ] Demo video recorded and reviewed (not yet supplied in this workspace).
- [ ] Presentation slides exported and checked.
- [ ] Screenshots captured from the final deployed version.
- [ ] Three-minute script rehearsed: `docs/SUBMISSION_DEMO_GUIDE.md`.

## Final technical verification

- [ ] Install the pinned demo requirements in a clean Python 3.12 environment.
- [ ] Run compile and complete test commands from the README.
- [ ] Start Streamlit headlessly and verify `/_stcore/health`.
- [ ] Visit all seven pages; verify no exceptions or missing-state crashes.
- [ ] Run full deterministic demo; confirm Stage A, Stage B, SLOW DOWN, and completed state.
- [ ] Verify both event types are labelled simulated in Event History.
- [ ] Verify singleton scenario `pedestrian_cleared` renders without a slider error.
- [ ] Verify calibration begins with **NO CALIBRATION CONFIGURED** and blank, not fabricated, controls.
- [ ] Confirm deployment has no camera, YOLO weights, secrets, personal data, local database, or uploaded video committed.
- [ ] Confirm cloud local SQLite storage is disclosed as temporary.

## Known limitations to disclose

- Real-world validation is pending.
- Camera-specific measured calibration is pending.
- M1 detection/tracking accuracy has not been established against ground truth.
- The default end-to-end demo uses simulated inputs and produces simulated warnings/events.
- Recorded-video inference is local-only and disabled by default in the public demo configuration.
- The hosted filesystem may not preserve event history through restarts or redeployments.
