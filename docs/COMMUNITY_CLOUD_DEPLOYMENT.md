# Streamlit Community Cloud deployment

## Deployment profile

Use Streamlit Community Cloud for the first public prototype. The app entrypoint is `dashboard/app.py`; choose Python 3.12 and the root `requirements.txt`. The pinned runtime uses Streamlit, NumPy, Pandas, PyArrow, and headless OpenCV. It deliberately excludes Ultralytics, PyTorch, ByteTrack's `lap`, model weights, and GPU packages. DemoRunner uses the project's deterministic M3–M6 components and SQLite; it does not open a camera or load YOLO.

Recorded-video inference remains in the repository. It is disabled by default by `CROSSGUARD_ENABLE_RECORDED_INFERENCE`; install `requirements-inference.txt` and explicitly set that variable to `1` only for local CPU inference. Cloud CPU inference is not part of the public demo acceptance path.

No `packages.txt` is required by the selected deployment dependency set: OpenCV is headless and the app does not call system video capture during startup. If a future codec/GUI path needs apt packages, add and validate them separately.

## Manual deployment steps

1. Review `git status --short` and confirm the intended changes and public-safe files. Keep `.venv`, secrets, uploaded videos, images/annotations containing people, SQLite databases, checkpoints, and temporary M1 outputs out of the public repository.
2. From a clean Python 3.12 environment, install `requirements.txt`, run the complete verification commands in the README, start the app, and verify its health endpoint and all seven pages. See the submission checklist.
3. Push the reviewed source to the intended public GitHub repository and branch using the repository owner's normal review process. No deployment or publishing action is performed by this workflow.
4. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**, then **Yup, I have an app**.
5. Select the intended GitHub repository, branch, and entrypoint `dashboard/app.py`. Check that the selected branch contains the reviewed dependency and demo configuration files.
6. In Advanced settings, select Python 3.12. Leave Secrets empty unless a future reviewed feature requires secrets; this prototype has no required API keys.
7. Deploy and wait for the build logs to report a healthy app. Test Overview, all seven navigation destinations, a full demonstration, singleton scenario, and simulated Event History from the public URL.
8. Record the actual public URL in `docs/SUBMISSION_CHECKLIST.md` and test it from a separate browser session.

Community Cloud's local filesystem should be treated as ephemeral. `CROSSGUARD_DB_PATH` can choose a writable path, and SQLite initializes its schema safely, but a restart/redeploy can lose event history. Do not promise durable history without integrating a persistent database service. Do not enable camera or real-time alert claims.

## Local startup and health smoke test

```bash
PYTHONPATH=src .venv/bin/python -m streamlit run dashboard/app.py --server.headless true --server.port 8765
```

In another terminal:

```bash
curl --fail http://localhost:8765/_stcore/health
```

The health endpoint verifies that Streamlit is serving. It does not verify browser layout, external accessibility, model inference, or field safety. Streamlit Community Cloud deployment and public URL verification must be performed by an authorized repository owner.
