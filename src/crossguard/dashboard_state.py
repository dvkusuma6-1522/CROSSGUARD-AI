"""Session state helpers for isolated recorded-video inference status."""

FAILED_INFERENCE_KEYS = "recorded_m1_failed_keys"


def mark_inference_failed(session_state, inference_key) -> None:
    failed_keys = set(session_state.get(FAILED_INFERENCE_KEYS, ()))
    failed_keys.add(inference_key)
    session_state[FAILED_INFERENCE_KEYS] = failed_keys


def mark_inference_succeeded(session_state, inference_key) -> None:
    failed_keys = set(session_state.get(FAILED_INFERENCE_KEYS, ()))
    failed_keys.discard(inference_key)
    session_state[FAILED_INFERENCE_KEYS] = failed_keys


def has_inference_failure(session_state, inference_key, *, demo_mode: bool) -> bool:
    """Report failure only for the selected real inference configuration."""
    if demo_mode or inference_key is None:
        return False
    return inference_key in session_state.get(FAILED_INFERENCE_KEYS, ())
