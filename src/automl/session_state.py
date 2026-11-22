"""Pure helpers for tracking UI result identity."""

from __future__ import annotations

from typing import Any, MutableMapping


RESULT_KEY = "automl_result"
IDENTITY_KEY = "automl_result_identity"


def invalidate_stale_result(
    state: MutableMapping[str, Any], identity: tuple[str, tuple[Any, ...]] | None
) -> bool:
    """Drop stored results when dataset fingerprint or experiment config changes."""
    has_result = RESULT_KEY in state
    has_failure = "automl_failure_report" in state
    if (has_result or has_failure) and state.get(IDENTITY_KEY) != identity:
        state.pop(RESULT_KEY, None)
        state.pop(IDENTITY_KEY, None)
        state.pop("automl_failure_report", None)
        state.pop("automl_failure_identity", None)
        return True
    return False
