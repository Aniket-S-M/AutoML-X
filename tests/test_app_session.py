from automl.session_state import IDENTITY_KEY, RESULT_KEY, invalidate_stale_result


def test_result_is_invalidated_when_dataset_fingerprint_changes():
    state = {RESULT_KEY: object(), IDENTITY_KEY: ("fingerprint-a", ("target", "classification", "accuracy", 42))}
    assert invalidate_stale_result(state, ("fingerprint-b", ("target", "classification", "accuracy", 42)))
    assert RESULT_KEY not in state
    assert IDENTITY_KEY not in state


def test_result_is_invalidated_when_experiment_config_changes():
    state = {RESULT_KEY: object(), IDENTITY_KEY: ("fingerprint-a", ("target", "classification", "accuracy", 42))}
    assert invalidate_stale_result(state, ("fingerprint-a", ("target", "regression", "mae", 42)))
    assert RESULT_KEY not in state


def test_result_remains_for_same_identity():
    result = object()
    identity = ("fingerprint-a", ("target", "classification", "accuracy", 42))
    state = {RESULT_KEY: result, IDENTITY_KEY: identity}
    assert not invalidate_stale_result(state, identity)
    assert state[RESULT_KEY] is result


def test_failure_report_is_invalidated_when_identity_changes():
    identity = ("fingerprint-a", ("target", "classification", "accuracy", 42))
    state = {
        "automl_failure_report": {"candidates": []},
        "automl_failure_identity": identity,
        IDENTITY_KEY: identity,
    }
    assert invalidate_stale_result(state, None)
    assert "automl_failure_report" not in state
