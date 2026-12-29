"""Canonical helpers and an explicit hold on the former personal finalization flow."""


def validate_finalization(definition):
    raise ValueError(
        "automatic finalization is disabled in this public candidate pending "
        "a hardware-verified, user-configurable workflow"
    )


def canonical(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()}
    if isinstance(value, list):
        return [canonical(item) for item in value]
    return value


def preset_state(state):
    return canonical({key: state.get(key) for key in
                      ("setlist", "slot", "name", "snapshot", "input", "output", "chain")})


def apply_target(adapter, job):
    validate_finalization(job.get("definition") or {})


def cleanup_work(adapter, job):
    validate_finalization(job.get("definition") or {})
