"""Conservative release-readiness aggregation. Never publishes releases."""

from pathlib import PurePosixPath

from .contracts import Evidence


DEFAULT_REQUIRED_KINDS = ["host_tests", "cuda_compile", "gpu_runtime"]
DEFAULT_REQUIRED_DOCS = ["README.md", "LICENSE", "docs/methodology.md"]
POLICY_BOOLEAN_FIELDS = (
    "block_on_health_warnings",
    "require_benchmark_evidence",
    "require_version_consistency",
)
ALLOWED_POLICY_FIELDS = frozenset({"required_kinds", "required_docs", *POLICY_BOOLEAN_FIELDS})


def _artifact_check(state, reason):
    return {"state": state, "reason": reason}


def _validated_run_order(item):
    """Return a sortable run identity only when GitHub metadata is well-formed."""
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    run_id = metadata.get("workflow_run_id")
    attempt = metadata.get("workflow_run_attempt")
    if type(run_id) is not int or run_id <= 0 or type(attempt) is not int or attempt <= 0:
        return None
    return run_id, attempt


def _stable_evidence_key(item):
    """Choose reproducible explanatory text when evidence has equal authority."""
    return (
        item.state.value,
        item.source,
        item.url,
        item.details,
    )


def _select_current_evidence(current):
    """Select the latest validated run, or fail closed when conflicting evidence is ambiguous."""
    if len(current) == 1:
        return current[0].state.value, current[0].details or current[0].source or current[0].state.value

    ranked = [( _validated_run_order(item), item) for item in current]
    if all(order is not None for order, _ in ranked):
        latest_order = max(order for order, _ in ranked)
        latest = [item for order, item in ranked if order == latest_order]
        states = {item.state.value for item in latest}
        if len(states) > 1:
            return "unknown", (
                "conflicting current evidence for the latest workflow run "
                f"{latest_order[0]} attempt {latest_order[1]}"
            )
    else:
        states = {item.state.value for item in current}
        if len(states) > 1:
            return "unknown", "conflicting current evidence has no complete, validated workflow run metadata"
        latest = current

    item = min(latest, key=_stable_evidence_key)
    reason = item.details or item.source or item.state.value
    if len(latest) > 1:
        reason = f"{reason} (selected deterministically from equivalent current evidence)"
    return item.state.value, reason


def _validate_policy(policy):
    """Return normalized policy values or a field-specific validation error."""
    if policy is None:
        policy = {}
    if not isinstance(policy, dict):
        return None, "readiness policy must be an object"

    unknown_fields = sorted(set(policy) - ALLOWED_POLICY_FIELDS)
    if unknown_fields:
        return None, "unknown readiness policy field(s): " + ", ".join(unknown_fields)

    required_kinds = policy.get("required_kinds", DEFAULT_REQUIRED_KINDS)
    if not isinstance(required_kinds, list) or not required_kinds:
        return None, "required_kinds must be a non-empty list"
    if any(not isinstance(kind, str) or not kind.strip() for kind in required_kinds):
        return None, "required_kinds must contain non-empty strings"
    if len(required_kinds) != len(set(required_kinds)):
        return None, "required_kinds must not contain duplicates"
    unknown_kinds = sorted(set(required_kinds) - set(DEFAULT_REQUIRED_KINDS))
    if unknown_kinds:
        return None, "required_kinds contains unknown value(s): " + ", ".join(unknown_kinds)

    required_docs = policy.get("required_docs", DEFAULT_REQUIRED_DOCS)
    if not isinstance(required_docs, list) or not required_docs:
        return None, "required_docs must be a non-empty list"
    if any(not isinstance(path, str) or not path.strip() for path in required_docs):
        return None, "required_docs must contain non-empty repository paths"
    if len(required_docs) != len(set(required_docs)):
        return None, "required_docs must not contain duplicates"
    for path in required_docs:
        parsed = PurePosixPath(path)
        if (
            parsed.is_absolute()
            or "\\" in path
            or parsed.as_posix() != path
            or any(part in {".", ".."} for part in parsed.parts)
        ):
            return None, "required_docs must contain normalized relative repository paths"

    for field in POLICY_BOOLEAN_FIELDS:
        if field in policy and type(policy[field]) is not bool:
            return None, field + " must be a boolean"

    normalized = {
        "required_kinds": list(required_kinds),
        "required_docs": list(required_docs),
        "block_on_health_warnings": policy.get("block_on_health_warnings", False),
        "require_benchmark_evidence": policy.get("require_benchmark_evidence", True),
        "require_version_consistency": policy.get("require_version_consistency", True),
    }
    return normalized, None


def evaluate_readiness(
    evidence: list[Evidence],
    policy: dict | None = None,
    *,
    health: dict | None = None,
    benchmark: dict | None = None,
    files: dict | None = None,
    version_evidence: dict | None = None,
) -> dict:
    """Evaluate validation and release artifacts without authorizing publication."""
    results = {}
    blockers = []

    def record(name, state, reason):
        results[name] = _artifact_check(state, reason)
        if state != "success":
            blockers.append({"kind": name, "state": state, "reason": reason})

    validated_policy, policy_error = _validate_policy(policy)
    if policy_error:
        record("readiness_policy", "unknown", policy_error)
        # Invalid policy must never weaken the default release gates.
        validated_policy, _ = _validate_policy(None)

    required = set(validated_policy["required_kinds"])
    by_kind = {}
    for item in evidence:
        by_kind.setdefault(item.kind, []).append(item)

    for kind in sorted(required):
        candidates = by_kind.get(kind, [])
        current = [item for item in candidates if item.current]
        if not current:
            state = "unknown" if candidates else "unavailable"
            reason = "no evidence tied to the observed head SHA"
        else:
            state, reason = _select_current_evidence(current)
        record(kind, state, reason)

    required_docs = validated_policy["required_docs"]
    missing = [path for path in required_docs if not isinstance(files, dict) or path not in files]
    record(
        "documentation",
        "failure" if missing else "success",
        "missing required documentation: " + ", ".join(missing)
        if missing
        else "all required documentation files are present",
    )

    if health is None:
        record("repository_health", "unavailable", "repository health evidence was not supplied")
    else:
        findings = health.get("findings", [])
        errors = [item for item in findings if item.get("severity") == "error"]
        warnings = [item for item in findings if item.get("severity") == "warning"]
        health_state = (
            "failure"
            if errors
            else ( "warning" if warnings and validated_policy["block_on_health_warnings"] else "success")
        )
        record(
            "repository_health",
            health_state,
            f"{len(errors)} error finding(s); {len(warnings)} warning finding(s)",
        )
        results["repository_health"]["warning_count"] = len(warnings)
        results["repository_health"]["error_count"] = len(errors)

    if validated_policy["require_benchmark_evidence"]:
        if benchmark is None:
            record("benchmark_integrity", "unavailable", "benchmark integrity evidence was not supplied")
        else:
            reports = benchmark.get("reports", [])
            valid_count = benchmark.get("valid_count", 0)
            invalid_count = len(reports) - valid_count
            state = (
                "success"
                if reports and valid_count == len(reports)
                else ( "failure" if invalid_count else "unavailable")
            )
            reason = f"{valid_count} valid benchmark result(s), {max(invalid_count, 0)} incomplete or invalid"
            record("benchmark_integrity", state, reason)

    if validated_policy["require_version_consistency"]:
        declared = (version_evidence or {}).get("declared_version")
        release = (version_evidence or {}).get("release_version")
        if not isinstance(declared, str) or not declared or not isinstance(release, str) or not release:
            record(
                "version_consistency",
                "unavailable",
                "declared project version and release version evidence are both required",
            )
        elif declared.lstrip("v") == release.lstrip("v"):
            record("version_consistency", "success", f"project version {declared} matches release {release}")
        else:
            record("version_consistency", "failure", f"project version {declared} does not match release {release}")

    ready = not blockers
    return {
        "ready": ready,
        "state": "ready" if ready else "not_ready",
        "required_evidence": results,
        "blockers": blockers,
        "publication_performed": False,
    }
