"""Read-only GitHub CLI adapter that builds the Steward snapshot format."""

import argparse
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ISSUE_REF = re.compile(r"(?<![\w/])#(\d+)\b")
DEPENDENCY_REF = re.compile(r"\b(?:depends on|blocked by|requires|dependency on)\s+#?(\d+)\b", re.I)
CRITERIA = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(?:\[[ xX]\]\s*)?(.+?)\s*$")
MAX_SNAPSHOT_FILE_BYTES = 1_000_000
MAX_SNAPSHOT_TOTAL_BYTES = 10_000_000
MAX_SNAPSHOT_FILES = 500
MAX_BENCHMARK_RESULT_FILE_BYTES = 1000000
MAX_BENCHMARK_RESULT_TOTAL_BYTES = 10000000
MAX_BENCHMARK_RESULT_FILES = 200


class SnapshotError(RuntimeError):
    pass


def run_gh(path: str, *, paginate: bool = False, runner=subprocess.run):
    command = ["gh", "api", "-H", "Accept: application/vnd.github+json"]
    if paginate:
        command += ["--paginate", "--slurp"]
    command.append(path)
    try:
        result = runner(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise SnapshotError(f"cannot execute gh: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout or "unknown error").strip()[:500]
        raise SnapshotError(f"GitHub API request failed for {path}: {detail}")
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise SnapshotError(f"GitHub API returned invalid JSON for {path}") from exc
    if paginate:
        if not isinstance(value, list):
            raise SnapshotError("paginated GitHub response was not a list")
        return [item for page in value if isinstance(page, list) for item in page]
    return value


def criteria_from_body(body: str) -> list[str]:
    criteria = []
    active = False
    for line in (body or "").splitlines():
        if re.match(r"^\s*#{1,6}\s+", line):
            if active:
                break
            active = bool(re.search(r"acceptance criteria", line, re.I))
            continue
        if active:
            match = CRITERIA.match(line)
            if match:
                criteria.append(match.group(1))
    return criteria


def issue_dependencies(body: str, current: int) -> list[int]:
    return sorted({int(value) for value in DEPENDENCY_REF.findall(body or "") if int(value) != current})


def acceptance_criteria_status_from_body(body: str) -> list[bool | None]:
    """Preserve explicit checkbox state; ordinary bullets remain unverified."""
    statuses = []
    active = False
    for line in (body or "").splitlines():
        if re.match(r"^\s*#{1,6}\s+", line):
            if active:
                break
            active = bool(re.search(r"acceptance criteria", line, re.I))
            continue
        if active:
            match = re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(?:\[([ xX])\]\s*)?(.+?)\s*$", line)
            if match:
                marker = match.group(1)
                statuses.append(None if marker is None else marker.lower() == "x")
    return statuses


def pull_request_review_decision(repository: str, pr_number: int, *, runner=subprocess.run) -> str:
    """Read GitHub's authoritative GraphQL reviewDecision; fail closed when unavailable."""
    owner, name = repository.split("/", 1)
    query = (
        "query($owner:String!, $name:String!, $number:Int!) { "
        "repository(owner:$owner, name:$name) { "
        "pullRequest(number:$number) { reviewDecision } } }"
    )
    command = [
        "gh",
        "api",
        "graphql",
        "-f",
        f"query={query}",
        "-F",
        f"owner={owner}",
        "-F",
        f"name={name}",
        "-F",
        f"number={pr_number}",
    ]
    try:
        response = runner(command, capture_output=True, text=True, check=False)
    except OSError:
        return "unknown"
    if response.returncode:
        return "unknown"
    try:
        payload = json.loads(response.stdout)
        decision = payload["data"]["repository"]["pullRequest"]["reviewDecision"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "unknown"
    return decision.lower() if decision in {"APPROVED", "CHANGES_REQUESTED", "REVIEW_REQUIRED"} else "unknown"


def load_repository_files(root: Path, *, skipped_files=None) -> dict[str, str]:
    """Load eligible tracked files and record omitted files as incomplete evidence."""
    skipped = skipped_files if skipped_files is not None else []
    try:
        tracked = (
            subprocess.run(
                ["git", "-C", str(root), "ls-files", "-z"],
                capture_output=True,
                text=False,
                check=True,
            )
            .stdout.decode("utf-8")
            .split("\0")
        )
    except (OSError, subprocess.CalledProcessError, UnicodeError) as exc:
        raise SnapshotError(f"cannot list tracked repository files: {exc}") from exc

    repository_root = root.resolve()
    result = {}
    eligible_file_count = 0
    total_input_bytes = 0
    for relative in tracked:
        basename = Path(relative).name.lower()
        eligible = (
            relative.lower().endswith(".md")
            or (relative.startswith(".github/") and Path(relative).suffix.lower() in {".json", ".yml", ".yaml"})
            or basename in {"action.yml", "action.yaml", "dockerfile"}
        )
        if not relative or not eligible:
            continue
        eligible_file_count += 1
        if eligible_file_count > MAX_SNAPSHOT_FILES:
            skipped.append({"path": relative, "reason": "snapshot file-count limit exceeded"})
            continue
        path = root / relative
        try:
            current = root
            for part in Path(relative).parts:
                current = current / part
                if current.is_symlink():
                    raise SnapshotError(f"tracked path is a symlink: {relative}")
            resolved = path.resolve(strict=True)
            try:
                resolved.relative_to(repository_root)
            except ValueError as exc:
                raise SnapshotError(f"tracked path resolves outside the repository: {relative}") from exc
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode):
                skipped.append({"path": relative, "reason": "not a regular file"})
                continue
            if metadata.st_size > MAX_SNAPSHOT_FILE_BYTES:
                skipped.append(
                    {"path": relative, "reason": f"per-file byte limit exceeded ({MAX_SNAPSHOT_FILE_BYTES})"}
                )
                continue
            remaining_bytes = MAX_SNAPSHOT_TOTAL_BYTES - total_input_bytes
            if metadata.st_size > remaining_bytes:
                skipped.append(
                    {"path": relative, "reason": f"aggregate byte limit exceeded ({MAX_SNAPSHOT_TOTAL_BYTES})"}
                )
                continue
            if remaining_bytes <= 0:
                skipped.append(
                    {"path": relative, "reason": f"aggregate byte limit exceeded ({MAX_SNAPSHOT_TOTAL_BYTES})"}
                )
                continue
            read_limit = min(MAX_SNAPSHOT_FILE_BYTES, remaining_bytes)
            with path.open("rb") as source_file:
                content = source_file.read(read_limit + 1)
            if len(content) > MAX_SNAPSHOT_FILE_BYTES:
                skipped.append(
                    {"path": relative, "reason": f"per-file byte limit exceeded ({MAX_SNAPSHOT_FILE_BYTES})"}
                )
                continue
            if len(content) > remaining_bytes:
                skipped.append(
                    {"path": relative, "reason": f"aggregate byte limit exceeded ({MAX_SNAPSHOT_TOTAL_BYTES})"}
                )
                continue
            if total_input_bytes + len(content) > MAX_SNAPSHOT_TOTAL_BYTES:
                skipped.append(
                    {"path": relative, "reason": f"aggregate byte limit exceeded ({MAX_SNAPSHOT_TOTAL_BYTES})"}
                )
                continue
            total_input_bytes += len(content)
            try:
                decoded = content.decode("utf-8")
            except UnicodeError:
                skipped.append({"path": relative, "reason": "invalid UTF-8"})
                continue
            result[relative] = decoded
        except SnapshotError:
            raise
        except FileNotFoundError:
            skipped.append({"path": relative, "reason": "missing"})
        except OSError as exc:
            skipped.append({"path": relative, "reason": f"unreadable: {exc.__class__.__name__}"})
    return result


def load_benchmark_results(root: Path, *, skipped_files=None) -> list[dict]:
    """Load bounded benchmark JSON and record malformed or omitted artifacts."""
    skipped = skipped_files if skipped_files is not None else []
    directory = root / "benchmarks" / "results"
    if not directory.exists():
        return []
    paths = sorted(directory.glob("*.json"))
    results = []
    total_bytes = 0
    for index, path in enumerate(paths):
        relative = str(path.relative_to(root))
        if index >= MAX_BENCHMARK_RESULT_FILES:
            skipped.append({"path": relative, "reason": "benchmark file-count limit exceeded"})
            continue
        try:
            size = path.stat().st_size
            if size > MAX_BENCHMARK_RESULT_FILE_BYTES:
                skipped.append(
                    {"path": relative, "reason": f"per-file byte limit exceeded ({MAX_BENCHMARK_RESULT_FILE_BYTES})"}
                )
                continue
            if total_bytes + size > MAX_BENCHMARK_RESULT_TOTAL_BYTES:
                skipped.append(
                    {"path": relative, "reason": f"aggregate byte limit exceeded ({MAX_BENCHMARK_RESULT_TOTAL_BYTES})"}
                )
                continue
            with path.open("rb") as source_file:
                content = source_file.read(MAX_BENCHMARK_RESULT_FILE_BYTES + 1)
            if len(content) > MAX_BENCHMARK_RESULT_FILE_BYTES:
                skipped.append(
                    {"path": relative, "reason": f"per-file byte limit exceeded ({MAX_BENCHMARK_RESULT_FILE_BYTES})"}
                )
                continue
            if total_bytes + len(content) > MAX_BENCHMARK_RESULT_TOTAL_BYTES:
                skipped.append(
                    {"path": relative, "reason": f"aggregate byte limit exceeded ({MAX_BENCHMARK_RESULT_TOTAL_BYTES})"}
                )
                continue
            total_bytes += len(content)
            value = json.loads(content.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            skipped.append({"path": relative, "reason": f"invalid or unreadable JSON: {exc.__class__.__name__}"})
            continue
        if not isinstance(value, dict):
            skipped.append({"path": relative, "reason": "JSON value is not an object"})
            continue
        results.append(value)
    return results


def load_version_evidence(repository: str, root: Path, *, runner=subprocess.run) -> dict:
    """Collect explicit project and published-release versions without guessing."""
    declared_version = None
    declared_details = ""
    cmake_file = root / "CMakeLists.txt"
    try:
        cmake_content = cmake_file.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        declared_details = f"project version unavailable: cannot read CMakeLists.txt: {exc}"
    else:
        match = re.search(r"(?is)\bproject\s*\(\s*[^)]*?\bVERSION\s+([^\s)]+)", cmake_content)
        if match:
            declared_version = match.group(1).strip('"')
            declared_details = f"declared version read from {cmake_file.name}"
        else:
            declared_details = (
                "project version unavailable: no literal project(VERSION ...) was found in CMakeLists.txt"
            )

    release_version = None
    release_url = ""
    release_details = ""
    try:
        release = run_gh(f"repos/{repository}/releases/latest", runner=runner)
    except SnapshotError as exc:
        release_details = f"published release version unavailable: {exc}"
    else:
        if not isinstance(release, dict):
            release_details = "published release version unavailable: latest release response was not an object"
        else:
            tag = release.get("tag_name")
            if isinstance(tag, str) and tag.strip() and not release.get("draft") and not release.get("prerelease"):
                release_version = tag.strip()
                release_url = release.get("html_url") or ""
                release_details = "version read from the latest published GitHub release"
            else:
                release_details = (
                    "published release version unavailable: latest release response had no usable published tag"
                )

    return {
        "declared_version": declared_version,
        "declared_source": "CMakeLists.txt",
        "declared_details": declared_details,
        "release_version": release_version,
        "release_source": "GitHub latest published release",
        "release_url": release_url,
        "release_details": release_details,
    }


def _labels(items):
    return sorted(item.get("name", "") for item in items or [] if item.get("name"))


def validation_run_metadata(repository: str, head_sha: str, *, runner=subprocess.run) -> dict:
    """Return metadata keyed by the exact check-run ID from the latest workflow attempt."""
    if not head_sha:
        return {}
    response = run_gh(
        f"repos/{repository}/actions/workflows/ci.yml/runs?head_sha={head_sha}&per_page=100",
        runner=runner,
    )
    runs = [
        item
        for item in response.get("workflow_runs", [])
        if item.get("head_sha") == head_sha
        and type(item.get("id")) is int
        and item.get("id") > 0
        and type(item.get("run_attempt")) is int
        and item.get("run_attempt") > 0
    ]
    if not runs:
        return {}

    def run_order(item):
        values = (item.get("run_number"), item.get("run_attempt"), item.get("id"))
        return tuple(value if type(value) is int and value > 0 else 0 for value in values)

    runs.sort(key=run_order, reverse=True)
    run = runs[0]
    run_id = run["id"]
    run_attempt = run["run_attempt"]
    jobs_response = run_gh(
        f"repos/{repository}/actions/runs/{run_id}/attempts/{run_attempt}/jobs?per_page=100",
        runner=runner,
    )
    base = {
        "workflow_run_id": run_id,
        "workflow_run_attempt": run_attempt,
        "workflow": run.get("name") or "ci",
        "event": run.get("event") or "unknown",
        "workflow_run_url": run.get("html_url") or "",
    }
    result = {}
    for job in jobs_response.get("jobs", []):
        name = (job.get("name") or "").lower()
        if name == "gpu":
            kind = "gpu_runtime"
        elif name in {"cuda-compile", "cuda compile"}:
            kind = "cuda_compile"
        elif name in {"cpu", "host tests", "host-tests"}:
            kind = "host_tests"
        else:
            continue
        check_run_url = job.get("check_run_url") or ""
        match = re.search(r"/check-runs/(\d+)$", check_run_url)
        if not match:
            continue
        check_run_id = int(match.group(1))
        status = job.get("status") or "unknown"
        conclusion = job.get("conclusion")
        state = (
            "pending"
            if status != "completed"
            else "success"
            if conclusion == "success"
            else "skipped"
            if conclusion == "skipped"
            else "failure"
            if conclusion in {"failure", "timed_out", "action_required"}
            else "unknown"
        )
        result[check_run_id] = {
            **base,
            "kind": kind,
            "state": state,
            "check_run_id": check_run_id,
            "check_run_url": check_run_url,
            "job_id": job.get("id"),
            "job_name": job.get("name") or "",
            "job_status": status,
            "job_conclusion": conclusion,
            "runner_name": job.get("runner_name"),
            "runner_id": job.get("runner_id"),
            "runner_group_name": job.get("runner_group_name"),
            "runner_labels": list(job.get("labels") or []),
            "device_identity": "not_reported",
        }
    return result


def workflow_evidence(repository: str, workflow_file: str, expected_sha: str = "", *, runner=subprocess.run) -> dict:
    """Read workflow evidence only when it matches the requested repository head."""
    suffix = f"?head_sha={expected_sha}&per_page=10" if expected_sha else "?per_page=10"
    response = run_gh(
        f"repos/{repository}/actions/workflows/{workflow_file}/runs{suffix}",
        runner=runner,
    )
    runs = response.get("workflow_runs", [])
    if expected_sha:
        runs = [item for item in runs if item.get("head_sha") == expected_sha]
    if not runs:
        return {
            "state": "unavailable",
            "head_sha": "",
            "expected_sha": expected_sha,
            "details": "No workflow run for the expected repository head was found.",
        }
    runs.sort(key=lambda item: (item.get("run_number") or 0, item.get("run_attempt") or 0), reverse=True)
    run = runs[0]
    status = run.get("status") or "unknown"
    conclusion = run.get("conclusion")
    if status != "completed":
        state = "pending"
    elif conclusion == "success":
        state = "success"
    elif conclusion == "skipped":
        state = "skipped"
    elif conclusion in {"failure", "cancelled", "timed_out", "action_required"}:
        state = "failure"
    else:
        state = "unknown"
    return {
        "state": state,
        "head_sha": run.get("head_sha") or "",
        "expected_sha": expected_sha,
        "source": run.get("name") or workflow_file,
        "url": run.get("html_url") or "",
        "details": f"Workflow run status={status}, conclusion={conclusion or 'none'}. Approval is not inferred.",
    }


def pull_request_workflow_evidence(
    repository: str, pr_number: int, head_sha: str, workflow_file: str, artifact_name: str, *, runner=subprocess.run
) -> dict:
    """Read an artifact only from a workflow run associated with this PR and exact head."""
    missing = {
        "state": "missing",
        "details": "No workflow run associated with this pull request head was found.",
    }
    if not head_sha:
        return missing
    response = run_gh(
        f"repos/{repository}/actions/workflows/{workflow_file}/runs?event=pull_request_target&per_page=100",
        runner=runner,
    )
    # pull_request_target runs execute against the base branch, so the run's
    # top-level head_sha is not the PR head. Bind through the associated PR.
    runs = [
        item
        for item in response.get("workflow_runs", [])
        if any(
            int(link.get("number") or 0) == pr_number and ((link.get("head") or {}).get("sha") == head_sha)
            for link in item.get("pull_requests") or []
        )
    ]
    if not runs:
        return missing
    runs.sort(key=lambda item: (int(item.get("run_number") or 0), int(item.get("run_attempt") or 0)), reverse=True)
    run = runs[0]
    source = run.get("name") or workflow_file
    url = run.get("html_url") or ""
    result_base = {"source": f"{source} run {run.get('id')}", "url": url}
    if run.get("status") != "completed":
        return {**result_base, "state": "pending", "details": "The matching workflow run is still in progress."}
    if run.get("conclusion") != "success":
        return {
            **result_base,
            "state": "failed",
            "details": f"Matching workflow run concluded {run.get('conclusion') or 'without a conclusion'}.",
        }

    run_id = run.get("id")
    if not isinstance(run_id, int):
        return {**result_base, "state": "malformed", "details": "Matching workflow run has no numeric ID."}
    artifacts = run_gh(f"repos/{repository}/actions/runs/{run_id}/artifacts?per_page=100", runner=runner)
    matches = [
        item for item in artifacts.get("artifacts", []) if item.get("name") == artifact_name and not item.get("expired")
    ]
    if not matches:
        return {
            **result_base,
            "state": "missing",
            "details": "The matching workflow run has no retained evidence artifact.",
        }
    artifact_id = matches[0].get("id")
    if not isinstance(artifact_id, int):
        return {**result_base, "state": "malformed", "details": "Evidence artifact has no numeric ID."}

    # gh run download follows GitHub's signed artifact redirect and extracts
    # the ZIP. No repository code from the pull request is executed.
    with tempfile.TemporaryDirectory(prefix="steward-evidence-") as temporary:
        command = ["gh", "run", "download", str(run_id), "--name", artifact_name, "--dir", temporary]
        try:
            downloaded = runner(command, capture_output=True, text=True, check=False)
        except OSError as exc:
            return {**result_base, "state": "missing", "details": f"Artifact download unavailable: {exc}"}
        if downloaded.returncode:
            detail = (downloaded.stderr or downloaded.stdout or "download failed").strip()[:300]
            return {**result_base, "state": "missing", "details": f"Artifact download failed: {detail}"}
        candidates = sorted(Path(temporary).glob("*.json"))
        if len(candidates) != 1:
            return {
                **result_base,
                "state": "malformed",
                "details": "Expected exactly one JSON evidence file in the artifact.",
            }
        try:
            evidence = json.loads(candidates[0].read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return {**result_base, "state": "malformed", "details": f"Evidence JSON could not be read: {exc}"}
    return {**result_base, "state": "success", "evidence": evidence}


def build_snapshot(repository: str, root: Path, *, runner=subprocess.run) -> dict:
    if not re.fullmatch(r"[^/]+/[^/]+", repository):
        raise SnapshotError("repository must use owner/name form")
    repo = run_gh(f"repos/{repository}", runner=runner)
    issue_rows = run_gh(
        f"repos/{repository}/issues?state=all&per_page=100",
        paginate=True,
        runner=runner,
    )
    pr_rows = run_gh(
        f"repos/{repository}/pulls?state=all&per_page=100",
        paginate=True,
        runner=runner,
    )

    issues = []
    for item in issue_rows:
        if item.get("pull_request"):
            continue
        number = int(item["number"])
        body = item.get("body") or ""
        issues.append(
            {
                "number": number,
                "title": item.get("title") or "",
                "body": body,
                "state": item.get("state") or "unknown",
                "url": item.get("html_url") or "",
                "labels": _labels(item.get("labels")),
                "assignees": sorted(user.get("login", "") for user in item.get("assignees") or []),
                "updated_at": item.get("updated_at") or "",
                "dependency_numbers": issue_dependencies(body, number),
                "acceptance_criteria": criteria_from_body(body),
                "acceptance_criteria_status": acceptance_criteria_status_from_body(body),
                "linked_pr_numbers": [],
            }
        )
        timeline = run_gh(f"repos/{repository}/issues/{number}/timeline?per_page=100", paginate=True, runner=runner)
        verified_prs = set()
        for event in timeline if isinstance(timeline, list) else []:
            source_issue = (event.get("source") or {}).get("issue") or {}
            if (
                event.get("event") == "cross-referenced"
                and source_issue.get("pull_request")
                and type(source_issue.get("number")) is int
            ):
                verified_prs.add(source_issue["number"])
        issues[-1]["linked_pr_numbers"] = sorted(verified_prs)

    pull_requests = []
    for item in pr_rows:
        number = int(item["number"])
        head_sha = (item.get("head") or {}).get("sha") or ""
        body = item.get("body") or ""
        linked = []
        checks = []
        if head_sha:
            response = run_gh(
                f"repos/{repository}/commits/{head_sha}/check-runs?per_page=100",
                runner=runner,
            )
            for check in response.get("check_runs", []):
                checks.append(
                    {
                        "name": check.get("name") or "",
                        "status": check.get("status") or "unknown",
                        "conclusion": check.get("conclusion"),
                        "head_sha": head_sha,
                        "url": check.get("html_url") or "",
                    }
                )
        pull_requests.append(
            {
                "number": number,
                "title": item.get("title") or "",
                "body": body,
                "state": item.get("state") or "unknown",
                "merged": bool(item.get("merged_at")),
                "merge_state": "merged"
                if item.get("merged_at")
                else "open"
                if item.get("state") == "open"
                else "closed_unmerged"
                if item.get("state") == "closed"
                else "unknown",
                "merged_at": item.get("merged_at") or "",
                "draft": bool(item.get("draft")),
                "url": item.get("html_url") or "",
                "head_sha": head_sha,
                "linked_issue_numbers": linked,
                "checks": checks,
                "review_decision": pull_request_review_decision(repository, number, runner=runner),
                "updated_at": item.get("updated_at") or "",
            }
        )

    default_branch = repo.get("default_branch") or ""
    branch = run_gh(f"repos/{repository}/branches/{default_branch}", runner=runner) if default_branch else {}
    observed_sha = (branch.get("commit") or {}).get("sha") or ""
    validations = []
    run_metadata = validation_run_metadata(repository, observed_sha, runner=runner) if observed_sha else {}
    for _, metadata in sorted(run_metadata.items()):
        validations.append(
            {
                "kind": metadata["kind"],
                "state": metadata["state"],
                "head_sha": observed_sha,
                "source": f"default branch {metadata['job_name']}",
                "url": metadata["check_run_url"],
                "details": metadata["job_conclusion"] or metadata["job_status"],
                "metadata": metadata,
            }
        )
    integration_evidence = {
        "label_review": workflow_evidence(repository, "labels.yml", observed_sha, runner=runner),
        "issue_landing": workflow_evidence(repository, "landing.yml", observed_sha, runner=runner),
    }
    pull_request_integrations = {}
    for pr in pull_requests:
        number = pr["number"]
        head_sha = pr["head_sha"]
        pull_request_integrations[str(number)] = {
            "pr_confidence": pull_request_workflow_evidence(
                repository, number, head_sha, "confidence.yml", "confidence-evidence", runner=runner
            ),
            "pr_scope_guard": pull_request_workflow_evidence(
                repository, number, head_sha, "scopeguard.yml", "scopeguard-evidence", runner=runner
            ),
        }
    file_skips = []
    benchmark_skips = []
    files = load_repository_files(root, skipped_files=file_skips)
    benchmark_results = load_benchmark_results(root, skipped_files=benchmark_skips)
    return {
        "repository": repository,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_ingestion": {"complete": not file_skips, "skipped": file_skips},
        "benchmark_ingestion": {"complete": not benchmark_skips, "skipped": benchmark_skips},
        "head_sha": observed_sha,
        "integration_evidence": integration_evidence,
        "pull_request_integrations": pull_request_integrations,
        "issues": issues,
        "pull_requests": pull_requests,
        "validations": validations,
        "version_evidence": load_version_evidence(repository, root, runner=runner),
        "benchmark_results": benchmark_results,
        "files": files,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("steward-snapshot.json"))
    args = parser.parse_args(argv)
    if not args.repository:
        parser.error("--repository or GITHUB_REPOSITORY is required")
    try:
        snapshot = build_snapshot(args.repository, args.root)
        args.output.write_text(
            json.dumps(snapshot, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (OSError, SnapshotError, ValueError) as exc:
        print(f"steward snapshot: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
