# CUDA Repository Steward architecture

## Purpose

The Repository Steward is a read-only reporting application. It coordinates
repository evidence without replacing GitHub Issues, GitHub Actions, or the
existing approval-gated workflows.

The deterministic path has two stages:

1. Snapshot collection reads GitHub and the checked-out repository.
2. Report generation evaluates the snapshot without network access.

This boundary keeps report logic deterministic and independently testable.
The optional model summary is a separate network operation. When enabled, it
sends the serialized report, which can contain issue, pull-request, and
repository data, to the configured model provider. Enable it only when that
data transfer is acceptable.

## Data flow

```text
GitHub API + checked-out repository
              |
              v
 engine.github_snapshot
   read-only collection
              |
              v
       snapshot JSON
              |
              v
     engine.steward
   deterministic analysis
              |
              v
         report JSON
              |
              v
    optional model summary
       outbound HTTPS
       advisory prose only
```

The snapshot is the handoff contract. The deterministic report engine must not
fetch live state, execute pull-request code, or mutate GitHub. A saved snapshot
can be replayed locally to reproduce the deterministic report. The optional
model summary is not part of that offline replay.

## Module boundaries

| Module | Responsibility | Authority |
| --- | --- | --- |
| Issue Tracking | Ownership, activity, dependencies, linked PR state, acceptance criteria, closure candidates | Read-only |
| Label Review integration | Record workflow run state and exact-head evidence; approval status remains unasserted | Read-only adapter |
| Issue Landing integration | Record workflow run state and exact-head evidence; approval status remains unasserted | Read-only adapter |
| PR Scope Guard and PR Confidence | Retain per-PR advisory findings and evidence | Read-only adapter |
| Repository Health | Check supplied Markdown links, JSON, workflow YAML, and local action references | Read-only |
| GPU Validation | Normalize host tests, CUDA compilation, and GPU runtime evidence | Read-only |
| Benchmark Integrity | Validate benchmark provenance and measurement completeness | Read-only |
| Release Readiness | Evaluate required evidence, docs, health, benchmarks, and version consistency | Read-only |
| Model Integration | Optionally summarize an already-generated report through a configured provider | Advisory only; network access |

The Steward currently consumes evidence from Label Review, Issue Landing,
PR Confidence, and PR Scope Guard. Squash Merge and Rebase Agent remain
separate systems without snapshot adapters; their Steward report states are
unavailable. The coordinator does not reimplement their workflows or invoke
their write paths.

## Snapshot contract

The collector emits a JSON object containing repository identity, a
timezone-aware collection timestamp, the observed default-branch SHA, issues,
pull requests, validation evidence, repository files, and optional benchmark,
version, and workflow-integration evidence.

Evidence must retain its source, URL, observed commit SHA, and expected commit
SHA where applicable. Missing, malformed, stale, skipped, pending, and failed
states must remain distinguishable. Workflow run state is not proof that an
Environment approval occurred. Approval status remains `not_asserted` unless
a trusted source explicitly supplies an approval decision. In particular:

- A closed pull request is not assumed to be merged.
- A skipped GPU job is not a successful GPU validation.
- An unavailable review decision remains unknown.
- Workflow evidence for a different head SHA is stale, not current.
- A valid benchmark record is not authorization to publish a performance claim.

The report stage consumes this contract and produces module results, findings,
and a consolidated evidence list. Module functions should accept ordinary
Python data and avoid GitHub client dependencies so unit tests can exercise
them with fixtures.

## Permission model

| Operation | Steward behavior |
| --- | --- |
| Read repository, issue, PR, check, and workflow state | Allowed with read-only credentials |
| Generate or upload a report artifact | Allowed |
| Produce model-assisted explanations | Optional, explicitly requested, advisory, and network-enabled |
| Apply labels or change issue/PR metadata | Not performed by the report engine |
| Approve, merge, rebase, or close issues | Not performed by the report engine |
| Publish a release | Not performed by the report engine |

The existing dedicated workflows retain their own permissions and approval
gates. Any future integration must consume their resulting evidence without
bypassing those gates. AI output cannot override deterministic checks or grant
permission to act.

## Testing strategy

- Unit-test each analysis module with deterministic dictionaries and fixtures.
- Test snapshot collection with a fake GitHub CLI runner. Assert the exact
  read-only endpoints and preserve unknown responses as unknown.
- Test snapshot-to-report behavior, including stale-head evidence, skipped GPU
  validation, incomplete benchmark provenance, and disabled model integration.
- Assert the scheduled workflow grants only the read permissions it needs and
  uploads the snapshot and report as artifacts.
- Keep hardware-dependent GPU execution separate from CPU-only tests. A skipped
  device test must never be counted as a pass.

## Extension rule

Add a new capability as a pure analysis module plus a snapshot adapter only
when it needs new source evidence. Keep the module independently testable.
Do not add write permissions to the scheduled reporting workflow. If a future
maintainer-approved action is required, it belongs in a dedicated workflow with
an explicit approval boundary, not in the report coordinator.
