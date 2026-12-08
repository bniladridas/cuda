import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.github_snapshot import build_snapshot
from engine.steward import build_report


class StewardEndToEndTests(unittest.TestCase):
    def test_snapshot_to_report_preserves_evidence_and_read_only_boundaries(self):
        head_sha = "a" * 40
        issue = {
            "number": 12,
            "title": "Add a deterministic integration test",
            "body": "## Acceptance Criteria\n- CPU tests pass",
            "state": "open",
            "html_url": "https://example.invalid/issues/12",
            "labels": [{"name": "enhancement"}],
            "assignees": [{"login": "maintainer"}],
            "updated_at": "2026-11-23T10:00:00Z",
        }
        responses = {
            "repos/example/cuda": {"default_branch": "main"},
            "repos/example/cuda/releases/latest": {
                "tag_name": "v0.1.0",
                "html_url": "https://example.invalid/releases/v0.1.0",
                "draft": False,
                "prerelease": False,
            },
            "repos/example/cuda/issues?state=all&per_page=100": [[issue]],
            "repos/example/cuda/issues/12/timeline?per_page=100": [],
            "repos/example/cuda/pulls?state=all&per_page=100": [[]],
            "repos/example/cuda/branches/main": {"commit": {"sha": head_sha}},
            f"repos/example/cuda/commits/{head_sha}/check-runs?per_page=100": {
                "check_runs": [
                    {"id": 101, "name": "CPU", "status": "completed", "conclusion": "success"},
                    {"id": 102, "name": "GPU", "status": "completed", "conclusion": "skipped"},
                ]
            },
            f"repos/example/cuda/actions/workflows/ci.yml/runs?head_sha={head_sha}&per_page=100": {
                "workflow_runs": [
                    {"id": 7, "run_number": 3, "run_attempt": 1, "head_sha": head_sha, "name": "CI", "event": "push"}
                ]
            },
            "repos/example/cuda/actions/runs/7/attempts/1/jobs?per_page=100": {
                "jobs": [
                    {
                        "id": 70,
                        "name": "CPU",
                        "status": "completed",
                        "conclusion": "success",
                        "check_run_url": "https://api.github.com/repos/example/cuda/check-runs/101",
                        "runner_name": "ubuntu",
                        "labels": ["ubuntu-latest"],
                    },
                    {
                        "id": 71,
                        "name": "GPU",
                        "status": "completed",
                        "conclusion": "skipped",
                        "check_run_url": "https://api.github.com/repos/example/cuda/check-runs/102",
                        "runner_name": None,
                        "labels": ["ubuntu-latest"],
                    },
                ]
            },
            f"repos/example/cuda/actions/workflows/labels.yml/runs?head_sha={head_sha}&per_page=10": {
                "workflow_runs": [
                    {"status": "completed", "conclusion": "success", "head_sha": head_sha, "name": "Label Review"}
                ]
            },
            f"repos/example/cuda/actions/workflows/landing.yml/runs?head_sha={head_sha}&per_page=10": {
                "workflow_runs": [
                    {"status": "completed", "conclusion": "success", "head_sha": head_sha, "name": "Issue Landing"}
                ]
            },
        }

        def runner(command, **kwargs):
            path = command[-1]
            if path not in responses:
                self.fail(f"Unexpected GitHub CLI request: {path}")
            value = responses[path]
            return SimpleNamespace(returncode=0, stdout=json.dumps(value), stderr="")

        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "CMakeLists.txt").write_text(
                "project(cuda_kernels VERSION 0.1.0 LANGUAGES CXX)\n", encoding="utf-8"
            )
            with (
                patch("engine.github_snapshot.load_repository_files", return_value={"README.md": "# Example\n"}),
                patch("engine.github_snapshot.load_benchmark_results", return_value=[]),
            ):
                snapshot = build_snapshot("example/cuda", Path(temporary), runner=runner)

        report = build_report(snapshot)
        self.assertEqual(snapshot["head_sha"], head_sha)
        self.assertEqual(snapshot["version_evidence"]["declared_version"], "0.1.0")
        self.assertEqual(snapshot["version_evidence"]["release_version"], "v0.1.0")
        self.assertEqual(snapshot["issues"][0]["number"], 12)
        self.assertEqual(report["modules"]["validation"]["evidence"][0]["state"], "success")
        gpu = next(item for item in report["modules"]["validation"]["evidence"] if item["kind"] == "gpu_runtime")
        self.assertEqual(gpu["state"], "skipped")
        self.assertEqual(gpu["observed_sha"], head_sha)
        self.assertEqual(gpu["expected_sha"], head_sha)
        self.assertTrue(gpu["current"])
        self.assertEqual(report["modules"]["integrations"]["mode"], "read_only")
        self.assertFalse(report["modules"]["integrations"]["mutations_performed"])
        label_review = report["modules"]["integrations"]["integrations"]["label_review"]
        self.assertEqual(label_review["state"], "success")
        self.assertEqual(label_review["approval_status"], "not_asserted")
        self.assertFalse(label_review["coordinator_write_performed"])
        self.assertFalse(report["modules"]["release_readiness"]["ready"])
        self.assertFalse(report["modules"]["model_integration"]["enabled"])

    def test_scheduled_workflow_has_read_only_permissions_and_artifact_output(self):
        root = Path(__file__).resolve().parents[2]
        workflow = (root / ".github" / "workflows" / "steward.yml").read_text(encoding="utf-8")
        self.assertIn("contents: read", workflow)
        self.assertIn("issues: read", workflow)
        self.assertIn("pull-requests: read", workflow)
        self.assertIn("checks: read", workflow)
        self.assertIn("actions: read", workflow)
        self.assertIn("actions/upload-artifact@v7", workflow)
        self.assertNotIn("contents: write", workflow)
        self.assertNotIn("issues: write", workflow)
        self.assertNotIn("pull-requests: write", workflow)

    def test_unified_report_keeps_health_and_pr_evidence_advisory(self):
        head_sha = "b" * 40
        confidence = {
            "rubric_version": 1,
            "head_sha": head_sha,
            "score": 4,
            "categories": ["tests"],
            "blockers": [],
            "notes": [],
            "pr": {"number": 21},
            "files": {"available": True, "truncated": False},
            "checks": {"available": True, "truncated": False},
            "review": {"available": True, "threads_truncated": False},
        }
        scope = {
            "version": 1,
            "pr_number": 21,
            "head_sha": head_sha,
            "coverage": {"complete": True, "expected_files": 2, "fetched_files": 2},
            "files": ["engine/steward.py", "tests/test_end_to_end.py"],
            "findings": [{"code": "scope.advisory"}],
            "counts": {"errors": 0, "warnings": 1},
        }
        report = build_report(
            {
                "repository": "example/cuda",
                "head_sha": head_sha,
                "generated_at": "2026-12-01T12:00:00Z",
                "issues": [],
                "pull_requests": [{"number": 21, "head_sha": head_sha}],
                "pull_request_integrations": {
                    "21": {
                        "pr_confidence": {"workflow_state": "success", "evidence": confidence},
                        "pr_scope_guard": {"workflow_state": "success", "evidence": scope},
                    }
                },
                "integration_evidence": {
                    "label_review": {"state": "success", "head_sha": head_sha, "expected_sha": head_sha},
                    "issue_landing": {"state": "success", "head_sha": head_sha, "expected_sha": head_sha},
                },
                "files": {"README.md": "[missing](docs/not-present.md)"},
                "validations": [
                    {
                        "kind": "gpu_runtime",
                        "state": "skipped",
                        "head_sha": head_sha,
                        "source": "CI",
                        "details": "No GPU runner was available.",
                    }
                ],
            }
        )

        modules = report["modules"]
        integrations = modules["integrations"]
        self.assertEqual(modules["repository_health"]["finding_count"], 1)
        self.assertEqual(modules["repository_health"]["findings"][0]["code"], "docs.link_missing")
        self.assertTrue(any(item["code"] == "docs.link_missing" for item in report["findings"]))
        self.assertEqual(
            integrations["integrations"]["pr_confidence"]["pull_requests"]["21"]["state"],
            "current",
        )
        self.assertEqual(
            integrations["integrations"]["pr_scope_guard"]["pull_requests"]["21"]["state"],
            "current",
        )
        self.assertEqual(integrations["integrations"]["label_review"]["approval_status"], "not_asserted")
        self.assertEqual(integrations["integrations"]["issue_landing"]["approval_status"], "not_asserted")
        self.assertTrue(integrations["integrations"]["squash_merge"]["approval_required"])
        self.assertTrue(integrations["integrations"]["rebase_agent"]["approval_required"])
        self.assertFalse(integrations["mutations_performed"])
        self.assertTrue(all(not item["coordinator_write_performed"] for item in integrations["integrations"].values()))
        self.assertFalse(modules["release_readiness"]["ready"])
        gpu = next(item for item in modules["validation"]["evidence"] if item["kind"] == "gpu_runtime")
        self.assertEqual(gpu["state"], "skipped")
        self.assertFalse(modules["model_integration"]["enabled"])


if __name__ == "__main__":
    unittest.main()
