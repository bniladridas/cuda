import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import github_snapshot
from engine.github_snapshot import (
    SnapshotError,
    acceptance_criteria_status_from_body,
    criteria_from_body,
    issue_dependencies,
    load_benchmark_results,
    load_repository_files,
    load_version_evidence,
    pull_request_review_decision,
    run_gh,
    validation_run_metadata,
    workflow_evidence,
)


class SnapshotAdapterTests(unittest.TestCase):
    def test_acceptance_criteria_extraction(self):
        body = """## Overview
text
## Acceptance Criteria
- [ ] CPU tests
- GPU evidence
## Notes
- not included"""
        self.assertEqual(criteria_from_body(body), ["CPU tests", "GPU evidence"])

    def test_dependency_extraction_is_sorted_and_excludes_self(self):
        self.assertEqual(issue_dependencies("Depends on #8 and #3, also #8", 3), [8])

    def test_version_evidence_uses_cmake_version_and_latest_published_release(self):
        with tempfile.TemporaryDirectory() as temporary:
            Path(temporary, "CMakeLists.txt").write_text(
                "project(cuda_kernels VERSION 0.1.0 LANGUAGES CXX)\n", encoding="utf-8"
            )
            payload = {
                "tag_name": "v0.1.0",
                "html_url": "https://github.com/example/repo/releases/tag/v0.1.0",
                "draft": False,
                "prerelease": False,
            }

            def runner(command, **kwargs):
                self.assertEqual(command[-1], "repos/example/repo/releases/latest")
                return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

            result = load_version_evidence("example/repo", Path(temporary), runner=runner)

        self.assertEqual(result["declared_version"], "0.1.0")
        self.assertEqual(result["release_version"], "v0.1.0")
        self.assertEqual(result["release_url"], payload["html_url"])

    def test_version_evidence_keeps_missing_release_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            Path(temporary, "CMakeLists.txt").write_text(
                "project(cuda_kernels VERSION 0.1.0 LANGUAGES CXX)\n", encoding="utf-8"
            )

            def runner(*args, **kwargs):
                return SimpleNamespace(returncode=1, stdout="", stderr="HTTP 404 Not Found")

            result = load_version_evidence("example/repo", Path(temporary), runner=runner)

        self.assertEqual(result["declared_version"], "0.1.0")
        self.assertIsNone(result["release_version"])
        self.assertIn("404", result["release_details"])

    def test_version_evidence_handles_malformed_release_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            Path(temporary, "CMakeLists.txt").write_text(
                "project(cuda_kernels VERSION 0.1.0 LANGUAGES CXX)\n", encoding="utf-8"
            )

            def runner(*args, **kwargs):
                return SimpleNamespace(returncode=0, stdout="[]", stderr="")

            result = load_version_evidence("example/repo", Path(temporary), runner=runner)

        self.assertEqual(result["declared_version"], "0.1.0")
        self.assertIsNone(result["release_version"])
        self.assertIn("not an object", result["release_details"])

    def test_version_evidence_does_not_infer_missing_project_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            Path(temporary, "CMakeLists.txt").write_text("project(cuda_kernels LANGUAGES CXX)\n", encoding="utf-8")

            def runner(*args, **kwargs):
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"tag_name": "v0.1.0", "draft": False, "prerelease": False}),
                    stderr="",
                )

            result = load_version_evidence("example/repo", Path(temporary), runner=runner)

        self.assertIsNone(result["declared_version"])
        self.assertEqual(result["release_version"], "v0.1.0")
        self.assertIn("no literal project(VERSION ...)", result["declared_details"])

    def test_benchmark_results_are_loaded_from_results_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmarks" / "results"
            results.mkdir(parents=True)
            record = {"git_commit": "a" * 40, "gpu": "test"}
            (results / "run.json").write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(load_benchmark_results(root), [record])

    def test_invalid_benchmark_json_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmarks" / "results"
            results.mkdir(parents=True)
            (results / "broken.json").write_text("{", encoding="utf-8")
            skipped = []
            self.assertEqual(load_benchmark_results(root, skipped_files=skipped), [])
            self.assertIn("invalid or unreadable JSON", skipped[0]["reason"])

    def test_benchmark_result_accepts_exact_byte_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmarks" / "results"
            results.mkdir(parents=True)
            (results / "exact.json").write_text("{}", encoding="utf-8")
            skipped = []
            with (
                patch.object(github_snapshot, "MAX_BENCHMARK_RESULT_FILE_BYTES", 2),
                patch.object(github_snapshot, "MAX_BENCHMARK_RESULT_TOTAL_BYTES", 2),
            ):
                loaded = load_benchmark_results(root, skipped_files=skipped)
            self.assertEqual(loaded, [{}])
            self.assertEqual(skipped, [])

    def test_benchmark_result_limits_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmarks" / "results"
            results.mkdir(parents=True)
            (results / "a.json").write_text("{}", encoding="utf-8")
            (results / "b.json").write_text("x" * 20, encoding="utf-8")
            skipped = []
            with patch.object(github_snapshot, "MAX_BENCHMARK_RESULT_FILE_BYTES", 10):
                loaded = load_benchmark_results(root, skipped_files=skipped)
            self.assertEqual(loaded, [{}])
            self.assertEqual(skipped[0]["path"], "benchmarks/results/b.json")

    def test_benchmark_result_aggregate_and_count_limits_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmarks" / "results"
            results.mkdir(parents=True)
            for name in ("a.json", "b.json", "c.json"):
                (results / name).write_text("{}", encoding="utf-8")
            skipped = []
            with patch.object(github_snapshot, "MAX_BENCHMARK_RESULT_TOTAL_BYTES", 3):
                loaded = load_benchmark_results(root, skipped_files=skipped)
            self.assertEqual(loaded, [{}])
            self.assertEqual(len(skipped), 2)

    def test_benchmark_result_file_count_limit_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmarks" / "results"
            results.mkdir(parents=True)
            for name in ("a.json", "b.json", "c.json"):
                (results / name).write_text("{}", encoding="utf-8")
            skipped = []
            with patch.object(github_snapshot, "MAX_BENCHMARK_RESULT_FILES", 2):
                loaded = load_benchmark_results(root, skipped_files=skipped)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(len(skipped), 1)

    def test_workflow_run_success_is_not_approval_evidence(self):
        payload = {
            "workflow_runs": [
                {
                    "status": "completed",
                    "conclusion": "success",
                    "head_sha": "abc",
                    "name": "Label Review",
                    "html_url": "https://example.invalid/run/1",
                }
            ]
        }

        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        result = workflow_evidence("example/repo", "labels.yml", runner=runner)
        self.assertEqual(result["state"], "success")
        self.assertEqual(result["head_sha"], "abc")
        self.assertIn("Approval is not inferred", result["details"])

    def test_missing_workflow_run_is_unavailable(self):
        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout='{"workflow_runs": []}', stderr="")

        result = workflow_evidence("example/repo", "landing.yml", runner=runner)
        self.assertEqual(result["state"], "unavailable")

    def test_validation_metadata_is_bound_to_exact_check_run_and_attempt(self):
        responses = [
            {
                "workflow_runs": [
                    {
                        "id": 42,
                        "run_number": 9,
                        "run_attempt": 2,
                        "head_sha": "abc",
                        "name": "ci",
                        "event": "push",
                        "html_url": "https://example.invalid/actions/runs/42",
                    }
                ]
            },
            {
                "jobs": [
                    {
                        "id": 99,
                        "name": "gpu",
                        "status": "completed",
                        "conclusion": "success",
                        "check_run_url": "https://api.github.com/repos/example/repo/check-runs/1234",
                        "runner_name": "ephemeral-gpu-1",
                        "runner_id": 7,
                        "runner_group_name": "NVIDIA",
                        "labels": ["self-hosted", "linux", "nvidia"],
                    }
                ]
            },
        ]

        def runner(command, **kwargs):
            if "attempts/2/jobs" in command[-1]:
                self.assertIn("actions/runs/42/attempts/2/jobs", command[-1])
            return SimpleNamespace(returncode=0, stdout=json.dumps(responses.pop(0)), stderr="")

        result = validation_run_metadata("example/repo", "abc", runner=runner)
        gpu = result[1234]
        self.assertEqual(gpu["kind"], "gpu_runtime")
        self.assertEqual(gpu["state"], "success")
        self.assertEqual(gpu["workflow_run_id"], 42)
        self.assertEqual(gpu["workflow_run_attempt"], 2)
        self.assertEqual(gpu["runner_name"], "ephemeral-gpu-1")
        self.assertEqual(gpu["runner_labels"], ["self-hosted", "linux", "nvidia"])
        self.assertEqual(gpu["device_identity"], "not_reported")

    def test_validation_metadata_omits_jobs_without_exact_check_run_ids(self):
        responses = [
            {"workflow_runs": [{"id": 42, "run_number": 9, "run_attempt": 1, "head_sha": "abc"}]},
            {"jobs": [{"id": 99, "name": "cpu", "status": "completed", "conclusion": "success"}]},
        ]

        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=json.dumps(responses.pop(0)), stderr="")

        self.assertEqual(validation_run_metadata("example/repo", "abc", runner=runner), {})

    def test_validation_metadata_ignores_runs_for_other_commits(self):
        payload = {
            "workflow_runs": [
                {
                    "id": 41,
                    "head_sha": "different",
                }
            ]
        }

        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        self.assertEqual(validation_run_metadata("example/repo", "abc", runner=runner), {})

    def test_gh_errors_fail_closed(self):
        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="denied")

        with self.assertRaises(SnapshotError):
            run_gh("repos/example/repo", runner=runner)

    def test_invalid_json_fails_closed(self):
        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout="not-json", stderr="")

        with self.assertRaises(SnapshotError):
            run_gh("repos/example/repo", runner=runner)

    def test_acceptance_criteria_status_preserves_unchecked_and_unmarked_items(self):
        body = """## Acceptance Criteria
- [x] CPU tests
- [ ] GPU runtime
- ordinary documentation bullet
## Notes
- ignored"""
        self.assertEqual(acceptance_criteria_status_from_body(body), [True, False, None])

    def test_workflow_evidence_requires_exact_head_when_requested(self):
        payload = {
            "workflow_runs": [
                {"status": "completed", "conclusion": "success", "head_sha": "old", "run_number": 9},
                {"status": "completed", "conclusion": "failure", "head_sha": "new", "run_number": 8},
            ]
        }
        calls = []

        def runner(command, **kwargs):
            calls.append(command[-1])
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        result = workflow_evidence("example/repo", "labels.yml", "new", runner=runner)
        self.assertEqual(result["head_sha"], "new")
        self.assertEqual(result["expected_sha"], "new")
        self.assertEqual(result["state"], "failure")
        self.assertIn("head_sha=new", calls[0])

    def test_workflow_evidence_does_not_fall_back_to_an_old_success(self):
        payload = {"workflow_runs": [{"status": "completed", "conclusion": "success", "head_sha": "old"}]}

        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        result = workflow_evidence("example/repo", "landing.yml", "new", runner=runner)
        self.assertEqual(result["state"], "unavailable")
        self.assertEqual(result["expected_sha"], "new")

    def test_review_decision_uses_github_graphql_and_fails_closed(self):
        payload = {"data": {"repository": {"pullRequest": {"reviewDecision": "CHANGES_REQUESTED"}}}}

        def runner(command, **kwargs):
            self.assertEqual(command[2], "graphql")
            self.assertIn("reviewDecision", command[4])
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        self.assertEqual(pull_request_review_decision("example/repo", 12, runner=runner), "changes_requested")

        def denied(*args, **kwargs):
            return SimpleNamespace(returncode=1, stdout="", stderr="denied")

        self.assertEqual(pull_request_review_decision("example/repo", 12, runner=denied), "unknown")

    def create_tracked_markdown_files(self, root, files):
        root.mkdir(parents=True)
        for name, content in files.items():
            if isinstance(content, bytes):
                (root / name).write_bytes(content)
            else:
                (root / name).write_text(content, encoding="utf-8")
        subprocess.run(["git", "init", str(root)], capture_output=True, check=True)
        subprocess.run(["git", "-C", str(root), "add", "--all"], capture_output=True, check=True)

    def test_snapshot_file_count_limit_accepts_exact_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            self.create_tracked_markdown_files(root, {"a.md": "a", "b.md": "b"})
            with patch.object(github_snapshot, "MAX_SNAPSHOT_FILES", 2):
                self.assertEqual(load_repository_files(root), {"a.md": "a", "b.md": "b"})

    def test_snapshot_file_count_limit_rejects_first_file_over_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            self.create_tracked_markdown_files(root, {"a.md": "a", "b.md": "b", "c.md": "c"})
            skipped = []
            with patch.object(github_snapshot, "MAX_SNAPSHOT_FILES", 2):
                loaded = load_repository_files(root, skipped_files=skipped)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(skipped[0]["path"], "c.md")

    def test_snapshot_per_file_limit_accepts_exact_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            content = "a" * github_snapshot.MAX_SNAPSHOT_FILE_BYTES
            self.create_tracked_markdown_files(root, {"exact.md": content})
            self.assertEqual(load_repository_files(root), {"exact.md": content})

    def test_snapshot_per_file_limit_rejects_first_byte_over_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            content = "a" * (github_snapshot.MAX_SNAPSHOT_FILE_BYTES + 1)
            self.create_tracked_markdown_files(root, {"oversized.md": content})
            skipped = []
            self.assertEqual(load_repository_files(root, skipped_files=skipped), {})
            self.assertIn("per-file byte limit", skipped[0]["reason"])

    def test_snapshot_aggregate_byte_limit_accepts_exact_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            self.create_tracked_markdown_files(root, {"a.md": "ab", "b.md": "cde"})
            with (
                patch.object(github_snapshot, "MAX_SNAPSHOT_FILE_BYTES", 10),
                patch.object(github_snapshot, "MAX_SNAPSHOT_TOTAL_BYTES", 5),
            ):
                self.assertEqual(load_repository_files(root), {"a.md": "ab", "b.md": "cde"})

    def test_snapshot_aggregate_byte_limit_rejects_first_file_over_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            self.create_tracked_markdown_files(root, {"a.md": "ab", "b.md": "cdef"})
            skipped = []
            with (
                patch.object(github_snapshot, "MAX_SNAPSHOT_FILE_BYTES", 10),
                patch.object(github_snapshot, "MAX_SNAPSHOT_TOTAL_BYTES", 5),
            ):
                loaded = load_repository_files(root, skipped_files=skipped)
            self.assertEqual(loaded, {"a.md": "ab"})
            self.assertIn("aggregate byte limit", skipped[0]["reason"])

    def test_snapshot_aggregate_limit_skips_before_opening_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            self.create_tracked_markdown_files(root, {"a.md": "ab", "b.md": "cdef"})
            original_open = Path.open
            opened = []

            def record_open(path, *args, **kwargs):
                opened.append(path.name)
                return original_open(path, *args, **kwargs)

            skipped = []
            with (
                patch.object(github_snapshot, "MAX_SNAPSHOT_FILE_BYTES", 10),
                patch.object(github_snapshot, "MAX_SNAPSHOT_TOTAL_BYTES", 5),
                patch.object(Path, "open", autospec=True, side_effect=record_open),
            ):
                loaded = load_repository_files(root, skipped_files=skipped)
            self.assertEqual(loaded, {"a.md": "ab"})
            self.assertEqual(opened, ["a.md"])
            self.assertEqual(skipped[0]["path"], "b.md")
            self.assertIn("aggregate byte limit", skipped[0]["reason"])

    def test_invalid_utf8_files_are_reported_as_skipped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            self.create_tracked_markdown_files(root, {"bad.md": bytes([0xFF])})
            skipped = []
            self.assertEqual(load_repository_files(root, skipped_files=skipped), {})
            self.assertEqual(skipped[0]["reason"], "invalid UTF-8")

    def assert_tracked_symlink_rejected(self, target_kind):
        with tempfile.TemporaryDirectory() as temporary:
            temporary_root = Path(temporary)
            root = temporary_root / "repo"
            docs = root / "docs"
            docs.mkdir(parents=True)
            link = docs / "linked.md"
            if target_kind == "in_repository":
                target = docs / "target.md"
                target.write_text("repository content", encoding="utf-8")
            elif target_kind == "outside_repository":
                target = temporary_root / "outside.md"
                target.write_text("outside content", encoding="utf-8")
            else:
                target = docs / "missing.md"
            link.symlink_to(target)
            subprocess.run(
                ["git", "init", str(root)],
                capture_output=True,
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(root), "add", "--all"],
                capture_output=True,
                check=True,
            )
            with self.assertRaisesRegex(SnapshotError, "symlink"):
                load_repository_files(root)

    def test_tracked_symlink_to_in_repository_file_is_rejected(self):
        self.assert_tracked_symlink_rejected("in_repository")

    def test_tracked_symlink_to_outside_file_is_rejected(self):
        self.assert_tracked_symlink_rejected("outside_repository")

    def test_tracked_dangling_symlink_is_rejected(self):
        self.assert_tracked_symlink_rejected("dangling")

    def test_validation_metadata_selects_highest_run_attempt_independent_of_api_order(self):
        responses = [
            {
                "workflow_runs": [
                    {"id": 42, "run_number": 9, "run_attempt": 4, "head_sha": "abc"},
                    {"id": 43, "run_number": 10, "run_attempt": 1, "head_sha": "abc"},
                    {"id": 43, "run_number": 10, "run_attempt": 2, "head_sha": "abc"},
                ]
            },
            {
                "jobs": [
                    {
                        "id": 99,
                        "name": "cpu",
                        "status": "completed",
                        "conclusion": "success",
                        "check_run_url": "https://api.github.com/repos/example/repo/check-runs/4321",
                        "runner_name": "ubuntu",
                    }
                ]
            },
        ]

        def runner(command, **kwargs):
            if "actions/runs/" in command[-1]:
                self.assertIn("actions/runs/43/attempts/2/jobs", command[-1])
            return SimpleNamespace(returncode=0, stdout=json.dumps(responses.pop(0)), stderr="")

        result = validation_run_metadata("example/repo", "abc", runner=runner)
        self.assertEqual(result[4321]["workflow_run_id"], 43)
        self.assertEqual(result[4321]["workflow_run_attempt"], 2)

    def test_validation_metadata_rejects_invalid_run_identity(self):
        payload = {
            "workflow_runs": [
                {"id": True, "run_number": 10, "run_attempt": 1, "head_sha": "abc"},
                {"id": 42, "run_number": 11, "run_attempt": 0, "head_sha": "abc"},
            ]
        }

        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        self.assertEqual(validation_run_metadata("example/repo", "abc", runner=runner), {})


if __name__ == "__main__":
    unittest.main()
