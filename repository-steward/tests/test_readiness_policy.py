import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.contracts import Evidence, State
from engine.readiness import evaluate_readiness


class ReadinessPolicyTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [
            Evidence("host_tests", State.SUCCESS, "ci", "head", "head"),
            Evidence("cuda_compile", State.SUCCESS, "ci", "head", "head"),
            Evidence("gpu_runtime", State.SUCCESS, "gpu-ci", "head", "head"),
        ]
        self.complete = {
            "health": {"findings": []},
            "benchmark": {"reports": [{"state": "valid"}], "valid_count": 1},
            "files": {"README.md": "", "LICENSE": "", "docs/methodology.md": ""},
            "version_evidence": {"declared_version": "0.1.0", "release_version": "v0.1.0"},
        }

    def evaluate(self, policy):
        return evaluate_readiness(self.evidence, policy, **self.complete)

    def assert_invalid_policy(self, policy, expected_reason):
        result = self.evaluate(policy)
        self.assertFalse(result["ready"])
        self.assertEqual(result["required_evidence"]["readiness_policy"]["state"], "unknown")
        self.assertIn(expected_reason, result["required_evidence"]["readiness_policy"]["reason"])
        self.assertIn("host_tests", result["required_evidence"])
        self.assertIn("cuda_compile", result["required_evidence"])
        self.assertIn("gpu_runtime", result["required_evidence"])

    def test_valid_policy_can_explicitly_override_default_gates(self):
        result = self.evaluate(
            {
                "required_kinds": ["host_tests"],
                "required_docs": ["README.md"],
                "require_benchmark_evidence": False,
                "require_version_consistency": False,
            }
        )
        self.assertTrue(result["ready"])
        self.assertEqual(set(result["required_evidence"]) - {"documentation", "repository_health"}, {"host_tests"})

    def test_empty_required_kinds_fails_closed(self):
        self.assert_invalid_policy({"required_kinds": []}, "required_kinds")

    def test_missing_required_kinds_uses_safe_defaults(self):
        result = self.evaluate({"required_docs": ["README.md"]})
        self.assertTrue(result["ready"])
        self.assertIn("gpu_runtime", result["required_evidence"])

    def test_wrong_type_required_kinds_fails_closed(self):
        self.assert_invalid_policy({"required_kinds": "host_tests"}, "required_kinds")

    def test_duplicate_required_kinds_fails_closed(self):
        self.assert_invalid_policy({"required_kinds": ["host_tests", "host_tests"]}, "duplicates")

    def test_unknown_required_kind_fails_closed(self):
        self.assert_invalid_policy({"required_kinds": ["host_tests", "made_up"]}, "unknown")

    def test_empty_required_docs_fails_closed(self):
        self.assert_invalid_policy({"required_docs": []}, "required_docs")

    def test_wrong_type_required_docs_fails_closed(self):
        self.assert_invalid_policy({"required_docs": "README.md"}, "required_docs")

    def test_duplicate_required_docs_fails_closed(self):
        self.assert_invalid_policy({"required_docs": ["README.md", "README.md"]}, "duplicates")

    def test_invalid_repository_path_fails_closed(self):
        self.assert_invalid_policy({"required_docs": ["../outside.md"]}, "normalized relative")

    def test_backslash_and_non_normalized_paths_fail_closed(self):
        for path in ("docs\\private.md", "docs//guide.md", "docs/./guide.md"):
            with self.subTest(path=path):
                self.assert_invalid_policy({"required_docs": [path]}, "normalized relative")

    def test_boolean_flags_require_actual_booleans(self):
        for field in (
            "block_on_health_warnings",
            "require_benchmark_evidence",
            "require_version_consistency",
        ):
            with self.subTest(field=field):
                self.assert_invalid_policy({field: "false"}, field)

    def test_unknown_policy_field_fails_closed(self):
        self.assert_invalid_policy({"skip_gpu": True}, "unknown readiness policy field")

    def test_non_object_policy_fails_closed(self):
        self.assert_invalid_policy(["host_tests"], "must be an object")


    def test_multiple_current_successes_select_latest_run(self):
        evidence = [
            Evidence("host_tests", State.SUCCESS, "run-10", "head", "head", metadata={"workflow_run_id": 10, "workflow_run_attempt": 1}),
            Evidence("host_tests", State.SUCCESS, "run-20", "head", "head", metadata={"workflow_run_id": 20, "workflow_run_attempt": 1}),
        ]
        result = evaluate_readiness(
            evidence,
            {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False},
            health={"findings": []},
            files={"README.md": ""},
        )
        self.assertEqual(result["required_evidence"]["host_tests"]["state"], "success")
        self.assertIn("run-20", result["required_evidence"]["host_tests"]["reason"])

    def test_success_followed_by_failure_uses_latest_run_failure(self):
        evidence = [
            Evidence("host_tests", State.SUCCESS, "older success", "head", "head", metadata={"workflow_run_id": 10, "workflow_run_attempt": 1}),
            Evidence("host_tests", State.FAILURE, "newer failure", "head", "head", metadata={"workflow_run_id": 11, "workflow_run_attempt": 1}),
        ]
        result = evaluate_readiness(
            evidence,
            {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False},
            health={"findings": []},
            files={"README.md": ""},
        )
        self.assertEqual(result["required_evidence"]["host_tests"]["state"], "failure")
        self.assertIn("newer failure", result["required_evidence"]["host_tests"]["reason"])

    def test_failure_followed_by_success_uses_latest_run_success(self):
        evidence = [
            Evidence("host_tests", State.FAILURE, "older failure", "head", "head", metadata={"workflow_run_id": 10, "workflow_run_attempt": 1}),
            Evidence("host_tests", State.SUCCESS, "newer success", "head", "head", metadata={"workflow_run_id": 11, "workflow_run_attempt": 1}),
        ]
        result = evaluate_readiness(
            evidence,
            {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False},
            health={"findings": []},
            files={"README.md": ""},
        )
        self.assertEqual(result["required_evidence"]["host_tests"]["state"], "success")
        self.assertIn("newer success", result["required_evidence"]["host_tests"]["reason"])

    def test_latest_attempt_wins_within_same_workflow_run(self):
        evidence = [
            Evidence("host_tests", State.FAILURE, "first attempt", "head", "head", metadata={"workflow_run_id": 11, "workflow_run_attempt": 1}),
            Evidence("host_tests", State.SUCCESS, "rerun", "head", "head", metadata={"workflow_run_id": 11, "workflow_run_attempt": 2}),
        ]
        result = evaluate_readiness(
            evidence,
            {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False},
            health={"findings": []},
            files={"README.md": ""},
        )
        self.assertEqual(result["required_evidence"]["host_tests"]["state"], "success")
        self.assertIn("rerun", result["required_evidence"]["host_tests"]["reason"])

    def test_conflicting_records_for_latest_run_fail_closed(self):
        evidence = [
            Evidence("host_tests", State.SUCCESS, "success", "head", "head", metadata={"workflow_run_id": 12, "workflow_run_attempt": 1}),
            Evidence("host_tests", State.FAILURE, "failure", "head", "head", metadata={"workflow_run_id": 12, "workflow_run_attempt": 1}),
        ]
        result = evaluate_readiness(
            evidence,
            {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False},
            health={"findings": []},
            files={"README.md": ""},
        )
        self.assertEqual(result["required_evidence"]["host_tests"]["state"], "unknown")
        self.assertIn("conflicting current evidence", result["required_evidence"]["host_tests"]["reason"])

    def test_duplicate_records_are_stable(self):
        item = Evidence("host_tests", State.SUCCESS, "ci", "head", "head", details="same run", metadata={"workflow_run_id": 12, "workflow_run_attempt": 1})
        result = evaluate_readiness(
            [item, item],
            {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False},
            health={"findings": []},
            files={"README.md": ""},
        )
        self.assertEqual(result["required_evidence"]["host_tests"]["state"], "success")
        self.assertIn("same run", result["required_evidence"]["host_tests"]["reason"])

    def test_shuffled_evidence_order_produces_identical_readiness(self):
        items = [
            Evidence("host_tests", State.SUCCESS, "older success", "head", "head", metadata={"workflow_run_id": 10, "workflow_run_attempt": 1}),
            Evidence("host_tests", State.FAILURE, "newer failure", "head", "head", metadata={"workflow_run_id": 11, "workflow_run_attempt": 1}),
            Evidence("host_tests", State.PENDING, "oldest pending", "head", "head", metadata={"workflow_run_id": 9, "workflow_run_attempt": 1}),
        ]
        policy = {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False}
        kwargs = {"health": {"findings": []}, "files": {"README.md": ""}}
        first = evaluate_readiness(items, policy, **kwargs)
        second = evaluate_readiness(list(reversed(items)), policy, **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(first["required_evidence"]["host_tests"]["state"], "failure")

    def test_conflicting_unranked_evidence_fails_closed(self):
        evidence = [
            Evidence("host_tests", State.SUCCESS, "success", "head", "head"),
            Evidence("host_tests", State.FAILURE, "failure", "head", "head"),
        ]
        result = evaluate_readiness(
            evidence,
            {"required_kinds": ["host_tests"], "require_benchmark_evidence": False, "require_version_consistency": False},
            health={"findings": []},
            files={"README.md": ""},
        )
        self.assertEqual(result["required_evidence"]["host_tests"]["state"], "unknown")


if __name__ == "__main__":
    unittest.main()
