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


if __name__ == "__main__":
    unittest.main()
