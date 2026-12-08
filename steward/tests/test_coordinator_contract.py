import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steward"))
from engine.steward import build_report


class CoordinatorContractTests(unittest.TestCase):
    def test_report_includes_each_coordinated_module(self):
        report = build_report(
            {
                "repository": "example/cuda",
                "issues": [],
                "pull_requests": [],
                "validations": [],
                "benchmark_results": [],
                "files": {},
            }
        )

        self.assertEqual(
            set(report["modules"]),
            {
                "issue_tracking",
                "validation",
                "repository_health",
                "benchmark_integrity",
                "benchmark_ingestion",
                "release_readiness",
                "integrations",
                "model_integration",
            },
        )

    def test_integrations_remain_read_only_and_approval_aware(self):
        report = build_report({"repository": "example/cuda"})
        integrations = report["modules"]["integrations"]

        self.assertEqual(integrations["mode"], "read_only")
        self.assertFalse(integrations["mutations_performed"])
        self.assertEqual(
            set(integrations["integrations"]),
            {
                "label_review",
                "issue_landing",
                "pr_confidence",
                "pr_scope_guard",
                "squash_merge",
                "rebase_agent",
            },
        )
        for name in ("label_review", "issue_landing"):
            self.assertTrue(integrations["integrations"][name]["approval_required"])
            self.assertEqual(integrations["integrations"][name]["approval_status"], "not_asserted")
            self.assertFalse(integrations["integrations"][name]["coordinator_write_performed"])


if __name__ == "__main__":
    unittest.main()
