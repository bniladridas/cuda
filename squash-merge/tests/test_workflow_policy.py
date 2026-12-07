import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class SquashMergeWorkflowPolicyTests(unittest.TestCase):
    def setUp(self):
        self.workflow = (ROOT / ".github/workflows/squash-merge.yml").read_text()
        self.config = json.loads((ROOT / ".github/squash-merge.json").read_text())

    def test_only_approval_label_event_triggers_workflow(self):
        self.assertIn("pull_request_target:", self.workflow)
        self.assertIn("types: [labeled]", self.workflow)
        self.assertIn("github.event.action == 'labeled'", self.workflow)
        self.assertIn("github.event.label.name == 'squash-merge:approved'", self.workflow)
        self.assertNotIn("workflow_dispatch:", self.workflow)

    def test_concurrency_does_not_cancel_in_flight_merge(self):
        self.assertIn("group: squash-merge-", self.workflow)
        self.assertIn("cancel-in-progress: false", self.workflow)

    def test_job_permissions_are_explicit_and_minimal_for_gate(self):
        for permission in (
            "checks: read",
            "contents: write",
            "issues: write",
            "pull-requests: write",
            "statuses: read",
        ):
            self.assertIn(permission, self.workflow)

    def test_only_trusted_default_branch_code_is_checked_out(self):
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", self.workflow)
        self.assertIn("persist-credentials: false", self.workflow)
        self.assertNotIn("github.event.pull_request.head.ref", self.workflow)

    def test_untrusted_ci_validation_cannot_write_caches_or_reuse_checkout_credentials(self):
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertNotIn("cache: pip", ci)
        self.assertEqual(ci.count("persist-credentials: false"), 4)

    def test_issue_intelligence_deduplication_trusts_only_app_comments(self):
        workflow = (ROOT / ".github/workflows/cuda-issue-intelligence.yml").read_text()
        self.assertIn('select(.user.login == "cuda-actions[bot]")', workflow)
        self.assertNotIn('"--jq", ".[].body"', workflow)

    def test_policy_check_names_match_trusted_assessment_jobs(self):
        confidence = (ROOT / ".github/workflows/pr-confidence.yml").read_text()
        scope = (ROOT / ".github/workflows/pr-scope-guard.yml").read_text()
        self.assertIn("name: pr-evidence", confidence)
        self.assertIn("name: pr-scope-check", scope)

    def test_policy_requires_successful_checks_and_squash_only(self):
        self.assertEqual(self.config["merge_method"], "squash")
        self.assertEqual(
            set(self.config["required_check_runs"]),
            {"cpu", "python", "pr-evidence", "pr-scope-check"},
        )
        self.assertNotIn("analyze (c-cpp)", self.config["required_check_runs"])
        self.assertNotIn("CodeQL", self.config["required_check_runs"])
        self.assertEqual(self.config["required_status_contexts"], [])
        self.assertIn("bniladridas", self.config["maintainers"])


if __name__ == "__main__":
    unittest.main()
