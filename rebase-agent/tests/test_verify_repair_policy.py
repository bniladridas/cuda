"""Tests for the deterministic PR repair path policy embedded in the trusted workflow."""

import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-repair.yml"
MATCH = re.search(
    r"python3 - staged-files\.bin <<'PY'\n(.*?)\n          PY",
    WORKFLOW.read_text(encoding="utf-8"),
    re.DOTALL,
)
if MATCH is None:
    raise RuntimeError("trusted workflow path-policy block was not found")
POLICY_SOURCE = textwrap.dedent(MATCH.group(1))


def run_policy(paths):
    with tempfile.NamedTemporaryFile() as changed_paths:
        changed_paths.write(b"\0".join(path.encode("utf-8") for path in paths) + b"\0")
        changed_paths.flush()
        return subprocess.run(
            [sys.executable, "-c", POLICY_SOURCE, changed_paths.name],
            capture_output=True,
            text=True,
            check=False,
        )


class RepairPolicyTests(unittest.TestCase):
    def test_allows_ordinary_source_changes(self):
        result = run_policy(["src/kernel.cu", "tests/test_kernel.py", "README.md"])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_workflow_ci_and_repair_automation_paths(self):
        paths = (
            ".github/workflows/pr-repair.yml",
            "src/.github/actions/build.yml",
            ".circleci/config.yml",
            "rebase-agent/engine/repair_agent.py",
            "ci/run-tests.py",
        )
        for path in paths:
            with self.subTest(path=path):
                self.assertNotEqual(run_policy([path]).returncode, 0)

    def test_rejects_dependency_and_build_manifests(self):
        paths = (
            "pyproject.toml",
            "requirements-ci.txt",
            "Cargo.lock",
            "src/package.json",
            "CMakeLists.txt",
            ".gitignore",
        )
        for path in paths:
            with self.subTest(path=path):
                self.assertNotEqual(run_policy([path]).returncode, 0)

    def test_rejects_script_and_deployment_directories(self):
        paths = (
            "scripts/release.sh",
            "deploy/run.py",
            "infra/terraform/main.tf",
            "hooks/pre-commit",
        )
        for path in paths:
            with self.subTest(path=path):
                self.assertNotEqual(run_policy([path]).returncode, 0)

    def test_rejects_unsafe_path_spellings(self):
        for path in ("../outside.py", "/absolute.py", "src\\escape.py"):
            with self.subTest(path=path):
                self.assertNotEqual(run_policy([path]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
