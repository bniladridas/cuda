"""Tests for the deterministic PR repair path policy."""

import importlib.util
import unittest
from pathlib import Path


ENGINE = Path(__file__).resolve().parents[1] / "engine"
SPEC = importlib.util.spec_from_file_location("verify_repair_policy", ENGINE / "verify_repair_policy.py")
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)


class RepairPolicyTests(unittest.TestCase):
    def test_allows_ordinary_source_changes(self):
        POLICY.validate_paths(["src/kernel.cu", "tests/test_kernel.py", "README.md"])

    def test_rejects_workflow_and_nested_ci_paths(self):
        paths = (
            ".github/workflows/pr-repair.yml",
            "src/.github/actions/build.yml",
            ".circleci/config.yml",
            "rebase-agent/engine/repair_agent.py",
            "ci/run-tests.py",
        )
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])

    def test_rejects_dependency_and_build_manifests(self):
        paths = (
            "pyproject.toml",
            "requirements-ci.txt",
            "Cargo.lock",
            "src/package.json",
            "CMakeLists.txt",
        )
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])

    def test_rejects_script_and_deployment_directories(self):
        paths = (
            "scripts/release.sh",
            "deploy/run.py",
            "infra/terraform/main.tf",
            "hooks/pre-commit",
        )
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])

    def test_rejects_unsafe_path_spellings(self):
        paths = ("../outside.py", "/absolute.py", "src\\\\escape.py")
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])


if __name__ == "__main__":
    unittest.main()
