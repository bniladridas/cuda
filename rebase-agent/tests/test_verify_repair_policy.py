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
        for path in (".github/workflows/pr-repair.yml", "src/.github/actions/build.yml", ".circleci/config.yml"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])

    def test_rejects_dependency_and_build_manifests(self):
        for path in ("pyproject.toml", "requirements-ci.txt", "Cargo.lock", "src/package.json", "CMakeLists.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])

    def test_rejects_script_and_deployment_directories(self):
        for path in ("scripts/release.sh", "deploy/run.py", "infra/terraform/main.tf", "hooks/pre-commit"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])

    def test_rejects_unsafe_path_spellings(self):
        for path in ("../outside.py", "/absolute.py", "src\\\\escape.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                POLICY.validate_paths([path])


if __name__ == "__main__":
    unittest.main()
