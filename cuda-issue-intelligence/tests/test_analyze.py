import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.analyze import (  # noqa: E402
    AssessmentError,
    assess,
    RepositoryReader,
    enforce_inspection_gate,
    validate_result,
)


class RepositoryReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        (self.root / "src").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "src" / "kernel.cu").write_text("__global__ void kernel() {}\n", encoding="utf-8")
        (self.root / "tests" / "test_kernel.py").write_text("def test_kernel():\n    assert True\n", encoding="utf-8")
        (self.root / "README.md").write_text("# CUDA project\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        self.reader = RepositoryReader(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_lists_tracked_files(self):
        result = self.reader.list_files()
        self.assertEqual(result["count"], 3)
        self.assertIn("src/kernel.cu", result["paths"])

    def test_reads_tracked_file(self):
        result = self.reader.read_file("src/kernel.cu")
        self.assertIn("__global__", result["content"])

    def test_rejects_untracked_file(self):
        (self.root / "secret.txt").write_text("not tracked", encoding="utf-8")
        self.assertIn("error", self.reader.read_file("secret.txt"))

    def test_searches_repository(self):
        result = self.reader.search_code("__global__")
        self.assertEqual(result["hits"][0]["path"], "src/kernel.cu")

    def test_rejects_path_outside_inventory(self):
        self.assertIn("error", self.reader.read_file("../outside"))


class ModelOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        (self.root / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
        (self.root / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
        (self.root / "c.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        self.reader = RepositoryReader(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def read_evidence(self, *paths):
        for path in paths:
            self.reader.read_file(path)

    def test_verifies_exact_evidence(self):
        self.read_evidence("a.py")
        result = validate_result(
            {
                "verdict": "related",
                "confidence": 0.9,
                "summary": "Relevant change.",
                "suggested_action": "Implement the missing behavior.",
                "reasoning": [
                    "The implementation is in this repository.",
                    "The tracked source is part of the project.",
                ],
                "missing_information": [],
                "evidence": [{"path": "a.py", "quote": "def alpha():"}],
            },
            self.reader,
        )
        self.assertEqual(result["verdict"], "related")

    def test_rejects_fabricated_evidence(self):
        self.read_evidence("a.py")
        with self.assertRaises(AssessmentError):
            validate_result(
                {
                    "verdict": "related",
                    "confidence": 0.9,
                    "summary": "Relevant change.",
                    "suggested_action": "Investigate.",
                    "reasoning": ["Claim.", "Second supporting point."],
                    "missing_information": [],
                    "evidence": [{"path": "a.py", "quote": "def nonexistent():"}],
                },
                self.reader,
            )

    def test_downgrades_weak_unrelated_verdict(self):
        self.read_evidence("a.py")
        result = validate_result(
            {
                "verdict": "unrelated",
                "confidence": 0.99,
                "summary": "No connection.",
                "suggested_action": "Ask a maintainer.",
                "reasoning": ["Claim.", "Second supporting point."],
                "missing_information": [],
                "evidence": [{"path": "a.py", "quote": "def alpha():"}],
            },
            self.reader,
        )
        self.assertEqual(result["verdict"], "uncertain")

    def test_accepts_strong_unrelated_verdict_with_two_file_evidence(self):
        self.read_evidence("a.py", "b.py")
        result = validate_result(
            {
                "verdict": "unrelated",
                "confidence": 0.99,
                "summary": "No meaningful connection.",
                "suggested_action": "Close as unrelated.",
                "reasoning": ["The requested domain is absent.", "The repository has a different purpose."],
                "missing_information": [],
                "evidence": [
                    {"path": "a.py", "quote": "def alpha():"},
                    {"path": "b.py", "quote": "def beta():"},
                ],
            },
            self.reader,
        )
        self.assertEqual(result["verdict"], "unrelated")

    def test_tool_budget_fallback_cannot_close_without_inspection(self):
        self.assertEqual(len(self.reader.paths), 3)
        tool_call_count = 0

        def fake_call_model(messages, model, key, enable_tools):
            nonlocal tool_call_count
            if not enable_tools:
                return {
                    "content": json.dumps(
                        {
                            "verdict": "unrelated",
                            "confidence": 0.99,
                            "summary": "No meaningful connection.",
                            "suggested_action": "Close as unrelated.",
                            "reasoning": [
                                "The requested domain is absent.",
                                "The repository has a different purpose.",
                            ],
                            "missing_information": [],
                            "evidence": [
                                {"path": "a.py", "quote": "def alpha():"},
                                {"path": "b.py", "quote": "def beta():"},
                            ],
                        }
                    )
                }
            path = ("a.py", "b.py")[tool_call_count] if tool_call_count < 2 else None
            name = "read_file" if path else "list_files"
            arguments = {"path": path} if path else {}
            tool_call_count += 1
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call-{tool_call_count}",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments),
                        },
                    }
                ],
            }

        issue = {"number": 7, "title": "Unrelated request", "body": "Please add feature X."}
        with patch("engine.analyze.call_model", side_effect=fake_call_model):
            result = assess(issue, [], self.reader, "test-model", "test-key", "owner/repo")

        self.assertEqual(tool_call_count, 36)
        self.assertEqual(result["verdict"], "uncertain")
        self.assertEqual(len(self.reader.read_paths), 2)


if __name__ == "__main__":
    unittest.main()
