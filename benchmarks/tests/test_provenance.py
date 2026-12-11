"""Tests for benchmark result provenance."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from provenance import (
    attach_provenance,
    current_commit,
    validate_device_identity,
    worktree_is_dirty,
    write_provenance,
)


class ProvenanceTests(unittest.TestCase):
    def test_attaches_full_commit_and_utc_timestamp(self):
        data = {"gpu": "Test GPU", "results": []}
        result = attach_provenance(data, "a" * 40, "2026-11-17T12:00:00Z")
        self.assertEqual(result["git_commit"], "a" * 40)
        self.assertEqual(result["timestamp_utc"], "2026-11-17T12:00:00Z")
        self.assertNotIn("git_commit", data)

    def test_validates_device_identity_before_publishing(self):
        data = {
            "device_uuid": "12345678-1234-5678-9abc-def012345678",
            "pci_bus_id": "0000:65:00.0",
        }
        validate_device_identity(data)
        result = attach_provenance(data, None, "2026-11-17T12:00:00Z")
        self.assertEqual(result["device_uuid"], data["device_uuid"])

    def test_allows_missing_optional_pci_bus_id(self):
        validate_device_identity(
            {
                "device_uuid": "12345678-1234-5678-9abc-def012345678",
                "pci_bus_id": None,
            }
        )

    def test_rejects_invalid_device_identity_before_publishing(self):
        invalid = (
            {"device_uuid": "bad", "pci_bus_id": None},
            {"device_uuid": "12345678-1234-5678-9abc-def012345678"},
            {"device_uuid": "12345678-1234-5678-9abc-def012345678", "pci_bus_id": "bad"},
        )
        for data in invalid:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    attach_provenance(data, None, "2026-11-17T12:00:00Z")

    def test_represents_missing_git_metadata_as_null(self):
        result = attach_provenance({"gpu": "Test GPU"}, None, "2026-11-17T12:00:00Z")
        self.assertIsNone(result["git_commit"])

    def test_rejects_short_or_non_hex_commit(self):
        for commit in ("abc123", "g" * 40):
            with self.subTest(commit=commit):
                with self.assertRaisesRegex(ValueError, "full hexadecimal"):
                    attach_provenance({}, commit, "2026-11-17T12:00:00Z")

    def test_rejects_non_utc_timestamp(self):
        with self.assertRaisesRegex(ValueError, "UTC"):
            attach_provenance({}, "a" * 40, "2026-11-17T12:00:00+05:30")

    def _init_git_repo(self, root: Path) -> None:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
        (root / "tracked.txt").write_text("committed\n", encoding="utf-8")
        (root / ".gitignore").write_text("result.json\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(root), "add", "tracked.txt", ".gitignore"], check=True)
        subprocess.run(["git", "-C", str(root), "commit", "-qm", "initial"], check=True)

    def test_clean_worktree_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._init_git_repo(root)
            self.assertFalse(worktree_is_dirty(root))
            result_path = root / "result.json"
            result_path.write_text(json.dumps({"gpu": "Test GPU", "results": []}), encoding="utf-8")
            write_provenance(result_path, root)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertIn("timestamp_utc", result)
            self.assertEqual(result["git_commit"], current_commit(root))

    def test_tracked_changes_make_worktree_dirty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._init_git_repo(root)
            (root / "tracked.txt").write_text("modified\n", encoding="utf-8")
            self.assertTrue(worktree_is_dirty(root))

    def test_untracked_files_make_worktree_dirty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._init_git_repo(root)
            (root / "untracked.txt").write_text("new\n", encoding="utf-8")
            self.assertTrue(worktree_is_dirty(root))

    def test_dirty_worktree_refuses_publication_without_modifying_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._init_git_repo(root)
            (root / "untracked.txt").write_text("new\n", encoding="utf-8")
            result_path = root / "result.json"
            original = json.dumps({"gpu": "Test GPU", "results": []})
            result_path.write_text(original, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkout is dirty"):
                write_provenance(result_path, root)
            self.assertEqual(result_path.read_text(encoding="utf-8"), original)

    def test_git_status_failure_refuses_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            completed = subprocess.CompletedProcess(
                args=["git", "rev-parse"], returncode=0, stdout="a" * 40 + "\\n", stderr=""
            )
            failure = subprocess.CalledProcessError(128, ["git", "status"], stderr="index unreadable")
            with patch("provenance.subprocess.run", side_effect=[completed, failure]):
                with self.assertRaisesRegex(ValueError, "unable to inspect benchmark checkout status"):
                    worktree_is_dirty(root)

    def test_current_commit_is_full_sha_inside_repository(self):
        root = Path(__file__).resolve().parents[2]
        commit = current_commit(root)
        self.assertIsNotNone(commit)
        self.assertIn(len(commit), (40, 64))
        self.assertTrue(all(char in "0123456789abcdef" for char in commit))


if __name__ == "__main__":
    unittest.main()
