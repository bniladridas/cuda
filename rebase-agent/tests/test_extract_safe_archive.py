"""Tests for rejecting ambiguous paths in PR source archives."""

import sys
import unittest
from pathlib import Path
from tarfile import DIRTYPE, REGTYPE, TarInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from extract_safe_archive import validate_members


def member(name, kind=REGTYPE):
    item = TarInfo(name)
    item.type = kind
    return item


class SafeArchivePathTests(unittest.TestCase):
    def test_rejects_duplicate_regular_file_paths(self):
        with self.assertRaisesRegex(ValueError, "duplicate or conflicting"):
            validate_members([member("src/file.txt"), member("src/file.txt")])

    def test_rejects_file_followed_by_child_path(self):
        with self.assertRaisesRegex(ValueError, "file/directory path conflict"):
            validate_members([member("src"), member("src/file.txt")])

    def test_rejects_directory_followed_by_file_at_same_path(self):
        with self.assertRaisesRegex(ValueError, "duplicate or conflicting"):
            validate_members([member("src/", DIRTYPE), member("src")])

    def test_rejects_equivalent_normalized_names(self):
        with self.assertRaisesRegex(ValueError, "unsafe or ambiguous"):
            validate_members([member("src/./file.txt")])

    def test_accepts_explicit_directory_and_nested_file(self):
        validate_members([member("src/", DIRTYPE), member("src/file.txt")])

    def test_rejects_child_before_file_parent(self):
        with self.assertRaisesRegex(ValueError, "file/directory path conflict"):
            validate_members([member("src/file.txt"), member("src")])


if __name__ == "__main__":
    unittest.main()
