"""Tests for bounded, safe extraction of PR source archives."""

import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from tarfile import DIRTYPE, LNKTYPE, REGTYPE, SYMTYPE, TarInfo
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import extract_safe_archive as safe_archive
from extract_safe_archive import extract_safe_archive, validate_members


def member(name, kind=REGTYPE, size=0, pax_headers=None):
    item = TarInfo(name)
    item.type = kind
    item.size = size
    item.pax_headers = pax_headers or {}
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

    def test_rejects_too_many_members(self):
        with patch.object(safe_archive, "MAX_MEMBERS", 1):
            with self.assertRaisesRegex(ValueError, "member-count limit"):
                validate_members([member("one"), member("two")])

    def test_accepts_exact_member_count_limit(self):
        with patch.object(safe_archive, "MAX_MEMBERS", 2):
            validate_members([member("one"), member("two")])

    def test_rejects_oversized_file(self):
        with patch.object(safe_archive, "MAX_FILE_BYTES", 4):
            with self.assertRaisesRegex(ValueError, "per-file size limit"):
                validate_members([member("large", size=5)])

    def test_accepts_exact_file_size_limit(self):
        with patch.object(safe_archive, "MAX_FILE_BYTES", 4):
            validate_members([member("exact", size=4)])

    def test_rejects_total_uncompressed_size_over_limit(self):
        with patch.object(safe_archive, "MAX_FILE_BYTES", 4), patch.object(safe_archive, "MAX_TOTAL_BYTES", 5):
            with self.assertRaisesRegex(ValueError, "total uncompressed size limit"):
                validate_members([member("one", size=3), member("two", size=3)])

    def test_accepts_exact_total_uncompressed_size_limit(self):
        with patch.object(safe_archive, "MAX_FILE_BYTES", 4), patch.object(safe_archive, "MAX_TOTAL_BYTES", 5):
            validate_members([member("one", size=3), member("two", size=2)])

    def test_rejects_sparse_members(self):
        with self.assertRaisesRegex(ValueError, "sparse"):
            validate_members([member("sparse", pax_headers={"GNU.sparse.map": "0,1"})])

    def test_rejects_symbolic_and_hard_links(self):
        with self.assertRaisesRegex(ValueError, "non-regular"):
            validate_members([member("symbolic", SYMTYPE)])
        with self.assertRaisesRegex(ValueError, "non-regular"):
            validate_members([member("hard", LNKTYPE)])


class SafeArchiveExtractionTests(unittest.TestCase):
    def make_archive(self, root, members):
        archive_path = root / "source.tar"
        with tarfile.open(archive_path, "w") as archive:
            for item, content in members:
                archive.addfile(item, content)
        return archive_path

    def test_extracts_valid_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            info = member("src/file.txt", size=4)
            archive_path = self.make_archive(root, [(info, io.BytesIO(b"data"))])
            destination = root / "source"
            destination.mkdir()
            extract_safe_archive(archive_path, destination)
            self.assertEqual((destination / "src/file.txt").read_text(encoding="utf-8"), "data")

    def test_rejected_archive_leaves_destination_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = self.make_archive(root, [(member("../escape"), None)])
            destination = root / "source"
            destination.mkdir()
            with self.assertRaisesRegex(ValueError, "unsafe or ambiguous"):
                extract_safe_archive(archive_path, destination)
            self.assertEqual(list(destination.iterdir()), [])
            self.assertFalse((root / "escape").exists())

    def test_limit_failure_leaves_destination_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = self.make_archive(root, [(member("large.txt", size=4), io.BytesIO(b"data"))])
            destination = root / "source"
            destination.mkdir()
            with patch.object(safe_archive, "MAX_FILE_BYTES", 3):
                with self.assertRaisesRegex(ValueError, "per-file size limit"):
                    extract_safe_archive(archive_path, destination)
            self.assertEqual(list(destination.iterdir()), [])
            self.assertEqual(list(root.glob(".source.extract-*")), [])

    def test_extraction_failure_cleans_staging_and_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive_path = self.make_archive(root, [(member("file.txt", size=4), io.BytesIO(b"data"))])
            destination = root / "source"
            destination.mkdir()
            with patch("tarfile.TarFile.extract", side_effect=OSError("simulated write failure")):
                with self.assertRaisesRegex(OSError, "simulated write failure"):
                    extract_safe_archive(archive_path, destination)
            self.assertEqual(list(destination.iterdir()), [])
            self.assertEqual(list(root.glob(".source.extract-*")), [])


if __name__ == "__main__":
    unittest.main()
