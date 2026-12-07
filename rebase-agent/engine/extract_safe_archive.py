#!/usr/bin/env python3
"""Extract a bounded source archive containing only regular files and directories."""

import argparse
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

MAX_MEMBERS = 20_000
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024


def _validate_member(member, state):
    state["count"] += 1
    if state["count"] > MAX_MEMBERS:
        raise ValueError("source archive exceeds the member-count limit")

    raw_name = member.name
    path = PurePosixPath(raw_name)
    normalized = path.as_posix()
    expected = normalized + ("/" if member.isdir() else "")
    if (
        not raw_name
        or path.is_absolute()
        or ".." in path.parts
        or normalized in ("", ".")
        or raw_name not in (normalized, expected)
    ):
        raise ValueError("unsafe or ambiguous path in source archive")
    if not (member.isfile() or member.isdir()):
        raise ValueError("non-regular source archive entry rejected")
    pax_headers = getattr(member, "pax_headers", {})
    if getattr(member, "sparse", None) or any(key.startswith("GNU.sparse") for key in pax_headers):
        raise ValueError("sparse source archive entry rejected")

    size = member.size
    if size < 0:
        raise ValueError("negative source archive member size")
    if member.isdir():
        if size:
            raise ValueError("directory source archive entry has a non-zero size")
    else:
        if size > MAX_FILE_BYTES:
            raise ValueError("source archive member exceeds the per-file size limit")
        state["total_bytes"] += size
        if state["total_bytes"] > MAX_TOTAL_BYTES:
            raise ValueError("source archive exceeds the total uncompressed size limit")

    if normalized in state["seen"]:
        raise ValueError("duplicate or conflicting path in source archive")
    if member.isfile() and normalized in state["implied_directories"]:
        raise ValueError("file/directory path conflict in source archive")

    parts = path.parts
    for index in range(1, len(parts)):
        parent = PurePosixPath(*parts[:index]).as_posix()
        if parent in state["files"]:
            raise ValueError("file/directory path conflict in source archive")
        state["implied_directories"].add(parent)

    state["seen"].add(normalized)
    if member.isfile():
        state["files"].add(normalized)


def validate_members(members):
    """Validate an iterable of members without materializing the archive."""
    state = {
        "count": 0,
        "total_bytes": 0,
        "seen": set(),
        "files": set(),
        "implied_directories": set(),
    }
    for member in members:
        _validate_member(member, state)
    return state


def _validate_archive(archive_file):
    archive_file.seek(0)
    with tarfile.open(fileobj=archive_file, mode="r|*") as archive:
        state = validate_members(archive)
    archive_file.seek(0)
    return state


def extract_safe_archive(archive_path, destination):
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("extraction destination must not be a symlink")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("extraction destination must be an empty directory")
    if not destination.parent.is_dir():
        raise ValueError("extraction destination parent must exist")

    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.extract-", dir=destination.parent))
    try:
        with open(archive_path, "rb") as archive_file:
            _validate_archive(archive_file)
            archive_file.seek(0)
            with tarfile.open(fileobj=archive_file, mode="r|*") as archive:
                for member in archive:
                    archive.extract(member, path=staging, filter="data")

        if destination.exists():
            destination.rmdir()
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("destination")
    args = parser.parse_args()
    try:
        extract_safe_archive(args.archive, args.destination)
    except (tarfile.TarError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
