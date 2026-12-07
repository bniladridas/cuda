#!/usr/bin/env python3
"""Extract a source archive containing only unambiguous regular files and directories."""

import argparse
import tarfile
from pathlib import PurePosixPath


def validate_members(members):
    """Validate the complete archive path set before any files are written."""
    kinds = {}
    for member in members:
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
        if normalized in kinds:
            raise ValueError("duplicate or conflicting path in source archive")
        kinds[normalized] = "directory" if member.isdir() else "file"

    for name, kind in kinds.items():
        parts = PurePosixPath(name).parts
        for index in range(1, len(parts)):
            parent = PurePosixPath(*parts[:index]).as_posix()
            if kinds.get(parent) == "file":
                raise ValueError("file/directory path conflict in source archive")
        if kind == "file" and any(
            other.startswith(name + "/") for other in kinds if other != name
        ):
            raise ValueError("file/directory path conflict in source archive")


def extract_safe_archive(archive_path, destination):
    with tarfile.open(archive_path) as archive:
        members = archive.getmembers()
        validate_members(members)
        archive.extractall(destination, members=members)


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
