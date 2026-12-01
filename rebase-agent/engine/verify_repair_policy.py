#!/usr/bin/env python3
"""Reject model-generated patches that modify repository control-plane files."""

import sys
from pathlib import PurePosixPath


PROTECTED_PREFIXES = (
    ".github/",
    ".circleci/",
    ".buildkite/",
    ".husky/",
    ".devcontainer/",
    ".gitlab/",
    ".teamcity/",
    "ci/",
    "hooks/",
    "scripts/",
    "deploy/",
    "infra/",
    "rebase-agent/",
)
PROTECTED_NAMES = {
    ".gitattributes",
    ".gitignore",
    ".gitmodules",
    ".pre-commit-config.yaml",
    "azure-pipelines.yml",
    "build.gradle",
    "build.gradle.kts",
    "cargo.toml",
    "cargo.lock",
    "cmakelists.txt",
    "codeowners",
    "composer.json",
    "composer.lock",
    "dockerfile",
    "gemfile",
    "gemfile.lock",
    "go.mod",
    "go.sum",
    "gradle.lockfile",
    "makefile",
    "package.json",
    "package-lock.json",
    "pipfile",
    "pipfile.lock",
    "poetry.lock",
    "pom.xml",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "setup.cfg",
    "setup.py",
    "taskfile.yml",
    "uv.lock",
    "yarn.lock",
    "pnpm-lock.yaml",
}


def is_protected(path):
    if not path or path.startswith("/") or "\\" in path:
        return True
    parts = PurePosixPath(path).parts
    if ".." in parts:
        return True
    normalized = path.lower()
    name = parts[-1].lower()
    if any(normalized.startswith(prefix) or ("/" + prefix) in normalized for prefix in PROTECTED_PREFIXES):
        return True
    if name in PROTECTED_NAMES:
        return True
    if name.startswith("requirements") and name.endswith(".txt"):
        return True
    if name.endswith((".yaml", ".yml", ".sh", ".bash", ".ps1", ".bat", ".cmd", ".lock")):
        return True
    if name.startswith("dockerfile"):
        return True
    return False


def validate_paths(paths):
    rejected = [path for path in paths if is_protected(path)]
    if rejected:
        raise ValueError("model-generated patch modifies protected paths: " + ", ".join(repr(path) for path in rejected))


def main():
    raw = sys.stdin.buffer.read()
    if not raw:
        raise SystemExit("repair policy: no changed paths supplied")
    try:
        paths = [item.decode("utf-8", errors="strict") for item in raw.split(b"\0") if item]
        validate_paths(paths)
    except (UnicodeDecodeError, ValueError) as exc:
        raise SystemExit("repair policy: " + str(exc)) from exc


if __name__ == "__main__":
    main()
