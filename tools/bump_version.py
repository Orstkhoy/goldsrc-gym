#!/usr/bin/env python3
"""Atomically bump goldsrc-gym version across pyproject.toml, Python package, and C ABI header."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?$")


def bump(new_ver: str, dry_run: bool) -> int:
    if not SEMVER_RE.match(new_ver):
        print(f"Invalid version '{new_ver}' (expected X.Y.Z or X.Y.Z.W)", file=sys.stderr)
        return 1

    targets = [
        (REPO_ROOT / "pyproject.toml", r'^(version\s*=\s*)"[^"]+"', rf'\1"{new_ver}"'),
        (REPO_ROOT / "src" / "goldsrc_gym" / "__init__.py", r'^(__version__\s*=\s*)"[^"]+"', rf'\1"{new_ver}"'),
        (REPO_ROOT / "protocol" / "qa_shm_abi.h", r'^(#define\s+GSR_QA_PACKAGE_VERSION\s+)"[^"]+"', rf'\1"{new_ver}"'),
    ]

    for path, pat, repl in targets:
        old = path.read_text(encoding="utf-8")
        updated, count = re.subn(pat, repl, old, count=1, flags=re.M)
        if count != 1:
            print(f"Failed to locate version pattern in {path}", file=sys.stderr)
            return 1
        print(f"{'[DRY-RUN] ' if dry_run else ''}Updated {path.relative_to(REPO_ROOT)} -> {new_ver}")
        if not dry_run:
            path.write_text(updated, encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Bump goldsrc-gym version atomically")
    parser.add_argument("version", help="Target version string (e.g. 0.1.1 or 0.2.0)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return bump(args.version, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
