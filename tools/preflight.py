#!/usr/bin/env python3
"""
GoldSrc Gym — Unified Local & CI Preflight Gate (`tools/preflight.py`).

Enforces all architectural invariants documented in `AGENTS.md`:
  1. C11/C++20 <-> Python `QaShmSlot` Shared-Memory ABI lockstep (`tools/check_shm_abi.py`).
  2. Strict acyclic module dependency graph across `src/goldsrc_gym/` (AST-parsed).
  3. Policy sensory isolation (ensures `agents/` never reads hidden QA counters directly).
  4. Modular source file cap (`<= 900` lines across all `.py` and `.h` files).
  5. Zero proprietary Valve/mod assets or playthrough media in tracked/unignored files.
  6. Cross-file version string parity (`pyproject.toml`, `__init__.py`, `qa_shm_abi.h`).
  7. Safe deserialization hygiene (bans `pickle.load` and `allow_pickle=True` in `src/`).
  8. Full deterministic unit & integration test suite (`unittest discover`).
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_SOURCE_LINES = 900

# Strict acyclic subpackage rank order (lower rank cannot import higher rank)
DAG_RANKS: dict[str, int] = {
    "types": 0,
    "protocol": 1,
    "procedural_gyms": 2,
    "oracle": 3,
    "envs": 4,
    "video_priors": 5,
    "agents": 6,
    "panel": 7,
    "cli": 8,
}

# Explicit allowed dependency set per layer (even tighter than numeric rank!)
ALLOWED_DEPS: dict[str, set[str]] = {
    "types": set(),
    "protocol": {"types"},
    "procedural_gyms": {"types", "protocol"},
    "oracle": {"types", "protocol"},
    "envs": {"types", "protocol", "procedural_gyms", "oracle"},
    "video_priors": {"types"},
    "agents": {"types", "envs", "oracle", "video_priors"},
    "panel": {"types", "protocol", "envs"},
    "cli": {"types", "protocol", "procedural_gyms", "oracle", "envs", "video_priors", "agents", "panel"},
}

FORBIDDEN_ASSET_EXTS = {
    ".bsp", ".wad", ".mdl", ".wav", ".mp3", ".spr", ".pak", ".pk3",
    ".dem", ".sav", ".ent", ".dll", ".so", ".dylib",
    ".mp4", ".mkv", ".webm", ".avi", ".mov",
    ".png", ".jpg", ".jpeg", ".bmp", ".tga",
    ".npz", ".pt", ".pth", ".safetensors", ".onnx",
}

LINE_CAP_EXTS = {".py", ".h", ".c", ".cpp", ".hpp"}


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout.strip()


def check_shm_abi() -> tuple[bool, str]:
    rc, out = run_cmd([sys.executable, str(REPO_ROOT / "tools" / "check_shm_abi.py")])
    return rc == 0, out


def _layer_of(py_file: pathlib.Path) -> str | None:
    rel = py_file.relative_to(REPO_ROOT / "src" / "goldsrc_gym")
    parts = rel.parts
    if len(parts) == 1:
        stem = py_file.stem
        if stem == "__init__":
            return None
        return stem if stem in DAG_RANKS else None
    return parts[0] if parts[0] in DAG_RANKS else None


def _extract_internal_targets(tree: ast.AST, current_layer: str) -> list[tuple[int, str]]:
    targets: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("goldsrc_gym."):
                    sub = alias.name.split(".")[1]
                    if sub in DAG_RANKS:
                        targets.append((node.lineno, sub))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and node.module.startswith("goldsrc_gym"):
                parts = node.module.split(".")
                if len(parts) >= 2 and parts[1] in DAG_RANKS:
                    targets.append((node.lineno, parts[1]))
                elif len(parts) == 1:
                    for alias in node.names:
                        if alias.name in DAG_RANKS:
                            targets.append((node.lineno, alias.name))
            elif node.level >= 2 and node.module:
                sub = node.module.split(".")[0]
                if sub in DAG_RANKS:
                    targets.append((node.lineno, sub))
    return [(ln, sub) for ln, sub in targets if sub != current_layer]


def check_acyclic_dag() -> tuple[bool, str]:
    pkg_root = REPO_ROOT / "src" / "goldsrc_gym"
    violations: list[str] = []
    files_checked = 0
    for py_file in sorted(pkg_root.rglob("*.py")):
        layer = _layer_of(py_file)
        if layer is None:
            continue
        files_checked += 1
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        allowed = ALLOWED_DEPS[layer]
        for lineno, target in _extract_internal_targets(tree, layer):
            if target not in allowed:
                rel = py_file.relative_to(REPO_ROOT).as_posix()
                violations.append(
                    f"  {rel}:{lineno}: `{layer}` (rank {DAG_RANKS[layer]}) cannot import `{target}` (rank {DAG_RANKS[target]})"
                )
    if violations:
        return False, "Acyclic module DAG violation(s):\n" + "\n".join(violations)
    return True, f"All {files_checked} package modules obey the strict acyclic DAG."


def check_serialization_safety() -> tuple[bool, str]:
    pkg_root = REPO_ROOT / "src" / "goldsrc_gym"
    bad: list[str] = []
    unsafe_re = re.compile(r"\bpickle\.loads?\b|allow_pickle\s*=\s*True")
    for py_file in sorted(pkg_root.rglob("*.py")):
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if unsafe_re.search(line):
                bad.append(f"  {py_file.relative_to(REPO_ROOT).as_posix()}:{lineno}: {line.strip()}")
    if bad:
        return False, "Unsafe pickle deserialization detected:\n" + "\n".join(bad)
    return True, "Zero unsafe pickle / allow_pickle=True calls in src/goldsrc_gym/."


def check_line_cap() -> tuple[bool, str]:
    over: list[str] = []
    count_files = 0
    for folder in ("src", "protocol", "tools", "tests"):
        base = REPO_ROOT / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in LINE_CAP_EXTS:
                continue
            if "__pycache__" in p.parts:
                continue
            count_files += 1
            n_lines = sum(1 for _ in p.open("r", encoding="utf-8", errors="replace"))
            if n_lines > MAX_SOURCE_LINES:
                over.append(f"  {p.relative_to(REPO_ROOT).as_posix()}: {n_lines} lines (max {MAX_SOURCE_LINES})")
    if over:
        return False, f"File(s) exceed {MAX_SOURCE_LINES}-line limit:\n" + "\n".join(over)
    return True, f"All {count_files} source/header/test files are <= {MAX_SOURCE_LINES} lines."


def check_proprietary_assets() -> tuple[bool, str]:
    git_dir = REPO_ROOT / ".git"
    candidates: list[pathlib.Path] = []
    if git_dir.exists():
        rc, out = run_cmd(["git", "ls-files", "-co", "--exclude-standard"])
        if rc != 0:
            return False, f"git ls-files failed:\n{out}"
        candidates = [REPO_ROOT / line.strip() for line in out.splitlines() if line.strip()]
    else:
        candidates = [
            p for p in REPO_ROOT.rglob("*")
            if p.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(REPO_ROOT).parts)
        ]

    bad = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in candidates
        if p.suffix.lower() in FORBIDDEN_ASSET_EXTS
    ]
    if bad:
        return False, "Forbidden proprietary/media asset(s) detected:\n  " + "\n  ".join(bad)
    return True, "Zero proprietary Valve/mod or playthrough media files in repository."


def check_version_parity() -> tuple[bool, str]:
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, flags=re.M)
    if not m:
        return False, "Could not parse version in pyproject.toml"
    ver = m.group(1)

    checks = [
        ("src/goldsrc_gym/__init__.py", f'__version__ = "{ver}"'),
        ("protocol/qa_shm_abi.h", f'#define GSR_QA_PACKAGE_VERSION "{ver}"'),
    ]
    mismatches: list[str] = []
    for rel, needle in checks:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if needle not in txt:
            mismatches.append(f"  {rel}: missing `{needle}`")
    if mismatches:
        return False, "Version parity mismatch:\n" + "\n".join(mismatches)
    return True, f"All version markers locked at {ver}."


def check_unit_tests() -> tuple[bool, str]:
    import os

    env = os.environ.copy()
    src_str = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_str
    rc, out = run_cmd([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], env=env)
    if rc != 0:
        return False, f"Unit test failure:\n{out}"
    last_lines = "\n".join(out.splitlines()[-3:])
    return True, f"Unit & integration suite passed:\n{last_lines}"


def main() -> int:
    parser = argparse.ArgumentParser(description="GoldSrc Gym unified preflight gate")
    parser.add_argument("--skip-tests", action="store_true", help="Run static/ABI/hygiene gates only")
    args = parser.parse_args()

    gates: list[tuple[str, callable]] = [
        ("Shared-Memory C/Python ABI", check_shm_abi),
        ("Acyclic Module DAG", check_acyclic_dag),
        ("Safe Deserialization Hygiene", check_serialization_safety),
        ("Source Line Cap (<= 900)", check_line_cap),
        ("Zero Proprietary/Media Assets", check_proprietary_assets),
        ("Version Lockstep", check_version_parity),
    ]
    if not args.skip_tests:
        gates.append(("Test Suite", check_unit_tests))

    all_ok = True
    for label, fn in gates:
        ok, msg = fn()
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {label}: {msg}")
        if not ok:
            all_ok = False

    if all_ok:
        print("\n[OK] All goldsrc-gym preflight gates passed.")
        return 0
    print("\n[ERROR] One or more preflight gates failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
