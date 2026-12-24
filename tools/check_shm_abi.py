#!/usr/bin/env python3
"""
Verify byte-for-byte struct layout parity between `protocol/qa_shm_abi.h`
and `src/goldsrc_gym/protocol/shm_layout.py` (including native C compiler
`offsetof` / `sizeof` verification whenever `cc`, `gcc`, or `clang` exists).
"""

from __future__ import annotations

import ctypes
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from goldsrc_gym.protocol.shm_layout import (  # noqa: E402
    EXPECTED_BLOCK_OFFSETS,
    EXPECTED_SLOT_SIZE,
    QaShmSlot,
)


def verify_python_ctypes() -> tuple[bool, list[str]]:
    errors: list[str] = []
    actual_size = ctypes.sizeof(QaShmSlot)
    if actual_size != EXPECTED_SLOT_SIZE:
        errors.append(f"ctypes.sizeof(QaShmSlot) = {actual_size}, expected {EXPECTED_SLOT_SIZE}")
    if actual_size % 64 != 0:
        errors.append(f"QaShmSlot size ({actual_size}) is not a 64-byte cache-line multiple")

    for field_name, expected_off in EXPECTED_BLOCK_OFFSETS.items():
        field_desc = getattr(QaShmSlot, field_name, None)
        if field_desc is None:
            errors.append(f"Missing field on QaShmSlot: {field_name}")
            continue
        if field_desc.offset != expected_off:
            errors.append(
                f"Field `{field_name}` offset mismatch: ctypes={field_desc.offset}, expected={expected_off}"
            )
    return len(errors) == 0, errors


def verify_native_c_compiler() -> tuple[bool, str]:
    compiler = None
    for cand in ("cc", "gcc", "clang"):
        found = shutil.which(cand)
        if found:
            compiler = found
            break

    if compiler is None:
        return True, "Native C compiler not on PATH; Python ctypes static offsets verified."

    fields_to_probe = [name for name, _ in QaShmSlot._fields_]
    c_lines = [
        "#include <stdio.h>",
        "#include <stddef.h>",
        f'#include "{(REPO_ROOT / "protocol" / "qa_shm_abi.h").as_posix()}"',
        "int main(void) {",
        '    printf("{\\"__sizeof__\\": %zu", sizeof(GsrQaShmSlot));',
    ]
    for fname in fields_to_probe:
        c_lines.append(f'    printf(", \\"{fname}\\": %zu", offsetof(GsrQaShmSlot, {fname}));')
    c_lines.append('    printf("}\\n");')
    c_lines.append("    return 0;")
    c_lines.append("}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        c_src = tmp_path / "probe_abi.c"
        exe_out = tmp_path / ("probe_abi.exe" if sys.platform == "win32" else "probe_abi")
        c_src.write_text("\n".join(c_lines), encoding="utf-8")

        comp = subprocess.run(
            [compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_src), "-o", str(exe_out)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return False, f"C11 ABI probe failed to compile with {compiler}:\n{comp.stderr}"

        run = subprocess.run([str(exe_out)], capture_output=True, text=True)
        if run.returncode != 0:
            return False, f"C11 ABI probe execution failed:\n{run.stderr}"

        c_offsets = json.loads(run.stdout.strip())

    mismatches: list[str] = []
    if c_offsets["__sizeof__"] != ctypes.sizeof(QaShmSlot):
        mismatches.append(
            f"sizeof mismatch: C={c_offsets['__sizeof__']} vs Python={ctypes.sizeof(QaShmSlot)}"
        )

    for fname in fields_to_probe:
        py_off = getattr(QaShmSlot, fname).offset
        c_off = c_offsets[fname]
        if py_off != c_off:
            mismatches.append(f"offsetof({fname}): C={c_off} vs Python={py_off}")

    if mismatches:
        return False, "C <-> Python ABI mismatch:\n  " + "\n  ".join(mismatches)

    return (
        True,
        f"Verified {len(fields_to_probe)} fields & {c_offsets['__sizeof__']}B total size against `{pathlib.Path(compiler).name} -std=c11`.",
    )


def main() -> int:
    ok_py, py_errs = verify_python_ctypes()
    if not ok_py:
        for err in py_errs:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1

    ok_c, msg_c = verify_native_c_compiler()
    if not ok_c:
        print(f"[FAIL] {msg_c}", file=sys.stderr)
        return 1

    print(f"[PASS] QaShmSlot ABI lockstep OK ({msg_c})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
