"""
Rank 4: Builds the private exam engine, a copy of the engine source with switchable old bugs.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import os
import pathlib
import shutil
import subprocess

from goldsrc_gym.envs.old_bugs import CONTROL, HEADER, OLD_BUGS, put_back

TARGET = "gsr_qa_worker"


def _run(command: list[str], log: pathlib.Path) -> None:
    env = {**os.environ, "CL": f"/MP {os.environ.get('CL', '')}"}  # lets Visual Studio compile on all cores
    with log.open("ab") as out:
        code = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env).returncode
    if code != 0:
        raise RuntimeError(f"`{' '.join(command[:4])} ...` failed. See {log}")


def _find_worker(build: pathlib.Path) -> pathlib.Path | None:
    names = (TARGET, f"{TARGET}.exe")
    return next((p for d in (build / "Release", build) for n in names if (p := d / n).is_file()), None)


def build_exam_engine(source: pathlib.Path, folder: pathlib.Path, say: Callable[[str], None] = print) -> tuple[pathlib.Path, str]:
    """
    Build the exam engine from the last commit of the engine repository in `source`, which is only read.

    Returns the engine worker and the commit. Does nothing when this commit was already built with the same old bugs.
    """
    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"The exam builds its own engine, which needs `{tool}`")
    git = ["git", "-C", str(source), "rev-parse", "HEAD"]
    answer = subprocess.run(git, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if answer.returncode != 0:
        raise RuntimeError(f"{source} is not a git copy of the engine")
    commit = answer.stdout.strip()

    folder.mkdir(parents=True, exist_ok=True)
    copy, stamp, log = folder / "engine", folder / "built.txt", folder / "build.log"
    key = hashlib.sha256(f"{commit}{HEADER}{CONTROL}{OLD_BUGS}".encode()).hexdigest()
    worker = _find_worker(copy / "build")
    if worker is not None and stamp.is_file() and stamp.read_text(encoding="utf-8") == key:
        return worker, commit

    stamp.unlink(missing_ok=True)
    log.unlink(missing_ok=True)
    say(f"[EXAM] Building the exam engine from {commit[:7]}. The first time takes some minutes")
    if not (copy / ".git").is_dir():
        _run(["git", "clone", "-q", "--no-checkout", str(source), str(copy)], log)
    _run(["git", "-C", str(copy), "fetch", "-q", str(source), commit], log)
    _run(["git", "-C", str(copy), "checkout", "-q", "--force", "--detach", commit], log)
    put_back(copy)
    options = ["-DCMAKE_BUILD_TYPE=Release", "-DGSR_ENABLE_VULKAN=OFF", "-DGSR_BUILD_TESTS=OFF"]
    _run(["cmake", "-S", str(copy), "-B", str(copy / "build"), *options], log)
    _run(["cmake", "--build", str(copy / "build"), "--config", "Release", "--target", TARGET, "--parallel"], log)
    worker = _find_worker(copy / "build")
    if worker is None:
        raise RuntimeError(f"The build made no {TARGET}. See {log}")
    stamp.write_text(key, encoding="utf-8")
    return worker, commit
