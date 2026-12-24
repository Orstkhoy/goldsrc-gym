"""
Rank 1 — Cross-Process Named POSIX / Win32 Shared-Memory Segment Wrapper.

Provides `NamedSharedMemorySlot` over `multiprocessing.shared_memory.SharedMemory`
so external `goldsrc_reborn --qa-shm=<segment_name>` worker processes and Python
trainers share the `67,136`-byte `QaShmSlot` with zero-copy lockstep handshakes.
"""

from __future__ import annotations

from multiprocessing import resource_tracker, shared_memory
import re
import subprocess
import time
from typing import Any

from goldsrc_gym.protocol.shm_layout import (
    EXPECTED_SLOT_SIZE,
    GSR_QA_SHM_ABI_VERSION,
    GSR_QA_SHM_MAGIC,
    SharedMemorySlotBuffer,
)
from goldsrc_gym.types import ActionCmd, SlotFlags

SAFE_SHM_NAME_RE = re.compile(r"^[A-Za-z0-9_]{3,48}$")
_PROCESS_OWNED_SEGMENTS: set[str] = set()


class NamedSharedMemorySlot:
    """OS-backed named shared-memory segment wrapping `SharedMemorySlotBuffer`."""

    def __init__(self, name: str, *, create: bool = True) -> None:
        if not SAFE_SHM_NAME_RE.match(name):
            raise ValueError(
                f"Unsafe shared-memory segment name {name!r}; must match {SAFE_SHM_NAME_RE.pattern}"
            )
        self.name = name
        self._owner = bool(create)
        self._shm = shared_memory.SharedMemory(
            name=name,
            create=create,
            size=EXPECTED_SLOT_SIZE,
        )
        if self._owner:
            _PROCESS_OWNED_SEGMENTS.add(self.name)
        elif self.name not in _PROCESS_OWNED_SEGMENTS and hasattr(self._shm, "_name"):
            # Separate child process attaching to parent's segment: unregister from child's
            # resource_tracker (CPython gh-82300) so child exit never unlinks parent SHM.
            try:
                resource_tracker.unregister(self._shm._name, "shared_memory")  # type: ignore[attr-defined]
            except Exception:
                pass

        assert self._shm.buf is not None
        self.buffer = SharedMemorySlotBuffer(self._shm.buf)
        if create:
            self.buffer.slot.magic = GSR_QA_SHM_MAGIC
            self.buffer.slot.abi_version = GSR_QA_SHM_ABI_VERSION
            self.buffer.slot.req_seq = 0
            self.buffer.slot.ack_seq = 0
            self.buffer.slot.slot_flags = int(SlotFlags.HAS_RAYGRID)

    def step_lockstep(
        self,
        cmd: ActionCmd,
        *,
        strict_scripts: bool = True,
        timeout_s: float = 3.0,
        proc: subprocess.Popen[Any] | None = None,
    ) -> None:
        expected_seq = self.buffer.write_action(cmd, strict_scripts=strict_scripts)
        self.wait_for_ack(expected_seq, timeout_s=timeout_s, proc=proc)

    def wait_for_ack(
        self,
        expected_seq: int,
        *,
        timeout_s: float = 3.0,
        proc: subprocess.Popen[Any] | None = None,
    ) -> None:
        deadline = time.perf_counter() + max(0.01, float(timeout_s))
        spins = 0
        while int(self.buffer.slot.ack_seq) < expected_seq:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"Worker process exited (code {proc.returncode}) while waiting for ack_seq={expected_seq}"
                )
            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for SHM ack_seq={expected_seq} on segment {self.name!r} "
                    f"(current ack_seq={int(self.buffer.slot.ack_seq)})"
                )
            spins += 1
            if spins > 200:
                time.sleep(0.0002)

    def close(self, *, unlink: bool | None = None) -> None:
        should_unlink = self._owner if unlink is None else bool(unlink)
        if hasattr(self, "buffer") and hasattr(self.buffer, "slot"):
            del self.buffer.slot
        if hasattr(self, "_shm") and self._shm is not None:
            try:
                self._shm.close()
            except (FileNotFoundError, BufferError):
                pass
            if should_unlink:
                _PROCESS_OWNED_SEGMENTS.discard(self.name)
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
