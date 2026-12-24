"""Rank 1 — Wire protocol bindings (`QaShmSlot` mmap ring + localhost JSON-RPC)."""

from goldsrc_gym.protocol.rpc_client import QaRpcClient, build_rpc_request_line
from goldsrc_gym.protocol.shm_layout import (
    EXPECTED_BLOCK_OFFSETS,
    EXPECTED_SLOT_SIZE,
    GSR_QA_SHM_ABI_VERSION,
    GSR_QA_SHM_MAGIC,
    QaShmSlot,
    SharedMemorySlotBuffer,
)

__all__ = [
    "EXPECTED_BLOCK_OFFSETS",
    "EXPECTED_SLOT_SIZE",
    "GSR_QA_SHM_ABI_VERSION",
    "GSR_QA_SHM_MAGIC",
    "QaRpcClient",
    "QaShmSlot",
    "SharedMemorySlotBuffer",
    "build_rpc_request_line",
]
