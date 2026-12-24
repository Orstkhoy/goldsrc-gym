from __future__ import annotations

import ctypes
import json
import unittest

from goldsrc_gym.protocol import (
    EXPECTED_BLOCK_OFFSETS,
    EXPECTED_SLOT_SIZE,
    GSR_QA_SHM_MAGIC,
    QaRpcClient,
    QaShmSlot,
    SharedMemorySlotBuffer,
    build_rpc_request_line,
)
from goldsrc_gym.types import ActionCmd, ButtonMask


class TestShmAbiAndProtocol(unittest.TestCase):
    def test_slot_size_and_64b_cache_alignment(self) -> None:
        self.assertEqual(ctypes.sizeof(QaShmSlot), EXPECTED_SLOT_SIZE)
        self.assertEqual(EXPECTED_SLOT_SIZE, 67136)
        self.assertEqual(EXPECTED_SLOT_SIZE % 64, 0)
        for field_name, expected_offset in EXPECTED_BLOCK_OFFSETS.items():
            self.assertEqual(getattr(QaShmSlot, field_name).offset, expected_offset)

    def test_mmap_action_and_observation_roundtrip(self) -> None:
        shm = SharedMemorySlotBuffer()
        try:
            self.assertEqual(shm.slot.magic, GSR_QA_SHM_MAGIC)
            seq = shm.write_action(
                ActionCmd(forward_move=0.75, side_move=-0.25, button_mask=int(ButtonMask.JUMP | ButtonMask.DUCK))
            )
            self.assertEqual(seq, 1)
            self.assertAlmostEqual(shm.slot.forward_move, 0.75, places=5)
            self.assertAlmostEqual(shm.slot.side_move, -0.25, places=5)
            obs = shm.read_observation()
            self.assertEqual(obs.ray_depth_q16.shape, (36, 64))
            self.assertEqual(obs.ray_mat_entity.shape, (36, 64))
            self.assertIsNone(obs.rgb_160x120)
        finally:
            shm.close()

    def test_rpc_loopback_and_identifier_security(self) -> None:
        with self.assertRaises(ValueError):
            QaRpcClient(host="192.168.1.50", port=27100)

        with self.assertRaises(ValueError):
            build_rpc_request_line(1, "load_map", {"map_stem": "../c1a0"})

        with self.assertRaises(ValueError):
            build_rpc_request_line(1, "eval_arbitrary_shell", {})

        line = build_rpc_request_line(7, "load_map", {"map_stem": "c1a0d", "seed": 99})
        parsed = json.loads(line.decode("utf-8"))
        self.assertEqual(parsed["jsonrpc"], "2.0")
        self.assertEqual(parsed["id"], 7)
        self.assertEqual(parsed["params"]["map_stem"], "c1a0d")


if __name__ == "__main__":
    unittest.main()
