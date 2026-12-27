"""The alarms for a game that keeps changing maps, and for a campaign that starts with weapons."""

from __future__ import annotations

import unittest

from goldsrc_gym import ActionCmd
from goldsrc_gym.oracle.watchdogs import BugWatchdogSuite
from goldsrc_gym.protocol.shm_layout import SharedMemorySlotBuffer

LOOP, ARMED = "L1_MAP_LOOP", "L1_ARMED_AT_START"


class TestMapAlarms(unittest.TestCase):
    def setUp(self) -> None:
        self.buffer = SharedMemorySlotBuffer()
        self.suite = BugWatchdogSuite(enable_layer2=False)

    def _rules(self, map_stem: str, tick: int, changes: int = 0, weapons: int = 0) -> list[str]:
        slot = self.buffer.slot
        slot.map_stem, slot.total_sim_ticks = map_stem.encode(), tick
        slot.level_transition_count, slot.owned_weapons_mask = changes, weapons
        found = self.suite.evaluate(self.buffer.read_observation(), self.buffer.read_oracle_telemetry(), ActionCmd(step_ticks=8), 0)
        return [f.rule_id for f in found]

    def test_walking_through_the_campaign_is_fine(self) -> None:
        for n in range(20):  # a map change every two seconds, back and forth
            self.assertEqual(self._rules("c0a0a" if n % 2 else "c0a0b", 200 * n, changes=n), [])

    def test_going_back_at_once_is_fine(self) -> None:
        self.assertEqual(self._rules("c1a1", 8, changes=1), [])
        self.assertEqual(self._rules("c1a0", 16, changes=2), [])
        self.assertEqual(self._rules("c1a1", 200, changes=3), [])

    def test_a_loop_between_two_maps_is_noticed_once_per_map(self) -> None:
        rules = [self._rules("c1a1" if n % 2 else "c1a0", 8 * n, changes=n) for n in range(12)]
        self.assertEqual(rules.count([LOOP]), 2)
        self.assertEqual(rules[:3], [[], [], []])

    def test_a_loop_within_one_decision_is_noticed(self) -> None:
        self.assertEqual(self._rules("c1a0", 8, changes=8), [LOOP])

    def test_a_new_game_starts_counting_again(self) -> None:
        self._rules("c1a1", 8, changes=2)
        self.assertEqual(self._rules("c1a0", 16, changes=0), [])
        self.assertEqual(self._rules("c1a1", 24, changes=1), [])
        self.suite.reset()
        self.assertEqual(self._rules("c1a0", 32, changes=0), [])

    def test_a_new_campaign_has_no_weapons(self) -> None:
        self.assertEqual(self._rules("c0a0", 8), [])
        self.assertEqual(self._rules("c0a0", 16, weapons=0b1011), [ARMED])

    def test_weapons_are_fine_later(self) -> None:
        self.assertEqual(self._rules("c1a1", 8, weapons=0b1), [])
        self.assertEqual(self._rules("c0a0", 16, changes=1, weapons=0b1), [])  # somebody who came back


if __name__ == "__main__":
    unittest.main()
