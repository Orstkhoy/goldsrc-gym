"""The player who pulls, pushes, holds and hits things on the map."""

from __future__ import annotations

import unittest

import numpy as np

from goldsrc_gym.agents.players import BACK, FORWARD, HIT, USE, curious_player
from goldsrc_gym.envs.campaign_env import BODY_SIZE, MEMORY_SHAPE, PITCH_DEG, VIEW_SHAPE, YAW_DEG, CampaignObs


def seen(units: float = 4000.0, row: int = 9, column: int = 16, *, thing: bool = True, players: int = 1) -> CampaignObs:
    """An open room, with one crate or button at this distance and place in the view."""
    view = np.zeros((players, *VIEW_SHAPE), dtype=np.float32)
    view[:, 0] = 1.0
    if thing:
        view[:, 0, row, column] = np.log1p(units / 16.0) / np.log1p(256.0)
        view[:, 2, row, column] = 1.0
    return CampaignObs(view, np.zeros((players, *MEMORY_SHAPE), np.float32), np.zeros((players, BODY_SIZE), np.float32))


class TestCuriousPlayer(unittest.TestCase):
    def test_turns_and_walks_to_a_thing(self) -> None:
        choose = curious_player(0)
        walk, _, yaw, pitch, button = choose(seen(300.0, row=14, column=20))[0]
        self.assertEqual((walk, button), (FORWARD, 0))
        self.assertLess(YAW_DEG[yaw], 0.0)  # it is on the right
        self.assertGreater(PITCH_DEG[pitch], 0.0)  # and below
        walk, _, yaw, pitch, _ = choose(seen(300.0, row=2, column=2))[0]
        self.assertEqual((walk, YAW_DEG[yaw], PITCH_DEG[pitch]), (0, 30.0, -12.0))

    def test_tries_everything_and_moves_on(self) -> None:
        choose = curious_player(3)
        done = [tuple(int(v) for v in choose(seen(30.0))[0]) for _ in range(80)]
        tried = {(a[0], a[4]) for a in done}
        self.assertTrue({(BACK, USE), (FORWARD, 0), (0, USE), (0, HIT)} <= tried, tried)
        # Somebody who has tried everything explores again, although the thing is still there
        self.assertTrue(all(a[0] == FORWARD for a in done[70:]), done[70:])

    def test_pulls_for_long_enough(self) -> None:
        choose = curious_player(3)
        done = [choose(seen(30.0))[0] for _ in range(80)]
        self.assertEqual(sum(a[0] == BACK and a[4] == USE for a in done), 8)

    def test_gives_up_on_what_it_cannot_reach(self) -> None:
        choose = curious_player(0)
        steps = [choose(seen(300.0, row=2, column=2))[0] for _ in range(90)]
        self.assertEqual(steps[0][0], 0)
        self.assertEqual(steps[85][0], FORWARD)  # exploring again

    def test_explores_without_things_and_players_do_not_share_hands(self) -> None:
        choose = curious_player(0)
        self.assertEqual(choose(seen(thing=False))[0][0], FORWARD)
        obs = seen(30.0, players=2)
        obs.view[1, 2] = 0.0
        moves = [choose(obs) for _ in range(6)]
        self.assertTrue(all(m[1][0] == FORWARD for m in moves))
        self.assertTrue(any(m[0][0] != FORWARD or m[0][4] for m in moves))


if __name__ == "__main__":
    unittest.main()
