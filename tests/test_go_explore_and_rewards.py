from __future__ import annotations

import unittest

from goldsrc_gym import GoExploreFrontierPool, TaintGatedRewardShaper


class TestGoExploreAndRewards(unittest.TestCase):
    def test_taint_zeroes_intrinsic_rewards_and_penalizes_onset(self) -> None:
        shaper = TaintGatedRewardShaper(
            beta_rnd=0.5,
            gamma_e3b=0.2,
            alpha_video=1.0,
            discount_gamma=0.99,
            taint_penalty_lambda=3.0,
        )
        clean_r = shaper.compute(
            extrinsic_reward=1.0,
            novelty_score=1.0,
            phi_prev=0.2,
            phi_next=0.5,
            tainted=False,
            newly_tainted=False,
            e3b_bonus=0.5,
        )
        self.assertGreater(clean_r, 1.8)

        onset_r = shaper.compute(
            extrinsic_reward=5.0,
            novelty_score=1.0,
            phi_prev=0.2,
            phi_next=0.9,
            tainted=True,
            newly_tainted=True,
            e3b_bonus=1.0,
        )
        self.assertEqual(onset_r, -3.0)

        after_taint_r = shaper.compute(
            extrinsic_reward=5.0,
            novelty_score=1.0,
            phi_prev=0.2,
            phi_next=0.9,
            tainted=True,
            newly_tainted=False,
        )
        self.assertEqual(after_taint_r, 0.0)

    def test_go_explore_pool_quarantines_tainted_snapshots(self) -> None:
        pool = GoExploreFrontierPool(max_entries=8, seed=12)
        accepted_tainted = pool.try_archive(
            cell_key=101,
            snapshot_bytes=b'{"pos":[100,0,0]}',
            tainted=True,
            map_stem="c0a0e",
            progress_score=10.0,
        )
        self.assertFalse(accepted_tainted)
        self.assertEqual(len(pool), 0)
        self.assertEqual(pool.quarantined_rejections, 1)

        accepted_clean = pool.try_archive(
            cell_key=102,
            snapshot_bytes=b'{"pos":[200,0,0]}',
            tainted=False,
            map_stem="c1a0",
            progress_score=4.0,
        )
        self.assertTrue(accepted_clean)
        self.assertEqual(len(pool), 1)

        entry = pool.sample_frontier()
        self.assertEqual(entry.cell_key, 102)
        self.assertEqual(entry.map_stem, "c1a0")


if __name__ == "__main__":
    unittest.main()
