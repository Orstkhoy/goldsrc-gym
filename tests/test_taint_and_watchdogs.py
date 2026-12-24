from __future__ import annotations

import unittest

from goldsrc_gym import (
    ActionCmd,
    ButtonMask,
    FaultInjectionConfig,
    GoldSrcGymEnv,
    TaintFlags,
)


class TestTaintAndWatchdogs(unittest.TestCase):
    def test_monotonic_taint_persists_across_changelevel(self) -> None:
        faults = FaultInjectionConfig(inject_npc_stuck_teleport=True)
        env = GoldSrcGymEnv(gym_id="ally_scanner_escort", seed=1, faults=faults)
        try:
            env.reset(seed=1)
            clean_snap, clean_taint = env.save_snapshot()
            self.assertEqual(clean_taint, 0)

            # Move near ally and recruit (+use) to trigger synthetic 1.5s stuck NPC teleport
            tainted_seen = False
            rules_seen: set[str] = set()
            for _ in range(12):
                _, _, _, info = env.step(ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.USE)))
                if info["tainted"]:
                    tainted_seen = True
                for f in info["findings"]:
                    rules_seen.add(f.rule_id)

            self.assertTrue(tainted_seen)
            self.assertIn("L1_NPC_SCRIPT_WARP", rules_seen)

            # Transition via trigger_changelevel -> taint MUST persist!
            env.trigger_changelevel("crouch_jump")
            self.assertTrue(env.taint_tracker.is_tainted)
            self.assertTrue(bool(env.taint_tracker.active_taint & int(TaintFlags.NPC_SCRIPT_STUCK_TELEPORT)))

            # Restoring an untainted snapshot clears taint cleanly
            env.restore_snapshot(clean_snap, clean_taint)
            self.assertFalse(env.taint_tracker.is_tainted)
        finally:
            env.close()

    def test_layer1_platform_slip_and_dead_button_watchdogs(self) -> None:
        # #37 Moving tram platform slip
        env_tram = GoldSrcGymEnv(
            gym_id="moving_tram",
            seed=5,
            faults=FaultInjectionConfig(inject_platform_slip=True),
        )
        try:
            env_tram.reset(seed=5)
            for _ in range(18):
                env_tram.step(ActionCmd(forward_move=1.0))
            _, _, _, info = env_tram.step(ActionCmd(forward_move=0.0, side_move=0.0))
            rule_ids = {f.rule_id for f in info["findings"]}
            self.assertIn("L1_PLATFORM_SLIP", rule_ids)
        finally:
            env_tram.close()

        # #64 Unresponsive +use button
        env_btn = GoldSrcGymEnv(
            gym_id="button_relay",
            seed=5,
            faults=FaultInjectionConfig(inject_dead_button=True),
        )
        try:
            env_btn.reset(seed=5)
            found_dead_btn = False
            for _ in range(30):
                _, _, _, info = env_btn.step(ActionCmd(forward_move=1.0, button_mask=int(ButtonMask.USE)))
                if any(f.rule_id == "L1_UNRESPONSIVE_USE" for f in info["findings"]):
                    found_dead_btn = True
                    break
            self.assertTrue(found_dead_btn)
        finally:
            env_btn.close()

    def test_layer2_render_and_hud_watchdogs_109_110_111(self) -> None:
        env = GoldSrcGymEnv(
            gym_id="tactical_arena",
            seed=9,
            faults=FaultInjectionConfig(
                inject_emissive_crate_hdr=True,
                inject_missing_scope_sprite=True,
                inject_vanished_dropped_gun=True,
            ),
        )
        try:
            env.reset(seed=9)
            collected_rules: set[str] = set()
            for _ in range(6):
                _, _, _, info = env.step(
                    ActionCmd(
                        forward_move=0.5,
                        button_mask=int(ButtonMask.ATTACK1 | ButtonMask.ATTACK2),
                    )
                )
                for f in info["findings"]:
                    collected_rules.add(f.rule_id)

            self.assertIn("L2_FALSE_EMISSIVE_HDR", collected_rules)
            self.assertIn("L2_MISSING_SCOPE_HUD", collected_rules)
            self.assertIn("L2_PREMATURE_MODEL_LOSS", collected_rules)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
