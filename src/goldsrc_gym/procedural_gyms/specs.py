"""
Rank 2 — Registry of all 8 parameterized clean-room Half-Life skill gyms
and QA fault-injection configuration.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProceduralGymSpec:
    gym_id: str
    title: str
    mechanic: str
    goal_x_g: float
    max_episode_steps: int
    requires_crouch_jump: bool = False
    requires_crate_push: bool = False
    requires_button_press: bool = False
    requires_ladder_climb: bool = False
    requires_tram_ride: bool = False
    requires_breakable_attack: bool = False
    requires_ally_escort: bool = False
    requires_combat_clear: bool = False


@dataclass(slots=True)
class FaultInjectionConfig:
    """Synthetic engine fault flags used to regression-test Layer-1/2 bug watchdogs."""

    inject_platform_slip: bool = False
    inject_npc_stuck_teleport: bool = False
    inject_npc_script_timeout: bool = False
    inject_dead_button: bool = False
    inject_hull_all_solid: bool = False
    inject_emissive_crate_hdr: bool = False
    inject_missing_scope_sprite: bool = False
    inject_vanished_dropped_gun: bool = False


PROCEDURAL_GYM_SPECS: dict[str, ProceduralGymSpec] = {
    "crouch_jump": ProceduralGymSpec(
        gym_id="crouch_jump",
        title="Hull-3 Crouch-Jump Vent",
        mechanic="Air-duck over a 48u lip into a low Hull-3 ventilation duct",
        goal_x_g=320.0,
        max_episode_steps=220,
        requires_crouch_jump=True,
    ),
    "crate_bridge": ProceduralGymSpec(
        gym_id="crate_bridge",
        title="Pushable Crate Pit Bridge",
        mechanic="Push/pull a func_pushable crate into a floor pit to cross safely",
        goal_x_g=360.0,
        max_episode_steps=280,
        requires_crate_push=True,
    ),
    "button_relay": ProceduralGymSpec(
        gym_id="button_relay",
        title="Timed Button & Blast Door Relay",
        mechanic="Activate wall func_button (+use) and pass timed remote blast door",
        goal_x_g=380.0,
        max_episode_steps=260,
        requires_button_press=True,
    ),
    "ladder_climb": ProceduralGymSpec(
        gym_id="ladder_climb",
        title="Vertical Ladder Shaft & Dismount",
        mechanic="Attach to vertical func_ladder, climb 192u, and dismount onto balcony",
        goal_x_g=260.0,
        max_episode_steps=260,
        requires_ladder_climb=True,
    ),
    "moving_tram": ProceduralGymSpec(
        gym_id="moving_tram",
        title="Moving TrackTrain Platform Carry",
        mechanic="Board moving func_tracktrain and ride across void chasm without slipping",
        goal_x_g=440.0,
        max_episode_steps=300,
        requires_tram_ride=True,
    ),
    "breakable_vent": ProceduralGymSpec(
        gym_id="breakable_vent",
        title="Breakable Grate & Dark Duct",
        mechanic="Shatter blocking func_breakable grate with crowbar/firearm to advance",
        goal_x_g=300.0,
        max_episode_steps=220,
        requires_breakable_attack=True,
    ),
    "ally_scanner_escort": ProceduralGymSpec(
        gym_id="ally_scanner_escort",
        title="Scientist Retinal-Scanner Escort",
        mechanic="Recruit friendly NPC (+use) and escort to retinal scanner blast door",
        goal_x_g=400.0,
        max_episode_steps=320,
        requires_ally_escort=True,
    ),
    "tactical_arena": ProceduralGymSpec(
        gym_id="tactical_arena",
        title="Cover Combat & Wall Charger Arena",
        mechanic="Neutralize hostile target using cover, reload discipline, and HEV charger",
        goal_x_g=340.0,
        max_episode_steps=300,
        requires_combat_clear=True,
    ),
}


def list_procedural_gyms() -> list[ProceduralGymSpec]:
    return list(PROCEDURAL_GYM_SPECS.values())


def get_procedural_gym_spec(gym_id: str) -> ProceduralGymSpec:
    if gym_id not in PROCEDURAL_GYM_SPECS:
        valid = ", ".join(sorted(PROCEDURAL_GYM_SPECS))
        raise KeyError(f"Unknown procedural gym {gym_id!r}. Available gyms: {valid}")
    return PROCEDURAL_GYM_SPECS[gym_id]
