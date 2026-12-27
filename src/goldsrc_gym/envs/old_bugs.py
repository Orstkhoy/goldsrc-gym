"""
Rank 4: Fixed engine bugs that the exam puts back into a private engine build.

Each bug is a list of exact text edits, switched on by `GSR_EXAM_BUG=<number>`. With the switch off, the build behaves
like the healthy engine. An edit that no longer fits stops the build, so the exam never runs with a bug silently missing.
When a bug really happens in front of a player, the engine writes a line to the file named in `GSR_EXAM_MARK`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import pathlib

SWITCH = "GSR_EXAM_BUG"
MARK = "GSR_EXAM_MARK"
START = "GSR_EXAM_START"

_SIM = "engine/world/src/world_simulation.cpp"
_LOAD = "engine/world/src/world_sim_load.cpp"
_BRUSHES = "engine/world/src/world_sim_load_brushes.cpp"
_TRIGGERS = "engine/world/src/world_sim_triggers.cpp"
_STATE = "engine/world/src/world_sim_state.cpp"
_TRAINS = "engine/world/src/world_sim_trains.cpp"
_CRATES = "engine/world/src/world_sim_pushables.cpp"
_FRAME = "engine/runtime/src/engine_frame.cpp"
_MAP_LOAD = "engine/runtime/src/engine_world_load.cpp"

HEADER_PATH = "engine/core/include/gsr/core/exam.hpp"
HEADER = """#pragma once
// Private goldsrc-gym exam build. Never part of the real engine.
#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
namespace gsr::exam {
[[nodiscard]] inline bool on(int bug) noexcept {
    static const int active = [] {
        const char* v = std::getenv("GSR_EXAM_BUG");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return active == bug;
}
inline void happened() noexcept {
    static bool told = false;
    if (told) return;
    told = true;
    const char* path = std::getenv("GSR_EXAM_MARK");
    if (path == nullptr) return;
    if (std::FILE* f = std::fopen(path, "a"); f != nullptr) {
        std::fputs("x\\n", f);
        std::fclose(f);
    }
}
// Only for the proof, never for the exam: start at "x y z" with all weapons
[[nodiscard]] inline bool start_at(float (&at)[3]) noexcept {
    const char* v = std::getenv("GSR_EXAM_START");
    return v != nullptr && std::sscanf(v, "%f %f %f", &at[0], &at[1], &at[2]) == 3;
}
// Movers that leave one of their parts behind
inline std::vector<int>& leaving_parts_behind() {
    static std::vector<int> ids;
    return ids;
}
} // namespace gsr::exam
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
"""

_INCLUDE_AFTER = {
    _SIM: '#include "world_sim_internal.hpp"\n',
    _LOAD: '#include "world_sim_internal.hpp"\n',
    _BRUSHES: '#include "world_sim_internal.hpp"\n',
    _TRIGGERS: '#include "world_sim_internal.hpp"\n',
    _STATE: '#include "world_sim_internal.hpp"\n',
    _TRAINS: '#include "world_sim_internal.hpp"\n',
    _CRATES: '#include "world_sim_internal.hpp"\n',
    _FRAME: '#include "engine_internal.hpp"\n',
    _MAP_LOAD: '#include "engine_internal.hpp"\n',
}


@dataclass(frozen=True, slots=True)
class Edit:
    file: str
    old: str
    new: str


@dataclass(frozen=True, slots=True)
class OldBug:
    """`maps` are the maps from the original report. `exact` is False when the symptom comes back in another way or place."""

    number: int
    title: str
    maps: tuple[str, ...]
    edits: tuple[Edit, ...]
    exact: bool = True
    label: str = ""

    @property
    def name(self) -> str:
        return self.label or f"#{self.number}"


# Not an old bug. Today's checks must find it, otherwise the exam itself is broken and a low score means nothing.
CONTROL = OldBug(
    1,
    "The player gets pushed into the floor",
    ("c1a0",),
    (
        Edit(
            _FRAME,
            "    player_.step(collision_, cmd, dt);\n\n    if (!player_.is_noclip() && !player_dead_) {\n",
            "    player_.step(collision_, cmd, dt);\n\n"
            "    if (exam::on(1)) {\n"
            "        const Vec3 at = player_.origin_goldsrc();\n"
            "        const Vec3 from = physics::BspCollisionWorld::yup_to_goldsrc(world_info_.spawn_position);\n"
            "        const f32 away = (at.x - from.x) * (at.x - from.x) + (at.y - from.y) * (at.y - from.y);\n"
            "        if (away > 256.0f * 256.0f && player_.is_on_ground() && !collision_.trace_hull(at, at, 1u).all_solid) {\n"
            "            player_.translate_goldsrc({0.0f, 0.0f, -44.0f});\n"
            "            exam::happened();\n"
            "        }\n"
            "    }\n\n"
            "    if (!player_.is_noclip() && !player_dead_) {\n",
        ),
    ),
)

OLD_BUGS = (
    OldBug(
        13,
        "A barrier swings open, but its collision stays closed",
        ("c0a0c",),  # reported on surf_ski_2, a Counter-Strike map
        (
            Edit(
                _STATE,
                "                   (std::abs(ent.rot_axis.x) > 0.5f || std::abs(ent.rot_axis.y) > 0.5f)) {\n            const f32 ang",
                "                   (std::abs(ent.rot_axis.x) > 0.5f || std::abs(ent.rot_axis.y) > 0.5f) && !exam::on(13)) {\n"
                "            const f32 ang",
            ),
            Edit(
                _STATE,
                "            std::abs(mover_rotation_deg(ent, ent.progress)) > 0.5f;\n        u8 nav_flags",
                "            std::abs(mover_rotation_deg(ent, ent.progress)) > 0.5f && !exam::on(13);\n        u8 nav_flags",
            ),
            Edit(
                _SIM,
                "    // Auto-trigger unnamed scripted_sequence when player enters m_flRadius\n",
                "    if (exam::on(13)) {\n"
                "        for (const auto& ent : entities_) {\n"
                "            if (ent.killed || !ent.solid || ent.kind != BrushEntityKind::DoorRotating || std::abs(ent.rot_axis.z) > 0.5f ||\n"
                "                std::abs(ent.travel_distance * ent.progress) < 5.0f) {\n"
                "                continue;\n"
                "            }\n"
                "            const Vec3 at = player_origin_goldsrc;\n"
                "            const Vec3 lo = ent.base_mins_goldsrc;\n"
                "            const Vec3 hi = ent.base_maxs_goldsrc;\n"
                "            if (at.x > lo.x - 24.0f && at.x < hi.x + 24.0f && at.y > lo.y - 24.0f && at.y < hi.y + 24.0f &&\n"
                "                at.z > lo.z - 44.0f && at.z < hi.z + 44.0f) {\n"
                "                exam::happened();\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "    // Auto-trigger unnamed scripted_sequence when player enters m_flRadius\n",
            ),
        ),
        exact=True,
    ),
    OldBug(
        22,
        "Unbreakable glass breaks",
        ("rapidcore",),
        (
            Edit(_BRUSHES, "be.unbreakable = (mat == 7);", "be.unbreakable = (mat == 7) && !exam::on(22);"),
            Edit(
                _TRIGGERS,
                "    ent.broken = true;\n    ent.solid = false;\n",
                "    ent.broken = true;\n    ent.solid = false;\n"
                "    if (exam::on(22) && ent.break_material == 7u) exam::happened();\n",
            ),
        ),
    ),
    OldBug(
        37,
        "The moving tram pushes the player to its front",
        ("c0a0d",),
        (
            Edit(
                _FRAME,
                "        player_.ride(ground_entity_id, {carry.x * inv_dt, carry.y * inv_dt, carry.z * inv_dt});\n",
                "        player_.ride(ground_entity_id, {carry.x * inv_dt, carry.y * inv_dt, carry.z * inv_dt});\n"
                "        if (exam::on(37)) {\n"
                "            if (math::dot(carry, carry) > 1e-6f) exam::happened();\n"
                "            player_.set_base_velocity_goldsrc({carry.x * inv_dt, carry.y * inv_dt, carry.z * inv_dt});\n"
                "        }\n",
            ),
        ),
    ),
    OldBug(
        39,
        "The campaign starts with all weapons",
        ("c0a0",),  # reported on c0a0e, where a player who starts there directly falls out of the world
        (
            Edit(
                _MAP_LOAD,
                "        if (!is_transition) {\n            weapons_.reset_empty_loadout();\n",
                "        if (exam::on(39)) exam::happened();\n"
                "        float proof[3]{};\n"
                "        if (!is_transition && !exam::on(39) && !exam::start_at(proof)) {\n            weapons_.reset_empty_loadout();\n",
            ),
        ),
    ),
    OldBug(
        46,
        "The wheel turns, but the bridge does not",
        ("t0a0a",),
        (
            Edit(
                _SIM,
                "                    if (std::abs(dst.progress - target_prog) > 1e-5f) {\n"
                "                        const Vec3 old_ofs = current_offset_goldsrc(dst);\n",
                "                    if (exam::on(46)) {\n"
                "                        exam::happened();\n"
                "                        continue;\n"
                "                    }\n"
                "                    if (std::abs(dst.progress - target_prog) > 1e-5f) {\n"
                "                        const Vec3 old_ofs = current_offset_goldsrc(dst);\n",
            ),
        ),
        exact=False,
    ),
    OldBug(
        47,
        "A broken crate can still be pushed around",
        ("t0a0b1",),
        (
            Edit(
                _CRATES,
                "        if (ent.killed || ent.kind != BrushEntityKind::Pushable || ent.broken) {\n",
                "        if (ent.killed || ent.kind != BrushEntityKind::Pushable || (ent.broken && !exam::on(47))) {\n",
            ),
            Edit(
                _CRATES,
                "        if (horiz_moved > 0.05f && ent.cooldown <= 0.0f) {\n",
                "        if (horiz_moved > 0.05f && ent.broken) exam::happened();\n"
                "        if (horiz_moved > 0.05f && ent.cooldown <= 0.0f) {\n",
            ),
        ),
    ),
    OldBug(
        63,
        "Crates cannot be pulled, and slide into other objects",
        ("t0a0b1",),
        (
            Edit(
                _CRATES,
                "                if (use_pressed && dt > 0.0f && ent.id != stands_on) {\n",
                "                if (exam::on(63) && use_pressed && player_dx * player_dx + player_dy * player_dy > 1e-4f) {\n"
                "                    exam::happened();\n"
                "                }\n"
                "                if (use_pressed && dt > 0.0f && ent.id != stands_on && !exam::on(63)) {\n",
            ),
            Edit(
                _CRATES,
                "        if (std::abs(clamped) < 1e-6f) {\n            return 0.0f;\n        }\n        for (const auto& other : entities_) {\n",
                "        if (std::abs(clamped) < 1e-6f) {\n            return 0.0f;\n        }\n"
                "        if (exam::on(63)) return clamped;\n"
                "        for (const auto& other : entities_) {\n",
            ),
            Edit(
                _FRAME,
                "    if (!player_.is_noclip()) {\n        Vec3 p_sep = player_.origin_goldsrc();\n",
                "    if (!player_.is_noclip() && !exam::on(63)) {\n        Vec3 p_sep = player_.origin_goldsrc();\n",
            ),
        ),
    ),
    OldBug(
        64,
        "The lift drives off without its button",
        ("c1a0a",),  # reported on t0a0d, but no lift there carries a button
        (
            Edit(
                _LOAD,
                "    for (auto& child : entities_) {\n        const bool is_button_child =\n",
                "    exam::leaving_parts_behind().clear();\n"
                "    for (auto& child : entities_) {\n        const bool is_button_child =\n",
            ),
            Edit(
                _LOAD,
                "                child.parent_mover_id = mover.id;\n",
                "                if (is_button_child && exam::on(64)) {\n"
                "                    exam::leaving_parts_behind().push_back(mover.id);\n"
                "                    break;\n"
                "                }\n"
                "                child.parent_mover_id = mover.id;\n",
            ),
            Edit(
                _TRAINS,
                "void WorldSimulation::sync_parented_children() {\n",
                "void WorldSimulation::sync_parented_children() {\n"
                "    for (const int id : exam::leaving_parts_behind()) {\n"
                "        for (const auto& mover : entities_) {\n"
                "            if (mover.id != id || mover.killed) continue;\n"
                "            const Vec3 d = mover.frame_delta;\n"
                "            if (d.x * d.x + d.y * d.y + d.z * d.z > 1e-6f) exam::happened();\n"
                "        }\n"
                "    }\n",
            ),
        ),
        exact=False,
    ),
    OldBug(
        812,
        "The game keeps changing back and forth between two maps",
        ("c0a0",),
        (
            Edit(
                _SIM,
                "                if (!ent.changelevel_use_only && !ent.suppressed_until_exit && changelevel_cooldown_ <= 0.0f) {\n",
                "                const bool held_back = ent.suppressed_until_exit || changelevel_cooldown_ > 0.0f;\n"
                "                if (exam::on(812) && held_back && !ent.changelevel_use_only) exam::happened();\n"
                "                if (!ent.changelevel_use_only && (!held_back || exam::on(812))) {\n",
            ),
        ),
        label="v0.8.12 a",
    ),
    OldBug(
        813,
        "Jumping in the moving tram throws the player off it",
        ("c0a0",),
        (
            Edit(
                _FRAME,
                "        if (player_.is_noclip() || player_.is_on_ladder() || player_.water_level() >= 2) {\n"
                "            player_.ride(0, {});\n",
                "        const Vec3 tram_moves = world_sim_.entity_frame_delta(player_.ride_entity());\n"
                "        const bool thrown_off = exam::on(813) && math::dot(tram_moves, tram_moves) > 1e-6f;\n"
                "        if (thrown_off) exam::happened();\n"
                "        if (thrown_off || player_.is_noclip() || player_.is_on_ladder() || player_.water_level() >= 2) {\n"
                "            player_.ride(0, {});\n",
            ),
        ),
        label="v0.8.12 b",
    ),
)

# Lets the proof put a player where a bug was reported
PROOF_START = (
    Edit(
        _MAP_LOAD,
        "    // Apply deferred Save/Load state when loading a save that required switching maps\n",
        "    if (float at[3]{}; !is_transition && exam::start_at(at)) {\n"
        "        player_.restore_state_goldsrc({at[0], at[1], at[2]}, {0.0f, 0.0f, 0.0f}, false, false);\n"
        "        world_info_.spawn_position = player_.eye_position_yup();\n"
        "    }\n"
        "    // Apply deferred Save/Load state when loading a save that required switching maps\n",
    ),
)


def put_back(source: pathlib.Path, bugs: Sequence[OldBug] = (CONTROL, *OLD_BUGS)) -> None:
    """Write all switches into a private copy of the engine source. Changes nothing if one edit does not fit."""
    texts: dict[str, str] = {}
    for name, edits in [*((f"Bug {b.name}", b.edits) for b in bugs), ("The proof start", PROOF_START)]:
        for edit in edits:
            if edit.file not in texts:
                texts[edit.file] = (source / edit.file).read_text(encoding="utf-8")
            if (count := texts[edit.file].count(edit.old)) != 1:
                raise ValueError(
                    f"{name} no longer fits into {edit.file}: its place was found {count} times. "
                    "The engine code there has changed, so the edit in old_bugs.py needs an update."
                )
            texts[edit.file] = texts[edit.file].replace(edit.old, edit.new)
    for file, text in texts.items():
        include = _INCLUDE_AFTER.get(file)
        if include is not None:
            text = text.replace(include, include + '#include "gsr/core/exam.hpp"\n', 1)
        (source / file).write_text(text, encoding="utf-8", newline="\n")
    header = source / HEADER_PATH
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(HEADER, encoding="utf-8", newline="\n")
