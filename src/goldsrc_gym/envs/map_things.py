"""
Rank 4: The things on a map that a person has a word for: doors, buttons, ladders, crates and so on.

Reads names and sizes out of the local map file. Whether a player can see a thing right now is decided in `senses.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import pathlib
import re
import struct

ENTITY_LUMP, MODEL_LUMP = 0, 14
MODEL_BYTES = 64
MAX_THINGS = 2000

WORDS = {
    "func_door": "door",
    "func_door_rotating": "door",
    "momentary_door": "door",
    "func_button": "button",
    "func_rot_button": "button",
    "momentary_rot_button": "valve",
    "func_ladder": "ladder",
    "func_pushable": "crate",
    "func_breakable": "breakable",
    "func_healthcharger": "health_station",
    "func_recharge": "suit_charger",
    "func_tank": "mounted_gun",
    "func_plat": "lift",
    "func_platrot": "lift",
    "func_train": "lift",
    "func_tracktrain": "train",
}
ITEM = "item"  # weapons, ammunition and so on, which are picked up by walking over them
ITEM_NAMES = ("weapon_", "ammo_", "item_")
USABLE = frozenset({"door", "button", "valve", "health_station", "suit_charger", "mounted_gun", "train"})


@dataclass(frozen=True, slots=True)
class Thing:
    id: str  # a word and a number, for example door_3
    word: str
    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]

    @property
    def middle(self) -> tuple[float, float, float]:
        x, y, z = ((a + b) / 2.0 for a, b in zip(self.mins, self.maxs))
        return x, y, z


def read_things(bsp: pathlib.Path) -> list[Thing]:
    """All known things of a map. A missing or damaged file gives an empty list."""
    try:
        data = bsp.read_bytes()
        spans = [struct.unpack_from("<ii", data, 4 + 8 * lump) for lump in (ENTITY_LUMP, MODEL_LUMP)]
        (e_at, e_len), (m_at, m_len) = spans
        text = data[e_at : e_at + e_len].decode("latin-1")
        models = [struct.unpack_from("<9f", data, m_at + MODEL_BYTES * i) for i in range(m_len // MODEL_BYTES)]
    except (OSError, struct.error):
        return []
    things: list[Thing] = []
    numbers: dict[str, int] = {}
    for block in re.findall(r"\{([^}]*)\}", text):
        keys = dict(re.findall(r'"([^"]*)" "([^"]*)"', block))
        if keys.get("classname", "").startswith(ITEM_NAMES):
            try:
                x, y, z = (float(v) for v in keys.get("origin", "").split())
            except ValueError:
                continue
            numbers[ITEM] = numbers.get(ITEM, 0) + 1
            things.append(Thing(f"{ITEM}_{numbers[ITEM]}", ITEM, (x - 16.0, y - 16.0, z), (x + 16.0, y + 16.0, z + 16.0)))
            continue
        word = WORDS.get(keys.get("classname", ""))
        model = keys.get("model", "")
        if word is None or not model.startswith("*") or not model[1:].isdigit() or int(model[1:]) >= len(models):
            continue
        sizes = models[int(model[1:])]
        try:
            ox, oy, oz = (float(v) for v in keys.get("origin", "0 0 0").split())
        except ValueError:
            ox = oy = oz = 0.0
        numbers[word] = numbers.get(word, 0) + 1
        mins, maxs = (sizes[0] + ox, sizes[1] + oy, sizes[2] + oz), (sizes[3] + ox, sizes[4] + oy, sizes[5] + oz)
        things.append(Thing(f"{word}_{numbers[word]}", word, mins, maxs))
        if len(things) >= MAX_THINGS:
            break
    return things
