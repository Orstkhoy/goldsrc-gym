"""
Rank 3 — Zero-Asset Reproducible Bug Bundle Exporter (Markdown + JSON).

Never bundles copyrighted `.bsp`, `.pak`, `.sav`, or `.mp4` files; records only
clean-room map identifiers, IEEE CRC32, `setpos`/`setang`, deterministic seeds,
and minimal `ActionCmd` replay traces.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any, Sequence

from goldsrc_gym.types import ActionCmd, BugFinding


def format_issue_bundle_json(
    finding: BugFinding,
    *,
    seed: int,
    minimal_trace: Sequence[ActionCmd],
    engine_version: str = "v0.11.4",
    start_snapshot: bytes | None = None,
    faults: dict[str, Any] | None = None,
) -> str:
    """
    Everything needed to replay the finding: reset with `seed`, restore `start_snapshot` if there is
    one, then apply `minimal_trace`. `faults` lists synthetic faults of the procedural test rooms.
    """
    payload = {
        "schema": "goldsrc-gym.bug-bundle.v2",
        "engine_version": engine_version,
        "seed": int(seed),
        "start_snapshot": start_snapshot.decode("utf-8") if start_snapshot else None,
        "faults": faults or {},
        "finding": asdict(finding),
        "setpos_command": (
            f"setpos {finding.origin_g[0]:.2f} {finding.origin_g[1]:.2f} {finding.origin_g[2]:.2f}; "
            f"setang {finding.view_angles_deg[1]:.2f} {finding.view_angles_deg[0]:.2f} 0"
        ),
        "minimal_trace_len": len(minimal_trace),
        "minimal_trace": [asdict(cmd) for cmd in minimal_trace],
    }
    return json.dumps(payload, indent=2)


def format_issue_markdown(
    finding: BugFinding,
    *,
    seed: int,
    minimal_trace: Sequence[ActionCmd],
    engine_version: str = "v0.11.4",
    start_snapshot: bytes | None = None,
) -> str:
    x, y, z = finding.origin_g
    yaw, pitch = finding.view_angles_deg
    detail_lines = "\n".join(f"- `{k}`: `{v}`" for k, v in sorted(finding.details.items()))
    if not detail_lines:
        detail_lines = "- *(none)*"

    return (
        f"## [{finding.rule_id}] {finding.summary}\n\n"
        f"- **Map:** `{finding.map_stem}.bsp` (`CRC32: 0x{finding.map_crc32:08X}`)\n"
        f"- **Engine Baseline:** `{engine_version}`\n"
        f"- **Watchdog Layer / Severity:** Layer {finding.layer} (`{finding.severity}`)\n"
        f"- **Sim Tick / Seed:** `tick={finding.sim_tick}` · `seed={seed}`\n"
        f"- **Starts From:** {'the saved state in the JSON bundle' if start_snapshot else 'a cold reset'}\n"
        f"- **Monotonic Taint Mask:** `0x{finding.taint_flags:02X}`\n"
        f"- **Exact Console Teleport:** `setpos {x:.1f} {y:.1f} {z:.1f}; setang {pitch:.1f} {yaw:.1f} 0`\n"
        f"- **Bisected Minimal Action Trace:** `{len(minimal_trace)}` step(s)\n\n"
        f"### Invariant Telemetry\n{detail_lines}\n"
    )
