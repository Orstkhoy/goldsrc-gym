## Summary
<!-- Describe what this PR changes and why. -->

## Related Issues
<!-- e.g. Fixes #12 -->

## Checklist
- [ ] `python3 tools/preflight.py` passes locally (C/Python `QaShmSlot` ABI lockstep, acyclic module DAG, `<= 900` lines per file, version lockstep)
- [ ] All unit & integration tests pass (`pytest` / `python3 -m unittest discover -s tests`) and regression tests were added for any bugfix
- [ ] Strict taint-gating & policy sensory isolation preserved (no internal QA counters leaked into RL policy observations; monotonic taint preserved across `trigger_changelevel`)
- [ ] Zero proprietary Valve/mod assets or playthrough media committed (`.bsp`, `.wad`, `.mdl`, `.wav`, `.mp3`, `.spr`, `.pak`, `.dem`, `.sav`, `.ent`, `.mp4`, `.png`, `.jpg`, `.npz`)
- [ ] Affected Markdown documentation synced (`CHANGELOG.md`, `README.md`, `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`, `docs/specs/*`)
