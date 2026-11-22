# Homeostasis

Application code for the Homeostasis-at-Home project: perception, decision, and
experiment layer built on top of pinned external simulators and planners.

External dependencies (read-only, pinned by commit/version, not modified here):
- PRPL `kindergarden` @ `3f57bb6` — simulation, camera/rendering, physics, robot state
- PRPL `kinder-baselines` @ `0c13d8b` — existing task models, TAMP skills, planners
- `bilevel_planning` @ `0.1.4` (PyPI) — SESAME solver

See `docs/interfaces.md` for implemented contracts and
`../../CONTEXT/ARCHITECTURE.md` in the workspace for the architecture map.
Do not patch upstream checkouts; wrap external APIs here.
