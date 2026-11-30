# corede — Coherent RF Receiver Chain Designer

## Reference Specification
- Authoritative tool specification: `docs/SPEC.md`.
- Always check the spec before inventing new schemas, warning codes, or physics equations.

## Python & `uv` Tooling (Windows / Python 3.14)
- **Always** run Python, scripts, and tests via `uv run` (e.g., `uv run pytest`, `uv run python ...`). Never invoke bare `python` or `pytest`.
- **Always** manage dependencies via `uv add` / `uv add --dev`. Never edit `uv.lock` manually or invoke `pip`.
- Keep `corede.engine` and `corede.render` 100% UI-independent (zero `nicegui` imports inside `src/corede/engine/` or `src/corede/render/`).

## Repository Layout (src layout — import as `corede.<subpackage>`)
- `src/corede/engine/` — 100% generic RF physics, budgeter, and comparison library (zero vendor/program hardcoding).
- `src/corede/render/` — Plotly plots, terminal/HTML tables, and pure-Python SVG diagrams.
- `src/corede/ui/` — Thin NiceGUI web workbench (`src/corede/ui/app.py`, zero physics logic).
- `src/corede/parts/cots/` — Bundled component definitions and Touchstone data. The shipped definitions are synthetic demos. See each definition's evidence declaration. EVB examples live in `parts/evb/`.
- `src/corede/designs/presets/` — Domain presets (Infozahyst/Unwave/MITS reference archetypes).
- `src/corede/tools/` — COTS onboarding tooling (`import_s2p.py`).
- `src/corede/cli.py` — `corede` console entry point (`uv run corede ...` / `uv run python -m corede ...`).
- `tests/` — Automated verification (`test_cross_validation.py`, `test_invariants.py`, `test_physics_benchmarks.py`, `test_integration.py`).

## Scope & Safety Discipline
- Implement only the scope explicitly requested by the user.
- Core `RFNode` schemas require only standard COTS datasheet parameters; optional plugin fields must remain `None`/inert unless explicitly populated.
- **Never** modify, relax tolerances on, or skip tests in `tests/test_physics_benchmarks.py` or `tests/fixtures/`.
- Prefer native Python list helpers (`insert_stage`, `replace_stage`, `bypass_stage`) and Pydantic `.model_copy(update=...)` over string-parsed DSLs.