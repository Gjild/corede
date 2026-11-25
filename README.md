# corede — Coherent RF Receiver Chain Designer

Pure-Python **RF-as-Code** engineering workbench for wideband, multi-channel, coherent RF receiver chains (Direct-RF, Single-Superheterodyne, and Dual-Superheterodyne architectures).

Authoritative specification: [docs/SPEC_v10.md](docs/SPEC_v10.md).

## Project Layout

Standard Python `src` layout; everything ships inside the importable `corede` package:

```text
corede/
├── pyproject.toml
├── src/corede/
│   ├── __init__.py          # package metadata (__version__, lazy main)
│   ├── __main__.py          # python -m corede
│   ├── cli.py               # `corede` console entry point
│   ├── engine/              # corede.engine  — generic RF physics, budget, compare
│   ├── render/              # corede.render  — Plotly plots, tables, SVG, reports
│   ├── ui/                  # corede.ui      — NiceGUI workbench
│   ├── designs/presets/     # corede.designs.presets — domain presets
│   ├── tools/               # corede.tools   — Touchstone → COTS YAML importer
│   └── parts/               # bundled COTS/EVB YAML + Touchstone data
├── tests/                   # pytest suite (+ locked fixtures)
└── docs/                    # SPEC_v10.md and reviews
```

## Supported Workflow (via `uv`)

`uv sync` installs `corede` in editable mode, so `import corede.engine` etc. resolve to `src/corede/`:

```bash
# 1. Inspect available CLI commands
uv run corede --help

# 2. Launch the interactive NiceGUI workbench (bare `corede` defaults to `ui`)
uv run corede
uv run corede ui --host 127.0.0.1 --port 8080   # with explicit options
# (or equivalently: uv run python -m corede ui)

# 3. Run a headless preset evaluation + compliance check
uv run corede eval --list-presets
uv run corede eval --preset "Direct-RF Shelter LNA (L/S-Band)"

# 4. Import a vendor Touchstone .s2p file into the bundled src/corede/parts/cots/ library
uv run corede import-s2p path/to/part.s2p --kind lna --non-interactive

# 5. Run the full verification suite (cross-validation, invariants, locked fixtures, integration & regressions)
uv run pytest -v
```

## Export Formats & Recovery Guarantees

- **JSON Sidecar (`export_chain_sidecar_json` / `load_chain_sidecar_json`)**: Canonical lossless round-trip format preserving topology edits (insert, remove, reorder), inline complex S-parameters (`InlineSParams` / `InlineS1P`), tolerances, provenance, and chain-level RBW/RTBW/SNR settings.
- **Python Override Snippet (`generate_override_snippet`)**: Executable Python delta relative to Baseline A using native list helpers (`insert_stage`, `replace_stage`, `bypass_stage`) and Pydantic `.model_copy(update=...)`.
- **YAML Tuning Snapshot (`export_tuning_snapshot_yaml` / `apply_tuning_snapshot_yaml`)**: Sparse unidirectional stage-parameter patch for an existing Python topology (preserving the `.s2p` `gain_delta_db` contract and warning on orphan stage IDs).
