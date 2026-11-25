# corede — Coherent RF Receiver Chain Designer

Pure-Python **RF-as-Code** engineering workbench for wideband, multi-channel, coherent RF receiver chains (Direct-RF, Single-Superheterodyne, and Dual-Superheterodyne architectures).

Authoritative specification: [docs/SPEC_v10.md](docs/SPEC_v10.md).

## Supported Workflow (Source Checkout via `uv`)

`corede` is designed to be run directly from a source checkout via `uv` (where the generic `engine/`, `render/`, `ui/`, `designs/`, `parts/`, and `tools/` trees live at the repository root):

```bash
# 1. Inspect available CLI commands
uv run corede --help

# 2. Launch the interactive NiceGUI workbench
uv run corede ui --host 127.0.0.1 --port 8080
# (or equivalently: uv run python -m ui.app)

# 3. Run a headless preset evaluation + compliance check
uv run corede eval --list-presets
uv run corede eval --preset "Direct-RF Shelter LNA (L/S-Band)"

# 4. Import a vendor Touchstone .s2p file into parts/cots/
uv run corede import-s2p path/to/part.s2p --kind lna --non-interactive

# 5. Run the full verification suite (cross-validation, invariants, locked fixtures, integration & regressions)
uv run pytest -v
```

## Export Formats & Recovery Guarantees

- **JSON Sidecar (`export_chain_sidecar_json` / `load_chain_sidecar_json`)**: Canonical lossless round-trip format preserving topology edits (insert, remove, reorder), inline complex S-parameters (`InlineSParams` / `InlineS1P`), tolerances, provenance, and chain-level RBW/RTBW/SNR settings.
- **Python Override Snippet (`generate_override_snippet`)**: Executable Python delta relative to Baseline A using native list helpers (`insert_stage`, `replace_stage`, `bypass_stage`) and Pydantic `.model_copy(update=...)`.
- **YAML Tuning Snapshot (`export_tuning_snapshot_yaml` / `apply_tuning_snapshot_yaml`)**: Sparse unidirectional stage-parameter patch for an existing Python topology (preserving the `.s2p` `gain_delta_db` contract and warning on orphan stage IDs).
