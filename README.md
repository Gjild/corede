# corede — Coherent RF Receiver Chain Designer

Pure-Python **RF-as-Code** engineering workbench for wideband, multi-channel, coherent RF receiver chains (Direct-RF, Single-Superheterodyne, and Dual-Superheterodyne architectures).

See the [authoritative tool specification](docs/SPEC.md) for current interfaces, model equations, evidence rules, and verification.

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
└── docs/                    # SPEC.md, historical specifications, and reviews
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

# 5. Run a headless evaluation on a saved .corede.json design (browser-parity results + JSON/CSV export)
uv run corede eval --design path/to/design.corede.json --results out.results.json --csv out.results.csv

# 6. Run the full verification suite (cross-validation, invariants, locked fixtures, integration & regressions)
uv run pytest -v
```

## Guided Coherent Trade Workflow

Open **Workflow guide** in the browser's Project Hub, or visit `/guide/` on the running Corede server. Start with the built-in modeled example, build a two-receiver suite from a brief, then use the downloadable eight-channel bench to study receiver diagnostics, evidence, and a replayable A/B decision.

Open the [5 MHz–18 GHz coherent receiver example](examples/coherent_bench/README.md) for a portable eight-channel SystemSuite with direct, single-conversion and dual-conversion receiver boards, shared timing, and a replayable crossover trade.

### Try a modeled SystemSuite crossover

1. In the browser, choose **New SystemSuite → Load modeled MDS example**. Step through the brief, receivers and route preview, then choose **Create & Evaluate Suite**.
2. In **Evaluate**, inspect the provisional MDS and crossover-step rows. The two idealized receivers use a matched 50 Ω source, 290 K noise, and estimated scalar NF. The 10 MHz instantaneous-window obligation stays open for full-path evidence.
3. In **Review → Current Run & Fork**, fork the example. On the fork, use **System → Move Crossover (Joint Edit)** to move the seam from 1550 to 1570 MHz while keeping the two priorities distinct.
4. In **Review → A/B Trade Comparison**, choose the original as A, the fork as B, and freeze A's brief. Run the comparison to inspect the two realized routes and the paired B − A sensitivity results. The values illustrate a model-based trade under the stated assumptions.

### Standalone receiver workflow

1. **New Design & Independent `.corede.json` Documents:** Start in the browser with **New Design** (4-step wizard: Requirements, Architecture starters, Signal Paths & Coherence, First Evaluation). Save independent `.corede.json` documents, fork revisions with **Save as New** (new `design_id`, preserved `lineage_id` for stage matching), and switch between open designs with isolated dirty state and results.
2. **Stage Evidence Revision:** In the stage drawer, upgrade scalar datasheet ratings, preview and attach local Touchstone `.s2p` files (either **Refine Same Part** preserving stage ID and nonlinear ratings, or **Replace with Different Part** leaving unverified ratings `unknown`), or attach scoped **Bench / EVB NF Tables** to `LNA` stages with mandatory source-impedance applicability (`matched_50ohm`, `custom`, or `unknown`). Passive filter NF continues to follow modeled loss and physical temperature.
3. **As-Evaluated & Common-Scenario Comparison:** Compare two open designs or saved results in **As evaluated** (suppresses incompatible deltas) or **Common scenario** (evaluates both on one shared grid under a governing target set). Export a replayable `.comparison.json` (embedding portable snapshots and SHA-256-verified evidence bytes) and `.comparison.csv`, optionally recording a **Decision Note** (`select_a`, `select_b`, or `defer`) outside the numerical evaluation identity.
4. **Guided 1D Sweep:** Preview a 1D gain or attenuation sweep under the fixed resolved scenario, checking only model validity, operating headroom, and explicitly enabled targets before adopting.
5. **Portable Evidence & Replay** — Design files can embed `.s2p`, `.s1p`, and `.csv` evidence with SHA-256 verification. Replayable common-scenario comparisons carry both evaluated design snapshots. On reopen, Corede reruns those snapshots and checks metrics, limiting coordinates, coverage, verdicts, and solver version. As-evaluated comparisons open for inspection.

## Legacy Import, Relinking & Coherent Model Scope

- **Legacy Imports:** Open legacy `WorkspaceSidecar` JSONs (restoring Active, Baseline, and Drafts as independent designs without discarding any) or plain chain sidecars (identifying missing scenario/requirement fields before comparison). Use **Relink Missing Artifact** in the stage drawer if a legacy file references an unresolved external path.
- **Common-Path Coherence Scope** — The guided reference configuration uses **2 antenna elements and 2 simultaneous channels** on a common modeled path with explicit RF delay and clock-skew inputs. Supported extended arrays can also be evaluated and are labeled outside that guided scope. The coherence solver rejects separately modeled unequal `channel_chains`.

## Export Formats & Recovery Guarantees

- **JSON Sidecar (`export_chain_sidecar_json` / `load_chain_sidecar_json`)**: Canonical lossless round-trip format preserving topology edits (insert, remove, reorder), inline complex S-parameters (`InlineSParams` / `InlineS1P`), tolerances, provenance, and chain-level RBW/RTBW/SNR settings.
- **Python Override Snippet (`generate_override_snippet`)**: Executable Python delta relative to Baseline A using native list helpers (`insert_stage`, `replace_stage`, `bypass_stage`) and Pydantic `.model_copy(update=...)`.
- **YAML Tuning Snapshot (`export_tuning_snapshot_yaml` / `apply_tuning_snapshot_yaml`)**: Sparse unidirectional stage-parameter patch for an existing Python topology (preserving the `.s2p` `gain_delta_db` contract and warning on orphan stage IDs).
