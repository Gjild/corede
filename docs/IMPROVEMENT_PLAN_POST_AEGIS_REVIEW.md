# Corede Post-Aegis-WB2 Assessment & Improvement Plan

**Date:** 2026-11-26  
**Authority:** [SPEC_v10.md](SPEC_v10.md) remains authoritative for RF physics, supported models, and mathematical verification; [NEXT_DEVELOPMENT_PHASE.md](NEXT_DEVELOPMENT_PHASE.md) remains the baseline contract for the versioned `.corede.json` guided workflow; [AGENTS.md](../AGENTS.md) and [.agents/rules/ui-nicegui.md](../.agents/rules/ui-nicegui.md) govern tooling, layering, and locked-benchmark immutability.  
**Reviewed Input:** [extreme-wideband-coherent-user-review.md](reviews/extreme-wideband-coherent-user-review.md) and its verification artifacts in [extreme-wideband-coherent-artifacts/](reviews/extreme-wideband-coherent-artifacts/).  
**Baseline Verified:** `HEAD` at `174ef39` (+ uncommitted 1-line hotfix on `src/corede/ui/app.py:5306`); `uv run pytest -q` passes **163 tests** (`82.61 s`), and all 5 locked fixture SHA-256 digests in `tests/fixture_hashes.sha256` are intact.

---

## Executive Thesis

The Aegis-WB2 stress trial confirms that `corede`'s RF physics and evidence-propagation kernel (`src/corede/engine/`) is genuinely strong—achieving machine-precision parity (`≤ 2.84e-14 dB` MDS, `0.00°` RF delay, `≤ 8.88e-16°` clock skew, `0.00 dB` ADC die-pin headroom) across browser, CLI, fresh-session replay, and first-principles checks.

However, the trial also exposed a clear architectural fault line: Phase 5's guided `WorkbenchSession` (`src/corede/ui/session.py`) was bolted onto the legacy Phase 1–4 `WorkbenchState` inside a **6,035-line `src/corede/ui/app.py`** via a fragile one-way mirror (`_sync_legacy_state_from_slot`). Nearly every high-severity defect observed in the trial—the `GET /` startup crash, the broken guided PDR/CDR HTML report, temperature-corner desynchronization, contradictory Guided vs. Rev A compliance verdicts, and stale `localStorage` draft bleed—originates from that split-brain UI state rather than from engine physics errors.

Accordingly, this plan prioritizes **stabilization and architectural consolidation first (M0–M1)** before extending wideband RF modeling (`tuned_if` swept-LO mixers, persistent AGC gain states, Pulsed-ELINT UI exposure, and full CLI parity) in **M2**, while deliberately **deferring** high-complexity, lower-ROI expansions (multi-band Receiver Suite containers, graphical `LOTree`/`CalTree` schematic editors, and bulk COTS catalog authoring).

---

## 1. Code-Verified Triage of Review Findings

Every claim in [extreme-wideband-coherent-user-review.md](reviews/extreme-wideband-coherent-user-review.md) was audited directly against the source tree and live execution.

| # | Review Finding / Proposal | Confirmed in Code? | Decision | Concrete Code Evidence & Architectural Rationale |
| :--- | :--- | :---: | :---: | :--- |
| **1** | **Browser Startup Crash (`HTTP 500`)** (`app.py:5306` `last_record` vs `last_comparison`) | **Yes** | **Accept (M0)** | `HEAD` `174ef39` references `session.compare.last_record`, whereas `CompareSessionState` (`src/corede/ui/session.py:167`) defines `last_comparison`. Currently fixed only as an uncommitted working-tree diff on `app.py:5306`. Commit the fix and add an automated NiceGUI ASGI `GET /` smoke test so startup regressions cannot reach `HEAD`. |
| **2** | **`Download PDR/CDR HTML Report` failure on guided `.s2p` design & guided/legacy divergence** (`app.py:4576–4605`) | **Yes** *(deeper root cause found)* | **Accept & Reshape (M0 fix, M1 unify)** | Reproduced directly via Python on `Aegis-HB-DualSuperhet-Rev2.corede.json`: `generate_pdr_cdr_report` raises **`ValueError: Precomputed shared_record.cascade is stale: blocker power mismatch (actual=-30.0 dBm vs expected=-15.0 dBm)`** (`report.py:422`). Root causes: (a) `EvaluationScenario` separates `p_avail_s_dbm` (default `-30.0`, passed to `evaluate_cascade` in `evaluation.py:273,303`) from `max_blocker_dbm` (`-15.0`, passed to `generate_pdr_cdr_report` in `app.py:4597`), causing `report.py:542` to hash `-15.0` against cascade's `-30.0`; (b) `session.py:256` resolves artifacts on `last_resolved_chain` without applying scenario `rbw_hz`/`rtbw_hz`/`snr_min_db` overrides as `evaluation.py:243` does (`eval_chain`), and `report.py:529,540` ignores `scenario.temp_corners_c` and `scenario.linearity_mode` overrides; (c) the guided branch (`app.py:4578–4605`) omits `budget_result`, `mc_result`, `tornado_result`, `rail_rollup`, `spur_result`, `lpi_result`, and `cosite_result`. **Do NOT weaken `report.py` identity checks**—fix the producer/consumer context alignment in M0 and unify both report branches in M1. |
| **3** | **Silent Pydantic field drop on `DecisionNote.coverage_limitation`** (`comparison.py:52`) | **Yes** | **Accept & Reshape (M0)** | `DecisionNote` (`comparison.py:46–53`) defines `coverage_limitations: list[str]` with default Pydantic `extra="ignore"`. `build_aegis_designs.py:163,231` passed singular `coverage_limitation="..."` and Pydantic silently dropped it. The same `extra="ignore"` applies to `DesignDocument`, `EvaluationScenario`, `DesignRequirements`, `CoherenceSetup`, `ReferenceViewSelection`, `ComparisonRecord`, and `MetricComparison`. Enforce `ConfigDict(extra="forbid")` on all persisted schema models in M0, paired with an explicit loader migration layer for existing v1 saved JSON files (e.g., stripping computed `content_revision`). |
| **4** | **Fresh-session stale draft bleed (`localStorage`) & Plotly resize error** (`app.py:3931,3942–3952,6025`) | **Yes** | **Accept (M0)** | `app.py:6025` schedules `ui.timer(0, _restore_local_workspace, once=True)` unconditionally on every page load, restoring stale legacy `corede.workspace.v1` from browser `localStorage` and emitting `"The restored scenario ID differs from the saved ID"` (`app.py:3931`). Calling `plot.update_figure(...)` on hidden tab panels triggers Plotly's resize warning. Gate legacy `localStorage` restore behind an explicit banner/button (never silently clobbering a fresh session) and defer Plotly updates to the active visible tab. |
| **5** | **Split-brain 6,035-line `app.py` (`WorkbenchState` vs. `WorkbenchSession`)** | **Yes** | **Accept (M1)** | `src/corede/ui/app.py` is 6,035 lines and mirrors `OpenDesignSlot` into legacy `WorkbenchState` via `_sync_legacy_state_from_slot` (`app.py:1233–1320`). Note: 4 existing test files (`test_workbench_workflows.py`, `test_review2_regressions.py`, `test_adversarial_regressions.py`, `test_ui_viz_regressions.py`) import `WorkbenchState` directly. In M1, make `WorkbenchSession` + `OpenDesignSlot` the sole UI state, convert presets/legacy imports into canonical `OpenDesignSlot`s, decompose `app.py` into focused UI modules, and migrate those 4 test files cleanly to `WorkbenchSession`. |
| **6** | **Temperature-corner desync (`T_casc` vs. `T_hr` vs. `T_coh` vs. `Rev A`)** | **Yes** | **Accept (M1)** | `evaluation.py:267–393` already supports multi-corner cascade (`scenario.temp_corners_c`), multi-corner headroom (`evaluate_adc_headroom_corners`), and multi-corner coherence (`coherence_temp_corners_c`). Yet the UI scatters corners across Wizard (nominal only), Coherence (`app.py:5737–5758`, mutating only `coherence_temp_corners_c`), and Rev A (`app.py:5907–5924`, mutating legacy `state.conservatism.temp_corner` without touching `slot.doc.scenario`). Replace with one unified Operating Scenario & Corners bar. |
| **7** | **Contradictory Guided vs. Rev A compliance verdicts** | **Yes** | **Accept (M1)** | `evaluation.py:50–52,434–455` restricts guided compliance to `enabled_targets ∩ GUIDED_EVALUATED_TARGETS`, whereas `app.py:1108–1120` (`ensure_domain("reva")`) calls `evaluate_compliance(..., enabled_targets=None)`, enforcing all default `RequirementSpec` limits (`IMAGE_REJECTION=70 dB`, `MAX_LPI=-90 dBm`, `SFDR2=70 dB`, `FIXED_SPUR_SFDR=75 dB`) the user never enabled. Unify into one table: **Governing Targets** (drive `overall_status` everywhere) vs. **Diagnostic Audits** (always computed/visible, one-click promotable to governing). |
| **8** | **Fixed-LO-only `Mixer` limitation** (`models.py:902`, `cascade.py:382`) | **Yes** | **Accept & Reshape (M2)** | `Mixer` only accepts scalar `lo_freq_hz: float`; `map_single_mixer_freqs`, `_map_if_to_rf_pair`, `spurs.py`, `coherence.py`, `cosite.py`, `montecarlo.py`, and `stage_evidence.py` all assume fixed scalar LO. Add `lo_mode: Literal["fixed_lo", "tuned_if"] = "fixed_lo"` and `if_freq_hz: float | None = None` on `Mixer` with strict per-dwell physics for `SwitchedBank` image-branch locking, 2^M image leaves, local-IF group delay, spur plans, Nyquist checks, parked-dwell ADC noise integration, and swept-LO LPI. Default `"fixed_lo"` keeps 100% backward compatibility. |
| **9** | **Single gain-state trap vs. persistent AGC envelope** | **Yes** *(minor numeric note)* | **Accept & Reshape (M2)** | Confirmed structurally: guided evaluation evaluates MDS and `-15 dBm` blocker headroom on the same static chain, while `app.py:895–899` and `918–922` hardcode synthetic `[0.0, 12.0, 24.0]` dB DSA states (review prose said `0, 10, 20, 30 dB`; actual code is `0, 12, 24 dB`). Reuse the existing `AGCState` model (`cascade.py:3664`) on `DesignDocument` with `blocker_eval_mode: Literal["same_state", "agc_mitigated"] = "same_state"` so both instantaneous same-state dynamic range and AGC-mitigated blocker envelopes are first-class, persisted, and identity-hashed. |
| **10** | **Unpersisted Phase 3/4 tabs & rich coherence controls** | **Partially** | **Reshape (M1/M2) + Defer GUI tree editor** | **Nuance verified in code:** `CoherenceSetup` (`document.py:172–206`) *already* persists `lo1_tree`, `lo2_tree`, `adc_clk_tree`, `cal_tree`, `per_channel_*_delay_s`, `tdoa_clock_sync_ns`, `am_pm_deg_at_p1db`, etc.—the gap is only that the guided Coherence UI (`app.py:5650–5778`) hides most of them while legacy `WorkbenchState` reads parallel `df_*` fields. Conversely, `Co-Site EW` settings (`cosite_profile_name`, coupling, notch, blanking, PLL `f_loop_khz`, `ping_pong_lo`) and `AGC` states are genuinely absent from `DesignDocument`. Persist a lean optional `AuditSettings` block + `agc_states` in `DesignDocument` (M1/M2); **defer** a full graphical `LOTree`/`CalTree` schematic node editor. |
| **11** | **Browser download-only persistence vs. `--workspace-dir`** (`app.py:1415`) | **Yes** | **Accept (M1)** | `cli.py:50–53` and `app.py:6029` have no `--workspace-dir` option; all saves use `ui.download(...)`. Add optional `corede ui --workspace-dir PATH` for atomic direct disk saves (`Ctrl+S`) scoped strictly within the workspace directory, preserving browser upload/download when omitted. |
| **12** | **Missing Pulsed-ELINT (`tau_p`) UI control** | **Yes** | **Accept (M2)** | `RequirementSpec` (`models.py:1460–1464`), `evaluate_cascade`, `evaluation.py:276–279,306–309`, and `compliance.py:980–986` already implement Pulsed-ELINT `pulse_width_s`/`pd`/`pfa`/`n_pulses`/`target_elint_mds_dbm`, and `app.py:2813` even formats `B_det`, yet `wizard.py` and the Scenario bar expose zero ELINT inputs and `SharedEvaluationRecord.metrics` omits `ELINT_MDS`. High-ROI, minimal-code UI + record wiring in M2. |
| **13** | **Missing stage drawer fields (`gain_tempco`, `SwitchedBank`, `Balun`, `Mixer`, `ADC .s1p`)** | **Yes** | **Accept (M2)** | `_EDITABLE_STAGE_FIELDS` (`app.py:164–188`) omits `gain_tempco_db_per_c`, `nf_tempco_db_per_c`, `impedance_ratio_nz`, `amp_imbalance_db`, `phase_imbalance_deg`, `c_junc_f`, `lo_drive_nom_dbm`; no `lo_side`/`lo_mode`/`if_freq_hz` controls; no `SwitchedBank` branch editor; `stage_editor.py:246` only attaches `.s2p` (not `.s1p` on `ADC`). Wire these cleanly in M2 using the existing embedded-artifact pipeline. |
| **14** | **Actionable infeasible-knee diagnostics on Guided 1D Sweep** | **Yes** | **Accept (M2)** | When `0/N` sweep points satisfy all active constraints (e.g., `Rev2` `dsa1 = 4.5 dB` missing by `0.25 dB`), `compare.py` returns an empty feasible set without identifying the closest minimum-violation knee or plotting the competing constraint margins. Low-complexity, high-ROI addition in `compare.py` + `plots.py`. |
| **15** | **Missing CLI commands (`compare`, `replay`, `report`, `eval --verbose`)** | **Yes** | **Accept (M2)** | `src/corede/cli.py` currently only exposes `ui`, `eval` (2-line summary), and `import-s2p`. Add thin CLI subcommands delegating directly to existing `compare_common_scenario`, `replay_comparison`, and `generate_pdr_cdr_report`—zero new physics, huge RF-as-Code / CI value. |
| **16** | **UX debt: 11 flat tabs, legacy Budget preset rows, silent ITU-R P.372 selection, KPI Spot vs. Worst, Undo/Redo** | **Yes** | **Accept (M0–M1)** | Confirmed: `_WORKBENCH_TABS` has 11 flat tabs (`app.py:161`); `app.py:865` injects `sub6_default_bands()`/`elint_default_bands()` (`vhf_70_100`, `ls_1000_2600`) into user-created Budget tables; `budget.py:980` silently selects `"residential"` `t_ant_mode` below `300 MHz`; `OpenDesignSlot.undo_stack` (`session.py:112`) exists but has no Redo stack or toolbar buttons. Fix legacy Budget rows in M0; deliver the rest cleanly during M1 UI consolidation. |
| **17** | **Multi-Band Receiver Suite / Band Plan container** | Structural request | **Defer (Post-M2)** | High schema, comparison, and replay complexity. Wait until `tuned_if` and persistent AGC are validated on real wideband designs. In M2, add lightweight non-blocking **band-partitioning guidance** in Wizard Step 2 when a brief spans `> 1` octave across `300 MHz` or `6 GHz`. |
| **18** | **Curated COTS Catalog (~15–25 new parts in `parts/cots/`)** | Confirmed (3 parts today) | **Defer (Separate Data Milestone)** | `AGENTS.md` strictly requires human-verified COTS datasheets/Touchstone files (no AI-synthesized part specs). Expanding `parts/cots/` is a human hardware-curation effort independent of software architecture; M2 improves `.s2p`/`.s1p` onboarding instead. |
| **19** | **Full graphical `LOTree` / `CalTree` schematic node editor** | Structural request | **Defer** | `CoherenceSetup` already serializes `LOTree`/`CalTree` and `system_diagram.py` renders them. Building a browser node-graph editor adds major UI maintenance debt for low solo-user ROI compared to scalar UI controls + Python/JSON definitions. |
| **20** | **Weakening `report.py` `EvaluationIdentity` checks or switching UI frameworks** | Anti-pattern | **Reject** | Strict `EvaluationIdentity` verification is a core safety invariant; fix the context mismatch at the source. NiceGUI + Plotly + pure-Python SVG remains the right single-stack architecture once `app.py` is decomposed. |

---

## 2. Target Architecture & Simplification Contracts

### 2.1 Single-Source-of-Truth UI State & `app.py` Decomposition

**Core Invariant:** Every active receiver design in the workbench—whether created via the New Design wizard, opened from `.corede.json`, converted from a legacy chain/workspace sidecar, or loaded from a built-in preset—is represented identically as an `OpenDesignSlot` inside `WorkbenchSession`. There is **no** shadow `WorkbenchState` object and **no** `_sync_legacy_state_from_slot(...)` mirror.

1. **Retiring `WorkbenchState`:**
   - **Presets as Canonical Slots:** Add `session.open_preset(preset_name: str) -> OpenDesignSlot` which converts any entry in `get_presets()` / `get_elint_presets()` into a canonical `DesignDocument` (with `source_origin="preset"`, explicit `enabled_targets` matching the preset spec, and `eval_mode="guided"`).
   - **Legacy Sidecar & Workspace Compatibility:** Preserve `import_legacy_chain_sidecar` and `import_legacy_workspace` (`src/corede/engine/document.py`). Opening a legacy workspace sidecar opens its `active` design as an `OpenDesignSlot` (plus optional one-click loading of its `baseline` and `drafts` slots with shared `lineage_id`), preserving 100% legacy compatibility without reviving `WorkbenchState`.
   - **Per-Slot Lazy Domain Caches (`OpenDesignSlot.domain_caches`):** Move lazy diagnostic caches (`budget`, `spurs`, `agc`, `lpi`, `cosite`, `mc`, `tornado`, `rail_rollup`, `evb_diff`, `sweep_2d`, `aoa_snr`, `scan_budget`, `tdoa_budget`) into a typed `SlotDomainCaches` dataclass keyed strictly by `(slot.doc.content_revision, effective_scenario_digest, domain_params_digest)` inside `src/corede/ui/session.py` (replacing the untyped `domain_caches: dict[str, Any]` stub at `session.py:132`). Any mutation to `slot.doc` automatically invalidates stale domain caches via revision mismatch—eliminating manual cache-key synchronization bugs.
   - **Undo / Redo:** Extend `OpenDesignSlot` with `redo_stack: list[DesignDocument]` alongside `undo_stack` (capped at 50 entries) with `session.undo(slot_id)` / `session.redo(slot_id)`.
   - **Test Suite Migration:** Port the 4 regression test files currently importing `WorkbenchState` (`test_workbench_workflows.py`, `test_review2_regressions.py`, `test_adversarial_regressions.py`, `test_ui_viz_regressions.py`) to run directly against `WorkbenchSession` + `OpenDesignSlot`, keeping every assertion intact before deleting `WorkbenchState`.

2. **Decomposition of `src/corede/ui/app.py` (6,035 lines → modular UI package):**
   Keep zero RF physics math inside `src/corede/ui/` and zero `nicegui` imports inside `src/corede/engine/` or `src/corede/render/`.

   | Module | Responsibility | Target Size |
   | :--- | :--- | :---: |
   | `src/corede/ui/app.py` | Thin NiceGUI page shell, `@ui.page('/')` assembly, top-level 5-workspace tab routing, `main(host, port, show, workspace_dir)` | ~350–500 lines |
   | `src/corede/ui/session.py` | Pure-Python `WorkbenchSession`, `OpenDesignSlot`, `SlotDomainCaches`, preset/legacy slot loaders, undo/redo, async run-ticket concurrency (zero NiceGUI imports) | ~1,300 lines |
   | `src/corede/ui/workspace_io.py` | Safe `--workspace-dir` atomic disk read/write (`os.replace`), path-traversal guard, browser upload/download adapters | ~250 lines |
   | `src/corede/ui/toolbar.py` | Top header, Open Documents strip, Unified Operating Scenario & Corners bar, Undo/Redo, Save/Export menu | ~400 lines |
   | `src/corede/ui/tabs_design.py` | **Workspace 1 — Design & Ladder:** Wrapping clickable Quasar stage strip, KPI cards (Spot `@ f_ref` + Band-Worst `@ f_lim`), Stage Drawer, RF Level Ladder, Stage Table, Budget & Frequency Response, Solver `AuditWarnings` | ~900 lines |
   | `src/corede/ui/tabs_optimize.py` | **Workspace 2 — Optimize & Compare:** Guided 1D Sweep (with infeasible-knee diagnostics), 2D Pareto Sweep, Gain Leveler / Multi-band Synth, hosts `compare_view.py` | ~500 lines |
   | `src/corede/ui/tabs_audits.py` | **Workspace 3 — RF Integrity Audits:** Sub-views for Spurs, AGC, LPI/EMSEC, and Co-Site EW (all driven from `OpenDesignSlot` + persisted `AuditSettings`) | ~600 lines |
   | `src/corede/ui/tabs_coherence.py` | **Workspace 4 — Coherence & Array:** Guided two-channel + extended `CoherenceSetup` controls, Phase Mechanisms plot, AOA/TDOA/Scan breakdown, Multi-Channel System SVG | ~450 lines |
   | `src/corede/ui/tabs_signoff.py` | **Workspace 5 — Sign-Off & Export:** Unified Governing vs. Diagnostic compliance table, Monte Carlo, OAT Tornado, Supply-Rail Rollup, SVG/Python/YAML/HTML Report exports | ~550 lines |
   | `src/corede/ui/wizard.py`, `stage_editor.py`, `evidence_dialog.py`, `compare_view.py` | Existing modular components, updated to consume unified scenario/compliance/evidence APIs | Existing |

---

### 2.2 Unified Scenario, Operating Corners, Compliance & Strict Schema Contracts

1. **Single Blocker Stimulus & Operating-Corner Contract (`EvaluationScenario`):**
   - **Resolve the `p_avail_s_dbm` vs. `max_blocker_dbm` split (M0):** Today `EvaluationScenario` has both `p_avail_s_dbm: float = -30.0` and `max_blocker_dbm: float = -30.0` (`document.py:300–301`), causing cascade (`p_avail_s_dbm`) and report/headroom (`max_blocker_dbm`) to silently diverge whenever only `max_blocker_dbm` is set.
     - **Contract:** Make `max_blocker_dbm` the canonical scenario input. Deprecate separate silent drift of `p_avail_s_dbm`: when `p_avail_s_dbm` is `None` (new default), `evaluate_design_with_details` resolves `eff_p_avail_s_dbm = eff_scenario.max_blocker_dbm`; when an existing v1 file supplies an explicit distinct `p_avail_s_dbm`, honor it AND pass that exact resolved `eff_p_avail_s_dbm` into `SharedEvaluationRecord.effective_conditions["p_avail_s_dbm"]` AND `generate_pdr_cdr_report(..., p_avail_s_dbm=...)` so identity matching is exact in both cases.
   - **Unified Corner Resolution:**
     - `EvaluationScenario.temp_corners_c: tuple[float, ...] | None` is the single primary corner vector (UI presets: **Nominal** `(T_nom,)`, **Cold/Nom/Hot** `(-40, 25, 85)`, or **Custom**).
     - Derived corners follow one deterministic rule across `cascade`, `adc_headroom`, `coherence`, `montecarlo`, `tornado`, and `report`:
       - `T_casc = scenario.temp_corners_c or (scenario.temp_c,)`
       - `T_hr = (scenario.headroom_temp_c,) if scenario.headroom_temp_c is not None else T_casc`
       - `T_coh = scenario.coherence_temp_corners_c if scenario.coherence_temp_corners_c is not None else T_casc`
     - Changing the Scenario bar's corner preset updates `scenario.temp_corners_c` (clearing stale per-domain overrides unless the user explicitly pins an override), so `T_casc == T_hr == T_coh` by default across every tab, CLI run, comparison, and HTML report.
     - `generate_pdr_cdr_report` accepts explicit `temp_corners_c`, `linearity_mode`, `p_avail_s_dbm`, and `enabled_targets` (automatically extracted from `shared_record` when `shared_record` is supplied, while still verifying full `EvaluationIdentity` cryptographic equality).

2. **Unified Compliance Contract — Governing Targets vs. Diagnostic Audits:**
   - Replace the contradictory `GUIDED_EVALUATED_TARGETS` vs. legacy Rev A `enabled_targets=None` split with one `ComplianceResult` model (`src/corede/engine/compliance.py`):
     - Add `role: Literal["governing", "diagnostic"] = "governing"` on `ComplianceRow`.
     - **Governing Targets:** Exact set `doc.requirements.enabled_targets` (expanding supported guided targets to include `MDS`, `FIELD_SENSITIVITY`, `ELINT_MDS`, `SFDR3`, `SFDR2`, `IMAGE_REJECTION`, `FIXED_SPUR_SFDR`, `MAX_LPI`, `MAX_DC_POWER`, `GROUP_DELAY_RIPPLE`, `RF_DELAY_PHASE`, `ADC_CLIPPING_HEADROOM`—each evaluated whenever its prerequisite solver ran, or marked `UNEVALUATED` with explicit reason if its prerequisite audit has not been run). **Only `role == "governing"` rows determine `ComplianceResult.overall_status` and `SharedEvaluationRecord.overall_status`.**
     - **Diagnostic Audits:** All remaining applicable metrics on `RequirementSpec` (e.g., `IMAGE_REJECTION`, `MAX_LPI`, `FIXED_SPUR_SFDR`, `SFDR2` when not enabled by the user) are returned as `role="diagnostic"` rows whenever their solver output is available. They are shown in a clearly separated *"Diagnostic Audits (Advisory — Not Governing Overall Verdict)"* section in Sign-Off & HTML Reports, with a one-click **"Promote to Governing Target"** action in the UI.
     - **Result:** Guided, Compare, CLI, Rev A Sign-Off, and PDR/CDR HTML Report always display the **exact same `overall_status`** for a given `DesignDocument` and scenario.

3. **Strict Schema Validation (`extra="forbid"`) with Backward-Compatible Loader Migration:**
   - Apply `model_config = ConfigDict(..., extra="forbid")` to persisted contract models: `DesignDocument`, `DesignRequirements`, `EvaluationScenario`, `CoherenceSetup`, `ReferenceViewSelection`, `AuditSettings`, `DecisionNote`, `MetricComparison`, `ComparisonRecord`, `SharedEvaluationRecord`, `MetricSeriesRecord`.
   - **Backward-Compatibility Migration (`_migrate_v1_payload` in `document.py` and `exports.py`):**
     - `load_design_document`: continues stripping the serialized computed key `content_revision` before `DesignDocument.model_validate(...)` (and accepts `format_version in (1, 2)` with deterministic migration of v1 defaults).
     - `load_comparison_json`: migrates legacy v1 comparison files safely (e.g., if an older file ever had unknown legacy keys only under an explicit allowlisted migration map, or cleanly validating standard v1 `.comparison.json` artifacts produced in `docs/reviews/extreme-wideband-coherent-artifacts/`), while **strictly rejecting** typos like `DecisionNote(coverage_limitation="...")` in Python constructors and newly authored JSON with a clear `ValidationError`.

---

### 2.3 Wideband RF Modeling Upgrades (`SPEC_v10`-Aligned)

#### A. `Mixer` `fixed_lo` (Instantaneous Dwell) vs. `tuned_if` (Swept-LO) Mode

**Schema Extension (`src/corede/engine/models.py` — `Mixer`):**
- Add two backward-compatible fields on `Mixer`:
  - `lo_mode: Literal["fixed_lo", "tuned_if"] = "fixed_lo"`
  - `if_freq_hz: float | None = Field(default=None, gt=0.0)` (required when `lo_mode == "tuned_if"`; validated in `_validate_mixer`).
- All existing presets, `.corede.json` files, tests, and locked benchmarks default to `lo_mode="fixed_lo"` and execute identically to `0 ULP`.

**Exact Mathematical Contract (`cascade.py`, `spurs.py`, `coherence.py`, `cosite.py`, `montecarlo.py`, `stage_evidence.py`):**
1. **Per-Point Frequency & LO Mapping (`map_single_mixer_freqs` + new helper `resolve_mixer_lo_freqs_hz`):**
   - For `lo_mode == "fixed_lo"`: $f_{\text{LO}}(f_{\text{RF}}) = f_{\text{LO,scalar}}$ (unchanged).
   - For `lo_mode == "tuned_if"` with target center IF $f_{\text{IF,nom}} = \text{mixer.if\_freq\_hz}$:
     - `diff` + `high` ($f_{\text{IF}} = f_{\text{LO}} - f_{\text{RF}}$):
       $$f_{\text{LO}}[i] = f_{\text{RF}}[i] + f_{\text{IF,nom}}, \qquad f_{\text{IF}}[i] = f_{\text{IF,nom}}, \qquad f_{\text{im}}[i] = f_{\text{RF}}[i] + 2 f_{\text{IF,nom}}$$
     - `diff` + `low` ($f_{\text{IF}} = f_{\text{RF}} - f_{\text{LO}}$, requires $f_{\text{RF}}[i] > f_{\text{IF,nom}}$):
       $$f_{\text{LO}}[i] = f_{\text{RF}}[i] - f_{\text{IF,nom}}, \qquad f_{\text{IF}}[i] = f_{\text{IF,nom}}, \qquad f_{\text{im}}[i] = |f_{\text{RF}}[i] - 2 f_{\text{IF,nom}}|$$
     - `sum` ($f_{\text{IF}} = f_{\text{RF}} + f_{\text{LO}}$, requires $f_{\text{IF,nom}} > f_{\text{RF}}[i]$):
       $$f_{\text{LO}}[i] = f_{\text{IF,nom}} - f_{\text{RF}}[i], \qquad f_{\text{IF}}[i] = f_{\text{IF,nom}}, \qquad f_{\text{im}}[i] = 2 f_{\text{IF,nom}} - f_{\text{RF}}[i]$$
   - `_map_if_to_rf_pair(freqs_if_hz, mixer, *, lo_freqs_hz=None)` accepts vectorized `lo_freqs_hz` so **Dual-Superhet** $2^2 = 4$ antenna leaves (`sig`, `im1`, `im2_sig`, `im2_im1`) map back through Mixer 1 using the exact per-dwell $f_{\text{LO1}}[i]$ (e.g., Mixer 1 in `tuned_if` holding `IF1 = 6.2 GHz`, Mixer 2 in `fixed_lo` translating `6.2 GHz → 550 MHz`).
2. **`SwitchedBank` Signal-Locked Image Evaluation (Critical RF Physics Guard):**
   - When a `SwitchedBank` precedes a mixer (in *either* `fixed_lo` or `tuned_if` mode, and critically in wideband `tuned_if`), the physical preselector switch during dwell $i$ is set to the **signal frequency's branch** $b_{\text{sig}}(f_{\text{RF}}[i])$.
   - Evaluating any image leaf $f_{\text{im}}[i]$ MUST lock the `SwitchedBank` to $b_{\text{sig}}(f_{\text{RF}}[i])$ rather than switching to the branch containing $f_{\text{im}}[i]$—otherwise a wideband sub-octave bank falsely switches into the image passband and predicts $0\text{ dB}$ preselector image rejection! Implement branch-locked evaluation cleanly in `evaluate_linear_segment` / `cascade.py` (grouping points by active signal branch ID to remain fully vectorized with zero per-frequency Python loops).
3. **Group Delay & Phase Conjugation in `tuned_if` Mode:**
   - Because `freqs_if` is constant (`f_IF,nom`) across the RF sweep in `tuned_if` mode, differentiating $\angle S_{21,\text{IF}}$ across the RF array would yield $0$. Instead, evaluate IF-segment group delay $\tau_{g,\text{IF}}(f_{\text{IF,nom}})$ via a local $\pm \delta f$ perturbation in the IF domain (respecting high-side LO phase conjugation) so instantaneous passband group delay remains physically exact.
4. **Spurs, Nyquist, ADC Wideband Noise Integration, Coherence & LPI:**
   - **`spurs.py`:** Evaluate mixer $m f_{\text{RF}}[i] \pm n f_{\text{LO}}[i]$, half-IF $f_{\text{LO}}[i] \mp \tfrac{1}{2} f_{\text{IF}}[i]$, LO1–LO2 cross-products, multiplier sub-harmonics, and fractional-N PLL IBS collisions using vectorized $f_{\text{LO}}[i]$ per RF point.
   - **Nyquist Check (`budget.py` / `cascade.py`):** For `tuned_if`, check the instantaneous IF passband $[f_{\text{IF,nom}} - \text{RTBW}/2,\, f_{\text{IF,nom}} + \text{RTBW}/2]$ against $k f_s / 2 \pm \Delta f_{\text{guard}}$ (eliminating the false 11–13 Nyquist collisions seen on wideband fixed-LO sweeps).
   - **ADC Clipping Headroom (`evaluate_adc_interface`):** At a chosen dwell reference frequency $f_{\text{ref}}$, the synthesizer is parked at $f_{\text{LO}}(f_{\text{ref}})$ during that dwell; the wideband IF integration grid $f_{\text{IF,grid}} \in [0, f_{\text{ADC,BW}}]$ maps back to RF using that single parked $f_{\text{LO}}(f_{\text{ref}})$.
   - **LPI (`evaluate_lpi_audit`):** Sweep backward leakage across `[min(f_LO), mid(f_LO), max(f_LO)]` plus `SwitchedBank` branch-edge LO points, reporting the worst-case emission and offending $f_{\text{LO}}$ with `OOB_S12_CLAMPED` intact.
   - **Coherence (`coherence.py`):** ADC clock-skew phase evaluates at mapped $f_{\text{ADC,in}} = f_{\text{IF,nom}}$ (or $f_{\text{IF2,nom}}$); `EvaluationIdentity` hashes `lo_mode` and `if_freq_hz`.
   - **Starter Synthesis (`budget.py` `suggest_architectures`):** When `spec.f_max_hz - spec.f_min_hz > 1.5 * spec.rtbw_hz` (wideband tunable brief), offer `tuned_if` superheterodyne starter(s) alongside fixed-dwell guidance and emit a non-blocking band-partitioning hint whenever the brief crosses `300 MHz` (VHF `T_ant` regime) or `6 GHz` (Direct-RF boundary).

#### B. Persistent AGC / Gain-State Modeling

**Schema Extension (`models.py`, `document.py`, `evaluation.py`, `comparison.py`):**
- Relocate `AGCState(name, dsa_attenuations_db, bypassed_stage_ids)` from `cascade.py:3664` to `models.py` (re-exported from `cascade.py` and `corede.engine` for full backward compatibility).
- Add optional fields on `DesignDocument`:
  - `agc_states: list[AGCState] = Field(default_factory=list)` (validated against `chain.stages` IDs; empty preserves single-state behavior).
  - `sensitivity_state_name: str | None = None`
  - `blocker_state_name: str | None = None`
- Add on `EvaluationScenario`:
  - `blocker_eval_mode: Literal["same_state", "agc_mitigated"] = "same_state"`
- **Solver & Comparison Semantics:**
  - `same_state` (default): `MDS`, `NF_IEEE`, `SFDR3`, and `ADC_CLIPPING_HEADROOM` all evaluate on the nominal configured `doc.chain` (instantaneous simultaneous dynamic range—100% backward compatible).
  - `agc_mitigated`: requires valid `sensitivity_state_name` and `blocker_state_name` (or explicit auto-resolution to highest-gain and designated backed-off states in `doc.agc_states`, raising an actionable `ValueError` if `agc_states` is empty). `G_T`/`NF_IEEE`/`MDS`/`SFDR3` evaluate on `_apply_agc_state(chain, sens_state)`; `ADC_CLIPPING_HEADROOM` and blocker stress evaluate on `_apply_agc_state(chain, blk_state)`.
  - Both state names and their chain digests are recorded in `SharedEvaluationRecord.effective_conditions` and hashed into `full_evaluation_id`.
  - `comparison.py` enforces condition matching on `blocker_eval_mode` so a `same_state` headroom is never silently subtracted from an `agc_mitigated` headroom in As-Evaluated mode.
  - `evaluate_agc_sweep` and `evaluate_lpi_audit` consume `doc.agc_states` whenever populated (falling back to explicitly labeled `[0, 12, 24 dB]` synthetic defaults only when `doc.agc_states` is empty).

#### C. Clean UI Exposure of Existing Engine Capabilities

- **Pulsed-ELINT (`tau_p`):** Add optional Pulsed-ELINT toggle + `pulse_width_s` (ns/µs), `pd`, `pfa`, `n_pulses`, and `target_elint_mds_dbm` in Wizard Step 1 and the Scenario bar; add `ELINT_MDS` series to `SharedEvaluationRecord.metrics` and `compare_common_scenario` when `spec.is_pulsed_elint` is true.
- **Stage Drawer Completeness:** Expose `gain_tempco_db_per_c`, `nf_tempco_db_per_c`, `Mixer` (`lo_mode`, `lo_side`, `mixing_mode`, `if_freq_hz`, `lo_drive_nom_dbm`), `Balun` (`impedance_ratio_nz`, `amp_imbalance_db`, `phase_imbalance_deg`), `SwitchedBank` (`c_junc_f` + branch passband table), `Antenna` (`t_ant_mode` + visibility of ITU-R P.372 auto-selection in Wizard Step 1), and `ADC` `.s1p` load attachment via the SHA-256 embedded artifact pipeline.
- **Infeasible-Knee Diagnostics on Guided 1D Sweep (`compare.py` + `plots.py`):** Extend `Sweep1DResult` with `closest_infeasible_idx: int | None` and `min_constraint_violation_summary: str | None` (minimizing worst normalized shortfall across active constraints when `not np.any(feasible_mask)`), rendered on the 1D sweep plot with annotated competing constraint margins (e.g., `MDS` shortfall vs. `ADC Headroom` margin).

---

### 2.4 Local RF-as-Code Ergonomics (`--workspace-dir` & Full CLI Parity)

1. **Optional Local Disk Save (`corede ui --workspace-dir PATH`):**
   - Resolve `workspace_root = Path(workspace_dir).resolve()` at server startup.
   - Enforce strict path containment (`target.resolve().is_relative_to(workspace_root)`); reject path traversal or escaping symlinks.
   - Atomic saves write to a hidden sibling temp file (`<dir>/.<name>.<hex>.tmp`), flush/fsync, and `os.replace(...)` to `<name>.corede.json` or `<name>.comparison.json`, then update `slot.saved_revision` and clear `slot.is_dirty`.
   - When `--workspace-dir` is supplied, the UI adds a **Workspace Files** picker and binds `Save` (`Ctrl+S`) to atomic disk writes (keeping `Download Copy` in the overflow menu). When omitted, browser upload/download behavior works identically to today.

2. **Complete Headless CLI Surface (`src/corede/cli.py`):**
   All commands run strictly via `uv run corede ...` and share the exact `engine` / `render` functions used by the browser:
   - `corede eval --design FILE [--results JSON] [--csv CSV] [--verbose]` — `--verbose` prints effective corners, per-target governing & diagnostic tables, evidence qualifications, and `AuditWarning`s.
   - `corede compare --a FILE --b FILE [--mode common_scenario|as_evaluated] [--scenario-from a|b] [--targets-from a|b] [--out JSON] [--csv CSV] [--decision select_a|select_b|defer --rationale TEXT --decisive-metric NAME --coverage-limitation TEXT ...]` — produces replayable `.comparison.json` + `.comparison.csv`.
   - `corede replay FILE [--strict]` — runs `replay_comparison(FILE)`, prints solver-version status, reconciliation verdict, and `DecisionNote`, returning exit code `0` if reconciled, `1` on discrepancy, `2` on invalid/inspection-only input.
   - `corede report --design FILE --out HTML [--include-audits]` — runs `evaluate_design_with_details` (plus optional spurs/LPI/AGC/budget/rail-rollup when `--include-audits` is passed) and writes the self-contained HTML5 PDR/CDR report.
   - `corede ui [--host ...] [--port ...] [--no-show] [--workspace-dir PATH]`.

---

## 3. Ordered Milestone Plan (Explicit Scope & Non-Goals)

### Milestone M0 — Stabilization, Schema Hardening & NiceGUI ASGI Smoke Tests

**Goal:** Eliminate every confirmed crash, silent failure, and schema footgun on `HEAD`, and establish an automated UI smoke-test safety net before refactoring `app.py`.

- **Exact Files & Public Contracts Touched:**
  - `src/corede/ui/app.py`:
    - Commit the `session.compare.last_comparison` fix at line `5306`.
    - Fix `_download_pdr_cdr_report` (`app.py:4576–4641`): pass `eval_chain` (materialized artifacts + scenario RBW/RTBW/SNR), resolved `p_avail_s_dbm`, `temp_corners_c`, and `linearity_mode`; surface exceptions visibly and never fail silently.
    - Fix Budget tab (`app.py:865`) so user-created guided designs do not inject hardcoded `sub6_default_bands()` / `elint_default_bands()` rows.
    - Gate `_restore_local_workspace` (`app.py:3942,6025`) so legacy `localStorage` never silently overwrites a fresh session; guard Plotly updates on hidden tabs to eliminate resize errors.
  - `src/corede/engine/document.py`, `src/corede/engine/evaluation.py`, `src/corede/render/report.py`:
    - Resolve `EvaluationScenario.p_avail_s_dbm` (`float | None = None` defaulting to `max_blocker_dbm` in `evaluation.py`) and pass canonical `temp_corners_c`, `linearity_mode`, and `p_avail_s_dbm` into `generate_pdr_cdr_report` without relaxing any `_check_identity_match` assertions.
    - Enforce `ConfigDict(extra="forbid")` on `DesignDocument`, `DesignRequirements`, `EvaluationScenario`, `CoherenceSetup`, `ReferenceViewSelection`, `DecisionNote`, `MetricComparison`, `ComparisonRecord`, `SharedEvaluationRecord`, and `MetricSeriesRecord`, with backward-compatible v1 JSON loader normalization in `load_design_document` and `load_comparison_json`.
  - `tests/test_ui_smoke.py` *(new)* & `tests/test_m0_hardening.py` *(new)*:
    - Automated NiceGUI ASGI / headless client smoke tests covering `GET /` (HTTP 200, zero exceptions), New Design wizard creation, `.s2p`/`.csv` attachment, Common Scenario compare & replay, and HTML report generation on `Aegis-HB-DualSuperhet-Rev2.corede.json`.
    - Strict schema rejection tests (`DecisionNote(coverage_limitation=...)` raises `ValidationError`) + v1 backward-compat load tests against all 7 saved Aegis-WB2 artifacts.
- **Non-Goals for M0:** No `app.py` module split, no `WorkbenchState` removal, no new RF physics.

### Milestone M1 — Unified Workbench State, Corners, Compliance, Reports & `--workspace-dir`

**Goal:** Retire the split-brain `WorkbenchState` mirror, decompose `app.py` into clean workspace modules, unify temperature corners and Governing-vs-Diagnostic compliance across every surface, and add local `--workspace-dir` RF-as-Code saving.

- **Exact Files & Public Contracts Touched:**
  - `src/corede/engine/compliance.py` & `src/corede/engine/evaluation.py`:
    - Add `ComplianceRow.role: Literal["governing", "diagnostic"] = "governing"` and unify `evaluate_compliance` + `evaluate_design_with_details` so `overall_status` is driven strictly by `role == "governing"` rows while all applicable non-enabled audits appear as `role == "diagnostic"`.
    - Add optional `AuditSettings` block on `DesignDocument` (persisting `cosite_profile_name`, `cosite_coupling_db`, `cosite_notch_enabled`, `cosite_blanking_enabled`, `pll_f_loop_khz`, `ping_pong_lo`, `reva_target_metric`) with defaults preserving full v1 load compatibility.
    - Unify corner fallback (`T_casc` → `T_hr` → `T_coh`) in `evaluation.py`.
  - `src/corede/render/report.py`:
    - Render Governing Targets and Diagnostic Audits distinctly; accept full domain attachments (`budget_result`, `spur_result`, `lpi_result`, `cosite_result`, `mc_result`, `tornado_result`, `rail_rollup`) seamlessly alongside `shared_record`.
  - `src/corede/ui/session.py`, `src/corede/ui/workspace_io.py` *(new)*, `src/corede/ui/toolbar.py` *(new)*, `src/corede/ui/tabs_design.py` *(new)*, `src/corede/ui/tabs_optimize.py` *(new)*, `src/corede/ui/tabs_audits.py` *(new)*, `src/corede/ui/tabs_coherence.py` *(new)*, `src/corede/ui/tabs_signoff.py` *(new)*, `src/corede/ui/app.py`, `src/corede/ui/wizard.py`, `src/corede/cli.py`:
    - Retire `WorkbenchState` and `_sync_legacy_state_from_slot`; convert presets into canonical `OpenDesignSlot`s; add `SlotDomainCaches` and `undo`/`redo`.
    - Collapse 11 flat tabs into 5 logical workspaces; unify the Operating Scenario & Corners bar; add Spot + Band-Worst KPI cards, Wizard Step 1 ITU-R P.372 visibility, Common-Scenario merged-grid Eval ID note, and unified HTML report export.
    - Wire `corede ui --workspace-dir PATH` with atomic disk saves and strict path containment.
  - `tests/test_workbench_workflows.py`, `tests/test_review2_regressions.py`, `tests/test_adversarial_regressions.py`, `tests/test_ui_viz_regressions.py`, `tests/test_m1_unified_workbench.py` *(new)*:
    - Migrate the 4 legacy `WorkbenchState` test suites to `WorkbenchSession` with zero assertion loss; add tests for corner unity, Governing vs. Diagnostic compliance parity, and atomic `--workspace-dir` save/load.
- **Non-Goals for M1:** No `Mixer` `tuned_if` physics changes, no multi-state AGC evaluation mode, no new CLI subcommands beyond `--workspace-dir` on `corede ui`.

### Milestone M2 — Wideband `tuned_if` Mixers, Persistent AGC States, Pulsed-ELINT UI, Stage Completeness & CLI Parity

**Goal:** Close the wideband multi-decade RF modeling gaps and complete the RF-as-Code CLI and stage-editing ergonomics without bloating core schemas.

- **Exact Files & Public Contracts Touched:**
  - `src/corede/engine/models.py`:
    - Add `Mixer.lo_mode: Literal["fixed_lo", "tuned_if"] = "fixed_lo"` and `Mixer.if_freq_hz: float | None = None`.
    - Move `AGCState` here (re-exported from `cascade.py` and `engine/__init__.py`).
  - `src/corede/engine/cascade.py`, `spurs.py`, `coherence.py`, `cosite.py`, `montecarlo.py`, `stage_evidence.py`, `budget.py`, `identity.py`:
    - Implement `resolve_mixer_lo_freqs_hz`, vectorized `tuned_if` mapping in `map_single_mixer_freqs` and `_map_if_to_rf_pair`, signal-locked `SwitchedBank` image-leaf evaluation, local-IF group delay, parked-dwell ADC wideband noise integration, swept-LO spur/IBS/LPI evaluation, and `tuned_if` starter synthesis + wideband band-partitioning hint in `suggest_architectures`.
  - `src/corede/engine/document.py`, `evaluation.py`, `comparison.py`, `compare.py`, `render/plots.py`:
    - Persist `agc_states`, `sensitivity_state_name`, `blocker_state_name` on `DesignDocument` and `blocker_eval_mode: Literal["same_state", "agc_mitigated"] = "same_state"` on `EvaluationScenario`; wire into `evaluate_design_with_details`, `evaluate_agc_sweep`, `evaluate_lpi_audit`, and `comparison.py`.
    - Expose `ELINT_MDS` in `SharedEvaluationRecord.metrics` and `ComparisonRecord`.
    - Add infeasible-knee diagnostics (`closest_infeasible_idx`, `min_constraint_violation_summary`) in `compare.py` and competing-constraint visualization in `plots.py`.
  - `src/corede/ui/wizard.py`, `toolbar.py`, `tabs_design.py`, `tabs_optimize.py`, `tabs_audits.py`, `stage_editor.py`, `evidence_dialog.py`:
    - Expose Pulsed-ELINT (`tau_p`, `pd`, `pfa`, `n_pulses`, `target_elint_mds_dbm`) in Wizard Step 1 & Scenario bar; expose `gain_tempco_db_per_c`, `nf_tempco_db_per_c`, `Mixer` (`lo_mode`/`lo_side`/`if_freq_hz`/`lo_drive_nom_dbm`), `Balun` (`impedance_ratio_nz`/imbalance), `SwitchedBank` branches/`c_junc_f`, `ADC` `.s1p` attachment, and persisted AGC state editor.
  - `src/corede/cli.py`:
    - Add `corede compare`, `corede replay`, `corede report`, and `corede eval --verbose`.
  - `tests/test_m2_tuned_if_and_agc.py` *(new)* & `tests/test_m2_cli_and_elint.py` *(new)*:
    - Cross-validate `tuned_if` against `sympy` / spot-frequency `fixed_lo` equivalence (at every single frequency $f_i$, `tuned_if` MUST match a `fixed_lo` chain parked at $f_{\text{LO}}(f_i)$ to `< 1e-12`!), verify `SwitchedBank` signal-locked image rejection, `agc_mitigated` identity/comparison guards, Pulsed-ELINT parity, infeasible-knee selection, and CLI subcommands.
- **Non-Goals for M2:** Multi-band Receiver Suite container, graphical `LOTree`/`CalTree` editor, bulk COTS catalog authoring.

### Explicitly Deferred / Out-of-Scope Items & Pull Criteria

| Deferred Item | Reason for Deferral | Concrete Pull Criterion |
| :--- | :--- | :--- |
| **Multi-Band Receiver Suite / Band-Plan Rollup Container** | Introduces multi-document manifest, band-stitching, and composite comparison schemas before `tuned_if` + AGC are validated. | Pull into Phase 6 once an engineer completes ≥ 2 real multi-band partitioned designs where manual per-band `.comparison.json` sign-off becomes the primary bottleneck. |
| **Curated 15–25 Part COTS Catalog (`parts/cots/`)** | Must be 100% human-verified from real vendor datasheets/Touchstone files (zero synthetic guesses). | Run as an independent hardware-data PR once real vendor `.s2p` / datasheet packages are vetted by the engineer. |
| **Graphical `LOTree` / `CalTree` Schematic Editor** | High UI complexity for low solo-user ROI; Python/JSON + read-only SVG already covers full physics. | Pull only if routine multi-channel trade studies require editing custom per-branch LO amplifier/divider topologies interactively in the browser. |
| **Zero-IF / Low-IF RFIC Transceivers (ADRV9009/9026)** | Explicitly out of scope per `SPEC_v10 §1`. | Only if project scope formally expands to integrated direct-conversion RFICs (`1/f` flicker, DC offset, I/Q image cal). |

---

## 4. Acceptance & Verification Gates

### 4.1 Deterministic Automated Gates (Required on Every Milestone)

| Gate | Command / Mechanism | Pass Criterion |
| :--- | :--- | :--- |
| **1. Full Test Suite** | `uv run pytest -v` | 100% pass, **0 skipped**, all existing 163 tests + new milestone tests green. |
| **2. Locked Benchmark & Fixture Integrity** | `sha256sum -c tests/fixture_hashes.sha256` and `git diff tests/test_physics_benchmarks.py tests/fixtures/ tests/fixture_hashes.sha256` | All 5 SHA-256 hashes `OK`; empty `git diff` on locked files. |
| **3. Architectural Layer Purity** | Automated AST import test (`tests/test_ui_viz_regressions.py`) | Zero `nicegui` imports in `src/corede/engine/` or `src/corede/render/`; zero physics equations (`sparam`, `scikit-rf`, `sympy`, `k_B T B`) in `src/corede/ui/`. |
| **4. NiceGUI ASGI / UI Render & Export Smoke** | `uv run pytest tests/test_ui_smoke.py -v` | `GET /` returns HTTP 200 with zero unhandled exceptions; New Design wizard creates & evaluates a slot; `.s2p`/`.csv` attachment succeeds; Common Scenario compare + replay reconciles; PDR/CDR HTML report exports valid non-empty HTML5 with zero `ValueError`. |
| **5. Browser-vs-CLI Parity** | Automated parity tests (`test_m1_comparison_replay_cli.py`, `test_m2_cli_and_elint.py`) | Identical `full_short_id` and numerical agreement `< 1e-9` across browser session, `corede eval`, `corede compare`, `corede replay`, and `corede report`. |
| **6. RF Physics Sign-Off Gate** | Invoke `/rf-physics-guard` before closing M0, M1, and M2 | Clean audit of forbidden solver patterns (`cumprod` on stage $G_T$, $T$-matrix inversion, silent active $|\Gamma|$ clamping, bare `python`/`pytest`) plus line-by-line physics sign-off table for any modified engine equations (mandatory for M2 `tuned_if` & AGC). |

### 4.2 Concrete Aegis-WB2 Re-Test Protocol (`50 MHz – 8.0 GHz`, `250 / 400 MHz` RTBW)

Before closing M2, execute the following deterministic re-test against [docs/reviews/extreme-wideband-coherent-artifacts/](reviews/extreme-wideband-coherent-artifacts/) to prove every friction point from the review is genuinely resolved:

1. **Backward Compatibility & Exact Physics Lock (M0 + M1 + M2):**
   - Run `uv run python docs/reviews/extreme-wideband-coherent-artifacts/verify_aegis_wb2.py`.
   - **Pass criterion:** All 5 saved `.corede.json` designs and both `.comparison.json` trades load cleanly under strict schema + v1 migration, reconcile `100%`, and match first-principles math to `≤ 1e-12` (`MDS`, `RF_DELAY_PHASE`, `CLOCK_SKEW_PHASE`, `ADC_CLIPPING_HEADROOM`).
2. **Guided `.s2p` HTML Report & Unified Compliance Proof (M0 + M1):**
   - Run `uv run corede report --design docs/reviews/extreme-wideband-coherent-artifacts/Aegis-HB-DualSuperhet-Rev2.corede.json --out /tmp/aegis_rev2_report.html --include-audits` AND trigger `Download PDR/CDR HTML Report` in the NiceGUI smoke harness.
   - **Pass criterion:** Non-empty self-contained HTML5 generated with zero identity mismatch, containing embedded SVG, stage table, and identical `overall_status` across Guided UI, CLI, Sign-Off tab, and HTML Report (with non-enabled `IMAGE_REJECTION` / `MAX_LPI` shown clearly under Diagnostic Audits).
3. **Unified Multi-Corner Proof (M1):**
   - On `Aegis-HB-DualSuperhet-Rev2`, select **All Corners (`-40 / +25 / +85 °C`)** once in the top Scenario bar.
   - **Pass criterion:** `T_casc == T_hr == T_coh == [-40.0, 25.0, 85.0]`, and `overall_status` / limiting corners update consistently across Ladder, Coherence, Sign-Off, Compare, and CLI.
4. **Wideband `tuned_if` Superhet Proof (`50 MHz – 8.0 GHz` & `2.0 – 8.0 GHz`, M2):**
   - Re-run the `2.0–8.0 GHz`, `400 MHz` RTBW Dual-Superhet (`IF1 = 6.2 GHz`, `IF2 = 550 MHz`, `fs = 1.6 GSPS`) with Mixer 1 in `lo_mode="tuned_if"`.
   - **Pass criterion:** `0` Nyquist collisions (down from `11–13` fixed-LO collisions), pointwise agreement `< 1e-12` against spot `fixed_lo` evaluations parked at $f_{\text{LO1}}(f_i)$, verified `SwitchedBank` signal-locked image rejection (no false switching into the image band), and swept-LO LPI/spur reporting.
5. **Infeasible-Knee, Persistent AGC & Pulsed-ELINT Closure on `Rev2` (M2):**
   - Run Guided 1D Sweep on `dsa1` (`0..10 dB`) for `Aegis-HB-DualSuperhet-Rev2`: verify the infeasible-knee diagnostic automatically pinpoints **`dsa1 = 4.5 dB`** (`0.25 dB` shortfall: `MDS = -124.75 dBm` vs `-125.0 dBm`, `HR = +6.02 dB`).
   - Persist `agc_states = [high_gain (dsa1=0 dB), blocker_backed_off (dsa1=10 dB)]` and evaluate in `blocker_eval_mode="agc_mitigated"`: verify clean simultaneous closure of `MDS ≤ -125.0 dBm` (`high_gain`) and `ADC_CLIPPING_HEADROOM ≥ +6.0 dB` (`blocker_backed_off`) with distinct `full_short_id` and condition-mismatch guard against `same_state`.
   - Enable Pulsed-ELINT (`tau_p = 100 ns`, `B_det = 10 MHz`) via UI & CLI: verify `ELINT_MDS = -85.30 dBm` (`SNR = 10 dB`) / `-82.30 dBm` (`SNR = 13 dB`) matches `verify_aegis_wb2.py` to `< 1e-9 dB`.
6. **Full RF-as-Code CLI & `--workspace-dir` Round-Trip (M1 + M2):**
   - Execute `corede eval --design ... --verbose`, `corede compare --a ... --b ... --out ...`, `corede replay ... --strict`, and atomic save via `--workspace-dir`: verify exit code `0`, zero duplicate `(1)` files, and clean `git diff`-friendly deterministic JSON output.
