# Corede 2.0 Architectural Opportunity Review: Multi-Receiver `SystemSuite` Orchestration

**Reviewer Role:** Principal RF Engineer (Coherent SIGINT / ELINT / DF Receiver Design)  
**Companion Report:** [user_review_aegis_wide.md](file:///home/miba/Projects/corede/docs/reviews/user_review_aegis_wide.md)  
**Scope:** Forensic mapping of the **AEGIS-WIDE** (`20 MHz – 18 GHz`, `500 MHz / 1.0 GHz RTBW`, `8–16 channels`, `+50 dBm` co-site EW) stress test onto Corede's current architecture, and a concrete blueprint for Corede 2.0.

---

## 1. Executive Thesis — Why This Is Corede's Highest-Leverage Evolution

Corede today is an unusually trustworthy **single-receiver-chain workbench**. Its wave-recurrence cascade physics, die-pin ADC voltage headroom, honest evidence/qualification tracking (`ComplianceStatus`, `EvidenceBinding`, `EvaluationIdentity`), and `--strict` comparison replay give a Principal RF Engineer genuine confidence at the sub-receiver level.

However, almost no real wideband EW, SIGINT, ELINT, or multi-band phased-array system spanning MHz to tens of GHz is a single linear RF chain. As explicitly noted in [SPEC.md §2.1](file:///home/miba/Projects/corede/docs/SPEC.md#L49) and [SPEC.md §11.2](file:///home/miba/Projects/corede/docs/SPEC.md#L515):

> *"The editable file represents one receiver design. Independent designs and their comparison records are the supported units of persistence and replay."*

When we pushed Corede with **AEGIS-WIDE**, it correctly proved that a monolithic `20 MHz – 18 GHz` chain is physically unviable and forced us to split the system into separate `.corede.json` files (`sub6_direct_rf.corede.json` and `mw_2_18g_evidenced.corede.json`). **At that exact moment, Corede's RF-as-Code single-source-of-truth loop broke.** To answer program-level PDR/CDR questions—*Does the full 20 MHz–18 GHz suite close sensitivity, AOA, co-site survival, LPI, and 85 W chassis power with clean band handoffs?*—an engineer is forced back into **Excel, Visio, and Word** to stitch separate exports together by hand.

**The Core Architectural Thesis:**  
Do **not** bloat `Chain` ([models.py](file:///home/miba/Projects/corede/src/corede/engine/models.py)) into an arbitrary multi-port cyclic RF graph. Corede's linear/single-translation/dual-translation cascade kernel (`sparam.py`, `cascade.py`) is clean, fast, and mathematically verified against scikit-rf and Bosma/SymPy controls. Instead, Corede 2.0 should introduce a declarative, cryptographically versioned **`SystemSuite` (`.corede-suite.json`)** orchestration layer **above** `DesignDocument` that composes independent sub-receivers, audits their seams and shared platform constraints, and drills down seamlessly into today's 5-tab workbench.

---

## 2. Forensic Mapping: How AEGIS-WIDE Exposed Six Concrete System-Level Gaps

Every gap below is grounded directly in observed AEGIS-WIDE test outputs and verified source behavior:

### Gap 1: Multi-Band Budgeting vs. Single-Band `DesignDocument` Compliance
- **What exists:** `compute_budget` ([budget.py](file:///home/miba/Projects/corede/src/corede/engine/budget.py)) natively accepts a list of `BandSpec` objects with per-band sensitivity and blocker levels.
- **What broke under AEGIS-WIDE:**
  1. When `BandSpec` for `xku_6_18g` (`6–18 GHz`) left `target_field_uv_m=None`, `compute_budget` fell back to the parent `RequirementSpec.target_field_uv_m=3.0` (`3 µV/m`), which at `18 GHz` corresponds to `-145 dBm` (below $kTB$) and triggered `EXTERNAL_NOISE_EXCEEDS_MDS`.
  2. Worse, `DesignDocument.requirements` ([document.py](file:///home/miba/Projects/corede/src/corede/engine/document.py#L264)) only holds **one** `RequirementSpec` span and **one** `(rbw_hz, rtbw_hz)` pair. When `sub6_direct_rf.corede.json` (`dd12dace0807`) evaluated `300 MHz – 6 GHz` separately from the external-noise-limited `20–300 MHz` VHF band, `evaluate_compliance` ([compliance.py](file:///home/miba/Projects/corede/src/corede/engine/compliance.py)) emitted `COMPLIANCE_PARTIAL_FREQ_COVERAGE` because the document had no way to express *"VHF 20–300 MHz is covered by Subsystem A; 0.3–6 GHz is covered by Subsystem B."*

### Gap 2: Architecture-Partitioning Dead End
- **What exists:** `suggest_architectures` ([budget.py](file:///home/miba/Projects/corede/src/corede/engine/budget.py)) and the browser New Design Wizard ([wizard.py](file:///home/miba/Projects/corede/src/corede/ui/wizard.py)) inspect `f_min_hz` and `f_max_hz` and emit intelligent guidance:
  - *"brief crosses 300 MHz (ITU-R P.372 external-noise regime); consider splitting VHF/UHF (<300 MHz) from microwave front-ends"*
  - *"brief crosses 6 GHz (Direct-RF boundary); consider splitting Direct-RF (<6 GHz) from superheterodyne microwave (>6 GHz)"*
- **What is missing:** Once Corede tells the engineer to split the architecture, it offers **no multi-band suite starter** to actually create the partitioned sub-receivers as a linked system. Furthermore, on our `2–18 GHz, 1.0 GHz RTBW` brief, `suggest_architectures` proposed `1.2 GSPS` (Nyquist `600 MHz`) and `1.5 GSPS` (Nyquist `750 MHz`) ADCs—undersized for a `1.0 GHz` instantaneous bandwidth without aliasing.

### Gap 3: Blind Spot at Band Crossover / Handoff Seams
- In real wideband EW/ELINT hardware, the hardest bugs live at the **crossover seams** (`300 MHz`, `2 GHz`, `6 GHz`):
  - **RTBW bisection:** If Sub-6 stops at `6.0 GHz` and Microwave starts at `6.0 GHz` with zero overlap, any `500 MHz`–`1.0 GHz` wideband emitter centered at `6.0 GHz` is sliced in half.
  - **Step discontinuities:** At `6.0 GHz`, AEGIS-WIDE transitions from `sub6_direct_rf` (`NF = 8.57 dB`, `MDS = -125.94 dBm`, `16-ant/8-ch UCA`, `AOA = 0.414°`) to `mw_2_18g_evidenced` (`NF = 19.06 dB` worst-case, `8-ant/8-ch UCA`, `AOA = 0.256°`).
  - Because `sub6_direct_rf.corede.json` and `mw_2_18g_evidenced.corede.json` are completely unaware of each other, Corede cannot flag coverage gaps, insufficient `overlap >= RTBW`, or handoff step jumps.

### Gap 4: Fragmented Platform DC Power & Ambiguous Rail Limits
- **Observed AEGIS-WIDE numbers:**
  - `sub6_direct_rf.corede.json` (`dd12dace0807`): `44.4 W` (`PASS` vs `85.0 W` limit)
  - `mw_2_18g_evidenced.corede.json` (`fd78ed8ff4a8`): `36.8 W` (`PASS` vs `85.0 W` limit)
  - **Combined platform RF draw:** **`81.2 W`**—leaving only **`3.8 W`** for the shared 10/100 MHz reference synthesizer, switch matrix, and digital/FPGA backplane! Both files individually reported `PASS` with `>40 W` margin, masking a near-certain chassis power breach.
- **Rail-limit ambiguity:** In `compute_supply_rail_rollup(..., channel_multiplier=8)`, multiplying `lna_rf`'s `180 mA` draw by `8` (`1440 mA`) tripped `lna_rf`'s `max_current_ma=250 mA` (`OVERCURRENT`), because `SupplyRail` currently cannot distinguish a **per-channel LDO limit** (`250 mA` per channel) from a **shared chassis bus limit**.

### Gap 5: Duplicated Platform Stressors & Missing Cross-Band Audits
- **Co-Site EW:** We had to run `evaluate_cosite` separately on Sub-6 Direct-RF and Sub-6 Single-Superhet using the same `+50 dBm` TX `BlockerProfile`. There is no system-level **Co-Site Vulnerability Matrix** (Threats × Subsystems) showing which band blinds or compresses first under a shared platform transmitter suite.
- **Cross-Band LPI / EMSEC:** `evaluate_lpi_audit` caught `mix1_LO_div2@38.00G` emitting `-74.41 dBm` (`FAIL` vs `-100 dBm`) in `mw_2_18g_evidenced`, while `sub6_direct_rf` returned `unevaluated_missing_inputs` (because Direct-RF `adc.kickback_dbm` was unset). At the platform level, a `-74.41 dBm` leak in one band or an unmodeled ADC clock harmonic in another is a single platform EMSEC failure.
- **Shared TDOA / Reference Clock:** Both Sub-6 and Microwave bands shared a `12 ns` TDOA clock-sync assumption (`TDOA RMS = 12.04–12.05 ns`), duplicated manually in both `CoherenceSetup` objects.

### Gap 6: Disconnected Reports, Suite Trades & the UI Event-Loop Ceiling
- **Two reports instead of one:** `corede report --include-audits` produced two separate files ([sub6_pdr_report.html](file:///home/miba/.gemini/antigravity/brain/aa7f0e0e-287b-4ff3-8f60-09ccd3c0eae4/scratch/aegis_wide/sub6_pdr_report.html) and [mw_2_18g_pdr_report.html](file:///home/miba/.gemini/antigravity/brain/aa7f0e0e-287b-4ff3-8f60-09ccd3c0eae4/scratch/aegis_wide/mw_2_18g_pdr_report.html)).
- **No suite-level trade studies:** `compare_common_scenario_with_details` ([comparison.py](file:///home/miba/Projects/corede/src/corede/engine/comparison.py)) compares two single `DesignDocument`s, so you cannot formally compare *Suite A (2-band: Direct-RF + Dual-Superhet)* against *Suite B (3-band: VHF + S/C + X/Ku)* under `--strict` replay.
- **UI event-loop ceiling (verified root cause):** In [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py#L780-L792), `open_json_text` calls `self.open_document(..., evaluate=True)` (which runs `evaluate_slot_sync` synchronously) and `replay_comparison` synchronously on the NiceGUI event loop. On `mw_2_18g_evidenced.corede.json` (13 stages, 3 temp corners, adaptive grid, embedded `.s2p`s), that synchronous call blocked for ~12–16 s—past NiceGUI's Socket.IO heartbeat timeout—causing `"Connection lost. Trying to reconnect..."` and wiping all open slots. Before Corede can host multi-receiver suites in the browser, all document loads and evaluations must be non-blocking.

---

## 3. Blueprint for "Corede 2.0": The Ideal Multi-Receiver `SystemSuite` Architecture

### 3.1 Core Principle: Compose Above `DesignDocument`
Keep `RFNode`, `Chain`, `sparam.py`, `cascade.py`, `DesignDocument`, and all locked physics benchmarks (`tests/test_physics_benchmarks.py`) **100% intact**. Build `SystemSuite` as a strict, declarative Pydantic envelope above `DesignDocument`:

```
  SystemSuite (.corede-suite.json)
   ├── SharedPlatformContext (OCXO/GPSDO ref, shared BlockerProfiles, platform overhead rails)
   ├── SuiteRequirements (per-band BandRequirementSpec, SeamRequirementSpec, PlatformTargets)
   └── SubsystemAllocation[]
        ├── id / role / active_band_hz / handoff_overlap_hz / duty_mode
        └── DesignDocument (embedded snapshot or workspace path, evaluated by existing engine)
```

### 3.2 Declarative Artifact Schema (`.corede-suite.json`)
- **Format marker:** `format: Literal["corede.suite"] = "corede.suite"`, `format_version: Literal[1] = 1`.
- **Identity & Replay:** `suite_id`, `lineage_id`, `name`, plus a canonical SHA-256 `content_revision` covering every member's `DesignDocument.content_revision`, band allocations, seam rules, and `SharedPlatformContext`.
- **Key Sub-Models:**
  1. `SubsystemAllocation`:
     - `subsystem_id: str`, `label: str`, `design: DesignDocument | Path` (portable save embeds full `DesignDocument`s just like `ComparisonRecord` embeds snapshots),
     - `assigned_bands: list[tuple[float, float]]` (the RF sub-bands this receiver owns in the suite, e.g., `[300e6, 6.0e9]`),
     - `operating_mode: Literal["simultaneous", "switched_exclusive", "time_shared"]` (crucial for power/thermal: two bands that never run simultaneously don't double peak DC power),
     - `cosite_coupling_offset_db: float = 0.0` (band-specific antenna-to-TX isolation delta).
  2. `SuiteRequirements`:
     - `band_targets: list[BandRequirementSpec]` (each with `f_low_hz`, `f_high_hz`, `rbw_hz`, `rtbw_hz`, `ref_snr_db`, `target_mds_dbm`, `target_field_uv_m`, `target_elint_mds_dbm`, `sfdr3_db`, `max_aoa_deg`, `min_adc_headroom_db`),
     - `seam_requirements: SeamRequirementSpec` (`min_overlap_hz` or `require_rtbw_overlap: bool = True`, `max_mds_step_db`, `max_nf_step_db`, `max_aoa_step_deg`, `max_coverage_gap_hz: float = 0.0`),
     - `platform_targets`: `max_total_dc_power_w`, `max_platform_lpi_dbm`, `min_platform_yield_pct`.
  3. `SharedPlatformContext`:
     - `ref_clock: LO | None` (shared 10/100 MHz OCXO/GPSDO + `tdoa_clock_sync_ns`),
     - `platform_blockers: list[BlockerProfile]` (shared co-site EW threat library),
     - `platform_overhead_rails: list[SupplyRail]` (switch matrix, FPGA/digital backplane, shared LO rack),
     - `cross_band_isolation_db: float` (e.g., diplexer/switch-matrix isolation between sub-receivers).
  4. `SupplyRail.scope`: Add `scope: Literal["per_channel", "shared_bus"] = "per_channel"` on `SupplyRail` ([models.py](file:///home/miba/Projects/corede/src/corede/engine/models.py#L172)) so `compute_supply_rail_rollup` scales per-channel current against per-channel LDO limits *and* sums total draw onto shared chassis rails without false overcurrent alarms.

### 3.3 Suite Engine Solvers (`corede.engine.suite_eval`)
Keeping `corede.engine` 100% NiceGUI-free, `evaluate_suite(suite)` produces a `SharedSuiteEvaluationRecord` (with its own canonical `suite_evaluation_id` SHA-256):
1. **Scoped Member Evaluation:** Evaluates each `SubsystemAllocation` using `evaluate_design_with_details` over its `assigned_bands` (automatically suppressing false `COMPLIANCE_PARTIAL_FREQ_COVERAGE` warnings when a sub-receiver intentionally covers a sub-slice of the suite's total span).
2. **Coverage & Handoff Seam Auditor:**
   - Sorts all `assigned_bands` across `[f_min_suite, f_max_suite]`, detects uncovered **coverage gaps**, checks whether crossover overlap meets `max(RTBW_A, RTBW_B)` (preventing wideband signal bisection), and computes step deltas (`ΔMDS`, `ΔNF`, `ΔSFDR3`, `ΔAOA`, `ΔG_T`) at every seam.
3. **Stitched Full-Spectrum Records:**
   - Concatenates exact, non-interpolated metric series across all subsystems (`20 MHz – 18 GHz`), tagging every sample with `subsystem_id`, `evidence_qualification`, and `operating_mode`.
4. **Platform Power, Co-Site Vulnerability Matrix & Cross-Band LPI:**
   - Computes worst-case simultaneous DC power (`sum(simultaneous) + max(switched_exclusive) + platform_overhead_rails`) with per-rail margins.
   - Runs `evaluate_cosite` across every `(subsystem, blocker_profile)` pair to build a **Platform Co-Site Vulnerability Matrix** (RBW desense, compressed stages, blind duty cycle per band).
   - Aggregates `evaluate_lpi_audit` across all subsystems to report the single worst conducted emission frequency, emitter, and subsystem.
5. **Unified Suite Compliance Reducer:**
   - Reuses Corede's existing `ComplianceStatus` precedence (`INVALID > FAIL > UNEVALUATED_CONDITION_MISMATCH > PROVISIONAL_EXTRAPOLATED > PROVISIONAL_PARTIAL_COVERAGE > PROVISIONAL_ESTIMATED > UNEVALUATED > PASS`) across band rows, seam rows, and platform rows.
6. **Auto-Partitioned Suite Synthesis (`suggest_suites`):**
   - Upgrades `suggest_architectures` so that when a brief crosses `300 MHz` or `6 GHz`, Corede can synthesize a ready-to-edit 2-band or 3-band `SystemSuite` starter (with `adc.fs_hz >= 2.5 * rtbw_hz` enforced!).
7. **Suite Comparison & `--strict` Replay (`compare_suites`, `replay_suite_comparison`):**
   - Compares Suite A (e.g., 2-band) vs. Suite B (e.g., 3-band) on stitched full-spectrum metrics, total SWaP, seam counts, and platform compliance, embedding all member `DesignDocument` snapshots for `--strict` replay.

### 3.4 Rendering, CLI & Browser Workbench ("Zoom Out to System, Drill Down to Stage")
- **Browser Workbench (`corede ui`) — Level 0 "System Suite" View:**
  - When a `.corede-suite.json` is opened, the top bar shows a **Suite Overview** tab alongside a breadcrumb (`AEGIS-WIDE Suite › Sub-6 Direct-RF` or `› 2–18 GHz Dual-Superhet`):
    - **Interactive System Suite SVG:** Antennas → Sub-Receivers (with band badges, channel counts, and `PASS`/`FAIL`/`PROVISIONAL` borders) → Shared Clock/LO & Power Buses. Clicking any sub-receiver box drills straight into today's 5-tab `DesignDocument` workbench for that subsystem.
    - **Stitched Full-Spectrum Plotly Charts:** Continuous `20 MHz – 18 GHz` `MDS`, `NF`, `SFDR3`, and `AOA` traces colored by subsystem, with shaded seam-overlap bands and vertical seam markers.
    - **Stacked Platform SWaP & Co-Site Heatmap:** One stacked DC power bar vs. chassis limit, plus a Threats × Sub-Bands co-site desense/compression grid.
    - **Unified Suite Compliance Matrix:** Band targets + Seam checks + Platform targets in one table.
- **CLI Integration (`corede.cli`):**
  - `corede eval --suite aegis_wide.corede-suite.json --results ... --csv ... --verbose`
  - `corede compare-suite --a suite_2band.corede-suite.json --b suite_3band.corede-suite.json --out ... --decision select_a --rationale "..."`
  - `corede replay <file.suite-comparison.json> --strict`
  - `corede report --suite aegis_wide.corede-suite.json --out aegis_wide_pdr.html --include-audits` → generates **one** executive PDR/CDR HTML package with the System Suite overview, stitched plots, seam audit, platform power/co-site/LPI rollups, and linked per-subsystem appendices.

---

## 4. Non-Negotiable Prerequisites & Phased Roadmap

| Phase | Scope | Key Deliverables & Exit Criteria |
| --- | --- | --- |
| **Phase 0: Foundation Fixes (Must Ship First)** | Fix single-design scalability & accuracy bugs uncovered in AEGIS-WIDE before composing suites. | 1. Make `open_json_text` / `replay_comparison` in [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py) async via `run.io_bound` (eliminating Socket.IO disconnects).<br>2. Add SHA-256 `EvaluationIdentity`-keyed memoization cache so switching or reopening unchanged designs is instant.<br>3. Add `SupplyRail.scope` (`per_channel` vs `shared_bus`).<br>4. Enforce `fs_hz >= 2.5 * rtbw_hz` in `suggest_architectures`. |
| **Phase 1: Headless `SystemSuite` Engine & CLI** | Core multi-receiver composition, seam auditing, stitching, and unified report. | `SystemSuite` codec (`.corede-suite.json`), `evaluate_suite`, seam auditor, stitched Plotly/SVG renderers, `corede eval --suite`, `corede report --suite`. |
| **Phase 2: Suite Synthesis, Comparison & Replay** | Program-level trade studies with cryptographic replay. | `suggest_suites` (auto-partitioning at 300 MHz / 6 GHz), `compare_suites`, `replay_suite_comparison --strict`. |
| **Phase 3: NiceGUI Suite Overview & Drill-Down UX** | Interactive Level-0 system workspace in `corede ui`. | Suite Overview tab, clickable Suite SVG drill-down, breadcrumb navigation, unified platform power & co-site heatmap, suite wizard mode. |

### Explicit Non-Goals (What Corede 2.0 Should Still Refuse to Become)
To preserve Corede's speed, determinism, and verification rigor, Corede 2.0 should **not** attempt:
- Full harmonic-balance or transistor-level transient SPICE simulation;
- Full-wave EM antenna mutual-coupling matrices;
- Unconstrained arbitrary cyclic RF graphs (keep physics strictly inside `Chain` and composition strictly acyclic at `SystemSuite`).
