# Coherent Receiver Design Trial — User Review of `corede`

**Date:** 2026-11-25  
**Reviewer Role:** RF Systems Engineer (end-to-end coherent receiver design trial via NiceGUI workbench + `corede` CLI)  
**Artifact Bundle:** [coherent-receiver-user-review-artifacts/](coherent-receiver-user-review-artifacts/)

---

## 1. Executive Summary & Overall Verdict

I gave myself two realistic coherent receiver briefs—a primary **2-channel S-band tactical ESM / interferometric DF receiver (`2.15–2.45 GHz`, `20 MHz` RTBW, `2 kHz` RBW)** and a wider **L/S-band stress case (`1.0–2.6 GHz`, `40 MHz` RTBW, `1 kHz` RBW)**—and designed them from scratch using `corede` (browser workbench + `corede eval --design` CLI + independent first-principles cross-checks).

| Evaluation Question | Verdict | Summary |
| :--- | :--- | :--- |
| **1. Does it let me work rather than get in my way?** | **Mostly yes, with sharp UI-sync & export rough edges** | The **New Design** 4-step wizard, **Guided 1D Sweep**, stage drawer, and **Common scenario** comparison let me go from a blank brief to two evaluated, refined architectures quickly without writing Python. However, NiceGUI state lag after dialog applies/tab closes, a broken `Rev A & Report` relative `.s2p` lookup, and a `content_revision` mismatch bug on `.comparison.json` replay currently interrupt the closing mile. |
| **2. Is it genuinely valuable and helpful?** | **Yes — genuinely valuable** | `corede` caught real RF traps immediately: a `-0.31 dB` band-edge MDS failure on the Superhet starter (hidden at center frequency), a `3.60°` RF-delay excursion failure at `1.0 ns` skew, a `2.0 GHz` Nyquist collision + `+0.10 dB` razor-edge clipping margin on wideband Direct-RF, and exact `matched_50ohm` bench-NF mismatch qualification (`\|Γ_S\| = 0.313`). |
| **3. Do I have confidence in the final designs?** | **High confidence in the RF physics; conditional on fixing replay** | Browser, CLI (`corede eval --design`), and independent first-principles checks agreed to `0.000000 dB` / `0.000000°` on MDS, ADC clock-skew phase, RF-delay phase, ADC die-pin clipping voltage ratio, and `B − A` deltas. The selected **Single-Superheterodyne Rev2** design is backed by clear margins (`+10.94 dB` ADC headroom, `-126.88 dBm` MDS, `96.17 dB` SFDR3, `5.45°` clock-skew phase) and honest provenance tags—though **two High-severity export/replay bugs** must be fixed before relying on `.comparison.json` as a standalone audit record. |

---

## 2. Receiver Specifications, Final Architectures & Design Decisions

### 2.1 Receiver 1 — 2-Channel S-Band Coherent ESM / DF Trade Study

#### Self-Imposed Requirements Brief
- **Band & Bandwidths:** `2150–2450 MHz` (`300 MHz` RF span), `20 MHz` instantaneous RTBW, `2 kHz` processing RBW, `10 dB` reference SNR.
- **Operating Conditions:** `+25 °C` nominal, `-25 dBm` max co-site blocker, `41`-point adaptive grid, `incoherent` IIP3 mode.
- **Coherence Setup:** `2` antenna elements, `2` simultaneous channels (`0.5 m` baseline, `ganged` AGC), `12.0 ps` static clock skew (`0.05 ps/°C` tempco), `0.6 ns` inter-channel RF path delay spread.
- **Enabled Targets (`25..25 °C` default scope):**
  - Terminal MDS `≤ -125.0 dBm`
  - Thermal SFDR3 `≥ 82.0 dB`
  - RF-delay phase excursion (`±RTBW/2`) `≤ 3.0°` at `20 MHz` RTBW

#### Candidate Iteration & Final Trade Comparison (`Common scenario`, `2150–2450 MHz`)
1. **Design A (`SBand-Coherent-DirectRF`):** `ant1` → `lim1` → `presel_bank_flt` → `lna1` (`+18.02 dB`) → `dsa1` (`-4.86 dB`) → `lna2` (`+22.09 dB`) → `bal1` → `adc1` (`4.0 GSPS`, `NSD=-153 dBFS/Hz`, `P_FS=10 dBm`, `Z_diff=100 Ω`, `2.80 W`; total `4.00 W`).
2. **Design B Initial (`SBand-Coherent-Superhet`):** `ant1` → `lim1` → `lna1` (`+15.99 dB`) → `presel_bank_flt` → `mix1` (`High-Side LO = 3.413 GHz`, `IF = 962.5–1262.5 MHz`) → `if_bpf` → `dsa1` (`-5.06 dB`) → `if_amp` (`+21.99 dB`) → `bal1` → `adc1` (`1.5 GSPS`, `NSD=-155 dBFS/Hz`, `P_FS=10 dBm`, `Z_diff=100 Ω`, `2.00 W`; total `3.15 W`).
   - Initial Superhet failed MDS at the `2150 MHz` band edge (`-124.69 dBm`, `-0.31 dB` margin) because `if_bpf` loss rose to `-2.96 dB` and `dsa1` (`-5.06 dB`) + `if_amp` dominated cascade NF.
   - Using **Guided 1D Sweep** on `dsa1.attenuation_db` (`0–10 dB`), I adopted `dsa1 = 1.0 dB` (`4/11` points feasible), lifting MDS to `-126.31 dBm` (`+1.31 dB` margin) while retaining `+11.91 dB` ADC clipping headroom.
3. **Design B Refined (`SBand-Coherent-Superhet-Rev2`):** Forked from `SBand-Coherent-Superhet` via **Save as New** (preserving `lineage_id` and stage IDs), then upgraded `lna1` with [lna_wb_2_18g.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/lna_wb_2_18g.s2p) (**Refine Same Part**, `SPARAM`) and [lna_wb_2_18g_nf.csv](file:///home/miba/Projects/corede/src/corede/parts/evb/lna_wb_2_18g_nf.csv) (**Bench / EVB NF**, `matched_50ohm`), improving worst-case NF from `4.66 dB` to `4.09 dB` and MDS to `-126.88 dBm`.

| Metric | Plane / Reduction | Design A (`Direct-RF`) | Design B (`Superhet-Rev2`) | Delta (`B − A`) | Target & Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Gain (`G_T`)** | `antenna_to_load` (min) | `31.21 dB` (`2150 MHz`) | `23.49 dB` (`2150 MHz`) | **`-7.72 dB`** | — (`supported`) |
| **IEEE NF** | `antenna_to_load_290K` (max) | `4.01 dB` (`2150 MHz`) | `4.09 dB` (`2150 MHz`) | **`+0.08 dB`** | — (`provisional`) |
| **MDS (2 kHz RBW)** | `antenna_available` (max) | `-126.95 dBm` (`2150 MHz`) | `-126.88 dBm` (`2150 MHz`) | **`+0.08 dB`** | `≤ -125 dBm`: Both `+1.95` / `+1.88 dB` (`PROVISIONAL_EXTRAPOLATED`) |
| **Thermal SFDR3** | `antenna_available` (min) | `99.74 dB` (`2352.5 MHz`) | `96.17 dB` (`2150 MHz`) | **`-3.57 dB`** | `≥ 82 dB`: Both `+17.74` / `+14.17 dB` (`PROVISIONAL_EXTRAPOLATED`) |
| **ADC Headroom** | `adc_die_pins` (`2300 MHz`) | `3.43 dB` | `10.94 dB` | **`+7.51 dB`** | Decisive margin (`provisional`) |
| **ADC Clock-Skew Phase** | `adc_input` (max) | `10.58°` (`2450 MHz`) | `5.45°` (`2150 MHz`) | **`-5.13°`** | `assumption_qualified` |
| **RF Delay (`±RTBW/2`)** | `rf_coax_rtbw_half` (max) | `2.16°` | `2.16°` | **`0.00°`** | `≤ 3.0°`: Both `+0.84°` (`PASS`) |
| **Total DC Power** | Chain + ADC | `4.00 W` | `3.15 W` | **`-0.85 W`** | — |

#### Recorded Trade Decision (`select_b`)
- **Decision:** **Carry forward `SBand-Coherent-Superhet-Rev2`** (`select_b`), with `ADC_CLIPPING_HEADROOM` as the decisive metric (`+10.94 dB` vs. `+3.43 dB` at `-25 dBm` blocker, plus `5.45°` vs. `10.58°` worst-case ADC clock-skew phase and `0.85 W` lower DC power, for virtually identical `-126.88 dBm` MDS).
- **Explicitly Recorded Limitations:** Downstream stages (`lim1`, `presel_bank_flt`, `mix1`, `if_bpf`, `dsa1`, `if_amp`, `bal1`) and `lna1` nonlinear ratings remain `estimated`; `lna1` bench NF (`matched_50ohm`) is evaluated under `|Γ_S| = 0.313` mismatch; evaluation covers nominal `+25 °C` only.

---

### 2.2 Receiver 2 — Wideband `1.0–2.6 GHz` Boundary & Stress Findings

- **Brief:** `1000–2600 MHz`, `40 MHz` RTBW, `1 kHz` RBW, `10 dB` SNR, `-20 dBm` blocker, `2 Ant / 2 Ch`, `15.0 ps` skew (`0.08 ps/°C`), `0.4 ns` RF delay (`RF_DELAY_PHASE ≤ 3.0°` over `-40..+85 °C`).
- **Direct-RF (`WB-Coherent-DirectRF`):**
  - Architecture Step 2 immediately flagged **`Nyquist collision(s): 1`** (`near 2 GHz for fs=4 GHz`).
  - Evaluated to `MDS = -128.01 dBm` worst-case (`+0.01 dB` margin, `42.5%` MC yield) and **`+0.10 dB` ADC clipping headroom** at `1760 MHz`—clearly unsuitable for production without either a higher-`fs` ADC or sub-band switching.
- **Single-Superhet (`WB-Coherent-Superhet`):**
  - Architecture Step 2 flagged **`Nyquist collision(s): 2`** (`1500.0 MHz`, `2250.0 MHz` for `fs=1.5 GHz`), and Solver AuditWarnings emitted both `NYQUIST_DEAD_ZONE_COLLISION` warnings.
  - `ADC Headroom = +12.28 dB`, `MDS = -126.16 dBm` (`FAIL -1.84 dB` vs `-128 dBm`).
  - **ADC Endpoint Delete/Restore:** Deleting `adc1` kept analog `Gain (19.76 dB)`, `NF (6.19 dB)`, `MDS (-127.79 dBm)`, and `RF Delay (2.88°)` available while cleanly marking `ADC Headroom` and `ADC Skew Phase` as `Unavailable (incomplete)` with `COHERENCE_ADC_ENDPOINT_MISSING`. Restoring `adc1` recovered the exact `Eval ID: 387e1ff7ae50`.
  - **Multi-Corner Coherence:** With `RF_DELAY_PHASE` requiring `-40..+85 °C`, a nominal-only run (`T_coh=[25.0] °C`) returned `PROVISIONAL_PARTIAL_COVERAGE (+0.12°)`; enabling `All Corners (-40/+25/+85 °C)` updated `T_coh=[-40.0, 25.0, 85.0] °C` independently of `T_casc=[25.0] °C`, flipped `RF_DELAY_PHASE` to **`PASS (+0.12°)`**, and updated `ADC Skew Phase` from `10.75°` to **`14.47°`** (reflecting `19.8 ps` worst-case skew at `+85 °C`).

---

### 2.3 CLI Parity & Independent First-Principles Physics Verification

All saved `.corede.json` files were re-evaluated headless via `uv run corede eval --design ...` and cross-checked by [verify_designs.py](file:///home/miba/Projects/corede/docs/reviews/coherent-receiver-user-review-artifacts/verify_designs.py):

| Design | Browser Eval ID | CLI Eval ID | Browser vs. CLI Parity | Independent Physics Check (`verify_designs.py`) |
| :--- | :--- | :--- | :--- | :--- |
| `SBand-Coherent-DirectRF` | `34db5c727b81` | `34db5c727b81` | **Exact match** (`G_T=31.21`, `NF=4.01`, `MDS=-126.95`, `SFDR3=99.74`, `HR=3.43`) | `\|MDS_err\| = 0.000000 dB`, `\|Skew_err\| = 0.000000°`, `\|RFDelay_err\| = 0.000000°`, `20·log10(V_FS_pk/V_pk_hard) = 3.4300 dB` |
| `SBand-Coherent-Superhet` | `a2ce875e6fb4` | `a2ce875e6fb4` | **Exact match** (`G_T=22.49`, `NF=4.66`, `MDS=-126.31`, `SFDR3=96.32`, `HR=11.91`) | Verified via CLI & comparison baseline |
| `SBand-Coherent-Superhet-Rev2` | `9dfa1adbaadf` | `9dfa1adbaadf` | **Exact match** (`G_T=23.49`, `NF=4.09`, `MDS=-126.88`, `SFDR3=96.17`, `HR=10.94`) | `\|MDS_err\| = 0.000000 dB`, `\|Skew_err\| = 0.000000°`, `\|RFDelay_err\| = 0.000000°`, `20·log10(V_FS_pk/V_pk_hard) = 10.9422 dB` |
| `WB-Coherent-Superhet` | `dc8040530db3` | `dc8040530db3` | **Exact match** (`G_T=17.26`, `NF=7.82`, `MDS=-126.16`, `SFDR3=97.24`, `HR=12.28`, `FAIL`) | `\|MDS_err\| = 0.000000 dB`, `\|Skew_err\| = 0.000000°` (`20.20 ps` at `+85 °C`), `\|RFDelay_err\| = 0.000000°` |
| `SBand-Trade.comparison.json` | — | — | **All 7 `B − A` deltas match `0.00e+00`** | `err = +0.00e+00` across `G_T`, `NF_IEEE`, `MDS`, `SFDR3`, `ADC_CLIPPING_HEADROOM`, `CLOCK_SKEW_PHASE`, `RF_DELAY_PHASE` |

*(Note on ADC headroom check: a naive `P_blk + G_T` calculation differs from `ADC_CLIPPING_HEADROOM` by `~0.59–0.78 dB` because `G_T` is transducer gain referenced to available antenna power, whereas `ADC_CLIPPING_HEADROOM` uses wave-delivered power at the `100 Ω` differential ADC die pins under `ant1` `VSWR=2.0` and `bal1` mismatch. Checking `20·log10(v_fs_die_pk_v / v_pk_hard_v)` matches `corede` to `0.000000 dB`.)*

---

## 3. End-to-End Experience Walkthrough

1. **Wizard & Independent Designs ([step2_1_designs.png](file:///home/miba/Projects/corede/docs/reviews/coherent-receiver-user-review-artifacts/step2_1_designs.png)):** Opening the fresh workbench lands on a built-in preset, with a clear **+ New Design** button. Entering the sparse S-band brief, selecting **Direct-RF** and **Single-Superheterodyne** starters, and setting `2 Ant / 2 Ch` coherence parameters produced two isolated design tabs with distinct `Eval ID`s.
2. **Bottleneck Drill-Down, 1D Sweep & Coherence:** Clicking the `MDS: FAIL (-0.31 dB)` chip on `SBand-Coherent-Superhet` jumped straight to `2150.00 MHz` and the `if_amp` drawer. The **Guided 1D Sweep** listed all 4 active constraints (`model_validity`, `operating_constraint`, and the two `enabled_target`s) and let me preview and adopt `dsa1 = 1 dB`. Setting `Rel RF Delay Spread = 1.0 ns` cleanly flipped `RF_DELAY_PHASE` to `FAIL (3.60°)`.
3. **Progressive Evidence & Fork Lineage ([step2_4_fork_compare.png](file:///home/miba/Projects/corede/docs/reviews/coherent-receiver-user-review-artifacts/step2_4_fork_compare.png)):** Forking `SBand-Coherent-Superhet-Rev2`, attaching `lna_wb_2_18g.s2p` (`Refine Same Part`), and attaching `lna_wb_2_18g_nf.csv` (`matched_50ohm`) preserved `lna1`'s stage ID and estimated nonlinear ratings, while `Replace with Different Part` with blank `IIP3` properly downgraded `SFDR3` to `incomplete`. `bad_file.s2p` was rejected cleanly without corrupting the active design. Lineage-aligned A/B diff clearly isolated `lna1` as `MODIFIED` (`Δ G_A = +1.07 dB`, `Δ Cum NF = -0.25 dB`).
4. **As-Evaluated vs. Common-Scenario & Decision Note ([step2_5_final_compare.png](file:///home/miba/Projects/corede/docs/reviews/coherent-receiver-user-review-artifacts/step2_5_final_compare.png)):** Setting Direct-RF to `+85 °C` in `As evaluated` suppressed the `ADC_CLIPPING_HEADROOM` delta (`corner mismatch: [85.0] vs [25.0]`). Switching to `Common scenario` aligned both candidates on one grid, let me tighten `MDS` to `-127.5 dBm` to verify both verdicts flipped to `FAIL`, and saved the `select_b` Decision Note.
5. **Fresh-Session Replay ([step3_replay_rev2.png](file:///home/miba/Projects/corede/docs/reviews/coherent-receiver-user-review-artifacts/step3_replay_rev2.png)) & Wideband Stress ([step4_wb_coherence_multicorner.png](file:///home/miba/Projects/corede/docs/reviews/coherent-receiver-user-review-artifacts/step4_wb_coherence_multicorner.png)):** Reopening `SBand-Coherent-Superhet-Rev2.corede.json` in a fresh browser session reproduced `Eval ID 9dfa1adbaadf` and all embedded `.s2p`/`.csv` provenance without external files—whereas reopening `SBand-Trade.comparison.json` hit a blocking `content_revision` mismatch (detailed below).

---

## 4. What Genuinely Worked Well

- **Honest Failure Attribution:** Clicking `MDS: FAIL (-0.31 dB)` took me straight to the `2150 MHz` band edge and the `if_amp` / `dsa1` / `if_bpf` bottleneck—preventing me from being fooled by the passing `-125.49 dBm` midband KPI.
- **Evidence-Aware Verdicts (No False Passes):** Replacing a part without `IIP3` immediately downgraded `SFDR3` to `incomplete`; applying a `matched_50ohm` bench NF CSV under `|Γ_S| = 0.313` retained the mismatch uncertainty warning; narrowband CSV (`2.15–2.45 GHz`) flagged `Image=False` in preview.
- **Guided 1D Sweep Constraint Transparency:** Explicitly listing `[model_validity]`, `[operating_constraint]`, and `[enabled_target]` sources before adopting `dsa1 = 1 dB` made gain-leveling feel auditable rather than black-box.
- **Independent Corner Tracking (`T_casc`, `T_coh`, `T_hr`):** Evaluating coherence across `-40/+25/+85 °C` while leaving cascade at `+25 °C` accurately captured `14.47°` worst-case skew at `+85 °C` and cleared `RF_DELAY_PHASE` from `PROVISIONAL_PARTIAL_COVERAGE` to `PASS`.
- **Browser-to-CLI Parity:** Every metric, limiting coordinate, and compliance verdict in `uv run corede eval --design` matched the browser `Common scenario` / compliance outputs identically.

---

## 5. Friction Points, Bugs & Confidence Gaps

### High Severity

1. **Freshly Exported `.comparison.json` Fails Replay When Snapshots Embed Stage Artifacts**
   - **Observed:** Opening [SBand-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/coherent-receiver-user-review-artifacts/SBand-Trade.comparison.json) in both a fresh browser session and `load_comparison_json(...)` fails with:
     `Snapshot B content_revision mismatch: expected da2c2b1d62f7, got a6484dfb7b45.`
   - **Root Cause:** In `src/corede/engine/comparison.py` (`compare_common_scenario_with_details`, lines 521–540), `embed_chain_artifacts(...)` is called to construct `snap_b` (updating `artifacts`/`evidence_bindings` and changing `snap_b.content_revision` to `a6484dfb7b45`), while `ComparisonRecord.content_revision_b` records the pre-embed `doc_b.content_revision` (`da2c2b1d62f7`).
   - **Impact:** Breaks the core Phase 5 portability & decision-replay promise whenever a compared design has `.s2p`/`.csv` evidence.

2. **`Rev A & Report` Crashes on Designs With Embedded `.s2p` Files**
   - **Observed:** Opening the **Rev A & Report** tab on `SBand-Coherent-Superhet-Rev2` displays:
     `Rev A solver error: [Errno 2] No such file or directory: '/home/miba/Projects/corede/lna_wb_2_18g.s2p'`
   - **Root Cause:** The Rev A sub-solver resolves `stage.s2p_path` relative to the server working directory instead of using the `ArtifactMaterializer` scratch path.

3. **NiceGUI UI State Lag Across Tabs, Dialog Applies & File Loads (Trust Hazard)**
   - **Observed:** After applying `.s2p`/`Bench NF` edits, creating a fork, closing a tab (`Temp-ReplacePart-Test`), or loading a `.corede.json` in a fresh session, the top KPI header updates to the new `Eval ID` while the **Active Chain** stage strip, **Level Ladder** closed-sum table, or **Source preset** banner continues showing the *previous* design's stages and totals until another tab switch flushes the UI.
   - **Impact:** An engineer reading the Level Ladder table right after a load/edit can easily misread another design's NF/IIP3/DC power as current.

### Medium Severity

4. **Top-Bar `Chain BW` Popover Does Not Update Guided `EvaluationScenario`**
   - **Observed:** Changing `RBW` to `1000 Hz` in the top-bar **Chain BW** popover and clicking **Apply** left `SBand-Coherent-DirectRF` at `RBW = 2 kHz` (`Eval ID: d86af91e321b` unchanged), creating split-brain between legacy toolbar controls and the guided `EvaluationScenario`.
5. **Direct-RF Omits `NYQUIST_DEAD_ZONE_COLLISION` From `Solver AuditWarnings`**
   - **Observed:** On `1.0–2.6 GHz`, `WB-Coherent-DirectRF` (`fs=4 GHz`) flagged `Nyquist collision(s): 1` in Wizard Step 2 and showed `2000 MHz` spurs on the Spurs tab, but emitted **zero** `NYQUIST_DEAD_ZONE_COLLISION` warnings in `Solver AuditWarnings` (whereas `WB-Coherent-Superhet` emitted two).
6. **KPI Card vs. Verdict Chip Context & Catch-All `PROVISIONAL_EXTRAPOLATED` Label**
   - **Observed:** KPI cards display center-frequency values (`2300.0 MHz`: `-125.49 dBm`) while target chips display band-worst-case verdicts (`FAIL (-0.31 dB)` at `2150 MHz`) without showing the limiting frequency on the chip. Similarly, nominal-only estimated designs show `PROVISIONAL_EXTRAPOLATED` rather than a clearer `ASSUMPTION_QUALIFIED` / `ESTIMATED` verdict, and `AuditWarning` rows with identical text repeat without frequency/corner tags.

### Low Severity

7. **UI Polish & Ergonomics:**
   - **Empty drawer backdrop** remains open and blocks clicks after clicking `Bypass` or `Delete` inside a stage drawer until `Escape` is pressed.
   - **Badge truncation:** `EVB_MEASURED` truncates to `EVB_` on stage cards; `presel_bank_flt` displays `G_A: N/A`.
   - **Dialog/menu transparency:** `.q-menu` dropdowns and the Bench NF dialog briefly render semi-transparent over underlying cards.
   - **Plotly & formatting:** `1D/2D Sweep` logs `Resize must be passed a displayed plot div element`, `"Working design"` overlaps the subplot title, `RF Delay Spread (ns)` displays `0.4` as `0.4000000000000001`, A/B tables overflow horizontally at `1440×900`, `Export YAML Snapshot` lags on forked names, and Wizard Step 1 target checkboxes re-render DOM nodes on toggle.

---

## 6. Prioritized Recommendations

1. **Fix `.comparison.json` snapshot revision alignment (`comparison.py`):** Compute `content_revision_a/b` from `snap_a`/`snap_b` *after* `embed_chain_artifacts(...)` (or embed before comparing) and add a regression test that exports + reloads a `.comparison.json` containing `.s2p` + `.csv` evidence.
2. **Route `Rev A & Report` through `ArtifactMaterializer`:** Materialize embedded `.s2p`/`.csv` assets before invoking Rev A Monte Carlo / Tornado / report generation so designs with uploaded Touchstone files work portably.
3. **Unify NiceGUI refresh triggers on slot/design/dialog changes:** Explicitly refresh the Active Chain strip, Level Ladder table, and header preset pill whenever `active_slot_id` changes, a dialog applies, or a file loads, and close/clear the stage drawer cleanly on `Delete`/`Bypass`.
4. **Emit `NYQUIST_DEAD_ZONE_COLLISION` consistently for Direct-RF chains** in `Solver AuditWarnings`, and unify the top-bar `Chain BW` popover with `EvaluationScenario` (or hide legacy-only controls in Guided mode).
5. **Improve verdict & warning clarity:** Show the limiting frequency on target chips (e.g. `FAIL (-0.31 dB @ 2150 MHz)`), tag duplicate `AuditWarning`s with frequency/corner, and distinguish `ESTIMATED` / `ASSUMPTION_QUALIFIED` from `PROVISIONAL_EXTRAPOLATED`.
