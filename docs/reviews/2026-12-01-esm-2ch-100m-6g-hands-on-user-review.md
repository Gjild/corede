# Corede — Independent Hands-On RF Systems Engineer Review (`ESM-2Ch-100M-6G`)

- **Date:** 2026-12-01
- **Reviewer Persona:** RF Systems Engineer (first-time hands-on user of Corede)
- **Interface Tested:** Live NiceGUI browser workbench (`http://127.0.0.1:8080`, `1440×900` desktop viewport), launched via `uv run corede ui --host 127.0.0.1 --port 8080`
- **Documentation Consulted:** `README.md`, `docs/SPEC.md`, `docs/corede_system_suite_spec.md`, `examples/coherent_bench/README.md`, and the in-app `/guide/` workflow guide (no prior review documents in `docs/reviews/` were read or consulted)
- **Engineering Task Chosen:** Design, evaluate, refine, fork, and trade a **2-channel coherent wideband ESM receiver (`ESM-2Ch-100M-6G`)** covering **100 MHz – 6000 MHz** across a two-receiver partition (Direct-RF low band + Single-Superheterodyne high band), targeting `-116 dBm` MDS (`10 kHz` RBW, `10 dB` SNR, `0/25/55 °C`), `≥ 78 dB` thermal SFDR3, `≤ 2.0 dB` crossover MDS step, 2-channel phase coherence, and `≤ 35 W` chassis power.

---

## 1. Executive Summary

Corede is built on an unusually serious, scientifically principled RF physics and epistemic-provenance engine. Over the course of a realistic end-to-end 100 MHz – 6 GHz receiver partition design, Corede accurately identified real physical limitations—including ITU-R residential man-made antenna noise (`16,027 K` at `100 MHz`), S-band preselector roll-off, 15 m coax $\sqrt{f}$ loss degrading 6 GHz sensitivity, exact clock-skew phase rotation (`5 ps` at `1200 MHz` → `2.16°`), power-entry staleness after RF stage edits, and clean Common-Brief A/B crossover trade deltas with a downloadable strict replay bundle (`438.1 kB`).

**However, the browser UI/UX currently undermines that physics rigor in ways that seriously impede both first-time productivity and day-to-day engineering trust.**

The three most damaging problems observed firsthand are:
1. **Trustworthiness hazards in Member Workbench state & scoping:**
   - Inside an embedded Suite Member (`Suite Context` active), **Guided 1D Sweep** reported **`13/13 Feasible`** and `Preview Point: PASS` even while the receiver was actively failing the SystemSuite's governing `-116 dBm` MDS requirement by `-9.67 dB`, because Member governing targets default to `None`.
   - Switching from Receiver 1 to Receiver 2 via `Open in Member Workbench` retained Receiver 1's sub-tab (`Sign-Off & Export`) and displayed **leftover Monte Carlo & OAT Tornado plots from Receiver 1** alongside Receiver 2's header.
   - `+ Add Stage → Custom Part` defaults **`Evidence Origin` to `measured`**, directly contradicting Corede's core provenance discipline.
2. **Systemic UI state-sync and data-loss defects:**
   - Virtually every stage edit (`Apply Changes`) and channel-table edit (`Apply Channel Table`) inside an embedded Suite Member left the UI **stuck on `"Updating receiver results"`** with stale stage values—even after the background SystemSuite run had already finished—requiring manual tab-switching to recover.
   - Pressing `Escape` to dismiss an open dropdown menu inside the `New SystemSuite` wizard **silently closed and discarded the entire multi-step wizard without confirmation**.
   - Opening the Member Workbench leaked its empty right-hand Stage Drawer panel onto the SystemSuite `BRIEF` tab.
3. **Severe vertical chrome bloat & opaque epistemic dead-ends:**
   - Editing a receiver inside `RECEIVERS` stacks **9 header/context bars (~510 px, >56% of a `1440×900` viewport)** with triple-duplicated RBW/RTBW/SNR/temperature metadata, clipping the 6th member tab (`SIGN-OFF & EXPORT`) off-screen horizontally.
   - Corede's admirable epistemic refusals (unconfirmed physical plane match, scalar NF under source mismatch, modeled vs. measured chassis power bounds) frequently present as cryptic, schema-ID-heavy dead ends (`Instance 'inst_rx1' native plane does not map directly to 'p_ant'`, `Missing upper bounds for: inst_rx1, inst_rx2, res_clk`) with little inline guidance on *why* a check refused to govern or *how* to resolve it honestly.

**Readiness Verdict:** The underlying RF calculation and trade-replay engine is **promising and already valuable for expert users willing to fight the UI**, particularly for formal A/B crossover comparisons and provenance-tracked reviews. As a standalone daily browser workbench for an RF systems engineer, however, it is **not yet ready for confident routine engineering use** until the state-synchronization bugs, cross-receiver plot leakage, 1D-sweep feasibility mismatch, wizard `Escape` data loss, and nested-shell chrome overload are resolved.

---

## 2. Methodology & Scope Boundaries

### What Was Exercised Firsthand in the Browser
- **Project Hub & Onboarding:** Initial landing screen (`/`), in-app Workflow Guide (`/guide/`), top-bar controls, and `More file actions` menu.
- **New SystemSuite Wizard (4 steps):** Full creation of `ESM-2Ch-100M-6G` from scratch (Steps 1–4), including testing `Add Estimated Starter`, `Add Preset`, route priority-tie validation, `Preview Routing`, and `Escape`-key behavior.
- **SystemSuite Tabs (`BRIEF`, `SYSTEM`, `RECEIVERS`, `EVALUATE`, `REVIEW`):**
  - Inspecting and editing brief cases, services, requirements, and source/noise assumptions (`Member antenna` vs. `Nominal 50 Ω / 290 K`).
  - Mapping physical planes (`DIRECT MATCH` to `p_ant`), adding a shared resource (`Shared Clock & Timing Module`), editing operating configurations, authoring chassis power entries (testing `Measured` briefly to verify engine admission, then reverting all entries to honest `Modeled`), and using **`Move Crossover (Joint Edit)`**.
  - Inspecting the Requirements & Obligations Matrix, Finding Details, Routing diagram, MDS/Power plots, and `Show exploratory (excluded)` / `Show unmapped native` toggles.
- **Embedded Member Workbench (all 6 tabs):**
  - `Design & Ladder`: inspecting stages, Antenna/ADC endpoints, Level Ladder, Bottleneck/Attribution table, AuditWarnings, Stage Drawer (`lna1`, `dsa1`, `rf_bpf`, `if_amp`), `Undo`/`Redo`, and `+ Add Stage` (`Generic Block`, `COTS Catalog`, `Custom Part`, `Opaque Placeholder`).
  - `Frequency Plan`: RF/LO/IF/Image probe and Nyquist/Image checks on both Direct-RF and Single-Superhet members.
  - `Coherence & Array`: default 2-channel array metrics, editing `CH2 Clock Skew = 5 ps`, and verifying phase plots.
  - `Optimize & Compare`: running a **Guided 1D Sweep** (`dsa1.attenuation_db` 0–12 dB, 13 points) and testing `Preview Point`.
  - `RF Integrity Audits`: inspecting `Spurs & Image`, `AGC Sweep`, `LPI / EMSEC`, and `Co-Site EW & PLL`.
  - `Sign-Off & Export`: inspecting Governing Targets vs. Diagnostic Audits, OAT Tornado, Monte Carlo, DC Power Rollup, SVG diagram, and Python `.model_copy` override snippet.
- **SystemSuite Fork, A/B Trade Comparison & Export:** Forking `ESM-2Ch-100M-6G` → `ESM-2Ch-100M-6G (1800MHz Xover)`, moving the crossover from `1200 MHz` to `1800 MHz`, running Common-Brief A/B Comparison, recording a `Defer Decision` note, and downloading the strict replay bundle (`.suite-replay.json`).
- **Standalone Wizard Spot-Check:** Inspected Steps 1–2 of `New Design` for UX comparison against `New SystemSuite`.

### Targeted Source Inspection (Strictly Diagnostic)
Source code was **never** used to bypass UI workflows. After observing anomalies firsthand in the browser, targeted read-only inspection of `src/corede/engine/suite_eval.py`, `src/corede/engine/suite_adapter.py`, `src/corede/ui/stage_editor.py`, and `src/corede/ui/toolbar.py` was performed strictly to distinguish intentional model contracts from bugs. All source-derived notes below are explicitly labeled as **Diagnostic Note**.

### What Could Not Be Established / Was Not Exercised
- Uploading real vendor Touchstone `.s2p` / `.s1p` files or Bench NF CSVs from disk into the Stage Drawer (only the dialog structure and bundled COTS catalog were inspected).
- Uploading/reopening a saved `.corede-suite.json` or running `Strict Replay` import back into the browser (`Export Strict Replay` download of `438.1 kB` succeeded, but round-trip re-import was not tested).
- `--workspace-dir` local filesystem workspace mode (`Workspace Files` card on Project Hub).
- Offline HTML report visual rendering in a browser tab (the `Export Offline Review HTML` button was observed but not opened).
- Simultaneous independent multi-tuner cases (`Acquisition Mode = Simultaneous Independent`) and full-window (`Centered Window > 0`) observation authoring.
- Long-running `Monte Carlo (N=1000)`, `2D Pareto Sweep`, `Co-Site EW` execution, and `2x Thru De-embedding` execution.

---

## 3. End-to-End Engineering Journey

### Phase 1: First Impressions & Starting `ESM-2Ch-100M-6G`
1. **Landing on Project Hub (`/`):** Clean visual presentation with clear entry actions (`New SystemSuite`, `Open File`, `New Design`, `Try a modeled system`, `Workflow guide ↗`, and 5 Quick-Start Standalone Presets). However, a brand-new RF engineer immediately hits unexplained product terminology (`SystemSuite`, `operating cases`, `modeled system`), a disabled `Save .corede.json` button styled in bright green like an active CTA, and an unlabeled three-dot menu.
2. **Project Setup Wizard (`New SystemSuite`):**
   - **Step 1 (`Brief & Planes`):** Entered `ESM-2Ch-100M-6G`, our multi-criteria engineering question (which clipped horizontally in a single-line input), `Antenna Launch Port` (`p_ant`), and `28V Chassis Inlet` (`b_chassis`, `35 W`). Exposing raw machine IDs (`p_ant`, `b_chassis`) alongside human labels with zero helper text felt developer-facing rather than RF-engineer-facing.
   - **Step 2 (`Case & Service`):** Configured `100–6000 MHz`, `10 kHz` RBW, `20 MHz` RTBW, `10 dB` Ref SNR, `0, 25, 55 °C` corners, `MDS ≤ -116 dBm`, and `SFDR3 ≥ 78 dB`. While inspecting the collapsed `Dwell and source assumptions` accordion, pressing `Escape` to close the `Antenna noise` dropdown **immediately closed and wiped the entire wizard** without confirmation—forcing us to re-enter Steps 1 and 2 from scratch. Dropdown menus also rendered semi-transparently, letting dialog buttons bleed through.
   - **Step 3 (`Receivers`):** Clicked `Add Estimated Starter`—with no architecture or sub-band prompt, Corede silently synthesized `Starter (direct_rf) 1` (`6 stages + ADC`). Then selected `Single-Superhet (L/S-Band)` from the Preset dropdown (`10 stages + ADC`). There was no way on Step 3 to synthesize a custom-band Superhet starter or declare our 2-channel coherent requirement.
   - **Step 4 (`Planes & Routes`):** Changed `Seam (MHz)` from default `3050` to `1200` MHz, switched `Governing seam check` to `MDS step` (`2 dB`), and intentionally tested a priority tie (`1` vs `1`). Clicking `Preview Routing` caught the tie cleanly with a clear error. Setting distinct priorities (`1` vs `2`) validated `[100, 1200) MHz` → `Starter (direct_rf) 1` and `[1200, 6000] MHz` → `Single-Superhet (L/S-Band)`. Note: changing `Seam (MHz)` left the `Selected:` summary stale at `3050 MHz` until `Preview Routing` was clicked, and `Direct same-plane match` defaulted unchecked with no warning about the immediate evaluation impact.

### Phase 2: Initial Evaluation & Diagnosing Open / Failing Obligations
3. **First Evaluation (`Run cec5834e6c`):** Landed on `EVALUATE` with **4 of 5 rows `Open` / `Open · scope mismatch`** (`MDS`, `SFDR3`, `Crossover MDS step`, and `Chassis <= 35 W`), and only `Allocated Centers` passing. Every refusal message spoke in raw IDs (`Instance 'inst_rx1' native plane does not map directly to 'p_ant'`, `Missing upper bounds for: inst_rx1, inst_rx2`).
4. **Resolving Planes & Exploring Chassis Power (`SYSTEM` + `EVALUATE`):**
   - Mapped `if_inst_rx1` and `if_inst_rx2` to `p_ant` (`DIRECT MATCH`) on `SYSTEM`, and added `Shared Clock & Timing Module` (`res_clk`, `clk_dist`, `Active`).
   - Discovered that chassis power entries are authored at the bottom of `EVALUATE` rather than on `SYSTEM`. Entered power estimates for `inst_rx1` (`Interval 7–11 W`), `inst_rx2` (`Nominal 14 W ± 2 W`), and `res_clk` (`Nominal 4 W ± 1 W`).
   - When entered with honest `Origin = Modeled`, Corede reported **`Open · Missing upper bounds for: inst_rx1, inst_rx2, res_clk`**—even though `Measured only` on `BRIEF → req_power` was **unchecked**! Briefly testing `Origin = Measured` turned `Chassis <= 35 W` to `Pass (32 W vs 35 W)`; we immediately reverted all three entries back to honest `Modeled` origin (never fabricating measurement evidence), returning the row to `Open`.
5. **First Numerical RF Results (`Run 24e1c672933c` / `6dca848d5e36`):**
   - `Primary Acquisition Service MDS`: **`Fail` (`-106.3 dBm` vs `-116 dBm`, margin `-9.679 dB`)**, worst at `100 MHz, +55 °C` on `inst_rx1`.
   - `Single-Superhet (L/S-Band)`: **33/33 coordinates excluded** due to `Unverified noise source condition on stage(s): if_amp, lna1`, also leaving `Crossover MDS step` `Open`.
   - Toggling `Show exploratory (excluded)` on the MDS plot immediately revealed that `Single-Superhet` rolled off to `-62 dBm` at `6 GHz`—though the Plotly legend crushed the actual chart area down to ~150 px wide.

### Phase 3: Deep-Dive Engineering in the Member Workbench
6. **Diagnosing `Starter (direct_rf) 1` (`RECEIVERS` → `Design & Ladder`):**
   - Immediately discovered the real physical root cause of `-106.32 dBm` at `100 MHz`: `Add Estimated Starter` created an antenna with `T_ant Mode = residential` (ITU-R P.372 man-made noise → **`T_ant = 16,027 K`**, **94.8%** of `T_sys`!), while the wizard's collapsed accordion defaulted `Antenna noise = Member antenna`. Receiver IEEE NF was a respectable `6.02 dB`, and ADC headroom was `+9.30 dB`. Corede's bottleneck table (`External Antenna T_ant = 94.8% T_sys%`) and `EXTERNAL_NOISE_EXCEEDS_MDS` warning were genuinely illuminating once we got inside the member!
   - **`Frequency Plan`:** Confirmed clean Nyquist Zone 1 (`fs = 4000 MHz`) across `100–1200 MHz`, `0 issues`.
   - **`Coherence & Array`:** Edited `CH2 Clock Skew = 5 ps` and clicked `Apply Channel Table`. Physics updated accurately (`ADC Clock-Skew Phase` reached `2.16°` at `1200 MHz` = $360 \times 1.2\text{ GHz} \times 5\text{ ps}$; `Calibrated RX Floor` shifted `0.097° → 0.197°`), **but** the status banner spun for >35s until we manually switched tabs.
   - **Stage Editing (`dsa1`: `4 dB → 2 dB`) & `Undo`/`Redo`:** `Gain (G_T)` shifted `30.22 → 32.25 dB`, `NF_IEEE` `6.02 → 5.93 dB`, `SFDR3` `86.40 → 85.42 dB`, `ADC Headroom` `+9.30 → +7.28 dB`. `Undo`/`Redo` worked cleanly—**but** `Design & Ladder` remained stuck on `"Updating receiver results"` with stale `-4.8 dB` on `dsa1` until we left and re-entered the tab.
   - **`Optimize & Compare` (Guided 1D Sweep):** Swept `dsa1.attenuation_db` `0–12 dB` (`13` points). Plot and `Suite Impact` preview notice (`re-evaluates 1 instance(s); revalidation needed for 1 power...`) were slick—**but** the sweep falsely reported **`13/13 Feasible`** and `Preview Point: PASS` even though the receiver was failing Suite MDS by `-9.67 dB`!
   - **`RF Integrity Audits` & `Sign-Off & Export`:** Verified `Spurs & Image` (`1 / 250` in-RTBW, `86.0 dB` fixed-spur SFDR), `AGC Sweep` (synthetic `[0, 12, 24 dB]`), `LPI` (`unevaluated_missing_inputs` because `adc1` kickback unset—appropriately honest!), `OAT Tornado`, `Monte Carlo (N=200)`, and `DC Supply-Rail Power Rollup` (`8.000 W` for `x2 ch`). Found that `Python .model_copy Override` falsely reported `# No changes relative to baseline.` despite the unsaved `dsa1` edit.

### Phase 4: Adapting the System for 100 MHz – 6 GHz & Executing the A/B Crossover Trade
7. **Switching Brief to Conducted 50 Ω / 290 K Reference (`BRIEF`):**
   - Edited `Primary Acquisition Service` to `Input source = Nominal 50 Ω` and `Antenna noise = Nominal 290 K` (matching a conducted antenna-launch-port specification).
   - Re-evaluation (`Run 9132aba5978e`) immediately cleared the 100 MHz external-noise failure: `Starter (direct_rf) 1` jumped to **`-118.4 dBm` MDS (`+2.45 dB` margin)** and **`93.27 dB` SFDR3 (`+15.27 dB` margin)**.
8. **Diagnosing & Adapting `Single-Superhet (L/S-Band)`:**
   - Opening `Single-Superhet` via `Open in Member Workbench` landed on `Sign-Off & Export` displaying **stale Tornado & Monte Carlo charts left over from `Starter (direct_rf) 1`**!
   - Found the exact two reasons `Single-Superhet` failed/excluded:
     1. `rf_bpf` had an `800–2600 MHz` passband with a `-55 dB` stopband floor (killing 6 GHz gain to `-42.3 dB`).
     2. `lna1` and `if_amp` had blank `Source-Mismatch Noise Params` (`F_min, R_n, |Γ_opt|, angle`), so `scalar_nf` triggered exclusion under `|Γ_S| > 0.05`.
   - Widened `rf_bpf` to `1100–6200 MHz` (`Estimated`) and populated estimated noise parameters on `lna1` and `if_amp` (hitting the stuck `"Updating receiver results"` bug after every single `Apply Changes`).
   - Re-evaluation (`Run 45f30602bc11`) admitted **all 72/72 coordinates (`24 × 3 corners`)**:
     - `Crossover MDS step` (`1200 MHz`): **`0.5444 dB`** (`+1.456 dB` margin, `Provisional · estimated`).
     - `SFDR3`: **`89.46 dB`** (`+11.46 dB` margin, `Provisional · estimated`).
     - `MDS`: **`Fail` at `-110.297 dBm` (`-5.703 dB` margin)** at `6000 MHz, +55 °C`—accurately driven by `coax15` (15 m mast coax `0.85 dB/m @ 2 GHz` scaling with $\sqrt{f}$ to high 6 GHz insertion loss!).
     - Corede automatically flagged power entries `pe_0ecae0` and `pe_a9278d` as **`Stale`** after the receiver stage edits.
9. **Fork, Move Crossover & Common-Brief A/B Trade (`REVIEW` + `SYSTEM`):**
   - Forked to `ESM-2Ch-100M-6G (1800MHz Xover)` and used `SYSTEM → Move Crossover (Joint Edit)` to shift the seam from `1200 MHz` to `1800 MHz` (`Run f7eb583c389d`).
   - `Crossover MDS step` increased from `0.5444 dB` (`+1.46 dB` margin) to **`1.048 dB`** (`+0.952 dB` margin).
   - Ran **Common-Brief A/B Comparison** (Frozen Brief `b8ac8c6d3ff4` from A): cleanly rendered realized routing, overlaid MDS traces across both seams, and paired `B − A` deltas (`69/84` paired samples; `B − A` MDS `-0.3741 to 0 dB`, SFDR3 `0 to +1.445 dB`, max `|Δ|` at `1280 MHz, +0 °C`).
   - Recorded a **`Defer Decision`** note documenting the 15 m coax 6 GHz bottleneck and missing measured power bounds, and successfully downloaded the **`438.1 kB` Strict Replay Bundle (`.suite-replay.json`)**.

---

## 4. What Corede Does Genuinely Well (Strengths to Preserve)

1. **Trustworthy, Honest RF Cascade & Coherence Physics:** Corede does not gloss over real physics. It caught ITU-R 100 MHz sky noise (`16,027 K`), S-band preselector stopband rejection, $\sqrt{f}$ coax attenuation at 6 GHz, exact `360·f·Δt` clock-skew phase rotation (`2.16°`), RF-band/image overlap (`[IMAGE_OVERLAPS_RF]`), and missing ADC kickback inputs (`unevaluated_missing_inputs`) rather than inventing optimistic numbers.
2. **Principled Epistemic Discipline & Staleness Tracking:** Distinguishing `Pass` vs. `Provisional · estimated` vs. `Open · scope mismatch`, refusing to silently equate unverified physical reference planes, tracking provenance per parameter (`s_params`, `nf`, `iip3`, `p1db`), automatically marking chassis power entries **`Stale`** after receiver stage edits, and showing `Suite Impact` before adopting a 1D sweep point are standout engineering features rarely seen in RF tools.
3. **Strong A/B Trade & Replayability Architecture:** `Move Crossover (Joint Edit)`, Frozen Common-Brief A/B comparisons, paired `B − A` sensitivity/linearity delta tables alongside independent extrema, explicit `Defer Decision` recording with a dynamic `Save Comparison with Decision` cue, and clean `.suite-replay.json` bundle export form a genuinely compelling decision-support backbone.
4. **Rich Stage-Level Evidence & Attribution Tooling:** Inside `Design & Ladder`, per-stage `NF%`, `T_sys%`, `IIP3%`, and `P1dB` margin badges—combined with the Stage Drawer's `Refine Same Part` vs. `Replace with Different Part` distinction and Bench NF Table workflow—reflect real RF hardware maturation from concept to EVB.
5. **Guided `New Design` Architecture Selection:** The standalone `New Design` wizard (Step 2) gives live **Nyquist cleanliness** badges, ADC/LO summaries, and active audit-check chips across candidate architectures—noticeably more helpful than `New SystemSuite` Step 3.

---

## 5. Prioritized Findings & Defects

Severity levels reflect practical engineering risk and usability impact:
- **P0 (Critical):** Can mislead an RF engineer's design decision, contaminate results across designs, or cause unprompted data loss.
- **P1 (High):** Breaks core interactive workflows, creates confusing dead ends on standard tasks, or severely impairs usability.
- **P2 (Medium):** Noticeable visual defects, missing/inconsistent controls, or layout collisions that degrade productivity.
- **P3 (Low):** Minor polish, truncation, or copy issues.

---

### P0 — Critical Trustworthiness & Data-Loss Defects

#### [P0-1] Member Workbench 1D Sweep Reports `13/13 Feasible` / `PASS` While Failing Active SystemSuite Governing Targets
- **Observed Behavior:** Inside `Starter (direct_rf) 1` with **`Suite Context`** active (while the receiver was failing the Suite's governing `MDS ≤ -116 dBm` target at `-106.33 dBm`, margin `-9.67 dB`), running **Guided 1D Sweep** (`dsa1.attenuation_db` `0–12 dB`, 13 points) reported **`13/13 Feasible`** and `Preview Point` showed **`Ref (100 MHz): PASS | Evaluated band: PASS`**. On `Sign-Off & Export`, `Governing Targets Compliance` read `Open (No governing targets enabled)`, while `MDS <= -116 dBm` appeared only under `Diagnostic Audits` as `Fail`.
- **Engineering Impact:** High risk of a false-confidence design decision. An RF engineer optimizing gain distribution inside an embedded Suite Member sees bright green `Feasible` / `PASS` verdicts while every single candidate point violates the active SystemSuite brief by nearly 10 dB.
- **Recommendation:** When `Suite Context` is active, bind the Suite's applicable governing requirements on that member's allocated span directly into the Member's active target mask for Sweeps and Sign-Off—or, if unbound (e.g., plane mismatch), suppress green `PASS`/`Feasible` badges and display an explicit warning (`Operating margins only — active Suite governing targets are not enforced here`).

#### [P0-2] Cross-Receiver Stale Plot Leakage When Switching Embedded Receivers
- **Observed Behavior:** After viewing `Sign-Off & Export` on `Starter (direct_rf) 1`, clicking `Open in Member Workbench` for `Single-Superhet (L/S-Band)` landed on `Sign-Off & Export` displaying `"A current design evaluation is required."` **while still rendering `Starter (direct_rf) 1`'s leftover OAT Tornado and Monte Carlo plots** underneath `Single-Superhet`'s header.
- **Engineering Impact:** Severe trustworthiness hazard. An engineer inspecting Monte Carlo yield or Tornado sensitivity drivers after switching receivers can easily mistake Receiver A's statistical plots for Receiver B's.
- **Recommendation:** Clear or unmount all transient member-level plot containers and reset/validate the active member sub-tab state whenever the selected embedded receiver ID changes, and stamp every diagnostic/statistical plot with the owning receiver name and evaluation run ID.

#### [P0-3] Pressing `Escape` Inside a Dropdown Discards the Entire `New SystemSuite` Wizard Without Confirmation
- **Observed Behavior:** On Step 2 of `New SystemSuite`, opening the `Antenna noise` dropdown and pressing `Escape` (the universal keyboard reflex to close a select menu) immediately closed the entire Project Setup Wizard modal without confirmation, losing all Step 1 and Step 2 inputs.
- **Engineering Impact:** Unprompted loss of user work during initial project setup.
- **Recommendation:** Stop `Escape` propagation when a select popover is open, and configure the multi-step wizard modal with `persistent` (or a `"Discard unsaved wizard progress?"` confirmation) whenever fields have been modified.

#### [P0-4] `+ Add Stage → Custom Part` Defaults `Evidence Origin` to `measured`
- **Observed Behavior:** In `Design & Ladder → + Add Stage → Custom Part`, the `Evidence Origin` dropdown defaults to **`measured`** (before the user uploads any file or types any provenance).
- **Diagnostic Note (source-verified):** Confirmed in `src/corede/ui/stage_editor.py` (`state_box["custom_origin"]` rendered at lines 284–295).
- **Engineering Impact:** Direct provenance integrity hazard. A rushed engineer typing nominal datasheet or hand-estimated values for a custom part will inadvertently stamp them as `measured` hardware evidence.
- **Recommendation:** Default `Custom Part` `Evidence Origin` to `estimated` (or `unknown` / `datasheet` when scalar ratings are entered), requiring an explicit deliberate selection to mark anything `measured`.

---

### P1 — High-Impact Workflow, State-Sync & Epistemic UX Defects

#### [P1-1] Embedded Member Workbench Systematically Gets Stuck on `"Updating receiver results"` After Edits
- **Observed Behavior:** Reproduced **five separate times** across two receivers and two tabs:
  1. `Starter (direct_rf) 1 → Coherence & Array`: `Apply Channel Table` (`CH2 Clock Skew = 5 ps`) left `Updating receiver results` / `Computing TDOA/Scan extras...` spinning for >35s until manually switching tabs.
  2. `Starter (direct_rf) 1 → Design & Ladder`: editing `dsa1` (`4 → 2 dB`) updated the SystemSuite run (`Run e2cf77d811`) in the background, yet `Design & Ladder` stayed stuck on `"Updating receiver results"` showing stale `dsa1 = -4.8 dB` until navigating to `Evaluate` and back.
  3. `Single-Superhet → Design & Ladder`: recurred after every `Apply Changes` on `rf_bpf`, `lna1`, and `if_amp`.
- **Diagnostic Note (source-verified):** `src/corede/ui/toolbar.py:540–541` renders `"Updating receiver results"` whenever `sl.result_stale and sl.is_evaluating`, indicating the embedded member slot refresh callback is not clearing/re-rendering the active member view once the background Suite re-evaluation completes.
- **Engineering Impact:** Makes iterative RF tuning (tweaking attenuation, filter edges, LNA parameters, or channel skews) feel broken and forces repeated manual tab-switching to trust whether an edit actually took effect.
- **Recommendation:** Ensure embedded member evaluation completion unconditionally triggers a reactive UI refresh of the active member tab and clears `is_evaluating`/`result_stale` in a `finally` block.

#### [P1-2] Misleading `"Missing upper bounds"` Error on Honest `Modeled` Chassis Power Entries
- **Observed Behavior:** After adding power entries for all three chassis owners (`inst_rx1` `Interval 7–11 W`, `inst_rx2` `Nominal 14 ± 2 W`, `res_clk` `Nominal 4 ± 1 W`) with honest `Origin = Modeled`—and confirming `Measured only` was **unchecked** on `BRIEF → req_power`—`EVALUATE` reported **`Open · Missing upper bounds for: inst_rx1, inst_rx2, res_clk`** with zero explanation of why all three entries were ignored.
- **Diagnostic Note (source-verified):** In `src/corede/engine/suite_eval.py:950–951, 1080–1098`, `origin="modeled"` sets `is_bound_admissible = False` (`allow_modeled=False`) and `is_nom_admissible = True`. Because `inst_rx1` was authored as an `Interval (7–11 W)` (`nom_v = None`), `led_nom` became `None`, causing the whole chassis check to fall through to line 1095 and print `"Missing upper bounds for: inst_rx1, inst_rx2, res_clk"`—even though all three owners had upper bounds entered, two had valid nominal values, and the real reason was the modeled-origin / missing-nominal contract.
- **Engineering Impact:** Actively pushes engineers toward mislabeling modeled estimates as `Measured` just to get a non-blank result, because the UI never explains that modeled entries only support *provisional nominal estimates* (requiring a `Nominal` value on every owner, not `Interval`).
- **Recommendation:** (1) Fix the diagnostic message to state the exact reason (e.g., *"Modeled power entries cannot establish hard upper bounds; to obtain a Provisional Nominal Estimate, supply a Nominal value for: `Starter (direct_rf) 1` (currently Interval-only)."*); (2) In the `Chassis Power Entry` dialog, show inline guidance when `Origin = Modeled` is chosen alongside `Bound Kind = Interval`.

#### [P1-3] Built-In `Single-Superhet (L/S-Band)` Preset Gets 0/33 Coordinates Admitted in SystemSuite Without Guidance
- **Observed Behavior:** Adding Corede's own bundled `Single-Superhet (L/S-Band)` preset in the SystemSuite wizard resulted in **0 of 33 coordinates admitted** for MDS and `Crossover MDS step = Open`, with the terse note: `Unverified noise source condition on stage(s): if_amp, lna1`.
- **Diagnostic Note (source-verified):** In `src/corede/engine/suite_adapter.py:637–639`, any stage consuming `scalar_nf` under source mismatch `|Γ_S| > 0.05` marks `noise_source_unverified_stages`, excluding the sample from governing SystemSuite metrics. The bundled `Single-Superhet (L/S-Band)` preset leaves `F_min / R_n / Γ_opt` blank on `lna1` and `if_amp` while having upstream stages with `|Γ_S| > 0.05`.
- **Engineering Impact:** A new user who follows the happy path using Corede's own built-in preset hits an immediate wall of excluded coordinates and has to hunt inside individual Stage Drawers (`Noise & Linearity → Source-Mismatch Noise Params`) to figure out what `"Unverified noise source condition"` even means. Furthermore, most real COTS gain-block/IF-amp datasheets do not publish `F_min / R_n / Γ_opt`, so users need clear explanation of both the physics risk and the remedy.
- **Recommendation:** (1) Populate documented estimated noise parameters (or clearly label preset limitations) on bundled presets; (2) Turn `Unverified noise source condition on stage(s): if_amp, lna1` into clickable stage links with a one-sentence explanation (*"Scalar 50 Ω NF is used while upstream reflection exceeds |Γ_S| = 0.05; add source-mismatch noise parameters (F_min, R_n, Γ_opt) or a matched-source justification to admit"*).

#### [P1-4] First-Run SystemSuite Wizard Creates a Wall of `Open · scope mismatch` and Hides Critical `T_ant` Defaults
- **Observed Behavior:**
  1. Step 4 leaves `Direct same-plane match to required plane` unchecked by default with minimal context; completing the wizard lands immediately on **4/5 `Open` rows** and empty governing traces.
  2. Step 2 hides `Input source = Member antenna` and `Antenna noise = Member antenna` inside a collapsed accordion (`Dwell and source assumptions`), while Step 3's `Add Estimated Starter` silently assigns `T_ant Mode = residential` (`16,027 K` at `100 MHz`). On `EVALUATE`, the resulting `-106.3 dBm` MDS failure gives **no indication at the Suite level** that 94.8% of the failure is ITU residential sky noise rather than receiver hardware NF (`6.02 dB`).
  3. Step 3's `Add Estimated Starter` offers zero architecture choice (always Direct-RF) and zero sub-band targeting, unlike `New Design` Step 2.
- **Engineering Impact:** First-time users spend 15–30 minutes untangling invisible wizard defaults before getting their first meaningful engineering trade.
- **Recommendation:** Surface `Input source & Antenna noise` explicitly on Step 2 (not collapsed) with clear `Conducted 50 Ω / 290 K` vs. `Member antenna` presets; add a plain-English consequence note beside `Direct same-plane match` on Step 4; and surface top root-cause tags (like `94.8% external antenna noise T_ant`) directly in Suite `EVALUATE` `Finding Details`.

#### [P1-5] Leaked Right-Hand Stage Drawer Persists on SystemSuite `BRIEF` Tab
- **Observed Behavior:** After opening the Member Workbench and returning to `BRIEF`, an empty right-hand drawer reading `"Click any stage card or table link to inspect & edit."` remained open on `BRIEF` at `1440×900`, consuming horizontal screen real estate on a tab that has no stage cards.
- **Diagnostic Note (source-verified):** The placeholder label originates in `src/corede/ui/tabs_design.py:464`.
- **Engineering Impact:** Visually broken layout and wasted width on `BRIEF`.
- **Recommendation:** Strictly scope the Member Stage Drawer visibility to the Member Workbench view (or auto-close/hide it whenever switching to `BRIEF`, `SYSTEM`, `EVALUATE`, or `REVIEW`).

#### [P1-6] Nested 9-Row Header Chrome Consumes >56% of Viewport and Clips Member Tabs
- **Observed Behavior:** Inside `RECEIVERS` (`1440×900`), **9 stacked header/context rows (~510 px of 900 px)** sit above the actual engineering workspace, repeating `RBW 10 kHz · RTBW 20 MHz · SNR 10 dB · +0/+25/+55 °C` three separate times across consecutive banners and forcing the 6-tab Member bar to overflow horizontally (hiding `SIGN-OFF & EXPORT` behind `<` `>` arrows, and slightly clipping it as `SIGN-OFF & EXPOR`).
- **Engineering Impact:** Severe constant vertical scrolling, visual noise, and hidden tabs during core RF design work.
- **Recommendation:** See Section 6 (Architectural Proposal 1: contextual drill-down with a single compact breadcrumb bar).

---

### P2 — Medium Usability, Plot & Consistency Defects

#### [P2-1] Translucent Dropdown Popovers Across Multiple Screens
- **Observed Behavior:** Select popovers (`Antenna noise` on Wizard Step 2, `Preset` on Step 3, `Route role` on Step 4, `Edit Provenance` in Stage Drawer, and `Decision` on `REVIEW`) render with a translucent/washed-out background so underlying text and buttons bleed through, hurting readability.
- **Recommendation:** Fix the Quasar/NiceGUI `q-menu` / popup CSS background to an opaque surface (`bg-white` with proper elevation/shadow and z-index).

#### [P2-2] Severe Plot Layout & Annotation Collisions
- **Observed Behavior (visually verified in screenshots):**
  1. **`EVALUATE` MDS Plot (`svc_main — MDS (dBm)`):** The right-side legend (`Exploratory (excluded) · MDS @ +55 C`) is so wide inside the half-width card that it squeezes the actual plot canvas down to ~150 px wide, crushing x-axis ticks and causing the `Limit: Primary Acquisition Service MDS (-116 dBm)` annotation to overflow past the plot edge.
  2. **`EVALUATE` Chassis Power Plot:** Title overlaps the Plotly modebar; x-axis prints raw `c_main:dwell_nom`; bars print vertical internal enums (`32.000 W (complete_upper_bound)`).
  3. **`REVIEW` A vs B Overlaid Trace:** The bottom annotation `B seam 1800 MHz` directly collides with the `1000` and `2000` x-axis tick labels (`1000B seam 1800 MHz2000`).
- **Recommendation:** Move multi-trace Plotly legends below the plot (`orientation="h"`, `y=-0.25`) or make the MDS plot full-width; place both seam annotations at staggered top offsets above the plot area; map raw enum/ID strings to human labels.

#### [P2-3] Chassis Power Authoring Lives on `EVALUATE` Instead of `SYSTEM` (and Disconnected from Member DC Power)
- **Observed Behavior:** System inventory (instances & shared resources like `res_clk`) is authored on `SYSTEM`, yet `Chassis Power Entries & Owner Bounds` and `Instantaneous Window Observations` are buried at the bottom of `EVALUATE`. Meanwhile, `Starter (direct_rf) 1` already computes its own modeled DC power (`4.00 W` on `Design & Ladder`, `8.000 W` for `x2 ch` on `Sign-Off & Export`), yet SystemSuite Chassis Power offers no way to reference or pre-fill from the member's modeled DC power rollup.
- **Recommendation:** Move canonical power-ledger and observation authoring to `SYSTEM` (or a dedicated `Evidence & Power` section) while keeping quick-add links on `EVALUATE`, and allow an explicit `"Copy modeled DC estimate from receiver (with provenance = Modeled)"` helper.

#### [P2-4] Python `.model_copy` Override Snippet Reported `# No changes relative to baseline.` After Stage Edit
- **Observed Behavior:** After editing `dsa1` from `4 dB` to `2 dB` on `Starter (direct_rf) 1` (with the unsaved dirty dot `•` active), `Sign-Off & Export → Python .model_copy Override` output `# No changes relative to baseline.` (`baseline digest=be9952a9584a`).
- **Engineering Impact:** Breaks the advertised RF-as-Code export workflow for capturing UI tuning edits back into Python.
- **Recommendation:** Verify what baseline digest the snippet compares against inside an embedded Suite Member (likely comparing against the current post-edit snapshot rather than the last saved or fork baseline) and make the baseline selector explicit.

#### [P2-5] Wizard Inconsistencies Between `New SystemSuite` and `New Design`
- **Observed Behavior:**
  - `New SystemSuite` defaults `Linearity` to **`Coherent IIP3`**; `New Design` defaults `Linearity` to **`Incoherent IIP3`** (note: `docs/SPEC.md` §5.5 specifies coherent summation as the default narrowband two-tone bound).
  - `New SystemSuite` has a `Cancel` button and no top-right `×`; `New Design` has a top-right `×` and no `Cancel` button.
  - On `New SystemSuite` Step 4, editing `Seam (MHz)` updated `f_hi`/`f_lo` immediately but left the `Selected:` route summary stale at `3050 MHz` until clicking `Preview Routing`.
- **Recommendation:** Align default linearity mode (`Coherent IIP3`) across both wizards, standardize dialog chrome (`Cancel` + `×`), and auto-refresh or clearly mark stale the Step 4 route preview whenever seam/interval inputs change.

#### [P2-6] Raw Internal IDs & Enums Exposed Throughout Primary UI Copy
- **Observed Behavior:** Users constantly encounter machine identifiers in primary labels, plots, and error notes: `ste_dd946813eed9`, `svc_main`, `c_main:dwell_nom`, `inst_rx1`, `inst_rx2`, `p_ant`, `def_rx1_4e98`, `complete_upper_bound`, `64-char SHA-256` strings in `Review`, and `Exact sample unavailable on candidate A.; Exact sample unavailable on candidate B.` (for normal non-overlapping candidate breakpoints in `Sampled Comparison`, `69/84`).
- **Recommendation:** Display human-readable names everywhere by default, keeping machine IDs and short hashes in subtle monospace badges or tooltips/expanders; explain non-overlapping breakpoint counts in `Sampled Comparison` clearly (e.g., *"15 candidate-specific seam/breakpoint samples omitted from paired B − A"*).

---

### P3 — Low Polish, Truncation & Accessibility Notes

- **Disabled `Save .corede.json` button styling on Project Hub:** Renders bright green with white text even when disabled, looking like an active primary CTA.
- **Text truncations at `1440×900`:**
  - `Case` and `Service` dropdowns (`Steady Acquisition (required, c...`, `Primary Acquisition Service (svc_mai...`)
  - `Apply handoff check` (`At each physical cross...`)
  - `Coherence & Array → Geometry` (`Geome...`) and section numbering jumping from **`Scope 2` directly to `Scope 4`** (missing `Scope 3`)
  - `New Design` Step 1 `Antenna Noise Model` and `Linearity` (`Incoherent II...`)
  - `REVIEW` A/B selector dropdowns (`ESM-2Ch-100M-6G · Unsav...`, `Frozen Brief from...`)
  - `EVALUATE` Matrix `Status` (`Open ·` / `scope` / `mismatch`) and `Limit` (`-116` / `dBm`) wrapping awkwardly across 2–3 narrow lines
  - `Top-Down Service Budget & Starter Feasibility` clips its bottom line horizontally when expanded
  - `Engineering Question` in Wizard Step 1 is a single-line input instead of a 2–3 line textarea
- **Toast overlap:** Bottom-center green notification toasts (`Created SystemSuite...`, `Decision recorded...`) temporarily obscure the bottom row of tables/cards underneath.
- **Missing accessibility / minor dialog controls:** `dsa1` spinbuttons lack `aria-label` attributes; `Include Chassis Power Boundary` checkbox has non-standard label association; `Add Stage → COTS Catalog (3)` lacks a `Cancel` button (only `×`); `More file actions` (three-dot menu) holds only one item (`Rename SystemSuite`) in SystemSuite mode; `Export B Offline HTML (with Decision)` offers only B's HTML report with no obvious A or combined A/B comparison HTML option.

---

## 6. First-Principles Critique of the Fundamental UI/UX Architecture

Stepping back from individual bugs, how well does Corede's **fundamental UI/UX structure** match the actual cognitive workflow of an RF systems engineer?

An RF systems engineer building a multi-band coherent receiver works across **two tightly coupled but distinct altitudes**:
1. **System Altitude (Partition & Compliance):** Defining the mission brief, splitting spectrum across receivers, managing crossover seams, verifying shared power/timing/interfaces, and comparing Architecture A vs. Architecture B under one frozen brief.
2. **Receiver-Chain Altitude (Hardware Cascade & Diagnostics):** Iterating on stage ordering, gain/NF/IIP3 budgets, filter passbands, LO/IF frequency plans, ADC clipping headroom, and multi-channel phase coherence.

Corede's **core conceptual split** (`SystemSuite` ↔ embedded `DesignDocument` receivers + separate `Common-Brief A/B Comparison`) is **fundamentally sound** and maps well to real RF engineering practice. I deliberately **do not** recommend replacing the tabular/card/ladder paradigm with a freeform visual node-graph canvas, nor weakening Corede's strict epistemic gates, nor collapsing `SystemSuite` and `DesignDocument` into a single document format.

However, after critically reviewing our own findings, there are **four structural UI/UX changes I am confident beyond reasonable doubt would dramatically improve Corede**:

### 1. Replace Tab-Inside-Tab Nesting With Contextual Drill-Down (Single Breadcrumb Bar)
- **The Current Structural Flaw:** Embedding the entire 6-tab Member Workbench *inside* the `RECEIVERS` tab of the 5-tab SystemSuite shell creates 9 stacked chrome/context rows (~510 px, >56% of a `1440×900` screen), triple-duplicates scenario metadata, forces horizontal scrolling on the Member tab bar, and causes UI state to bleed across scopes (right drawer leaking onto `BRIEF`, statistical plots leaking between receivers).
- **The Better Model:** Treat entering a receiver as a **mode transition (drill-down)**—standard in hierarchical EDA/CAD tools:
  - At **System Altitude**, `RECEIVERS` is a clean inventory & comparison summary of installed receivers (architecture, allocated span, worst MDS/SFDR3, ADC headroom, DC power, evidence readiness, `+ New Receiver`, `Edit Receiver`).
  - Clicking `Edit Receiver` switches the main canvas cleanly into the **Member Workbench** with **one compact top breadcrumb strip**:
    `← ESM-2Ch-100M-6G (Evaluate)  ›  Starter (direct_rf) 1 [switch receiver ▾]  |  Suite Context: 100–1200 MHz · 10 kHz RBW · 0/25/55 °C · 50 Ω/290 K [Switch to Standalone]  |  Ref: 100 MHz [slider]`
  - **Why this is clearly superior:** Instantly reclaims ~250–300 px of vertical workspace, eliminates all three duplicate banners, lets all 6 Member tabs fit comfortably at `1440px` without scrolling, and creates a clean mount/unmount boundary that eliminates cross-scope drawer and plot leaks.

### 2. Make `EVALUATE` a Pure Diagnostic & Remediation Hub; Consolidate Authoring Into `BRIEF` and `SYSTEM`
- **The Current Structural Flaw:** Authoring inputs are scattered across `BRIEF`, `SYSTEM`, *and* the bottom of `EVALUATE` (`Chassis Power Entries`, `Instantaneous Window Observations`), while exports are duplicated across `EVALUATE` and `REVIEW`. Meanwhile, `EVALUATE` lists `Open` obligations with passive text (`Missing upper bounds for: inst_rx1, inst_rx2`) instead of guiding the engineer straight to the fix.
- **The Better Model:**
  - `BRIEF` = **What the system must do** (cases, services, RF planes, explicit source/noise assumptions, limits, power boundaries).
  - `SYSTEM` = **What hardware is installed and how it is configured & evidenced** (receivers, shared resources, plane correspondence, routing/crossovers, operating configurations, **and** chassis power ledger / window observations).
  - `EVALUATE` = **What the physics says right now** (summary status, Requirements & Obligations Matrix, full-width readable plots, routing diagram, and **actionable one-click remediation links** on every `Open` or `Fail` row: e.g., `[Confirm plane match]`, `[Add power entry]`, `[Open lna1 noise params]`, `[Inspect 100 MHz T_ant breakdown]`).
  - `REVIEW` = **Fork, A/B Trade, Decision & Formal Exports** (keep `Export Reviewed Run JSON` / `Offline HTML` / `Replay Bundle` centralized here instead of duplicating across `EVALUATE`).

### 3. Enforce Live Context Parity Between SystemSuite Brief and Embedded Member Workbench
- **The Current Structural Flaw:** Today, `Suite Context` syncs the *scenario* (frequency grid, RBW, RTBW, corners, source/noise) into the Member Workbench, **but does not sync the Suite's governing targets**—allowing 1D Sweeps and Preview Points to report `13/13 Feasible / PASS` while the receiver fails Suite MDS by nearly 10 dB.
- **The Better Model:** Make `Suite Context` a single coherent contract: when active inside a Member Workbench, both the scenario **and** the applicable Suite governing requirements (MDS, SFDR3, etc., scoped to that member's owned band) govern Member Sign-Off and 1D/2D Sweeps. If the physical plane is not yet mapped, explicitly label Sweep feasibility as `"Native-plane proxy only (plane unmapped to p_ant)"`.

### 4. Unify Receiver Synthesis Across `New SystemSuite` and `New Design`
- **The Current Structural Flaw:** `New Design` already offers architecture-aware synthesis (`Direct-RF`, `Single-Superhet`, `Manual`) with live Nyquist cleanliness checks and visible `T_ant` selection, whereas `New SystemSuite` Step 3 offers only a blind `Add Estimated Starter` button (always Direct-RF) plus fixed presets that don't match arbitrary sub-bands (forcing manual filter/noise-param surgery on `Single-Superhet (L/S-Band)` just to cover `1.2–6.0 GHz`).
- **The Better Model:** Reuse `New Design`'s architecture-picker/synthesizer inside `New SystemSuite` Step 3 and `+ New Receiver`—allowing an engineer to specify each receiver's intended sub-band (e.g., `100–1200 MHz` Direct-RF and `1200–6000 MHz` Single-Superhet) and immediately synthesize valid, Nyquist-clean, noise-parameter-complete estimated starters before entering Step 4 routing.

---

## 7. Overall Assessment & Highest-Leverage Roadmap

### Candid Readiness Assessment
- **Engineering Physics & Provenance Model:** **Strong.** Corede solves real RF cascade, noise-temperature, mismatch, frequency-plan, coherence, and common-brief trade problems with refreshing intellectual honesty. It never fakes numbers when data is missing or invalid.
- **Usability & Workflow Ergonomics:** **Rough and fragile for routine use.** State-sync hangs after stage/channel edits, cross-receiver plot leakage, 1D-sweep false `PASS` verdicts, wizard `Escape` data loss, translucent dropdowns, crushed plots, and 9-row stacked header chrome create severe friction and genuine risk of misreading results.
- **Ready for Serious Practical Use?** **Not yet in the browser for general RF teams**, though an experienced RF engineer who already knows Corede's quirks can extract real value today (especially for formal A/B crossover trade records and replay bundles).

### Improvements That Would Make the Greatest Difference (In Priority Order)
1. **Fix the four P0/P1 trust & stability bugs immediately:** (a) bind Suite governing targets into Member 1D/2D Sweeps (or block false `PASS`), (b) clear/isolate Member plots & right drawer when switching receivers or tabs, (c) fix the stuck `"Updating receiver results"` refresh bug after embedded stage/channel edits, and (d) fix wizard `Escape` data loss + `Custom Part` `measured` origin default.
2. **Eliminate the 9-row nested header chrome** via contextual drill-down into the Member Workbench with a single compact breadcrumb strip.
3. **Make epistemic refusals human-readable and actionable:** human names instead of raw IDs (`inst_rx1`, `p_ant`, `svc_main`), accurate diagnostics for `Modeled` vs. `Measured` chassis power entries, and one-click remediation links for plane matching, `T_ant` dominance, and scalar-NF mismatch exclusions.
4. **Fix plot ergonomics & dropdown CSS:** opaque select menus, full-width or bottom-legend MDS plots, non-overlapping seam annotations on A/B overlay traces, and human-readable axis/bar labels.
5. **Bring `New Design`'s architecture-aware starter synthesis into `New SystemSuite` Step 3** and unify wizard defaults (`Coherent IIP3`, visible `Input source / Antenna noise` choice, consistent `Cancel`/`×`).
