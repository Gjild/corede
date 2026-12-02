# Independent Hands-On RF Systems Engineer Review of Corede

- **Date:** 2026-12-02
- **Reviewer Persona:** RF systems engineer new to Corede (wideband multi-channel coherent ESM/DF receiver architecture background)
- **Primary Interface:** Live Corede NiceGUI browser workbench (`http://127.0.0.1:8091/`, `1440×900` desktop viewport, dedicated scratch workspace via `--workspace-dir`)
- **Scope & Independence:** End-to-end hands-on evaluation from Project Hub through creating a new multi-band coherent SystemSuite from scratch, configuring both receiver chains, modeling front-end diplexer/switch losses, resolving mixer and ADC anomalies, upgrading to 4-channel coherent arrays, mapping physical planes, authoring chassis DC power bounds, forking Candidate B, running an A/B trade comparison with a committed decision note, verifying Strict Replay, inspecting standalone preset workflows (`Dual-Superhet ELINT`), Undo/Redo, and reviewing the built-in `/guide/` documentation. No application code or tests were modified, and no prior review documents were read.

---

## 1. Executive Summary & Candid Overall Assessment

**Bottom line:** Corede has an **unusually strong, trustworthy RF physics core and an impressively disciplined governance/reproducibility engine**, wrapped in a **browser UI/UX that is genuinely productive once learned, yet currently undermined by two serious trust/consistency defects at the SystemSuite ↔ Member Workbench seam, heavy vertical navigation chrome, and non-standard system-level terminology.**

### What Corede Already Does Exceptionally Well
1. **Real, fast, responsive RF physics in the browser:** In under a second per edit, Corede caught Nyquist boundary collisions across 100–6000 MHz during starter synthesis, detected a reactive mixer image termination (`max |Gamma_out,im| = 0.862`) and cleared it immediately when I inserted a 3 dB resistive pad ahead of `mix1`, computed exact multi-corner ADC clock-skew phase (`15.0°` at 1700 MHz Direct-RF vs `3.31°` at 375 MHz IF Single-Superhet for the same 20 ps skew + 0.1 ps/°C tempco), flagged 2-element spatial ambiguity (`d/λ = 2.84`) and wide-baseline 4-element ambiguity jump risk (`10.7° > 10.0°` at 6 GHz), and quantified an organic `1.99 dB` crossover MDS seam step.
2. **Epistemic honesty & audit-grade reproducibility:** Corede refuses to silently turn estimated starters or unmapped native planes into fake green `PASS` badges. Parameter provenance and solver consumption (`Param · Consumed`, `Estimated · Consumed`, `Unknown · Consumed`) are transparent at the stage level, and the **A/B Trade Comparison → Frozen Brief → Decision Note → `.suite-replay.json` Strict Replay** loop reconciled with **zero discrepancies**.
3. **Architecture-aware synthesis & diagnostics:** The Step 3 starter synthesis cards, Frequency Plan Nyquist zone map, Spurs & Image sawtooth rejection chart, Guided 1D Sweep with feasibility masks, and live Python `.model_copy` / `insert_stage` override snippet are genuinely useful to a practicing RF engineer.

### Where Corede Currently Falls Short for Serious Practical Use
1. **Critical Trust Bug — Suite Context Blocker Discrepancy (`-20 dBm` shown vs `-30 dBm` plotted/audited):** When a SystemSuite specifies a `-20 dBm` blocker, the Member Workbench header pill displays `Blk -20 dBm` and `ADC Headroom` evaluates `-20 dBm`, yet the **RF Level Ladder**, **Stage-by-Stage Power Table**, **IF-Plan Sweep**, and **Spurs & Image** table silently evaluate at the member's standalone `-30 dBm` default. On `Direct-RF`, this produced an actively contradictory chart showing the blocker line at `+0.65 dBm` (9.35 dB below `+10 dBm` ADC full scale) directly underneath a red label reading `ADC P_FS Nom (+10.0 dBm) | Die-Pin Mgn -0.8 dB`.
2. **Critical Blind Spot — SystemSuite `EVALUATE` Hides Member `CRITICAL` ADC & Coherence Alerts:** Both `CRITICAL · ADC_CLIPPING_EXCEEDED` (on `Direct-RF`) and `CRITICAL · DF_AMBIGUITY_JUMP_RISK` (on `Single-Superhet`) were completely invisible on the SystemSuite `EVALUATE` dashboard, which reported only `RF Health: 1 warning` (`IMAGE_OVERLAPS_RF`). An RF lead reviewing `EVALUATE` could sign off on a suite whose installed receiver is actively clipping its ADC or failing DF ambiguity bounds.
3. **Mental-Model Friction Around Front-End Networks & Shared Resources:** `SYSTEM → Planes & Interfaces` exposes `Add Resource` (`switch_matrix`, `lo_dist`, `clk_dist`) and `Add Interface` (`rf_input`, `lo_dist`, `clk_dist`), strongly implying an RF interconnect canvas—yet these carry zero RF S-parameter, loss, noise, or phase-tracking physics and function strictly as chassis/power ledger objects. Engineers must instead embed shared front-end diplexer/switch losses inside each receiver chain and then assert direct plane correspondence.
4. **Heavy Vertical Chrome, ID Clutter, and Ergonomic Papercuts:** Stacked bars (wrapped header at narrower widths, `Suites:`/`Standalone Designs:` strip, 5 main tabs, Case/Service bar, Budget accordion, sub-tabs) consume ~40% of a `1440×900` viewport before primary diagrams or plots appear. Internal IDs (`c_main`, `cfg_steady`, `def_rx1_cb3a`, `inst_rx1`, `if_inst_rx1`, `p_native_rx1`) leak throughout primary labels, stage card names overflow card borders, the Stage Drawer `X` button clears the form without closing the panel, and editing a 0 W passive DSA invalidates the receiver's DC power entry as stale.

### Readiness Verdict
- **For an experienced RF engineer willing to learn its mental model:** **Usable today for real architecture trade studies, cascade budgeting, frequency planning, coherence tradeoffs, and PDR/CDR trade packages**, *provided* the blocker-propagation and critical-health-rollup defects (Findings F1 and F2) are fixed immediately so displayed numbers and alerts can be trusted without second-guessing.
- **For a new RF user expecting walk-up clarity:** **Not yet frictionless.** Resolving F1–F2, clarifying the front-end/resource model (F3), tightening vertical layout and terminology (F4–F6), and polishing the ergonomic defects (F7–F10) would elevate Corede from a powerful specialist workbench to a standout engineering tool.

---

## 2. Engineering Objective & Hands-On Journey Log

To test Corede under realistic pressure rather than canned happy paths, I approached it with a self-chosen tactical RF engineering objective:

> **Objective:** Design a **4-channel coherent wideband ESM/DF receiver suite covering 100 MHz – 6 GHz** capable of meeting `MDS ≤ -115 dBm` (1 kHz RBW, 10 dB SNR), `SFDR3 ≥ 75 dB`, `ADC clipping headroom ≥ 6 dB` against a `-20 dBm` blocker, `≤ 1.5 dB` crossover MDS smoothness, `20 MHz` centered acquisition window (`40 MHz` RTBW), `≤ 5°` phase tracking across `-20 / +25 / +65 °C`, within a `35 W` chassis DC power budget.

### Chronological Journey (Directly Observed Behavior)

1. **Project Hub (`http://127.0.0.1:8091/`):**
   - Loaded cleanly (`HTTP 200`, 0 console errors) with clear primary CTA `New SystemSuite`, `Open File`, `New Design`, `Try a modeled system`, `Workflow guide ↗`, an empty `Workspace Files (review_workspace)` card, and 5 `Quick-Start Standalone Receiver Presets`.
   - Initial ambiguity: `SystemSuite` ("connect installed receivers, operating cases, and evidence") vs `New Design` ("build one reusable receiver chain") vs `Try a modeled system` was slightly opaque before clicking in, and the `Workspace Files` card had a redundant magnifying-glass button also named `Workspace Files` with awkward header spacing.

2. **New SystemSuite Setup Wizard (Steps 1–4):**
   - **Step 1 (`Brief & Planes`):** Entered suite name, engineering question, `Rev 1.0`, `Antenna Connector`, and `35 W` chassis power boundary. Good progressive disclosure of `p_ant` / `b_chassis` inside `Advanced Identifiers`. Confusing terminology: `"Required Plane Label"` (sounds boolean; help text calls it an RF reference plane), `"Source Revision"`, and `"Chassis Power Boundary"`.
   - **Step 2 (`Case & Service`):** Entered `100–6000 MHz`, `-20, 25, 65 °C`, `RBW = 1 kHz`, `RTBW = 40 MHz`, `Ref SNR = 10 dB`, `Base Sample Points = 41`, `Centered Window = 20 MHz`, `Sampled MDS = -115 dBm`, `Sampled SFDR3 = 75 dB`, `Track Cross-Receiver Phase Continuity (External Check)`, `Nominal 50 Ω (conducted)` / `Nominal 290 K (IEEE thermal)`, and `Blocker Stimulus = -20 dBm`.
     - Setting `Centered Window = 20 MHz` dynamically revealed `Window edge guard`, required `Window acceptance criterion *` (correctly blocked `NEXT` with `"Enter a window acceptance criterion."` when blank), and `Window evidence must be measured`.
     - Good RF guidance note warning about ITU sky/environmental noise dominating below 300 MHz.
     - Missing targets at brief creation: no ADC headroom target input, no blocker frequency/offset input, and no numeric phase-tracking tolerance (deg) on the Phase Continuity checkbox.
   - **Step 3 (`Receivers`):**
     - Live architecture synthesis cards immediately flagged **3 Nyquist boundary collisions (2, 4, 6 GHz)** for Direct-RF over 100–6000 MHz and an **image-rejection span warning** for Single-Superhet over the full 5900 MHz span, plus a `< 300 MHz` ITU-R P.372 partitioning hint.
     - Based on this genuine RF insight, I partitioned the band into **Low-Band Direct-RF (`100–1800 MHz`)** — which immediately flipped to `Nyquist clean across band` (`4.5 GSPS` ADC) — and **High-Band Single-Superhet (`1600–6000 MHz`)** — `Nyquist clean across band` (`375 MHz` tuned IF, `1.5 GSPS` ADC), leaving a 200 MHz overlap for crossover optimization.
     - Friction: No channel-count selector (both starters defaulted to `2 ch`), no `"Blank / Custom Receiver"` option, and `Add Estimated Starter` sits at the top of the scrolling section rather than on each architecture card.
   - **Step 4 (`Planes & Routes`):**
     - Automatically detected the `1600–1800 MHz` overlap, centered the static crossover at `1700 MHz`, partitioned `[100, 1700)` and `[1700, 6000]`, and rendered a live routing preview.
     - Enabled `Governing seam check = MDS step` (`1.5 dB` max; unlocked cleanly). Left `Direct same-plane match to required plane` unchecked intentionally because in real hardware a diplexer/switch sits between `p_ant` and the two receiver boards.
     - Clicked `CREATE & EVALUATE SUITE` → completed in `~752 ms`.

3. **Initial `EVALUATE` & Exploring `SYSTEM`:**
   - `EVALUATE` immediately surfaced 2 RF health advisories on `Single-Superhet · mix1` (`REACTIVE_MIXER_IMAGE_TERMINATION`, `IMAGE_OVERLAPS_RF`) and 6 open obligations (`Crossover MDS step`, `MDS`, `SFDR3` all `Open · scope mismatch` due to unmapped planes; `Instantaneous Window`, `Phase Continuity`, and `Chassis <= 35 W` all `Open`).
   - Explored all 3 `SYSTEM` sub-tabs (`Architecture & Routing`, `Planes & Interfaces`, `Power & Evidence`). Discovered that **Corede does not cascade a shared RF front-end diplexer/switch or LO/clock electrical network in `SYSTEM`**—`Add Resource` and `Add Interface` are chassis/power ledger & plane-mapping records only. Also noticed `Top-Down Service Budget & Starter Feasibility` accordion (`Max NF 18.98 dB`, `Min IIP3 -12.50 dBm` for our brief).

4. **Member Workbench — Refining `Direct-RF (100–1800 MHz)`:**
   - Opened via `RECEIVERS → Open in Member Workbench` (in-place transition with suite breadcrumb and `Suite Context` / `Standalone Defaults` toggle).
   - Immediately discovered `ADC Headroom = -0.83 dB` (`CRITICAL · ADC_CLIPPING_EXCEEDED`: `1.556 Vpk > 1.414 Vpk`) — **which had NOT appeared in `EVALUATE`'s `RF Health` banner!** — AND discovered that the RF Level Ladder plotted `Max Blocker (-30 dBm @-20C)` / `P_out Blk = +0.65 dBm` while the header said `Blk -20 dBm` and ADC Headroom used `-20 dBm`.
   - Inserted a `1.2 dB` front-end diplexer/switch (`fe_diplexer_sw`) directly at position 0 (`Before lim1`), increasing NF from `5.57` to `6.87 dB` and shifting `ADC Headroom` from `-0.83 dB` to `+0.40 dB` (clearing the critical clipping alert).
   - Tuned `dsa1` from `4 dB` to `12.0 dB` attenuation (`Estimated` provenance): `Gain = 21.36 dB`, `NF = 8.05 dB` (worst `8.41 dB`), `MDS = -125.92 dBm` (worst `-125.56 dBm`), `SFDR3 = 102.45 dB`, `ADC Headroom = +8.42 dB`.
   - Upgraded in `Coherence & Array` from `2` to `4` antennas / `4` simultaneous channels (clearing `DF_TWO_ELEMENT_SPATIAL_AMBIGUITY`, surfacing `GUIDED_ARRAY_OUT_OF_SCOPE`, doubling DC power from `8.00 W` to `16.00 W`). Entered realistic mismatches (`CH2: 0.25 ns / 10 ps`, `CH3: -0.15 ns / 15 ps`, `CH4: 0.30 ns / -5 ps`, `Skew Tempco = 0.1 ps/°C`): ADC clock-skew phase rose linearly from `~0.9°` at `100 MHz` to `~15.0°` at `1700 MHz` (exact match to $360^\circ \times 1700\text{ MHz} \times 24.5\text{ ps} = 14.99^\circ$), RF delay excursion held flat at `~3.2°` (exact match to $360^\circ \times 20\text{ MHz} \times 0.45\text{ ns} = 3.24^\circ$), and `Min Ambiguity Margin` dropped to `-13.34°`.

5. **Member Workbench — Refining `Single-Superhet (1600–6000 MHz)`:**
   - Switched directly via breadcrumb dropdown. Confirmed the same `-30 dBm` vs `-20 dBm` blocker discrepancy across `Design & Ladder`, `Frequency Plan` (`IF-Plan Sweep` default `Blocker = -30`), and `RF Integrity Audits → Spurs & Image` (`In-channel mixer products at -30 dBm available RF`).
   - `Spurs & Image` and `LPI / EMSEC` revealed real engineering issues in the synthesized starter: `Worst Image Rejection = 39.9 dB @ 4350.1 MHz` (`< 40 dB` alert with actionable guidance) and `Worst LPI Emission = -30.6 dBm` (vs `-90 dBm` limit).
   - Inserted `1.2 dB` `fe_diplexer_sw` at position 0, then inserted a **`3 dB` resistive pad (`dsa_0cbedf`) `Before mix1`**: **`REACTIVE_MIXER_IMAGE_TERMINATION` cleared completely** (`Gain = 14.50 dB`, `NF = 10.34 dB`, worst `MDS = -122.46 dBm`, `SFDR3 = 96.85 dB`, `ADC Headroom = +15.99 dB`).
   - Upgraded to `4` antennas / `4` channels (`12.60 W` total DC) with identical skew/delay mismatches: ADC clock-skew phase stayed flat at `~3.31°` across `1700–6000 MHz` (demonstrating the fixed-375 MHz-IF advantage over Direct-RF!), and `CRITICAL · DF_AMBIGUITY_JUMP_RISK` triggered (`3-sigma phase error 10.7° > 10.0°` for `d/λ = 10.01` at 6 GHz).
   - Ran a **Guided 1D Sweep** (`dsa1` `0–20 dB`, 11 points) in `Optimize & Compare` → fast 3-panel plot + 11-row feasibility table (`7/11` band-feasible). Inspected `Sign-Off & Export` (Monte Carlo, OAT Tornado, Diagnostic Audits, Rail Power Rollup, live Python `insert_stage` override).

6. **Plane Mapping, Chassis Power Budget & System-Level Evaluation:**
   - Returned to `SYSTEM → Planes & Interfaces` and checked `Maps p_native_rx1 -> p_ant` and `Maps p_native_rx3 -> p_ant` (now physically justified because both chains start at `p_ant` with `fe_diplexer_sw`). Suite auto-re-evaluated cleanly.
   - In `SYSTEM → Power & Evidence → Quick Power Budget`, both rows automatically reflected our 4-ch DC rollups (`16 W` and `12.6 W`). Switched `Origin` from `Modeled` to `Eng. Judgment` to unlock `Upper (W)`, saved `18 W` and `14.5 W`, and added `Shared Clock & LO Dist` (`2 W` nom / `2.5 W` upper) → total `Lower = 26.2 W`, `Nominal = 30.6 W`, `Upper = 35.0 W / 35 W` (`Provisional · estimated`).
   - On `EVALUATE` (`Run 1024ae3ab4e6`): `MDS` (`-122.46 dBm`, `+7.46 dB`), `SFDR3` (`96.85 dB`, `+21.85 dB`), and `Chassis <= 35 W` (`+0.00 W`) all became `Provisional · estimated`, and swept `MDS` / `SFDR3` / `Gain` plots populated cleanly across 100–6000 MHz. However, **`Crossover MDS step` FAILED (`1.99 dB` vs `1.5 dB` limit, `-0.49 dB` margin at `1700 MHz, -20 °C`)** because our 3 dB mixer pad widened the sensitivity gap between Direct-RF and Single-Superhet! Also verified `CRITICAL · DF_AMBIGUITY_JUMP_RISK` did **not** appear in `EVALUATE`'s `RF Health: 1 warning` banner.

7. **Save, Fork, Joint Seam Edit, Candidate B Optimization, A/B Trade & Strict Replay:**
   - Saved Baseline A (`Tactical_4-Ch_Coherent_ESM_DF__100_MHz_-_6_GHz.corede-suite.json`).
   - Forked Candidate B (`Tactical 4-Ch ESM/DF — Candidate B (Tuned Seam)`).
   - Used `SYSTEM → Move Crossover (Joint Edit)` (`1700 → 1650 MHz`) with instant live preview (`2.04 dB` step alone).
   - Lowered `Single-Superhet` IF `dsa1` from `4.0 dB` to `1.0 dB`: `Crossover MDS step` dropped from **`1.99 dB` (Fail)** to **`0.22 dB` (`+1.28 dB` margin, Provisional · estimated)**, worst `MDS` improved by `2.43 dB` (`-124.89 dBm`), `SFDR3` improved by `1.59 dB` (`98.44 dB`), and `ADC Headroom` remained `+13.03 dB`. Side effect: editing 0 W passive `dsa1` marked `Single-Superhet`'s chassis power entry `pe_384b9d` as **stale**, pushing `Chassis <= 35 W` back to `Open`.
   - Ran `REVIEW → A/B Trade Comparison` (Frozen Brief from A, `237/237` paired points), committed `Select Candidate B` with rationale, and clicked `Save Trade Artifacts to Workspace` (wrote `.suite-comparison.json`, `.suite-replay.json`, and `_suite_review.html`).
   - Loaded the saved `.suite-replay.json` via `Workspace Files` and ran `Strict Replay`: **`RECONCILED (ZERO DISCREPANCIES)`**.

8. **Standalone Preset (`Dual-Superhet ELINT`), Undo/Redo & `/guide/`:**
   - Opened `Dual-Superhet ELINT (2-18 GHz Ku-Window)` alongside our two open SystemSuites. Confirmed that in standalone mode `Operating Scenario & Corners:` exposes `Blk (dBm) = -30` consistently with `P_in Blk = -30.00 dBm`.
   - Verified `Undo` / `Redo` works cleanly in standalone mode (and observed the Stage Drawer `X` button bug where clicking `X` empties the drawer without closing it).
   - Reviewed `/guide/`: 13 well-written, well-illustrated sections (15 crisp `.webp` figures, zero broken assets) that clearly explain SystemSuite vs Standalone, plane-mapping discipline, and replay workflows—highlighting that much of Corede's conceptual clarity currently lives in `/guide/` rather than in-context inside the workbench itself.

### What Could Not Be Exhaustively Established
- Browser-upload of an external local Touchstone `.s2p` / bench NF `.csv` file was not exercised end-to-end (only COTS/estimated stage creation and provenance tagging were exercised).
- `Simultaneous Independent` multi-service tuner-collision workflows and authoring a `Window Observation` to close `Instantaneous Window` were inspected in dialogs/preview but not driven to `Pass` on measured data (deliberately refraining from inventing measurement evidence).
- `Undo` / `Redo` inside SystemSuite-level edits (as opposed to Standalone Design) was observed disabled throughout the suite workflow; full undo-stack coverage across suite mutations was not tested.

---

## 3. Prioritized Findings (Observed Behavior vs. Root-Cause Diagnosis)

Findings are prioritized by practical RF engineering risk and workflow impact: **P0 (Trust / Data Integrity)**, **P1 (Major Workflow / Comprehension Barrier)**, **P2 (Usability & Visual Polish)**.

### P0 — Engineering Trust & Consistency Defects

#### F1. Suite Context Blocker (`-20 dBm`) Is Not Propagated to RF Level Ladder, Stage Table, IF-Plan Sweep, or Spur Map (`-30 dBm` Used Instead)
- **Directly Observed Behavior:**
  - In Step 2, `Blocker Stimulus (dBm)` was set to `-20`. Inside the Member Workbench (`Suite Context` active), the top context bar displayed `Blk -20 dBm` on both `Direct-RF` and `Single-Superhet`.
  - On `Direct-RF` (initial chain, `G_T = 30.65 dB`), `ADC Headroom` reported `-0.83 dB` (`CRITICAL · ADC_CLIPPING_EXCEEDED: 1.556 Vpk > 1.414 Vpk`), which is physically consistent with a `-20 dBm` blocker (`-20 + 30.65 = +10.65 dBm` into a `+10 dBm` full-scale ADC).
  - Simultaneously, on the exact same `Design & Ladder` screen, the **RF Level Ladder** legend read **`Max Blocker (-30 dBm @-20C)`** and plotted `P_out Blk = +0.65 dBm` (9.35 dB below the `+10 dBm` dashed ADC line) right next to the red annotation `ADC P_FS Nom (+10.0 dBm) | Die-Pin Mgn -0.8 dB`. The **Stage-by-Stage Power Table** reported `TOTAL CHAIN P_in Blk = -30.00 dBm` and inflated stage P1dB/CW margins by 10 dB.
  - On `Single-Superhet`, `Frequency Plan → IF-Plan Sweep` defaulted to `Blocker (dBm) = -30`, and `RF Integrity Audits → Spurs & Image` displayed **`In-channel mixer products at -30 dBm available RF`** directly below the `Blk -20 dBm` header pill.
  - In Standalone mode (`Dual-Superhet ELINT`), `Operating Scenario & Corners:` showed `Blk (dBm) = -30`, matching `TOTAL CHAIN P_in Blk = -30.00 dBm`.
- **Secondary Root-Cause Diagnosis (Source Inspection):**
  - `src/corede/ui/session.py:657-662` applies the suite's `p_avail_s_dbm` (`-20.0`) as a scenario override (`scen_ov`) passed to the shared evaluator (which computes `ADC_CLIPPING_HEADROOM` and populates the header chip).
  - However, downstream UI renderers and audit calls bypass the active effective/override scenario and read the member document's persisted standalone default (`-30.0`) directly: [tabs_design.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_design.py#L388) (`build_stage_table`), [tabs_design.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_design.py#L1513) (`plot_level_ladder`), [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py#L1524) (`analyze_spurs`), [tabs_optimize.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_optimize.py#L180), and [tabs_signoff.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_signoff.py#L410).
- **Engineering Impact:** **Severe.** Stage `P1dB` margins, CW stress margins, visual level ladders, and mixer spur amplitudes are 10 dB too optimistic when the suite blocker exceeds `-30 dBm`, while contradicting the `ADC Headroom` figure on the very same chart. An RF engineer spotting `+0.65 dBm` labeled as clipping `+10 dBm` immediately loses trust in the tool's math.
- **Recommendation:** Route every Member Workbench plot, table, sweep, and audit through a single `effective_scenario(slot)` accessor that honors the active `Suite Context` override when enabled, and verify via an automated UI/session parity test that ladder, stage table, headroom, and spur inputs share one blocker value.

#### F2. SystemSuite `EVALUATE` `RF Health` Banner Silently Omits `CRITICAL` ADC Clipping and Coherence/Array Warnings
- **Directly Observed Behavior:**
  - Immediately after wizard creation, `Direct-RF` had `CRITICAL · ADC_CLIPPING_EXCEEDED` (`-0.83 dB` headroom), yet SystemSuite `EVALUATE` showed `RF Health: 2 warnings` (`0 critical`) listing only `Single-Superhet`'s `REACTIVE_MIXER_IMAGE_TERMINATION` and `IMAGE_OVERLAPS_RF`.
  - Later, after configuring 4-channel mismatches on `Single-Superhet`, `Single-Superhet` raised `2 critical · 3 RF warnings` including `CRITICAL · DF_AMBIGUITY_JUMP_RISK` (`10.7° > 10.0°` at 6 GHz), yet SystemSuite `EVALUATE` still displayed `RF Health: 1 warning` (`IMAGE_OVERLAPS_RF` only) and `0 critical`.
- **Secondary Root-Cause Diagnosis (Source Inspection):**
  - In [suite_eval.py](file:///home/miba/Projects/corede/src/corede/engine/suite_eval.py#L1582-L1635), `member_diagnostics` aggregates only `bundle.cascade_warnings` and `bundle.frequency_plan_issues`. Warnings emitted by the ADC interface solver (`ADC_CLIPPING_EXCEEDED`, [cascade.py](file:///home/miba/Projects/corede/src/corede/engine/cascade.py#L3888)) and coherence/array solver (`DF_AMBIGUITY_JUMP_RISK`, [coherence.py](file:///home/miba/Projects/corede/src/corede/engine/coherence.py#L1103)) are never surfaced into `member_diagnostics` on the suite record.
- **Engineering Impact:** **Severe.** A system lead reviewing `EVALUATE` (or exporting an offline suite review HTML) gets a false sense of safety—seeing `RF Health: Clean` or `1 warning` while an active receiver is clipping its ADC or suffering DF phase-ambiguity jumps.
- **Recommendation:** Aggregate critical and warning diagnostics from ADC interface and coherence/array evaluations into `member_diagnostics` (tagging `source="adc"` / `"coherence"` so clicking `Inspect Receiver` lands directly on `Design & Ladder` or `Coherence & Array`), and evaluate whether `ADC_CLIPPING_HEADROOM` should also be selectable as a governing SystemSuite requirement in Step 2 of the wizard.

---

### P1 — High-Impact Workflow, Mental-Model & Usability Barriers

#### F3. Front-End Interconnect & Shared Resource Model in `SYSTEM` Misleads New RF Engineers
- **Directly Observed Behavior:**
  - When I intentionally left `Direct same-plane match` unchecked (because a real split-band receiver needs a diplexer/switch between `Antenna Connector` and two receiver boards), `EVALUATE` flagged `unmapped_plane: 231` and rendered a blank frequency-sweep chart with no CTA guiding me on how to model the front-end network.
  - Going to `SYSTEM → Planes & Interfaces`, I found `Add Resource` (`Kind: switch_matrix, lo_dist, clk_dist, power_supply`) and `Add Interface` (`Role: rf_input, rf_feed, lo_dist, clk_dist`). Opening these dialogs revealed **no RF insertion loss, isolation, S2P, or phase-noise parameters**—they are purely governance/chassis-power ledger entries.
  - Meanwhile, `/guide/` Section 4 clearly explains Corede's actual rule (*model shared front-end selectors/loss once inside each member chain if claiming direct plane correspondence, or leave upstream sampled performance open and inspect native results*).
- **Engineering Impact:** High onboarding friction. New RF engineers expect `switch_matrix` and `lo_dist` under `SYSTEM` to be electrical/RF interconnect blocks, waste time hunting for where to enter diplexer loss or LO tree specs at the system level, and stare at an empty `EVALUATE` chart until they discover `Show unmapped native` or realize front-end stages belong inside each member chain.
- **Recommendation:**
  1. Label `Shared Hardware Resources` explicitly as **Chassis / Power & Topology Ledger (no cascaded RF/LO physics)**, with a one-line helper: *"Model shared RF front-end switches/diplexers as input stages inside each receiver chain before asserting Direct Plane Match; configure LO/Clock trees inside each receiver's Coherence & Array tab."*
  2. On `EVALUATE`, when all samples are unmapped (`unmapped_plane > 0`), add a direct action button (`Map Planes in System` + a prominent toggle `Preview Unmapped Native Curves`) instead of showing an empty chart box.

#### F4. Severe Vertical Chrome Overhead Pushes Core Plots & Diagrams Below the Fold
- **Directly Observed Behavior:**
  - Across `SYSTEM`, `REVIEW`, and `Member Workbench`, 5–6 stacked horizontal bars occupy the top of the viewport before reaching primary engineering content:
    - Top app bar (which also **wraps onto 2 rows** at ~1024–1280px widths because 9 buttons sit alongside the logo and workspace badge).
    - `Suites:` / `Standalone Designs:` open-document pill bar (wraps onto 2 rows once both suites and standalone designs are open).
    - Main tabs (`BRIEF`, `SYSTEM`, `RECEIVERS`, `EVALUATE`, `REVIEW`) or 4-row Member Workbench breadcrumb card + 6 Member tabs.
    - Context selector bar (`Case`, `Service`, `Run`) + `Top-Down Service Budget` accordion + sub-tabs (`Architecture & Routing`, `Planes & Interfaces`, `Power & Evidence`).
  - Result at `1440×900`: on `SYSTEM`, the **System Architecture Block Diagram & Coverage Chart** are completely below the fold; on `Design & Ladder`, the **RF Level Ladder** is reduced to a ~70–150px sliver at the bottom edge (especially when `PULSED ELINT MDS` creates an orphan 7th KPI card row); on `REVIEW → A/B Trade Comparison`, the comparison table and overlaid traces are entirely below the fold.
- **Engineering Impact:** Constant vertical scrolling during iterative tuning; engineers cannot simultaneously see KPIs, the stage chain, and the RF Level Ladder without scrolling back and forth.

#### F5. SystemSuite Wizard & `BRIEF` Terminology Friction + Missing Core RF Targets
- **Directly Observed Behavior:**
  - **Non-standard labels:** `"Required Plane Label"` (sounds boolean vs `"RF Reference Plane"`), `"Chassis Power Boundary"` (vs `"Chassis DC Power Budget"`), `"Sampled MDS"` / `"Sampled SFDR3"` (to RF/DSP engineers, "sampled" suggests ADC digitization rather than swept frequency-grid evaluation), and `"Source Revision"` (unclear whose revision).
  - **Missing upfront RF brief controls:** Step 2 has `Blocker Stimulus (dBm)` with no blocker frequency/offset and no **ADC Clipping Headroom limit (dB)**; `Track Cross-Receiver Phase Continuity (External Check)` has no numeric phase limit (deg) and no indication of where it is edited (`BRIEF → Requirements` only; absent from `SYSTEM`); Step 3 has **no channel-count input** (forcing every multi-channel starter to be created as 2-ch and then manually upgraded receiver-by-receiver in `Coherence & Array`).
  - **Unexplained `Quick Power Budget` lock:** `Upper (W)` is disabled with the cryptic placeholder `"Switch Origin"` until `Origin` is changed away from `Modeled`. The epistemic intent (modeled DC is nominal, not a worst-case upper bound) is good, but the 2-word placeholder gives zero explanation. Also, `Quick Power Budget` silently constructs symmetric `± delta` lower bounds (`Lower = 26.2 W` from `30.6 W` nom / `35.0 W` upper) without showing `Lower (W)` in the row.

#### F6. Passive Stage Edits Invalidate Receiver Chassis Power Entries as Stale Without a One-Click Re-Confirm
- **Directly Observed Behavior:**
  - On Candidate B, lowering `Single-Superhet` `dsa1` (a `0 W` passive attenuator) from `4.0 dB` to `1.0 dB` incremented the receiver revision (`Rev e800cd75`), which invalidated the previously saved chassis power entry `pe_384b9d` as **stale** (`Chassis <= 35 W` regressed from `Provisional` to `Open` with *"Power entry 'pe_384b9d' is stale"*).
  - No one-click `"Confirm DC power unchanged"` control appeared on `EVALUATE` or `Power & Evidence`; the user must navigate back to `SYSTEM → Power & Evidence` and re-save.
- **Engineering Impact:** While tying evidence freshness to revision is sound for active/DC-bearing edits (changing an LNA or ADC), invalidating DC power budgets on every passive tuning tweak (`dsa1` attenuation, filter order, or delay trim) creates tedious rework during normal RF gain/seam optimization.
- **Recommendation:** Either track a separate DC-power fingerprint (covering channel count and DC-bearing stages/rails) for power-entry freshness, or provide a 1-click **"Re-confirm power bound (modeled DC unchanged: 12.6 W)"** action directly inside the stale finding's `Details` panel.

---

### P2 — Concrete UI/UX Bugs, Ergonomics & Visual Polish Issues

#### F7. Stage Drawer Close (`X`) Clears Form Without Closing Panel (Occluding Top-Right Toolbar)
- **Directly Observed Behavior:** On `Dual-Superhet ELINT`, clicking the `X` button on the right-hand `Edit Stage: dsa1` drawer cleared the drawer body to *"Click any stage card or table link to inspect & edit."* while leaving the drawer panel open and overlapping the top-right `Undo` / `Redo` / `Save` controls until pressing `Escape`.
- **Impact:** Directly interferes with the edit → close → undo/save rhythm.

#### F8. Stage Card Text Overflow & Clipping on Standard Desktop Viewports
- **Directly Observed Behavior (Visually Confirmed in Screenshots):**
  - On `Direct-RF`, `"Wideband RX Antenna"` overflowed onto the connecting wire into `lim1`, `presel_bank` truncated to `pres...`, and `ADC ENDPOINT` sat off-screen to the right even for a 6-stage chain at `1440px`.
  - On `Dual-Superhet ELINT`, `"2-18 GHz Sub-Octave Bank"` and `"RF->IF1 Mixer (High-Side L..."` overflowed past their card borders, colliding with adjacent wires and stage cards.
  - In `Design & Ladder`, `ADC HEADROOM` card sublabel prints `@ 100.0 MHz | Worst: -0.83 dB @ 570.1 MHz, +65°C` even though ADC headroom is a point evaluation at `570.1 MHz`, not a spot value at `100.0 MHz`.

#### F9. Raw Internal IDs & Verbose Path Duplication Clutter System Views
- **Directly Observed Behavior:**
  - Step 1 carefully hides `p_ant` / `b_chassis` under `Advanced Identifiers`, yet Step 4 and `SYSTEM` expose raw internal IDs everywhere: `Assigned Config for 'c_main'`, `cfg_steady: Steady Configuration`, `def_rx1_cb3a`, `inst_rx1`, `if_inst_rx1`, `p_native_rx1`, `al_1_inst_rx1`, `switch_6e13a9`.
  - Routing summaries and seam findings duplicate receiver names (`Direct-RF (100–1800 MHz) / Direct-RF (100–1800 MHz) Input`), show double brackets (`Selected: [[100, 1700) MHz ...]]`), and format seam frequencies with 6 trailing zeros (`1700.000000 MHz`).
  - Newly added stages display the random hex ID (`switch_6e13a9`) above the user-authored name (`fe_diplexer_sw`).

#### F10. Small State-Feedback & Navigation Inconsistencies
- **`Decision in session · save a copy to keep it` badge does not clear after `Save Trade Artifacts to Workspace`:** After committing `Select Candidate B` and clicking `Save Trade Artifacts to Workspace`, the saved `.suite-comparison.json` **did** persist the full `decision_note` (`decision: "select_b"`, rationale, timestamp — confirmed via JSON inspection), yet the amber `"Decision in session · save a copy to keep it"` badge remained on screen ([suite_review.py](file:///home/miba/Projects/corede/src/corede/ui/suite_review.py#L338)), making it appear unsaved.
- **`Strict Replay (0)` empty state lacks an inline workspace picker:** Unlike `A/B Trade Comparison` (which has `Open Candidate from Workspace...`), `Strict Replay` tells the user to go use the top-bar `Workspace Files` button.
- **`Undo` / `Redo` toolbar buttons appear in SystemSuite mode while permanently disabled:** They work cleanly in Standalone Design mode, but sitting grayed-out next to `Save Editable Suite (Ctrl+S)` across all SystemSuite tabs creates the impression of broken/missing functionality rather than an explicit scope boundary.
- **Minor visual glitches:**
  - Step 3 Direct-RF `"No Nyquist boundary collisions in 100–1800 MHz"` stayed styled in orange-red warning text even after the badge turned green.
  - Step 3 `Single-Superhet (1600–6000 MHz)` slightly clipped its trailing `)` in the added-receivers input box; deleting an intermediate receiver (`inst_rx2`) left default priorities non-contiguous (`1` and `3`).
  - Step 2 `Nominal 50 Ω (conducted)` truncated to `Nominal 50 Ω (con...` in the combobox; `Base Sample Points` had `min="2" step="2"` on odd default `21`.
  - `Quick Power Budget` truncated `Eng. Judgment` to `Eng. Judgm...`; `Chassis Power Bounds vs. Limit` Plotly x-axis tick text overlapped the `Case · Condition` axis title; `Planes & Interfaces` wrapped row 2's `Edit` link onto an orphan line; transient stale KPIs flashed briefly when switching from a Member Workbench to a newly opened Standalone Preset.

---

## 4. First-Principles Critique of Corede's Fundamental UI/UX Architecture

Setting aside the existing screens and asking from first principles how an RF systems engineer naturally conceives, builds, iterates, and defends a coherent multi-band receiver system, I critically reviewed candidate architectural changes and **retained only those I am confident beyond reasonable doubt would substantially improve Corede** (explicitly avoiding speculative rewrites of parts that already work well).

### What Should Be Preserved (Do Not Over-Redesign)
- **Keep the SystemSuite ↔ Reusable Receiver Definition (`Member Workbench`) two-tier architecture.** Real RF programs reuse receiver boards across platforms, bands, and chassis configurations; collapsing suites and receiver chains into one flat document would destroy reuse and make single-board bench studies heavier.
- **Keep the 6-tab Member Workbench structure (`Design & Ladder`, `Frequency Plan`, `Optimize & Compare`, `RF Integrity Audits`, `Coherence & Array`, `Sign-Off & Export`).** Once inside a receiver, this decomposition matched my engineering workflow intuitively and kept specialized analyses (spurs, LPI, AGC, coherence, Monte Carlo) fast and uncluttered.
- **Keep the epistemic verdict discipline (`Pass` vs `Provisional · estimated` vs `Open · scope mismatch` vs `Fail`) and Frozen-Brief Strict Replay.** This is Corede's signature strength over spreadsheet link budgets.

### High-Confidence Structural UX Improvements

#### 1. Make the System Architecture Diagram the Primary Interactive Workspace of `SYSTEM` (Instead of Burying It Below Forms)
- **Why (First Principles):** RF systems engineers think in **signal-flow block diagrams**—Antenna Plane → Front-End / Band Split → Receiver Chains → Digitizer / Shared Timing—and drill into parameters by clicking blocks, arrows, or crossover seams. Currently, `SYSTEM → Architecture & Routing` opens onto a wall of tabular config/allocation forms while hiding the System Architecture Block Diagram and 3-track Coverage Chart below the fold.
- **Concrete Improvement:** Put the **System Architecture Block Diagram + Frequency Coverage Strip** at the top of `SYSTEM` as the persistent anchor, and make its elements interactive:
  - Clicking an `UNMAPPED` arrow between `Antenna Connector` and a receiver opens the Plane Mapping / Front-End guidance control directly.
  - Clicking the `1700 MHz` dashed crossover seam opens `Move Crossover (Joint Edit)`.
  - Clicking a receiver block switches between quick summary controls (mode, availability, channels, power bound) and `Open in Member Workbench`.
- **Why Confident:** Corede *already renders* this exact diagram and coverage chart cleanly—it is simply positioned below the fold and passive rather than serving as the spatial index for `SYSTEM`.

#### 2. Reclaim 180–250 px of Vertical Screen Space by Collapsing Stacked Chrome
- **Why (First Principles):** RF chain design is a **cause-and-effect visual loop**: change a stage parameter → watch the RF Level Ladder, KPI margins, and warnings move simultaneously. When 6 stacked header/tab/context bars eat ~40% of a `1440×900` display (and even more on 13–14" laptops), the engineer loses simultaneous visibility of cause (stages) and effect (ladder/plots).
- **Concrete Improvement:**
  - Move infrequently used top-bar actions (`New SystemSuite`, `New Design`, `Open File`, `Workspace Files`, `Presets`) into a compact `File` / `Projects` menu or left collapsible sidebar, eliminating the 2-row header wrap entirely.
  - Merge the `Case` / `Service` / `Run` bar onto the same horizontal row as the 5 suite tabs (`BRIEF · SYSTEM · RECEIVERS · EVALUATE · REVIEW`), and compact the Member Workbench's 4-row breadcrumb box into a single 2-row header strip (`← Suite › Member Dropdown · Plane Status · Context Summary` + `Ref Slider · Suite/Standalone Toggle`).
  - Render `Design & Ladder` KPIs as a single compact 6–7 metric strip (horizontal bar rather than 2–3 tall rows of bordered cards) so the Stage Strip **and** the RF Level Ladder both fit comfortably above the fold on `1440×900`.
- **Why Confident:** Every piece of information stays visible; only redundant container padding and vertical stacking disappear, immediately fixing the worst day-to-day ergonomic drag across the entire app.

#### 3. Make the `Suite ↔ Member` Seam Seamless, Single-Source-of-Truth, and Bidirectionally Aware
- **Why (First Principles):** When an engineer drills from `EVALUATE` into a member receiver, they are diagnosing *that system* under *that system's operating conditions*, and anything critically wrong inside the member *is* critically wrong with the system.
- **Concrete Improvement:**
  - Enforce one resolved `effective_scenario` across all Member Workbench views (`Ladder`, `Stage Table`, `Headroom`, `IF-Plan`, `Spurs`) so `Suite Context` is 100% consistent everywhere.
  - Roll up *all* `critical` and `warning` diagnostics (cascade, frequency plan, ADC interface, and coherence/array) into `EVALUATE`'s `RF Health` banner with deep-links to the exact member tab (`Design & Ladder`, `Frequency Plan`, `RF Integrity Audits`, `Coherence & Array`).
  - Surface a compact `"System Impact"` indicator in the Member Workbench header (or upon return) showing if a member edit affected a governing crossover seam or invalidated a power bound, with a 1-click re-confirm when DC draw did not change.
- **Why Confident:** Directly eliminates both P0 trust failures (F1, F2) and the biggest workflow friction observed during iterative optimization (F6).

#### 4. Progressive Disclosure of Machine Identifiers & RF-Native Naming
- **Why (First Principles):** Internal graph IDs (`c_main`, `cfg_steady`, `def_rx1_cb3a`, `inst_rx1`, `if_inst_rx1`, `al_1_inst_rx1`, `switch_6e13a9`) are essential for JSON serialization and deterministic replay, but exposing them inline in every primary UI label increases cognitive load and causes line-wrapping/truncation across cards and tables.
- **Concrete Improvement:** Display user-authored human labels everywhere by default (e.g., `fe_diplexer_sw`, `Direct-RF (100–1800 MHz)`, `Steady Configuration`), tucking canonical IDs into monospace tooltips or an optional `"Show internal IDs"` toggle (consistent with Step 1's `Advanced Identifiers` pattern). Rename `"Required Plane"` → `"RF Reference Plane"`, `"Chassis Power Boundary"` → `"Chassis DC Power Budget"`, and `"Sampled MDS/SFDR3"` → `"Band MDS / Band SFDR3 (Swept)"`.
- **Why Confident:** Zero loss of traceability or serialization fidelity; immediate jump in scanability and first-time RF engineer comprehension.

---

## 5. Highest-Leverage Improvement Roadmap

If prioritizing engineering effort for maximum practical impact:

1. **Fix immediately (Trust / Correctness):**
   - **F1:** Propagate active `Suite Context` blocker/scenario override into RF Level Ladder, Stage Table, IF-Plan Sweep, and Spurs & Image.
   - **F2:** Bubble `ADC_CLIPPING_EXCEEDED` and `DF_AMBIGUITY_JUMP_RISK` (all ADC & coherence critical/warning diagnostics) into SystemSuite `EVALUATE` `RF Health`.
2. **Fix next (Workflow & Comprehension):**
   - **F3:** Clarify `Shared Hardware Resources` as ledger-only (no RF cascade), add inline guidance + `Preview Unmapped Native Curves` CTA on unmapped `EVALUATE` plots.
   - **F7 & F8:** Fix Stage Drawer `X` button to actually close the drawer; fix stage-card text overflow/clipping and the misleading `@ 100.0 MHz` sublabel on `ADC HEADROOM`.
   - **F6 & F10:** Add 1-click re-confirmation (or DC-only freshness hashing) for passive-edit power staleness; clear the `"Decision in session"` badge after `Save Trade Artifacts to Workspace`; add inline workspace picker to `Strict Replay`.
3. **High-payoff UX architecture refinement:**
   - **Chrome compaction (Section 4.2)** to bring the RF Level Ladder and System Architecture Diagram above the fold on `1440×900`.
   - **Diagram-first interactive `SYSTEM` tab (Section 4.1)** and **RF-native terminology / ID de-cluttering (Section 4.4)**.
   - **Wizard completeness (F5):** Allow selecting channel count (`N` channels) and optional `ADC Clipping Headroom` target during SystemSuite creation.
