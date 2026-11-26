# Extreme-Wideband Coherent Receiver Design Trial ("Aegis-WB2") — Comprehensive User Review & Critical Assessment of `corede`

**Date:** 2026-11-26  
**Reviewer Role:** RF Systems Engineer (end-to-end coherent receiver design trial via NiceGUI workbench, `corede` CLI, and first-principles verification)  
**Target Brief:** **"Aegis-WB2"** — `50 MHz – 8.0 GHz` (`160:1` / `7.3` octaves), `250 MHz` / `400 MHz` RTBW, `2 kHz` RBW, `10 dB` SNR, `-15 dBm` co-site blocker, `2 Ant / 2 Ch` coherent DF (`-40 °C / +25 °C / +85 °C`)  
**Artifact Bundle:** [extreme-wideband-coherent-artifacts/](extreme-wideband-coherent-artifacts/)

---

## 1. Executive Summary & Overall Verdict

To stress-test `corede` beyond comfortable narrowband S-band examples, I gave myself an ambitious, multi-decade coherent SIGINT / Pulsed-ELINT / 2-channel interferometric DF specification (**"Aegis-WB2"**) and designed it through the NiceGUI workbench, the `corede eval --design` CLI, fresh-session portability replay, and an independent first-principles verification script.

> **Overarching Strategic Conclusion:** `corede` already has a genuinely rare, trustworthy RF physics and evidence kernel—easily its strongest asset—but the workbench wrapped around it is currently split across two competing architectures (legacy Phase 1–4 `WorkbenchState` vs. Phase 5 guided `WorkbenchSession` inside a 6,035-line `app.py`) and assumes single-dwell, fixed-LO, single-gain-state chains. Consolidating those architectural seams will unlock far more everyday engineering value than adding more RF physics formulas right now.

| Evaluation Question | Verdict | Summary |
| :--- | :--- | :--- |
| **1. Does it let me work rather than get in my way?** | **Mostly yes — once past a Critical startup crash** | Headless `HEAD` at commit `174ef39` crashed on browser page load (`HTTP 500`, `AttributeError: 'CompareSessionState' object has no attribute 'last_record'` at `src/corede/ui/app.py:5306`), which was unblocked via a user-approved 1-line hotfix (`last_comparison`). Once running, the **New Design** 4-step wizard, clickable stage strip, **Guided 1D Sweep**, progressive `.s2p`/`.csv` attachment, **Common scenario** compare, and fresh-session `.comparison.json` replay let me iterate rapidly without writing Python. Remaining friction: `Download PDR/CDR HTML Report` was a silent no-op on `Rev2`, `T_casc` stays at `+25 °C` while `T_coh` switches to `All Corners`, Pulsed-ELINT (`100 ns` pulse) is engine-only with no UI control, and browser download-only persistence fights Git-tracked RF-as-Code workflows. |
| **2. Is it genuinely valuable and helpful?** | **Yes — genuinely valuable on real RF physics** | `corede` immediately exposed physical truths that would have broken a naive spreadsheet: (a) ITU-R P.372 residential `T_ant = 17,964 K` at `95.92 MHz` (`94.7%` of `T_sys`), proving `-125 dBm` VHF MDS is physically infeasible and masking mast-head vs. shelter coax loss at `95 MHz` (`0.02 dB` delta) while revealing it at `367.2 MHz` (`-0.92 dB` NF, `-0.80 dB` MDS); (b) fixed-LO `50–8000 MHz` Single/Dual-Superhet producing `11–13` Nyquist collisions and `360` in-RTBW spurs; (c) High-Band Single-Superhet failing `IMAGE_REJECTION` (`65.52 dB` vs `70 dB`) and `4.75°` ADC skew vs. Dual-Superhet `1.88°`; and (d) swapping to real measured `lna_wb_2_18g.s2p` (`13.0 dB` gain vs `17 dB` parametric) squeezing the `MDS ≤ -125 dBm` vs `ADC Headroom ≥ +6 dB` window by `0.25 dB` (`FEASIBLE=False` across all `dsa1` settings). |
| **3. Do I have confidence in the final designs?** | **High confidence in the physics & partitioned Low-Band; clear closure path for High-Band** | Browser, CLI (`corede eval --design`), fresh-session replay, and independent first-principles checks agreed to `≤ 2.84e-14 dB` on MDS, `0.00e+00°` on RF-delay excursion, `≤ 8.88e-16°` on multi-corner ADC clock-skew phase, and `0.00e+00 dB` on die-pin ADC clipping headroom. **Low-Band (`50–2200 MHz`, `Aegis-LB-DirectRF`)** is selected with full confidence above the VHF `T_ant` floor (`-123.05 dBm` MDS, `88.93 dB` SFDR3, `+6.77 dB` headroom, `5.50°` skew). **High-Band (`7.4–7.8 GHz`, `Aegis-HB-DualSuperhet-Rev2`)** wins the architecture trade (`1.88°` skew, `+11.45 dB` headroom, `73.4 dB` image rejection) and needs a `≥ 16 dB` front-end LNA (or second pre-IF1 gain stage) to recover the `0.25 dB` `MDS` vs. `Headroom` squeeze exposed by `lna_wb_2_18g.s2p`. |

---

## 2. Mission Brief ("Aegis-WB2") & Full-Span Probe (`50 MHz – 8.0 GHz`, `250 MHz` RTBW)

### Self-Imposed Stress Specifications

| Parameter | Target Specification | Engineering Stress Imposed on `corede` |
| :--- | :--- | :--- |
| **Frequency Coverage** | `50 MHz – 8.0 GHz` (`160:1` / `7.3` octaves) | Crosses both the ITU-R P.372 external-noise-limited VHF regime (`< 300 MHz`) and the `> 6 GHz` microwave/dual-superhet boundary. |
| **Instantaneous RTBW** | `250 MHz` (low/mid-band) / `400 MHz` (high-band ELINT dwell) | Forces tight `±RTBW/2` RF-delay phase-slope budgets (`±125 MHz` / `±200 MHz`) and wide IF/Nyquist planning. |
| **Sensitivity Modes** | COMINT: `MDS ≤ -125 dBm` (`-122 dBm` low-band) @ `2 kHz` RBW, `10 dB` SNR<br>ELINT: `100 ns` pulse (`B_det ≈ 10 MHz`) | Tests band-edge MDS attribution, external-noise-limited VHF realism, and UI access to pulsed-ELINT sensitivity. |
| **Linearity & Blocker** | `SFDR3 ≥ 80.0 dB`; `-15 dBm` co-site blocker; `ADC Headroom ≥ +6.0 dB` | Forces a sharp NF vs. IIP3 vs. die-pin voltage clipping trade across a narrow gain window. |
| **Coherence (2-Ch DF)** | `2 Ant / 2 Ch`, `0.25 m` baseline, `ganged` AGC; `RF_DELAY_PHASE ≤ 3.0°`; `5.0 ps` clock skew (`0.03 ps/°C`) | At `250–400 MHz` RTBW, even `60 ps` RF mismatch consumes `2.70°`; at `6–8 GHz`, Direct-RF vs. downconverted ADC input frequency drives clock skew. |
| **Environment** | `-40 °C / +25 °C / +85 °C` target scope | Exercises multi-corner cascade and multi-corner coherence independently. |

### Full-Span Probe (`Aegis-WB2-FullSpan`, `Eval ID: 61c8f505f9a3`)
Before partitioning the receiver, I entered the raw `50–8000 MHz`, `250 MHz` RTBW brief into **+ New Design** ([02-fullspan-eval.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/02-fullspan-eval.png)):

- **Wizard Step 2 Diagnostics:** `corede` offered **Single-Superheterodyne** (`LO = 9.500 GHz`, `IF = 1.500–9.450 GHz`, **11 Nyquist collisions** at `fs = 1.5 GSPS`) and **Dual-Superheterodyne** (`LO1 = 14.00 GHz`, `LO2 = 5.65 GHz`, **13 Nyquist collisions** at `fs = 1.2 GSPS`)—correctly omitting Direct-RF above `6 GHz`.
- **What Broke Physically (and Why Partitioning Is Mandatory):**
  1. **ITU-R P.372 VHF External Noise:** At `95.92 MHz`, `T_ant = 17,964 K` (`residential`) accounted for **94.7% of `T_sys`**, yielding `-105.25 dBm` MDS at `50 MHz` (`-19.75 dB` fail vs `-125 dBm`), `Max NF = INFEASIBLE`, and an inverted Budget gain window (`[31.0, 24.8] dB`).
  2. **Fixed-LO Spur & Nyquist Explosion:** Sweeping a fixed `LO1 = 14.00 GHz / LO2 = 5.65 GHz` across `160:1` RF span produced **360 in-RTBW spurs** (`1356` total) and **13 Nyquist dead-zone collisions**, plus `mix1` reactive image termination (`|Γ_out,im| = 0.866`) and `MAX_LPI = -55.71 dBm` (`-34.29 dB` fail).

This confirmed the necessity of partitioning **Aegis-WB2** into a **Low/Mid-Band Direct-RF path (`50–2200 MHz`, `250 MHz` RTBW)** and a **High-Band Microwave Dual-Superhet path (`2.0–8.0 GHz`, `400 MHz` RTBW dwell at `7.4–7.8 GHz`)**.

---

## 3. Low/Mid-Band Coherent Trade (`50 MHz – 2.2 GHz`, `250 MHz` RTBW)

- **Candidate L-A (`Aegis-LB-DirectRF`, `Eval ID: 3e8e6022ddfb`):** Tuned `adc1` to `fs = 6.0 GSPS` (`0` Nyquist collisions) and swept `dsa1` to `16.0 dB` to clear `≥ +6.0 dB` ADC clipping headroom (`+6.77 dB` at `476 MHz`, `MDS = -123.05 dBm` at `2200 MHz`, `DC = 4.00 W`).
  - **Mast-Head vs. Shelter LNA Experiment (`5 m` Coax Cable):** At `95.0 MHz` (`T_ant = 18,457 K`), moving the cable after `lna1` changed MDS by only `-0.02 dB` (`-112.71` vs `-112.73 dBm`). At `367.2 MHz` (`T_ant = 463 K`), mast-head LNA placement improved NF by **`-0.92 dB`** (`6.78 → 5.86 dB`) and MDS by **`-0.80 dB`** (`-123.68 → -124.48 dBm`), dropping cable NF contribution from `17.7%` to `0.3%`.
- **Candidate L-B (`Aegis-LB-Superhet`, `Eval ID: 29244d0af611`):** High-side `LO = 3.100 GHz` mapped `50–2200 MHz` to `IF = 900–3050 MHz`, causing **IF=RF overlap at `1550 MHz`** (`282` in-RTBW spurs vs `30` in Direct-RF), **3 Nyquist collisions** (`1.5 GSPS` ADC), **`IMAGE_REJECTION = 68.95 dB` (`FAIL -1.05 dB`)**, and **inverted clock-skew phase** (`7.63°` at `50 MHz / -40 °C` because `50 MHz` RF maps to `3050 MHz` IF).

### Common-Scenario Comparison (`Aegis-LB-DirectRF` vs. `Aegis-LB-Superhet`)
Screenshot: [04-lb-compare.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/04-lb-compare.png)

| Metric | Plane / Reduction | `Aegis-LB-DirectRF` (A) | `Aegis-LB-Superhet` (B) | Delta (`B − A`) | Verdict / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`G_T`** | `antenna_to_load` (min) | `17.34 dB` (`103.8 MHz`) | `18.08 dB` (`103.8 MHz`) | **`+0.73 dB`** | `supported` |
| **`NF_IEEE`** | `antenna_to_load_290K` (max) | `9.05 dB` (`103.8 MHz`) | `7.23 dB` (`103.8 MHz`) | **`-1.82 dB`** | `provisional` |
| **`MDS`** | `antenna_available` (max) | `-105.22 dBm` (`50.0 MHz`) | `-105.24 dBm` (`50.0 MHz`) | **`-0.02 dB`** | `FAIL` at VHF (`T_ant`), `-123.05 dBm` @ `2.2 GHz` |
| **`SFDR3`** | `antenna_available` (min) | **`88.93 dB`** (`50.0 MHz`) | `83.30 dB` (`50.0 MHz`) | **`-5.63 dB`** | `PROVISIONAL_EXTRAPOLATED` (`+8.93` vs `+3.30 dB`) |
| **`ADC_CLIPPING_HEADROOM`** | `adc_die_pins` (`498.9 MHz`) | `7.01 dB` (`6.77 dB` @ `476 MHz`) | `8.47 dB` | **`+1.46 dB`** | `provisional` |
| **`CLOCK_SKEW_PHASE`** | `adc_input` (max, `-40 °C`) | **`5.50°`** (`2200 MHz`) | `7.63°` (`50 MHz`) | **`+2.13°`** | `assumption_qualified` |
| **`RF_DELAY_PHASE`** | `rf_coax_rtbw_half` (max) | `2.70°` | `2.70°` | **`0.00°`** | `PASS` (`+0.30°` margin) |

- **Recorded Decision (`select_a`):** **Carry forward `Aegis-LB-DirectRF`** (`SFDR3` `+5.63 dB` advantage, `5.50°` vs `7.63°` skew, `0` Nyquist collisions, `0` `IF=RF` feedthrough/image failures).

---

## 4. High-Band Microwave Trade (`7.4 – 7.8 GHz`, `400 MHz` RTBW), Evidence Upgrades & Deep Audits

- **Candidate H-A (`Aegis-HB-SingleSuperhet`, `Eval ID: 5f5bd0ebb65f`):** Tuned `adc1` to `fs = 4.20 GSPS` (`IF = 1500–1900 MHz`, `0` Nyquist hits) and `dsa1 = 4.5 dB` via **Guided 1D Sweep**. Cleared `MDS = -125.22 dBm` (`+0.22 dB`), `SFDR3 = 95.54 dB`, `ADC Headroom = +6.26 dB`, `RF Delay = 2.52°`, **but failed `IMAGE_REJECTION = 65.52 dB` (`-4.48 dB` vs `70 dB`)** and suffered `4.75°` worst-case ADC clock-skew phase (`-40 °C`).
- **Candidate H-B Parametric (`Aegis-HB-DualSuperhet`, `Eval ID: 4be8b7144b59`):** `LO1 = 13.80 GHz`, `LO2 = 5.65 GHz`, `adc1` tuned to `fs = 1.60 GSPS` (`IF2 = 350–750 MHz`, `0` Nyquist hits), `dsa1 = 9.9 dB`. Passed `MDS = -125.01 dBm`, `SFDR3 = 92.71 dB`, `ADC Headroom = +6.03 dB`, `IMAGE_REJECTION = 74.32 dB` (`PASS`), `ADC Skew = 1.88°`, `RF Delay = 2.52°`.
- **Candidate H-B Refined (`Aegis-HB-DualSuperhet-Rev2`, `Eval ID: 0be032e7ee34`):** Forked via **Save as New** (lineage preserved) and upgraded with bundled COTS/EVB files:
  - `lna1`: [lna_wb_2_18g.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/lna_wb_2_18g.s2p) (`Refine Same Part`, `1–18 GHz`, flagged `Image=False` at `18.7–20.2 GHz`) + [lna_wb_2_18g_nf.csv](file:///home/miba/Projects/corede/src/corede/parts/evb/lna_wb_2_18g_nf.csv) (`matched_50ohm`, triggering `ACTIVE_MISMATCH_NF_UNCERTAINTY` at `|Γ_S| = 0.307`).
  - `if1_bpf`: [bpf_if1_6g.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/bpf_if1_6g.s2p) (`1–12 GHz`, `Network covered=True` across `6.0–6.4 GHz` IF1).
  - `if2_amp`: [lna_if_driver.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/lna_if_driver.s2p) (`50–6000 MHz`, `Network covered=True` across `350–750 MHz` IF2; properly rejected on `if1_amp` preview as `Signal covered=False`).
  - *Negative control:* Clearing `IIP3` on a scratch LNA immediately downgraded `Thermal SFDR3` to `incomplete`.

### Common-Scenario Comparison (`Aegis-HB-SingleSuperhet` vs. `Aegis-HB-DualSuperhet-Rev2`)
Screenshot: [08-hb-compare.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/08-hb-compare.png)

| Metric | Plane / Reduction | `Aegis-HB-SingleSuperhet` (A) | `Aegis-HB-DualSuperhet-Rev2` (B) | Delta (`B − A`) | Verdict / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`G_T`** | `antenna_to_load` (min) | `20.35 dB` | `13.03 dB` | **`-7.33 dB`** | `supported` |
| **`NF_IEEE`** | `antenna_to_load_290K` (max) | `5.75 dB` | `8.67 dB` | **`+2.92 dB`** | `provisional` |
| **`MDS`** | `antenna_available` (max) | `-125.22 dBm` (`+0.22 dB`) | `-122.29 dBm` (`-2.71 dB`) | **`+2.92 dB`** | `B` `FAIL` (un-retuned `dsa1=9.9 dB`) |
| **`SFDR3`** | `antenna_available` (min) | `95.54 dB` | `93.65 dB` | **`-1.89 dB`** | `PROVISIONAL_EXTRAPOLATED` |
| **`ADC_CLIPPING_HEADROOM`** | `adc_die_pins` (`7600 MHz`) | `6.26 dB` | **`11.45 dB`** | **`+5.19 dB`** | `provisional` |
| **`CLOCK_SKEW_PHASE`** | `adc_input` (max, `-40 °C`) | `4.75°` | **`1.88°`** | **`-2.88°`** | `assumption_qualified` |
| **`RF_DELAY_PHASE`** | `rf_coax_rtbw_half` (max) | `2.52°` | `2.52°` | **`0.00°`** | `PASS` (`+0.48°` margin) |

- **Rev2 Closure Sweep (`verify_aegis_wb2.py`) & Pulsed-ELINT Check:** Sweeping `dsa1` from `0..10 dB` on `Aegis-HB-DualSuperhet-Rev2` revealed **`0/21` feasible points** closing both `MDS ≤ -125.0 dBm` and `ADC Headroom ≥ +6.0 dB` simultaneously (`dsa1 = 4.5 dB` gives `MDS = -124.75 dBm` and `HR = +6.02 dB` — a `0.25 dB` squeeze caused by `lna_wb_2_18g.s2p` having `13.0 dB` gain vs `17.0 dB` parametric). Hardware action: upgrade `lna1` to a `≥ 16 dB` LNA (or add pre-IF1 gain) to close with margin. For **Pulsed-ELINT (`τ_p = 100 ns`, `B_det = 10 MHz`)**, `verify_aegis_wb2.py` computed `MDS = -85.30 dBm` (`10 dB` SNR) / `-82.30 dBm` (`13 dB` SNR) at `max T_sys = 2136.4 K`.
- **Deep-Dive Engineering Tabs (`Aegis-HB-DualSuperhet-Rev2`):**
  - **Spurs:** `Worst Fixed-Spur SFDR = 82.0 dB`, `96` in-RTBW spurs (`222` total), `0` PLL IBS/dither collisions; worst in-RTBW spurs are `adc1` `2x0` harmonics (`43.7–44.1 dBc`).
  - **Co-Site EW (`-38.0 dB` coupling, Notch/Blanking OFF):** `Survivable = PASS`, `Recip NF Deg = +0.02 dB`, `Total Desense = +16.01 dB`, `POI Loss = 100%`, `lim1` clamping `+13.6 dBm` (`2.98 Vpk`), `lna1` `13.04 dB` compressed with in-RTBW `HD3 = -9.4 dBm`.
  - **LPI / EMSEC:** `Worst Emission = -54.2 dBm` (`FAIL -35.8 dB` vs `-90 dBm`) via `lna_bypass_worst_case / mix1_LO_div2` at `6.900 GHz`, with honest `OOB_S12_CLAMPED` (`-55 dB` floor) and `LPI_ADC_KICKBACK_UNEVALUATED`.
  - **Coherence & SVGs:** Multi-channel `LOTree` / `CalTree` / `System Topology` SVGs rendered cleanly; `T_coh = [-40, 25, 85] °C` evaluated `0.88–1.88°` ADC skew.

---

## 5. Browser vs. CLI vs. Fresh-Session Replay vs. First-Principles Verification

All 5 saved `.corede.json` designs and both `.comparison.json` trades were verified across browser, `uv run corede eval --design`, fresh-session browser replay ([09-fresh-replay.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/09-fresh-replay.png)), and [verify_aegis_wb2.py](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/verify_aegis_wb2.py):

| Design / Trade | Eval ID (Browser = CLI = Python) | `\|MDS_err\|` (dB) | `\|RF_Delay_err\|` (°) | `\|Skew_err\|` (°) | `\|HR_err\|` (dB) | Replay / Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Aegis-LB-DirectRF` | `3e8e6022ddfb` | `2.84e-14` | `0.00e+00` | `8.88e-16` (`5.50°`) | `0.00e+00` (`6.77 dB`) | `FAIL` (VHF `T_ant`) |
| `Aegis-LB-Superhet` | `29244d0af611` | `0.00e+00` | `0.00e+00` | `8.88e-16` (`7.63°`) | `0.00e+00` (`8.47 dB`) | `FAIL` (VHF `T_ant`, `IRM`) |
| `Aegis-HB-SingleSuperhet` | `5f5bd0ebb65f` | `0.00e+00` | `0.00e+00` | `8.88e-16` (`4.75°`) | `0.00e+00` (`6.26 dB`) | `PROVISIONAL_EXTRAPOLATED` |
| `Aegis-HB-DualSuperhet` | `4be8b7144b59` | `0.00e+00` | `0.00e+00` | `2.22e-16` (`1.88°`) | `0.00e+00` (`6.03 dB`) | `PROVISIONAL_EXTRAPOLATED` |
| `Aegis-HB-DualSuperhet-Rev2` | `0be032e7ee34` | `0.00e+00` | `0.00e+00` | `2.22e-16` (`1.88°`) | `0.00e+00` (`11.45 dB`) | Fresh replay exact; `FAIL` (`dsa1`) |
| `Aegis-LB-Trade.comparison.json` | — | — | — | — | — | Reconciled (`select_a`, 7 deltas) |
| `Aegis-HB-Trade.comparison.json` | — | — | — | — | — | Reconciled (`select_b`, 7 deltas) |

*(Both `.comparison.json` files replayed in a fresh browser session with zero `content_revision` mismatch errors and `Solver: recorded=0.1.0, replay=0.1.0 (changed=False)`.)*

---

## 6. Deep Critical Assessment: Preserving, Redesigning, Adding & Removing

### 6.1 What Must Be Preserved (`corede`'s Real Moat)
1. **Zero-Compromise, Independently Verifiable RF Physics:** Machine-precision parity across Browser, CLI, and first-principles math; die-pin voltage-domain ADC clipping headroom (`V_FS_die_pk / V_pk_hard`); and ITU-R P.372 `T_ant` with dual `NF %` / `T_sys %` attribution.
2. **Honest Evidence Propagation (No Silent False Passes):** Automatic `incomplete` / `provisional` downgrades on missing `IIP3`, `ACTIVE_MISMATCH_NF_UNCERTAINTY` behind `|Γ_S| > 0.05`, `OOB_SPARAM_EXTRAPOLATED` on out-of-band image leaves, and clean **Refine Same Part** vs. **Replace with Different Part** semantics.
3. **Portable, Replayable `.corede.json` + `.comparison.json` Bundles:** SHA-256-verified embedded artifacts and snapshots that reconcile identically in fresh sessions.
4. **Guided 1D Sweep Constraint Transparency:** Explicitly listing `[model_validity]`, `[operating_constraint]`, and `[enabled_target]` sources before adoption.
5. **Strict Engine / Render / UI Separation & Browser-to-CLI Parity:** Keeping `corede.engine` and `corede.render` UI-independent and sharing `evaluate_design`.

### 6.2 Confirmed Bugs & Defects

| Severity | Finding & Exact Location | Observed Impact |
| :--- | :--- | :--- |
| **Critical** | **Browser Startup Crash (`HTTP 500`) on `HEAD` (`174ef39`)**<br>`src/corede/ui/app.py:5306` (`session.compare.last_record` instead of `last_comparison`) | Completely blocks `GET /` out-of-the-box with `AttributeError`. Unblocked during this trial via 1-line hotfix. |
| **High** | **`Download PDR/CDR HTML Report` Silent No-Op on Guided `.s2p` Design**<br>`src/corede/ui/app.py:4576–4605` | Clicking `Download PDR/CDR HTML Report` on `Aegis-HB-DualSuperhet-Rev2` produced no download, toast, or error; the guided branch also omits `budget_result`, `mc_result`, `tornado_result`, `rail_rollup`, `spur_result`, `lpi_result`, and `cosite_result` passed by the legacy branch below it. |
| **Medium** | **Silent Pydantic Field Drop on `DecisionNote.coverage_limitation`**<br>`src/corede/engine/comparison.py:52` (`coverage_limitations: list[str]`) | Passing singular `coverage_limitation="..."` is silently ignored by Pydantic default `extra="ignore"`, causing the UI `Coverage Limitations` box to render empty on replay. |
| **Medium** | **Fresh-Session Stale Draft Bleed & Plotly Resize Error** | Clicking `Open File` on initial load briefly displayed a pre-existing server-side draft with `"The restored scenario ID differs from the saved ID"` and a Plotly `"Resize must be passed a displayed plot div element"` console error. |

### 6.3 Architectural & Modeling Redesigns Needed

1. **Collapse the Split-Brain UI in `src/corede/ui/app.py` (6,035 Lines):**
   - `app.py` currently maintains two parallel states—legacy Phase 1–4 `WorkbenchState` and Phase 5 `WorkbenchSession`—glued together by `_sync_legacy_state_from_slot(...)`. This directly caused the `last_record` crash, the split `_download_pdr_cdr_report` branches, and temperature-corner desync (`Temp Corner = worst` mutating legacy `state.conservatism` while `T_casc` stayed `[25.0] °C`).
   - **Action:** Make `DesignDocument` + `EvaluationScenario` + `SharedEvaluationRecord` the single source of truth, convert presets into in-memory slots on load, decompose `app.py` into tab modules, and delete the shadow `WorkbenchState`.
2. **Add `tuned_if` (Swept-LO) Mode Alongside `fixed_lo` on `Mixer`:**
   - Currently `Mixer` (`src/corede/engine/models.py:902`, `cascade.py:382`) only supports a scalar fixed `lo_freq_hz`. That models one instantaneous RTBW dwell accurately, but breaks down on wideband tunable superhets (`2–8 GHz`, `50–8000 MHz`), forcing manual per-dwell files.
   - **Action:** Support `lo_mode: Literal["fixed_lo", "tuned_if"]` so wideband sweeps can hold `IF = f_IF,nom` while sweeping RF preselectors, LNAs, and image leaves across multi-GHz spans.
3. **Solve the "Single Gain-State" Trap (Instantaneous Dynamic Range vs. AGC Envelope):**
   - Guided evaluation tests `MDS` and `Max Blocker` at the exact same static DSA setting, while the `AGC` tab (`app.py:889–908`) uses hardcoded synthetic states (`0, 10, 20, 30 dB`) not saved in `.corede.json`.
   - **Action:** Persist explicit gain states (`sensitivity_state`, `blocker_state` / `agc_states`) in `.corede.json` and let the engineer choose **Instantaneous (Same-State)** vs. **AGC-Mitigated (Backed-Off State)** blocker checks.
4. **Unify the Two Contradictory Compliance Systems (Guided vs. Rev A):**
   - On `Aegis-HB-SingleSuperhet`, Guided/Compare reported `PROVISIONAL_EXTRAPOLATED` (all enabled targets met) while `Rev A & Report` reported `Overall: FAIL` by enforcing default `RequirementSpec` thresholds (`IMAGE_REJECTION`, `MAX_LPI`, `SFDR2`, `FIXED_SPUR_SFDR`) the user never enabled.
   - **Action:** Use one requirements table distinguishing **Governing Targets** (affecting overall verdict) from **Diagnostic Audits** (always shown, one-click promotable to governing).
5. **Unify Temperature Corner Controls Across All Domains:**
   - The engine (`src/corede/engine/evaluation.py:267–357`) already supports multi-corner cascade (`scenario.temp_corners_c`) and multi-corner headroom, yet the UI scatters corners across Wizard, `Coherence`, and `Rev A` without exposing `temp_corners_c` in the main Scenario bar.
   - **Action:** Provide one top-level **Operating Scenario & Corners** bar driving `T_casc`, `T_hr`, `T_coh`, and Common Scenario together.
6. **Add Optional Local `--workspace-dir` Save Mode Alongside Browser Downloads:**
   - `ui.download(...)` (`app.py:1415`) creates `Design (1).corede.json`, `Design (2).corede.json` in `Downloads`, fighting Git-tracked RF-as-Code workflows. Adding `--workspace-dir ./designs/` lets `Save` (`Ctrl+S`) write atomically to disk for clean `git diff` and immediate `corede eval --design` runs.

### 6.4 High-Leverage Capabilities to Add

1. **Expose Already-Implemented Engine Features in the UI:** Surface `pulse_width_s` / `pd` / `pfa` / `n_pulses` (**Pulsed-ELINT mode**) in Wizard Step 1 and the Scenario bar, plus `scenario.temp_corners_c`.
2. **Persist & Wire Stranded Phase 3/4 Subsystems:** `Co-Site EW` (hardcoded preset, unpersisted), `LPI`, `Spurs`, `AGC`, and rich `coherence.py` capabilities (`LOTree` divider `360°/N` ambiguity, `CalTree` directivity bias, filter-skirt `2π τ_g Δf_c`, AOA CRLB, TDOA/Scan budgets) are currently disconnected from `.corede.json` and uneditable in the guided UI. Similarly, expose `gain_tempco_db_per_c`, `SwitchedBank` band breaks/`c_junc_f`, `Mixer` `lo_side`/`lo_drive_nom_dbm`, `Balun` `N_Z`, and ADC `.s1p` load attachment in the stage drawer.
3. **Band-Partitioning Guidance & Multi-Band Suite:** When a brief spans `> 1` octave or crosses `300 MHz` (`T_ant`) and `6 GHz` (Direct-RF limit), prompt the engineer to either use `tuned_if` or split into band-partitioned `.corede.json` paths under a lightweight **Receiver Suite** rollup.
4. **Actionable Infeasibility Diagnostics on Guided 1D Sweep:** When `0/N` points are feasible (as on `Rev2` where `dsa1 = 4.5 dB` missed by `0.25 dB`), highlight the **minimum-violation knee point** and plot the competing constraints (`MDS` vs. `Headroom`) on a trade curve.
5. **Strict Pydantic Validation (`extra="forbid"`) + NiceGUI ASGI Smoke Tests:** Catch typos like `coverage_limitation` at parse time and run an automated `GET /` + Wizard + `.s2p` + Compare + Report smoke test in `pytest` so startup crashes never reach `HEAD`.
6. **Curated Starter COTS Catalog (~20 Vetted Parts) & Complete RF-as-Code CLI:** Add ~15–25 real part archetypes to `parts/cots/`, plus `corede compare`, `corede replay`, `corede report`, and `corede eval --verbose` CLI commands.

### 6.5 UX Simplifications & Debt to Remove
- Collapse the 11 flat `_WORKBENCH_TABS` (`app.py:161`) into 4–5 logical workspaces (*Design & Ladder*, *Optimize & Compare*, *RF Integrity Audits*, *Coherence & Array*, *Sign-Off & Export*).
- Display both **Spot (`@ f_ref`)** and **Band-Worst (`Worst @ f_lim`)** on top KPI cards so midband numbers aren't misread as band-wide compliance.
- Surface Wizard Step 1's auto-selected **ITU-R P.372 Antenna Noise Environment** (`budget.py:980` silently turns on `"residential"` below `300 MHz`), add a 1-line explanation when Common-Scenario's merged grid shifts a snapshot's `Eval ID`, add per-slot **Undo/Redo**, remove hardcoded legacy preset rows (`vhf_70_100`, `ls_1000_2600`) from user-created Budget tables, and stop silently swallowing exceptions in export handlers.

### 6.6 Prioritized Engineering Roadmap

| Priority | Action | Impact |
| :--- | :--- | :--- |
| **P0 (Immediate)** | Commit `app.py:5306` fix (`last_comparison`), fix `_download_pdr_cdr_report` for guided `.s2p` designs, add `extra="forbid"` on persisted models, and add a `GET /` + wizard + report NiceGUI smoke test to `pytest`. | Restores reliability and blocks startup/export regressions. |
| **P1 (High ROI)** | Collapse legacy `WorkbenchState` into `WorkbenchSession`, unify the Scenario & Multi-Corner bar (`T_casc` + `T_hr` + `T_coh`), unify Guided vs. Rev A compliance, add `--workspace-dir` local save, and expose Pulsed-ELINT (`τ_p`) in UI. | Eliminates UI desync and unlocks existing engine capabilities. |
| **P2 (High Impact)** | Add `Mixer` `tuned_if` (swept-LO) mode, persistent AGC gain states, infeasible-knee diagnostics on Guided 1D Sweep, expanded COTS catalog, and `corede compare` / `replay` / `report` CLI commands. | Turns `corede` into a complete multi-decade RF-as-Code workbench. |
| **P3 (Later)** | Multi-band **Receiver Suite / Band Plan** container + full `LOTree` / `CalTree` / `Co-Site` persistence in `.corede.json`. | Enables single-artifact sign-off for partitioned multi-band systems. |

---

## 7. Artifact & Screenshot Index
- **Scripts:** [build_aegis_designs.py](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/build_aegis_designs.py) · [verify_aegis_wb2.py](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/verify_aegis_wb2.py)
- **Saved `.corede.json` Designs & CLI Exports:**
  - [Aegis-LB-DirectRF.corede.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-LB-DirectRF.corede.json) · [cli_Aegis-LB-DirectRF.results.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/cli_Aegis-LB-DirectRF.results.json) · [cli_Aegis-LB-DirectRF.results.csv](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/cli_Aegis-LB-DirectRF.results.csv)
  - [Aegis-LB-Superhet.corede.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-LB-Superhet.corede.json) · [cli_Aegis-LB-Superhet.results.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/cli_Aegis-LB-Superhet.results.json)
  - [Aegis-HB-SingleSuperhet.corede.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-HB-SingleSuperhet.corede.json) · [cli_Aegis-HB-SingleSuperhet.results.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/cli_Aegis-HB-SingleSuperhet.results.json)
  - [Aegis-HB-DualSuperhet.corede.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-HB-DualSuperhet.corede.json) · [cli_Aegis-HB-DualSuperhet.results.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/cli_Aegis-HB-DualSuperhet.results.json)
  - [Aegis-HB-DualSuperhet-Rev2.corede.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-HB-DualSuperhet-Rev2.corede.json) · [cli_Aegis-HB-DualSuperhet-Rev2.results.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/cli_Aegis-HB-DualSuperhet-Rev2.results.json)
- **Comparisons:** [Aegis-LB-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-LB-Trade.comparison.json) · [Aegis-LB-Trade.comparison.csv](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-LB-Trade.comparison.csv) · [Aegis-HB-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-HB-Trade.comparison.json) · [Aegis-HB-Trade.comparison.csv](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/Aegis-HB-Trade.comparison.csv)
- **Screenshots:** [02-fullspan-eval.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/02-fullspan-eval.png) · [04-lb-compare.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/04-lb-compare.png) · [05-hb-starter-fork.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/05-hb-starter-fork.png) · [08-hb-compare.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/08-hb-compare.png) · [09-fresh-replay.png](file:///home/miba/Projects/corede/docs/reviews/extreme-wideband-coherent-artifacts/09-fresh-replay.png)
