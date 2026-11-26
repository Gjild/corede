# "Valkyrie-16X" Ultra-Wideband Multi-Channel Coherent Receiver — Principal RF Engineer User Review of `corede`

**Date:** 2026-11-26  
**Reviewer Role:** Principal RF Engineer (Coherent Receiver Architecture, EW/SIGINT/ELINT & Interferometric DF)  
**Target Under Test:** `corede` at `HEAD` (`00de9cf`, Phase 6 Milestone 2 — NiceGUI 5-Workspace Workbench, `--workspace-dir`, `Mixer.lo_mode="tuned_if"`, persistent `AGCState`/`agc_mitigated`, Pulsed-ELINT UI, CLI `eval`/`compare`/`replay`/`report`)  
**Stress Brief ("Valkyrie-16X"):** `30 MHz – 18.0 GHz` (`600:1` / `9.23` octaves), `500 MHz` / `1.0 GHz` RTBW, `2 kHz` RBW, `10 dB` SNR, `50 ns` Pulsed-ELINT, `-10 dBm` co-site blocker, `16 Ant / 8 Ch` time-multiplexed (Low-Band) & `8 Ant / 8 Ch` simultaneous (High-Band), `-40 °C / +25 °C / +85 °C`  
**Artifact Bundle:** [valkyrie-16x-artifacts/](valkyrie-16x-artifacts/)

---

## 1. Executive Summary & Three-Question Verdict

To push `corede` beyond comfortable 2-channel narrowband or `fixed_lo` benchmarks, I designed **"Valkyrie-16X"**, an expeditionary/airborne coherent SIGINT, Pulsed-ELINT, DF, and TDOA receiver spanning `30 MHz – 18.0 GHz` with `500 MHz – 1.0 GHz` instantaneous RTBW and `8–16` antenna/channel arrays. I exercised the live NiceGUI workbench (`--workspace-dir`), the full CLI (`eval --verbose`, `compare`, `replay --strict`, `report --include-audits`), isolated portability replay, and an independent first-principles verification script ([verify_valkyrie_16x.py](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/verify_valkyrie_16x.py)).

| Evaluation Question | Verdict | Summary |
| :--- | :--- | :--- |
| **1. Does `corede` let me work rather than get in my way?** | **Mixed — strong RF-as-Code & CLI workflow, but blocked by 3 high-severity UI/report regressions** | The new `--workspace-dir` atomic save (`Save (Ctrl+S)` + `Workspace Files`), 4-step Wizard (with Pulsed-ELINT & `tuned_if` starters), 5-workspace layout, **Guided 1D Sweep** infeasible-knee banner, **Common scenario** compare, and `corede` CLI (`eval`/`compare`/`replay`) are genuinely productive. However, live browser testing uncovered **3 major blockers**: (1) the right-side **Stage Drawer renders completely empty** (`div#ng-5` has 0 DOM children) on every stage card click because `drawer_content()` is never mounted inside `with drawer:` in [app.py](file:///home/miba/Projects/corede/src/corede/ui/app.py#L432-L434); (2) opening **RF Integrity Audits** (23.03 s) or **Sign-Off & Export** (13.16 s) on a 61-point `tuned_if` Dual-Superhet (`Valkyrie-HB-DualSuperhet-Rev2`) blocks the NiceGUI asyncio loop synchronously and triggers a WebSocket disconnect (`"Connection lost. Trying to reconnect..."`); and (3) `corede report` crashes on multi-corner Pulsed-ELINT designs (`Precomputed shared_record.cascade is stale: Pulsed-ELINT parameters mismatch`) because `evaluation.py` omits `pulse_width_s`/`pd`/`pfa`/`n_pulses` in `build_evaluation_identity` when `len(temp_corners_c) > 1`. |
| **2. Is `corede` genuinely valuable and helpful?** | **Yes — exceptional RF physics & honest evidence propagation** | `corede` caught real physical bottlenecks immediately: (a) ITU-R P.372 residential `T_ant` contributing `95.5%` of `T_sys` at `90.5 MHz` (`-99.18 dBm` MDS); (b) `50 ns` Pulsed-ELINT + `1 GHz` RTBW squeezing `same_state` `-10 dBm` ADC clipping headroom (`-0.11 dB` vs `+39.18 dB` in `agc_mitigated`); (c) `16 Ant / 8 Ch` time-multiplexed DF with `1500 Hz` Doppler exploding to `1928.4°` AOA error (`dt_mux = 1.01 ms`); (d) our own `17 ps` RF delay spread (`-5 ps` to `+12 ps`) exceeding the `2.5°` limit (`3.06°` at `1 GHz` RTBW); and (e) `lna_wb_2_18g.s2p` + `bpf_if1_6g.s2p` + `lna_if_driver.s2p` exposing a `12.09 dB` NF/MDS degradation when upgrading `Rev2` from parametric ideals to real `.s2p`/`.csv` hardware data. |
| **3. Do I have confidence in the final designs?** | **High confidence in the physics & partitioned architecture; clear hardware closure actions identified** | `tuned_if` matches spot-parked `fixed_lo` with signal-locked `SwitchedBank` to `0.00e+00` across `2.5–17.5 GHz` (`G_T`, `NF_IEEE`, `MDS`, `ELINT_MDS`, `SFDR3`, `image1_nf_contrib_pct`), and `RF_DELAY_PHASE` / multi-corner `CLOCK_SKEW_PHASE` match first principles to `0.00e+00°`. **Band 1 (`30–2500 MHz`)** selects **`Valkyrie-LB-DirectRF`** (must use `8 Ant / 8 Ch` simultaneous instead of `16 Ant / 8 Ch` time-mux for Doppler resilience, plus `agc_mitigated` gain state). **Band 2 (`2–18 GHz`)** selects **`Valkyrie-HB-DualSuperhet-Rev2-AGC`** for its `1.89°` ADC clock skew (`-2.27°` better than Single-Superhet) and `+39.18 dB` `agc_mitigated` headroom, with a clear hardware mandate to replace `lna_wb_2_18g.s2p` (`~13 dB` gain) with a `≥ 20 dB`, `≤ 1.5 dB` NF front-end LNA and tighten RF channel skew from `17 ps` to `≤ 13.8 ps`. |

---

## 2. Mission Brief ("Valkyrie-16X") & Full-Span Probe (`30 MHz – 18 GHz`)

### Self-Imposed High-Stress Specifications

| Parameter | Target Specification | Stress Imposed on `corede` |
| :--- | :--- | :--- |
| **Frequency Coverage** | `30 MHz – 18.0 GHz` (`600:1` / `9.23` octaves) | Spans HF/VHF external-noise dominance (`< 300 MHz`), Direct-RF (`< 6 GHz`), and Ku-band (`6–18 GHz`). |
| **Instantaneous RTBW** | `500 MHz` (Low/Mid-Band) / `1.0 GHz` (High-Band) | Extreme `±RTBW/2` RF-delay phase-slope budgets (`±250 MHz` / `±500 MHz`) and wide integrated ADC noise. |
| **Sensitivity Modes** | **COMINT:** `MDS ≤ -122 / -124 dBm` (`2 kHz` RBW, `10 dB` SNR)<br>**Pulsed-ELINT:** `τ_p = 50 ns` (`B_det ≈ 20 MHz`), `Pd=0.9`, `Pfa=1e-6`, `ELINT_MDS ≤ -82 dBm` | Tests newly exposed Pulsed-ELINT UI/metrics/comparison and ITU-R P.372 `T_ant` dominance. |
| **Linearity & Blocker** | `SFDR3 ≥ 78 dB`; `-10 dBm` co-site blocker; `ADC Headroom ≥ +6.0 dB` with complex [adc_load_rc.s1p](file:///home/miba/Projects/corede/tests/fixtures/adc_load_rc.s1p) | Forces `same_state` vs. `agc_mitigated` gain-state trade across `high_gain`, `mid_atten`, `blocker_survival`. |
| **Array & Coherence** | **LB:** `16 Ant / 8 Ch` (`time_multiplexed`, `1500 Hz` Doppler) vs `8 Ant / 8 Ch`<br>**HB:** `8 Ant / 8 Ch` (`simultaneous`, `0.35 m` baseline)<br>`RF_DELAY_PHASE ≤ 2.5°`, `2.0 ps` clock skew (`0.025 ps/°C`), `TDOA sync = 15 ns` | Pushes past 2-element/2-channel guided scope (`GUIDED_ARRAY_OUT_OF_SCOPE`), exercises 8-way `LOTree`, `CalTree`, and multi-channel SVG scaling. |
| **Corners & Sign-Off** | `-40 °C / +25 °C / +85 °C` (`All Corners`), `gain_tempco`/`nf_tempco`, `N=1000` MC, 8-ch `SupplyRail` rollup | Tests unified `T_casc == T_hr == T_coh` corner propagation across UI, CLI, and reports. |

### Full-Span Probe (`Valkyrie-16X-FullSpan`, `Eval ID: 232378d52581`)
Entering the unpartitioned `30–18000 MHz` brief into **New Design** ([02-wizard-fullspan-step2.png](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/02-wizard-fullspan-step2.png), [03-fullspan-eval.png](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/03-fullspan-eval.png)):
- **Wizard Step 2 Diagnostics:** `corede` offered **Single-Superheterodyne (Swept-LO Tuned IF)** (`IF = 1500 MHz`, `1` Nyquist collision at `fs = 1.5 GSPS`) and **Dual-Superheterodyne (Swept-LO IF1 -> Clean IF2)** (`IF1 = 6.00 GHz`, `LO2 = 5.65 GHz`, `1` Nyquist collision at `fs = 1.2 GSPS`), and explicitly emitted both band-partitioning hints (`< 300 MHz` ITU-R P.372 external-noise regime and `> 6 GHz` Direct-RF boundary).
- **Wizard Step 3 (`16 Ant / 8 Ch`):** Accepted `16 Ant / 8 Ch` cleanly without clamping (minor UI glitch: Step 3 subtitle still statically said `"2 antenna elements and 2 simultaneous channels"`).
- **Evaluation Findings:** At `90.5 MHz`, `External Antenna T_ant` accounted for **`95.5%` of `T_sys`** (`MDS = -99.18 dBm` worst at `30 MHz`, `ELINT_MDS = -56.07 dBm`, `ADC Headroom = +1.98 dB`), plus `NYQUIST_DEAD_ZONE_COLLISION`, `REACTIVE_MIXER_IMAGE_TERMINATION` (`|Γ_out,im| = 0.862`), `TIME_MUX_DF_ACTIVE`, and `GUIDED_ARRAY_OUT_OF_SCOPE`. Clicking **Save (Ctrl+S)** wrote [Valkyrie-16X-FullSpan.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-16X-FullSpan.corede.json) atomically to `--workspace-dir`.

---

## 3. Band 1 Coherent Trade (`30 MHz – 2.5 GHz`, `500 MHz` RTBW, `16 Ant / 8 Ch`)

Using [build_valkyrie_16x.py](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/build_valkyrie_16x.py), I built and evaluated two Band 1 candidates across `All Corners (-40 / +25 / +85 °C)` with complex [adc_load_rc.s1p](file:///home/miba/Projects/corede/tests/fixtures/adc_load_rc.s1p), `SupplyRail`s, and `16 Ant / 8 Ch` time-multiplexed coherence:

| Metric | Plane / Reduction | `Valkyrie-LB-DirectRF` (A, `7916d2db8c26`) | `Valkyrie-LB-TunedIF-Superhet` (B, `c3e93a1cbf0d`) | Delta (`B − A`) | Engineering Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`G_T`** | `antenna_to_load` (min) | **`17.70 dB`** | `14.17 dB` | **`-3.53 dB`** | `supported` |
| **`NF_IEEE`** | `antenna_to_load_290K` (max) | **`4.51 dB`** | `10.16 dB` | **`+5.65 dB`** | `provisional` |
| **`MDS`** | `antenna_available` (max) | `-99.19 dBm` | `-99.18 dBm` | **`+0.01 dB`** | Masked at `30 MHz` by ITU-R P.372 `T_ant` |
| **`SFDR3`** | `antenna_available` (min) | **`84.28 dB`** | `79.06 dB` | **`-5.22 dB`** | `PROVISIONAL_EXTRAPOLATED` (`+6.28` vs `+1.06 dB` margin) |
| **`ADC_CLIPPING_HEADROOM`** | `adc_die_pins` | `-1.29 dB` | **`+4.14 dB`** | **`+5.42 dB`** | Both fail `+6 dB` in `same_state` at `-10 dBm` blocker |
| **`CLOCK_SKEW_PHASE`** | `adc_input` (max, `-40 °C`) | `4.72°` | **`1.89°`** | **`-2.83°`** | `assumption_qualified` |
| **`RF_DELAY_PHASE`** | `rf_coax_rtbw_half` (max) | `1.53°` | `1.53°` | **`0.00°`** | `PASS` (`+0.97°` margin) |

- **Coherence & Array Stress (`16 Ant / 8 Ch` Time-Mux):** In Workspace 4, `Valkyrie-LB-DirectRF` reported **`Max Total RMS AOA = 1928.438°`** (`Calibrated RX Floor = 1927.711°`, `TDOA RMS = 36.46 ns`). `corede` exposed a real physical showstopper: with `dwell_time_s = 1 ms`, `mux_switch_time_s = 10 µs`, and `target_doppler_hz = 1500 Hz`, inter-dwell Doppler phase rotation is `360 × 1500 × 1.01 ms = 545.4°`, which scales at `30 MHz` (`d/λ = 0.045`) into `> 1900°` AOA error. **Hardware conclusion:** Band 1 DF requires `8 Ant / 8 Ch` simultaneous (or `≤ 100 µs` dwell) plus `agc_mitigated` mode for `-10 dBm` blocker survival.
- **Decision (`select_a`):** Carry forward `Valkyrie-LB-DirectRF` ([Valkyrie-LB-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-LB-Trade.comparison.json)) for its `+5.65 dB` NF and `+5.22 dB` SFDR3 advantage and lower SWaP.

---

## 4. Band 2 Extreme Microwave Trade (`2.0 – 18.0 GHz`, `1.0 GHz` RTBW, `50 ns` Pulsed-ELINT, `8 Ant / 8 Ch`)

### Architecture Trade & Evidence Upgrade (`tuned_if` Single vs. Dual-Superhet)
Comparison screenshot: [07-compare-hb-common.png](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/07-compare-hb-common.png) | Replayed artifact: [Valkyrie-HB-SingleSuperhet-TunedIF_vs_Valkyrie-HB-DualSuperhet-Rev2_common_scenario.comparison.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-HB-SingleSuperhet-TunedIF_vs_Valkyrie-HB-DualSuperhet-Rev2_common_scenario.comparison.json)

| Metric | `Valkyrie-HB-SingleSuperhet-TunedIF` (`e46ee7ed19e7`) | `Valkyrie-HB-DualSuperhet-TunedIF` (`dff2ca50f158`) | `Valkyrie-HB-DualSuperhet-Rev2` (`68a1accb0ef9`) | Delta (`Rev2 − Single`) |
| :--- | :---: | :---: | :---: | :---: |
| **`G_T` (min)** | `14.46 dB` | `20.03 dB` | `7.53 dB` | **`-6.93 dB`** |
| **`NF_IEEE` (max)** | `8.04 dB` | **`6.64 dB`** | `20.12 dB` | **`+12.09 dB`** |
| **`MDS` (max)** | `-122.93 dBm` | **`-124.33 dBm`** | `-110.84 dBm` | **`+12.09 dB`** |
| **`ELINT_MDS` (`50 ns`, max)** | `-79.81 dBm` | **`-81.21 dBm`** | `-67.73 dBm` | **`+12.09 dB`** |
| **`SFDR3` (min)** | **`97.26 dB`** | `95.15 dB` | `91.60 dB` | **`-5.66 dB`** |
| **`ADC_CLIPPING_HEADROOM`** (`same_state`) | **`+4.59 dB`** | `-1.18 dB` | `-0.36 dB` (`-0.11 dB` on own grid) | **`-4.94 dB`** |
| **`CLOCK_SKEW_PHASE` (max)** | `4.16°` | **`1.89°`** | **`1.89°`** | **`-2.27°`** |
| **`RF_DELAY_PHASE` (max)** | `3.06°` | `3.06°` | `3.06°` | **`0.00°`** |

- **What `Rev2` Evidence Upgrade Exposed:** Upgrading `Valkyrie-HB-DualSuperhet-Rev2` with bundled measured/S-param parts ([lna_wb_2_18g.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/lna_wb_2_18g.s2p) + [lna_wb_2_18g_nf.csv](file:///home/miba/Projects/corede/src/corede/parts/evb/lna_wb_2_18g_nf.csv) + [bpf_if1_6g.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/bpf_if1_6g.s2p) + [lna_if_driver.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/lna_if_driver.s2p) + [adc_load_rc.s1p](file:///home/miba/Projects/corede/tests/fixtures/adc_load_rc.s1p)) dropped `G_T` by `12.5 dB` and raised `NF_IEEE` from `6.64 dB` to `20.12 dB` (`lna_wb_2_18g.s2p` has lower gain than the `17 dB` parametric placeholder, and `if1_bpf`/`if2_amp` `.s2p` files introduce passband roll-off across `6.0 ± 0.5 GHz` and `1.0 ± 0.5 GHz`). `corede` also flagged `ACTIVE_MISMATCH_NF_UNCERTAINTY` (`|Γ_S| = 0.311 > 0.05`) and `OOB_SPARAM_EXTRAPOLATED` on `adc1` (`[10 MHz, 2 GHz]` extrapolated to `2.5 GHz`).
- **Guided 1D Sweep Infeasible-Knee Diagnostic:** Sweeping `dsa1.attenuation_db` (`0..20 dB`, 21 pts) on `Rev2` in `same_state` mode produced:
  `0/21 feasible. Closest knee at dsa1.attenuation_db=0: MDS -10.28 dB, SFDR3 +15.47 dB, ADC_CLIPPING_HEADROOM -6.11 dB`
  The **Preview Closest Knee** button and **2D Pareto Sweep** (`0/15 feasible`) worked cleanly and proved that `same_state` cannot simultaneously close `MDS ≤ -124 dBm` and `+6 dB` headroom at `-10 dBm` blocker.
- **`same_state` vs. `agc_mitigated` Resolution (`Valkyrie-HB-DualSuperhet-Rev2-AGC`):** Enabling `blocker_eval_mode="agc_mitigated"` (`sensitivity_state="high_gain"`, `blocker_state="blocker_survival"` with `lna1` bypassed and `dsa1=24 dB`) raised `ADC_CLIPPING_HEADROOM` from **`-0.11 dB`** (`FAIL`) to **`+39.18 dB`** (`PASS`), while **As evaluated** comparison cleanly suppressed the cross-mode delta (`Blocker eval mode mismatch: 'same_state' vs 'agc_mitigated'.`).

---

## 5. Verification Matrix: Browser vs. CLI vs. Portability Replay vs. First Principles

All 6 designs and both comparison trades were verified across Browser, `uv run corede eval/compare/replay`, isolated `/tmp/valkyrie_portability_check/` replay, and [verify_valkyrie_16x.py](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/verify_valkyrie_16x.py):

| Check / Design | Browser Eval ID | CLI Eval ID | Isolated Replay | First-Principles / Physics Result |
| :--- | :---: | :---: | :---: | :--- |
| **`tuned_if` == spot `fixed_lo`** (`2.5–17.5 GHz`, 6 pts, 4 `SwitchedBank` branches) | — | — | — | **`0.00e+00`** max error (`G_T`, `NF_IEEE`, `MDS`, `ELINT_MDS`, `SFDR3`, `image1_nf_contrib_pct`) |
| **`Valkyrie-LB-DirectRF`** | `7916d2db8c26` | `7916d2db8c26` | `7916d2db8c26` | `RF_Delay = 1.53°` (`err=0.00e+00`), `Skew_err = 0.00e+00°` |
| **`Valkyrie-LB-TunedIF-Superhet`** | — | `c3e93a1cbf0d` | `c3e93a1cbf0d` | `RF_Delay = 1.53°` (`err=0.00e+00`), `Skew_err = 0.00e+00°` |
| **`Valkyrie-HB-SingleSuperhet-TunedIF`** | `e46ee7ed19e7` | `e46ee7ed19e7` | `e46ee7ed19e7` | `RF_Delay = 3.06°` (`err=0.00e+00`), `Skew_err = 0.00e+00°` |
| **`Valkyrie-HB-DualSuperhet-TunedIF`** | `dff2ca50f158` | `dff2ca50f158` | `dff2ca50f158` | `RF_Delay = 3.06°` (`err=0.00e+00`), `Skew_err = 0.00e+00°` |
| **`Valkyrie-HB-DualSuperhet-Rev2`** | `68a1accb0ef9` | `68a1accb0ef9` | `68a1accb0ef9` | `RF_Delay = 3.06°` (`err=0.00e+00`), `Skew_err = 0.00e+00°` |
| **`Valkyrie-HB-DualSuperhet-Rev2-AGC`** | `b55e14e02d` *(in cmp)* | `0d86c911e1e7` | `e9e781494db6` *(differs!)* | **DEFECT:** Non-deterministic `full_evaluation_id` across runs in `agc_mitigated` mode; metrics match |
| **Comparisons (`LB-Trade`, `HB-Trade`)** | Reconciled | Reconciled | `--strict` exit `0` (`Discrepancies=0`) | Fresh-session browser replay ([11-fresh-replay.png](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/11-fresh-replay.png)) preserved `DecisionNote` & `coverage_limitations` |
| **High-Ch Coherence & Audits** | — | — | — | Post-splitter `/2` divider `180.0°` hop ambiguity; unisolated `CalTree` `1.91°` bias; indep AGC `9.00°` phase error; `Spurs=60/87`; `LPI=-77.6 dBm` |
| **Strict Schema (`extra="forbid"`)** | — | — | — | `DecisionNote(coverage_limitation=...)` raised `ValidationError` as expected |

---

## 6. Critical Assessment: Confirmed Bugs, Friction & Recommendations

### 6.1 Confirmed Bugs & Defects (Reproduced at `HEAD` `00de9cf`)

| Severity | Defect & Exact Location | Observed Impact & Root Cause |
| :--- | :--- | :--- |
| **Critical** | **Right-Side Stage Drawer Renders Completely Empty (`0` DOM Children)**<br>[app.py](file:///home/miba/Projects/corede/src/corede/ui/app.py#L432-L434) & [tabs_design.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_design.py#L285-L286) | Clicking any stage card opens `<div id="ng-5" class="q-drawer__content ..."></div>` with **zero DOM children**. Root cause: `with drawer:` calls `drawer_content_ref["refresh"]()` (`drawer_content.refresh()`), but the `@ui.refreshable` function `drawer_content()` was never initially invoked inside `with drawer:` to mount its UI elements. This blocks all browser stage editing, `.s2p`/`.csv`/`.s1p` evidence uploads, and `SwitchedBank`/`Mixer`/`Balun` drawer controls. |
| **Critical** | **WebSocket Disconnect (`"Connection lost. Trying to reconnect..."`) on Workspaces 3 & 5 for 61-pt `tuned_if` Dual-Superhet**<br>[tabs_audits.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_audits.py#L309-L335) & [tabs_signoff.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_signoff.py#L42) | Opening **RF Integrity Audits** (3/3) or **Sign-Off & Export** (2/2) on `Valkyrie-HB-DualSuperhet-Rev2` reproducibly disconnects NiceGUI's Socket.IO client. Root cause: `ensure_domain(sl.slot_id, "spurs")` takes **`23.03 s`** and `ensure_domain(sl.slot_id, "signoff")` takes **`13.16 s`** **synchronously on the asyncio event loop** (unlike `tabs_design`, which uses `run.io_bound`), starving Socket.IO heartbeats. |
| **High** | **`corede report` Fails on Multi-Corner Pulsed-ELINT Designs**<br>[evaluation.py](file:///home/miba/Projects/corede/src/corede/engine/evaluation.py#L332-L340) vs. [report.py](file:///home/miba/Projects/corede/src/corede/render/report.py) | `uv run corede report --design Valkyrie-HB-DualSuperhet-Rev2.corede.json --include-audits` failed with `ValueError: Precomputed shared_record.cascade is stale: Pulsed-ELINT parameters mismatch (actual={} vs expected={'pulse_width_s': 5e-08, ...})`. Root cause: when `len(temp_corners_c) > 1`, `evaluation.py:332` calls `build_evaluation_identity(...)` without forwarding `pulse_width_s`, `pd`, `pfa`, and `n_pulses`. (`Valkyrie-LB-DirectRF_report.html`, which has no ELINT params, generated cleanly.) |
| **High** | **Non-Deterministic `full_evaluation_id` in `agc_mitigated` Mode**<br>[evaluation.py](file:///home/miba/Projects/corede/src/corede/engine/evaluation.py) | `Valkyrie-HB-DualSuperhet-Rev2-AGC` produced a different `full_evaluation_id` on every run (`fbc832c41e41`, `b55e14e02d`, `0d86c911e1e7`, `9084b2c44b2f`), whereas all 5 `same_state` designs were 100% deterministic. Likely caused by hashing materialized scratch file paths in `blocker_state_digest` / `sensitivity_state_digest`. |
| **Medium** | **Recurring Plotly Resize Error, Coherence Plot Placeholder & Minor UI Glitches**<br>[tabs_coherence.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_coherence.py#L145-L155), [wizard.py](file:///home/miba/Projects/corede/src/corede/ui/wizard.py), [tabs_audits.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_audits.py#L265-L277) | (1) Switching tabs logs `Uncaught (in promise) Error: Resize must be passed a displayed plot div element.`; (2) Coherence Phase Mechanisms plot stayed on placeholder `"Open Coherence & Array tab to view."` on `Rev2` and `LB-DirectRF`; (3) `Synthetic Demo EVB Overlay` first click jumped tabs to `RF Integrity Audits`; (4) `PLL f_loop (kHz)` spinbutton reverted `500 -> 100` on Enter, and PLL subplot x-axis label overlapped the lower title; (5) Scenario bar `tau_p (ns)` displayed `50.00000000000001`; (6) Corners badge omits `T_hr`. |

### 6.2 What Works Great & Should Be Preserved
1. **Physics & `tuned_if` Kernel:** `0.00e+00` parity between swept-LO `tuned_if` and spot-parked `fixed_lo` across 4 `SwitchedBank` branches, plus exact `RF_DELAY_PHASE` and multi-corner `CLOCK_SKEW_PHASE`.
2. **RF-as-Code `--workspace-dir` + CLI Parity:** `Workspace Files`, `Save (Ctrl+S)`, `corede eval --verbose`, `corede compare`, `corede replay --strict`, and isolated portability replay worked seamlessly.
3. **Infeasible-Knee Sweep & Cross-Mode Guards:** Clear constraint shortfall breakdown when `0/21` points close, and automatic suppression of `same_state` vs `agc_mitigated` headroom deltas.
4. **High-Channel SVG Scaling:** 8-channel and 16-antenna/8-channel `LOTree`/`CalTree`/`MUX` SVGs remained legible without label collisions.

### 6.3 Prioritized Recommendations
1. **P0 — Fix Stage Drawer Mounting (`app.py:432`):** Invoke `drawer_content()` inside `with drawer:` (or mount it inside `tabs_design` and pass the drawer) and add a Playwright/NiceGUI test asserting `len(drawer_children) > 0` after clicking a stage card.
2. **P0 — Move `ensure_domain` Audits/Sign-Off to `run.io_bound`:** Offload `spurs`, `agc`, `lpi`, `cosite`, `mc`, and `tornado` off the asyncio event loop with a loading spinner so heavy 61-point `tuned_if` designs never drop WebSockets.
3. **P0 — Fix Multi-Corner Pulsed-ELINT Identity & `agc_mitigated` Digest Determinism:** Pass `pulse_width_s`/`pd`/`pfa`/`n_pulses` to `build_evaluation_identity` in `evaluation.py:332`, and normalize materialized artifact paths before hashing `sensitivity_state_digest`/`blocker_state_digest`.
4. **P1 — Fix Remaining UI Polish:** Eliminate hidden-tab Plotly resize calls, fix `tabs_coherence.py` plot refresh, round `tau_p (ns)` display, and show `T_hr` in the Corners badge.

---

## 7. Artifact & Screenshot Index

- **Scripts:** [build_valkyrie_16x.py](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/build_valkyrie_16x.py) · [verify_valkyrie_16x.py](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/verify_valkyrie_16x.py)
- **Saved `.corede.json` Designs & CLI Exports:**
  - [Valkyrie-16X-FullSpan.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-16X-FullSpan.corede.json) · [cli_Valkyrie-16X-FullSpan.results.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/cli_Valkyrie-16X-FullSpan.results.json)
  - [Valkyrie-LB-DirectRF.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-LB-DirectRF.corede.json) · [cli_Valkyrie-LB-DirectRF.results.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/cli_Valkyrie-LB-DirectRF.results.json) · [Valkyrie-LB-DirectRF_report.html](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-LB-DirectRF_report.html)
  - [Valkyrie-LB-TunedIF-Superhet.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-LB-TunedIF-Superhet.corede.json) · [cli_Valkyrie-LB-TunedIF-Superhet.results.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/cli_Valkyrie-LB-TunedIF-Superhet.results.json)
  - [Valkyrie-HB-SingleSuperhet-TunedIF.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-HB-SingleSuperhet-TunedIF.corede.json) · [cli_Valkyrie-HB-SingleSuperhet-TunedIF.results.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/cli_Valkyrie-HB-SingleSuperhet-TunedIF.results.json)
  - [Valkyrie-HB-DualSuperhet-TunedIF.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-HB-DualSuperhet-TunedIF.corede.json) · [cli_Valkyrie-HB-DualSuperhet-TunedIF.results.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/cli_Valkyrie-HB-DualSuperhet-TunedIF.results.json)
  - [Valkyrie-HB-DualSuperhet-Rev2.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-HB-DualSuperhet-Rev2.corede.json) · [cli_Valkyrie-HB-DualSuperhet-Rev2.results.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/cli_Valkyrie-HB-DualSuperhet-Rev2.results.json)
  - [Valkyrie-HB-DualSuperhet-Rev2-AGC.corede.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-HB-DualSuperhet-Rev2-AGC.corede.json) · [cli_Valkyrie-HB-DualSuperhet-Rev2-AGC.results.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/cli_Valkyrie-HB-DualSuperhet-Rev2-AGC.results.json)
- **Comparisons:** [Valkyrie-LB-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-LB-Trade.comparison.json) · [Valkyrie-HB-Trade-CLI.comparison.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-HB-Trade-CLI.comparison.json) · [Valkyrie-HB-SingleSuperhet-TunedIF_vs_Valkyrie-HB-DualSuperhet-Rev2_common_scenario.comparison.json](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/Valkyrie-HB-SingleSuperhet-TunedIF_vs_Valkyrie-HB-DualSuperhet-Rev2_common_scenario.comparison.json)
- **Host-Verified Screenshots:** [03-fullspan-eval.png](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/03-fullspan-eval.png) · [07-compare-hb-common.png](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/07-compare-hb-common.png) · [11-fresh-replay.png](file:///home/miba/Projects/corede/docs/reviews/valkyrie-16x-artifacts/11-fresh-replay.png)
