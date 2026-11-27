# "HYPERION-32" Extreme-Wideband 16/32-Element Coherent Receiver — Principal RF Engineer User Review of `corede`

**Date:** 2026-11-26  
**Reviewer Role:** Principal RF Engineer (Coherent Receiver Architecture, EW/SIGINT/ELINT & Interferometric DF)  
**Target Under Test:** `corede` at `HEAD` (`78ba686` — post-Valkyrie-16X remediations)  
**Stress Brief ("HYPERION-32"):** `2 MHz – 26.5 GHz` (`13,250:1` / `13.7` octaves), `100 MHz / 1.2 GHz / 2.0 GHz` RTBW, `200 Hz` RBW, `10 dB` SNR, `20 ns` Pulsed-ELINT (`50 MHz` matched-filter BW), `16 Ant / 16 Ch` simultaneous & `32 Ant / 16 Ch` / `16 Ant / 4 Ch` time-multiplexed arrays, `200 W (+53 dBm)` co-site EW (`-30 dB` coupling), `≥ 1.0 THz/s` scan rate, `-40 °C / +25 °C / +85 °C`  
**Artifact Bundle:** [hyperion-32-artifacts/](hyperion-32-artifacts/)

---

## 1. Executive Summary & Three-Question Verdict

To push `corede` beyond sub-6 GHz or 2–18 GHz designs, I defined **"HYPERION-32"**, a shipboard/airborne multi-mission coherent SIGINT, ultra-short Pulsed-ELINT, DF, and TDOA receiver spanning **`2 MHz – 26.5 GHz`** with up to **`2.0 GHz` instantaneous RTBW** and **`16–32` antenna elements**. I exercised the top-down budgeter, COTS `import-s2p`, live NiceGUI 5-workspace workbench (`--workspace-dir`, Journeys A–F), full CLI (`eval`, `compare`, `report --include-audits`, `replay --strict`), isolated portability replay, and an independent first-principles verification script ([verify_hyperion_32.py](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/verify_hyperion_32.py)).

| Evaluation Question | Verdict | Summary |
| :--- | :--- | :--- |
| **1. Does `corede` let me work rather than get in my way?** | **Mostly yes for RF-as-Code & core UI; blocked by 2 concrete tool bugs + several UX rough edges** | All 3 major `78ba686` regressions are confirmed fixed: the **Stage Drawer** now mounts cleanly with 20 editable fields, **Workspace 3 & 5** async evaluations complete without WebSocket disconnects, and **`corede report --include-audits`** succeeds on multi-corner Pulsed-ELINT designs. However, live testing uncovered **2 functional bugs**: (1) `uv run corede import-s2p` crashes immediately with a **circular `ImportError`** between `corede.tools.import_s2p` and `corede.engine.stage_evidence`; and (2) clicking **Level Gain (Preview)** in Workspace 2 fails with **`TypeError: level_chain_gain() got an unexpected keyword argument 'target_gain_db'`** ([tabs_optimize.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_optimize.py)). |
| **2. Is `corede` genuinely valuable and helpful?** | **Yes — exceptional physical honesty across extreme regimes** | `corede` immediately exposed real physical limits that a spreadsheet would miss: (a) ITU-R P.372 `urban` `T_ant = 2.044 × 10⁹ K` at `2 MHz` (`-72.48 dBm` MDS), proving shelter vs mast-head LNA placement gives `0.00 dB` MDS delta at HF despite `-7.21 dB` IEEE NF improvement; (b) `25 m` shipboard coax reaching `58.83 dB` loss at `26.5 GHz`; (c) `same_state` `-5 dBm` blocker clipping the Band C Dual-Superhet ADC (`-14.49 dB`) vs `agc_mitigated` (`+4.97 dB`); (d) `16 Ant / 4 Ch` & `32 Ant / 16 Ch` time-mux Doppler (`1500 Hz`, `dt_mux = 1.01 ms`) exploding AOA error to `36.14°` with `DF_AMBIGUITY_JUMP_RISK`; (e) `200 W` co-site CW (`+23 dBm` at RX) tripping `CW_THERMAL_BURNOUT` and `105.75 dB` reciprocal-mixing desense; and (f) partial-noise `.s2p` (`6–18 GHz` noise, `6–26.5 GHz` S-params) keeping `G_T` `assumption_qualified` while flagging `NF_IEEE` `provisional`. |
| **3. Do I have confidence in the final designs?** | **High confidence in the physics, parity, and partitioned architecture; clear closure actions identified** | Independent first-principles checks match `corede` to **`0.00 dB`** on `2 MHz` ITU-R P.372 MDS, **`0.00 dB`** on die-pin ADC headroom under complex `.s1p` load, **`0.00°`** on `2.0 GHz` RTBW `RF_DELAY_PHASE`, **`0.00 dB`** on 16-way `LOTree` drive, and **`0.00 dB` / `0` discrepancies** across Python, CLI, and isolated `--strict` replay. **Band A (`2–500 MHz`)** selects `Hyperion-BandA-MastHead`; **Band B (`0.5–6.0 GHz`)** selects `Hyperion-BandB-LSC-DirectRF` (needs `dsa1` tuned for `+6 dB` headroom); **Band C (`6.0–26.5 GHz`)** selects `Hyperion-BandC-KuK-DualSuperhet-Rev2-HW` (`2.22°` ADC clock skew, `+9.45 dB` headroom), with clear hardware closures on front-end NF/gain (`-4.90 dB` MDS gap), LPI shielding (`-55.12 dBm` vs `-95 dBm`), and `VDD_5V_RF` regulator sizing. |

---

## 2. Mission Brief & Full-Span Probe (`2 MHz – 26.5 GHz`)

### Self-Imposed High-Stress Specifications

| Parameter | Target Specification | Stress Imposed on `corede` |
| :--- | :--- | :--- |
| **Frequency Coverage** | `2 MHz – 26.5 GHz` (`13,250:1` / `13.7` octaves) | Spans HF `urban` ITU-R P.372 `T_ant` (`> 10⁹ K`), Sub-6 Direct-RF, and K-band beyond bundled `18 GHz` `.s2p` files. |
| **Instantaneous RTBW** | `100 MHz` (Band A) / `1.2 GHz` (Band B) / `2.0 GHz` (Band C) | Extreme `±1.0 GHz` RF-delay phase slope (`RF_DELAY_PHASE ≤ 2.0°`) and `8–9 GHz` ADC noise integration bandwidth. |
| **Sensitivity Modes** | **COMINT:** `MDS ≤ -135 dBm` (`200 Hz` RBW, `10 dB` SNR); `≤ 2.0 µV/m` (Band A)<br>**Pulsed-ELINT:** `τ_p = 20 ns` (`B_det = 50 MHz`), `Pd = 0.9`, `Pfa = 1e-6`, `ELINT_MDS ≤ -78 dBm` | Ultra-narrow RBW + ultra-short `20 ns` pulse dual budgeting across 3 temperature corners. |
| **Linearity & ADC** | `SFDR3 ≥ 82 dB`, `-5 dBm` operational blocker, `ADC Headroom ≥ +6.0 dB` with [adc_load_rc.s1p](file:///home/miba/Projects/corede/tests/fixtures/adc_load_rc.s1p), `n_interleave = 4`, dither | Forces `agc_mitigated` gain states, interleaving skew/offset spurs, and die-pin complex-load clipping. |
| **Array & Coherence** | `16 Ant / 16 Ch` simultaneous vs `16 Ant / 4 Ch` & `32 Ant / 16 Ch` time-mux; `1.5 ps` skew (`0.02 ps/°C`), `10 ns` TDOA sync | Tests `max=16` UI widget cap, 16-way `LOTree` (`13.54 dB` split loss), `CalTree` directivity bias, and 16-ch SVG scaling. |
| **Co-Site EW & Scan** | `200 W (+53 dBm)` co-site TX @ `-30 dB` coupling (`+23 dBm` at RX); `≥ 1.0 THz/s` scan rate | Tests PIN limiter clamping, switch hot-switching, C2 blanking/notch, and coupled `ParametricPLL` `f_loop` trade. |

### Full-Span Probe Results (Wizard + Top-Down Budget)
- **Live Wizard (`HYPERION-32-FullSpan`, `Eval b207308f74d7`):** Entering `2–26500 MHz` (`2000 MHz` RTBW, `200 Hz` RBW, `20 ns` Pulsed-ELINT, `16 Ant / 16 Ch`) automatically activated `Auto ITU-R P.372`, omitted Direct-RF above `6 GHz`, offered **Single-Superhet** (`3` Nyquist collisions) and **Dual-Superhet** (`2` Nyquist collisions), and emitted both band-partitioning hints (`< 300 MHz` external-noise regime and `> 6 GHz` Direct-RF boundary). Saving via `Ctrl+S` wrote [HYPERION-32-FullSpan.corede.json](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/workspace/HYPERION-32-FullSpan.corede.json) atomically.
- **Top-Down `compute_budget` & `check_masthead_feasibility` ([hyperion_32_summary.json](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/hyperion_32_summary.json)):**
  - **Band A (`2–500 MHz`):** `external_noise_limited = True`, `T_ant = 492 K – 2.044 × 10⁹ K`, `EXTERNAL_NOISE_EXCEEDS_MDS` & `GAIN_WINDOW_INVERTED_AGC_REQUIRED` (`18.03 dB` AGC DR).
  - **Band B (`0.5–6.0 GHz`):** `G_min = [29.08, 38.85] dB > G_max = [11.06, 11.07] dB` (`27.78 dB` AGC DR required), `1` Nyquist collision at `5.12 GHz`.
  - **Band C (`6.0–26.5 GHz`):** `4` Direct-RF Nyquist collisions (`10.24, 15.36, 20.48, 25.60 GHz`), `25 m` mast coax reaches **`58.83 dB`** feed loss (`MASTHEAD_LNA_REQUIRED`).

---

## 3. Band-by-Band Design & Trade Results

All 8 partitioned designs were evaluated across `All Corners (-40 / +25 / +85 °C)` in `agc_mitigated` mode (`high_gain` sensitivity / `blocker_survival` blocker) and verified via `corede eval --design` ([cli/](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/cli/)).

### Band A (`2 – 500 MHz`, `100 MHz` RTBW, `16 Ant / 16 Ch`, `urban` `T_ant`)
| Metric | `Hyperion-BandA-HF-UHF-DirectRF` (`69b5b4bc7c96`) | `Hyperion-BandA-MastHead` (`3b0445250bcb`) | Delta (`B − A`) |
| :--- | :---: | :---: | :---: |
| **`G_T` (min)** | `20.38 dB` | `20.81 dB` | `+0.43 dB` |
| **`NF_IEEE` (max)** | `10.89 dB` | **`3.68 dB`** | **`-7.21 dB`** |
| **`MDS` (max @ 2 MHz)** | `-72.48 dBm` | `-72.48 dBm` | `0.00 dB` (masked by `T_ant = 2.04×10⁹ K`) |
| **`SFDR3` (min)** | `65.16 dB` | `65.17 dB` | `+0.02 dB` |
| **`ADC_CLIPPING_HEADROOM`** | `+10.05 dB` | `+9.70 dB` | `-0.35 dB` |
| **`CLOCK_SKEW_PHASE` / `RF_DELAY_PHASE`** | `0.50°` / `0.36°` | `0.50°` / `0.36°` | `0.00°` / `0.00°` |
- **Decision (`select_b`):** [BandA-Trade-CLI.comparison.json](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/cli/BandA-Trade-CLI.comparison.json) — Mast-head LNA recovers `7.21 dB` NF at UHF (`500 MHz`) while HF (`2 MHz`) is physics-limited by `urban` `T_ant`.

### Band B (`0.5 – 6.0 GHz`, `1.2 GHz` RTBW, `20 ns` Pulsed-ELINT, `16 Ant / 16 Ch`)
| Metric | `Hyperion-BandB-LSC-DirectRF` (`d1c9adf2b45c`) | `Hyperion-BandB-LSC-Superhet` (`491407272cf4`) | Delta (`B − A`) |
| :--- | :---: | :---: | :---: |
| **`G_T` (min)** | **`29.72 dB`** | `26.39 dB` | `-3.33 dB` |
| **`NF_IEEE` (max)** | **`7.31 dB`** | `8.16 dB` | **`+0.85 dB`** |
| **`MDS` (max)** | **`-133.65 dBm`** | `-132.80 dBm` | `+0.85 dB` |
| **`ELINT_MDS` (max)** | **`-76.56 dBm`** | `-75.71 dBm` | `+0.85 dB` |
| **`SFDR3` (min)** | **`106.64 dB`** | `103.79 dB` | `-2.85 dB` |
| **`ADC_CLIPPING_HEADROOM`** | `+0.43 dB` | **`+3.94 dB`** | `+3.51 dB` |
| **`CLOCK_SKEW_PHASE` (max)** | `6.05°` | **`3.23°`** | `-2.82°` |
- **Decision (`select_a`):** [BandB-Trade-CLI.comparison.json](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/cli/BandB-Trade-CLI.comparison.json) — Direct-RF wins on NF/MDS (`+0.85 dB`) and SFDR3 (`+2.85 dB`), avoiding mixer spurs; requires `dsa1` blocker-state increase for `≥ +6 dB` headroom.

### Band C (`6.0 – 26.5 GHz`, `2.0 GHz` RTBW, `20 ns` Pulsed-ELINT, `16 Ant / 16 Ch`)
| Metric | `SingleSuperhet` (`cc8525d789ba`) | `DualSuperhet` (`c398e7127b56`) | `DualSuperhet-Rev2-HW` (`d77717720af8`) |
| :--- | :---: | :---: | :---: |
| **`G_T` (min)** | `21.52 dB` | `25.55 dB` | `20.16 dB` |
| **`NF_IEEE` (max)** | `10.00 dB` | `10.13 dB` | `10.87 dB` (`provisional`, partial `.s2p`) |
| **`MDS` (max)** | `-130.96 dBm` | `-130.83 dBm` | `-130.10 dBm` (`FAIL` vs `-135 dBm`) |
| **`ELINT_MDS` (max)** | `-73.87 dBm` | `-73.74 dBm` | `-73.00 dBm` (`FAIL` vs `-78 dBm`) |
| **`SFDR3` (min)** | `101.15 dB` | `100.07 dB` | `99.46 dB` (`PROVISIONAL_EXTRAPOLATED`) |
| **`ADC_CLIPPING_HEADROOM`** | `+9.20 dB` | `+4.97 dB` | **`+9.45 dB`** |
| **`CLOCK_SKEW_PHASE` (max)** | `4.03°` | **`2.22°`** | **`2.22°`** (`-1.81°` vs Single) |
| **`RF_DELAY_PHASE` (max)** | `1.62°` | `1.62°` | `1.62°` (`PASS` vs `2.0°`) |
- **Decision (`select_b`):** [BandC-Trade-CLI.comparison.json](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/cli/BandC-Trade-CLI.comparison.json) — Dual-Superhet cuts ADC clock-skew phase nearly in half (`2.22°` vs `4.03°`) and enables clean `2.2 GHz` IF2 digitization.

---

## 4. Extreme Stress Findings

- **200 W (`+53 dBm`) Co-Site EW & Coupled PLL Scan Rate:** Under `+23 dBm` incident co-site power (`-30 dB` coupling), `evaluate_cosite` flagged `survivable = False`, `CW_THERMAL_BURNOUT`, `LIMITER_CLAMPING_ACTIVE`, `TX_EMITTED_HARMONIC_INBAND`, `POI loss = 59.5%`, and `105.75 dB` reciprocal-mixing desense (improved only `0.80 dB` by `38 dB` notch + C2 blanking because the wideband `2.2–2.5 GHz` barrage and `-110 dBm/Hz` TX noise floor still enter the passband). `sweep_pll_loop_bw` found `0/15` feasible points for `≥ 1.0 THz/s` at `max_recip_nf_deg_db = 1.0 dB` (`scan_rate = 0.266 THz/s` due to `1 ms` dwell floor).
- **16-Way `LOTree` & `CalTree`:** Unbuffered 16-way split (`13.54 dB` loss) triggered `16` `LO_UNDERDRIVE` warnings (`-7.54 dBm` delivered vs `+13 dBm` nominal); adding per-branch `LOBuffer`s restored `+14.46 dBm` and `174.0 dB` `RF->LO->RF` isolation. A post-splitter `/2` `Divider` triggered `180.0°` hop ambiguity (`LO_DIVIDER_HOP_AMBIGUITY`), whereas pre-splitter `/2` gave `0.0°`. Leaving `antenna_isolated_during_cal=False` raised `CAL_COUPLER_DIRECTIVITY_BIAS` from `0.60°` to `2.56°`.
- **16/16 vs 16/4 vs 32/16 Coherence & TDOA:** `16 Ant / 16 Ch` simultaneous achieved `2.68°` max RMS AOA and `10.05 ns` TDOA (`3.01 m` range-diff error). Switching to `16 Ant / 4 Ch` or `32 Ant / 16 Ch` time-mux with `1500 Hz` Doppler produced `545.4°` inter-dwell Doppler phase and **`36.14°`** RMS AOA (`DF_AMBIGUITY_JUMP_RISK`).
- **Spurs, AGC & LPI:** Band B had `43` in-band spurs (`76.0 dB` fixed-spur SFDR); Band C Dual-Superhet had `248` (`1319 / 2420` in UI adaptive grid, `70.0 dB` fixed-spur SFDR, `PLL_IBS_COLLISION`, `REACTIVE_MIXER_IF_TERMINATION`). `dwell_frozen` AGC clipped at `-14.37 dB` margin; LPI failed at `-55.12 dBm` (`mix1_LO@22.25G` in `lna_bypass_worst_case`).
- **Monte Carlo, Tornado & 16-Ch Power Tree:** `N=1000` `worst_case_revA` MC on Band C Rev2-HW gave `NF_IEEE p95 = 13.76 dB`, `MDS p95 = -127.20 dBm` (`0.0%` yield vs `-135 dBm`), `SFDR3 p05 = 99.36 dB` (`100.0%` yield). OAT Tornado ranked `lim1.insertion_loss_db` #1. `compute_supply_rail_rollup(..., channel_multiplier=16)` summed **`75.11 W`** total input power and flagged `VDD_5V_RF`, `AVDD_1V8`, and `DVDD_1V0` overcurrent when exceeding per-rail limits.
- **Evidence & Isolated Portability Replay:** Missing-IIP3 controls on `lna1` and `mix1` both forced `SFDR3` to `incomplete` (`MISSING_IIP3`); partial-noise `.s2p` (`lna_kband_partial_noise.s2p`) kept `G_T` `assumption_qualified` while flagging `NF_IEEE` `provisional` (`EXTRAPOLATED`); `deembed_2x_thru_audited` passed (`4.16e-17` asymmetry). Isolated replay in `/tmp/hyperion32_isolated_replay/` (zero external `.s2p`/`.s1p`/`.csv` files) returned `Reconciled=True | SolverMatch=True | Discrepancies=0` and identical `Eval ID: d77717720af8`.

---

## 5. First-Principles Verification & Cross-Entry-Point Parity

Independent equations in [verify_hyperion_32.py](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/verify_hyperion_32.py) ([verify_hyperion_32_results.json](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/verify_hyperion_32_results.json)):

| Check | `corede` Value | First-Principles Value | Abs. Discrepancy | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Band A `2 MHz` Urban `T_ant` MDS** | `-72.4835 dBm` | `-72.4835 dBm` | **`0.00e+00 dB`** | `T_ant = 2.044×10⁹ K` |
| **Band B `20 ns` ELINT − COMINT Offset** | `57.0939 dB` | `57.1158 dB` | `2.19e-02 dB` | Albersheim `ln(0.62/Pfa)` vs `corede` constant |
| **Band B Die-Pin ADC Headroom (`.s1p` + 1:2 Balun)** | `+0.4279 dB` | `+0.4279 dB` | **`0.00e+00 dB`** | Verified from `v_fs_die_pk_v / v_pk_hard_v` |
| **Band C `RF_DELAY_PHASE` (`2.0 GHz` RTBW, `4.5 ps`)** | `1.6200°` | `1.6200°` | **`0.00e+00°`** | `360 × 1.0 GHz × 4.5 ps` |
| **Band C `CLOCK_SKEW_PHASE` (`2.2 GHz` IF2, `-40/+25/+85 °C`)** | `2.2176°` | `2.1384°` | `7.92e-02°` | `corede` uses `|skew_0| + |tempco*ΔT|` (`2.80 ps` at `-40 °C`) |
| **16-Way `LOTree` Delivered Power** | `+14.4588 dBm` | `+14.4588 dBm` | **`0.00e+00 dBm`** | `10 + (-10) + 14 - 13.5412 + 14` |
| **Python vs CLI `eval` vs Isolated `replay --strict`** | `d77717720af8` | `d77717720af8` | **`0.00e+00 dB`** | `eval_id_match=True`, `Discrepancies=0` |

---

## 6. Workflow, UX Review & Defect Register

### Verified `78ba686` Remediations (Confirmed Working)
- **Stage Drawer:** Clicking `lna1` opens `Edit Stage: lna1` with all 20 controls and evidence attachment buttons.
- **Async Audits & Sign-Off Stability:** Workspace 3 (`Spurs`, `AGC`, `LPI`, `Co-Site & PLL`) and Workspace 5 (`Sign-Off & Export`) complete on 41+ point `tuned_if` Dual-Superhet designs with **zero WebSocket disconnects**.
- **Multi-Corner Pulsed-ELINT `corede report`:** Both [Hyperion-BandB-LSC-DirectRF_report.html](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/Hyperion-BandB-LSC-DirectRF_report.html) and [Hyperion-BandC-KuK-DualSuperhet-Rev2-HW_report.html](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/Hyperion-BandC-KuK-DualSuperhet-Rev2-HW_report.html) generated cleanly with `--include-audits`.

### Newly Discovered Defects & Limitations

| Severity | Component / Location | Observed Defect / Limitation |
| :--- | :--- | :--- |
| **High** | `uv run corede import-s2p` ([import_s2p.py](file:///home/miba/Projects/corede/src/corede/tools/import_s2p.py) ↔ [stage_evidence.py](file:///home/miba/Projects/corede/src/corede/engine/stage_evidence.py)) | **Circular `ImportError` on CLI launch:** `cannot import name 'build_cots_node_from_s2p' from partially initialized module 'corede.tools.import_s2p'`. Workaround: `python -c "import corede.engine; from corede.tools.import_s2p import main; ..."` |
| **High** | Workspace 2 → **Level Gain (Preview)** ([tabs_optimize.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_optimize.py#L121-L127)) | **UI button always crashes:** Passes `target_gain_db=...` to `level_chain_gain(...)`, which expects `target_adc_loading_db=...`, raising `TypeError: level_chain_gain() got an unexpected keyword argument 'target_gain_db'`. |
| **Medium** | Workspace 5 → **Supply Rail Rollup** ([tabs_signoff.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_signoff.py)) | **Hardcoded `x1 ch` multiplier:** Displays single-channel (`4.695 W`, `x1 ch`) instead of multiplying by `coherence.n_channels` (`16 ch` → `75.11 W`). |
| **Medium** | Workspace 4 → **Antennas input** ([tabs_coherence.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_coherence.py#L94)) | **HTML `max="16"` mismatch:** Loading `Hyperion-BandC-32Ant-16Ch` displays `32` in a widget constrained to `max=16`, while `16-Ch` SVG diagram scales cleanly via `... (11 channels omitted) ...`. |
| **Low** | Workspace 3 → **Co-Site EW & PLL** ([tabs_audits.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_audits.py)) | **Sticky loading label:** `Computing Co-Site EW & PLL trade...` spinner text remains visible above rendered charts after completion. |
| **Low** | Workspace 3 → **LPI Plotly chart** | **Label overlap:** `Note: Unevaluated emitter(s)...` annotation overlaps red bars and y-axis title slightly overlaps chart title. |
| **Low** | Workspace 2 → **Compare** ([compare_view.py](file:///home/miba/Projects/corede/src/corede/ui/compare_view.py)) | **Default Common Scenario:** Defaults to `1000–2500 MHz / 1 kHz RBW / 20 MHz RTBW` instead of inheriting Candidate A's scenario until explicitly selected; tab switches also emit `Resize must be passed a displayed plot div element` in browser console. |

### Verified Browser Screenshots
- [Band B Common-Scenario Compare (Journey C)](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/screenshots/journeyC_compare_bandB.png)
- [Band C Rev2-HW Sign-Off, Supply Rails & Tornado (Journey F)](file:///home/miba/Projects/corede/docs/reviews/hyperion-32-artifacts/screenshots/journeyF_signoff_rev2hw.png)

---

## 7. Confidence Assessment & Prioritized Recommendations

1. **Fix `corede import-s2p` circular import** (High): Move `import_s2p` imports inside functions in `stage_evidence.py` or extract `inspect_s2p`/`build_cots_node_from_s2p` into a shared helper so `uv run corede import-s2p` works out of the box.
2. **Fix `tabs_optimize.py:125` `level_chain_gain` call** (High): Pass `target_adc_loading_db=float(level_cfg["target_gain_db"])` (and relabel the UI field to `Target ADC Noise Loading (dB)`).
3. **Wire `channel_multiplier=doc.coherence.n_channels` in Workspace 5** (Medium) and raise `tabs_coherence.py` `Antennas` widget `max` from `16` to `64` (Medium) so 32-element arrays can be edited natively in the UI.
4. **Clean up UI polish** (Low): Clear the Co-Site spinner container when data arrives, move the LPI unevaluated-emitter note into a caption below the plot, and guard Plotly `resize` on hidden tab panels.
