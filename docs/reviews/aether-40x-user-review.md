# "AETHER-40X" Extreme Multi-Band Coherent Receiver (`0.5 MHz – 40.0 GHz`) — Principal RF Engineer User Review of `corede`

**Date:** 2026-11-26  
**Reviewer Role:** Principal RF Engineer (Coherent Receiver Architecture, EW/SIGINT/ELINT & Interferometric DF)  
**Target Under Test:** `corede` (`HEAD` at `78ba686` + working-tree fixes; `225 passed` baseline test suite)  
**Stress Brief ("AETHER-40X"):** `0.5 MHz – 40.0 GHz` (`80,000:1` / `16.3` octaves), `80 MHz / 1.0 GHz / 1.5 GHz / 2.0 GHz` RTBW, `200 Hz` RBW, `10 dB` SNR, `≤ 3.0 µV/m` (HF/VHF), `15 ns` Pulsed-ELINT (`66.7 MHz` matched-filter BW, `N_p = 16`), `SFDR3 ≥ 80 dB` (coherent), `16 Ant / 16 Ch` simultaneous vs `32 Ant / 16 Ch` & `24 Ant / 8 Ch` time-multiplexed, `1.5 kW (+61.8 dBm)` co-site EW (`-35 dB` coupling), `≥ 2.5 THz/s` scan rate, `-40 °C / +25 °C / +85 °C`  
**Artifact Bundle:** [aether-40x-artifacts/](aether-40x-artifacts/)

---

## 1. Executive Summary & Three-Question Verdict

To push `corede` across its entire `SPEC_v10` envelope—from HF external-noise-limited wavelengths (`0.5 MHz`) through multi-Nyquist Direct-RF (`0.12–6 GHz`) and Ku-band (`6–18 GHz`) up to Ka-band mmWave (`18–40 GHz`) with `2.0 GHz` instantaneous RTBW, `15 ns` Pulsed-ELINT, `16–32` antenna arrays, and `1.5 kW` co-site EW—I designed **"AETHER-40X"** using the top-down budgeter, `corede import-s2p`, Python RF-as-Code API, full CLI (`eval`, `compare`, `replay --strict`, `report --include-audits`), isolated portability replay, and the live 5-workspace NiceGUI workbench.

| Evaluation Question | Verdict | Summary |
| :--- | :--- | :--- |
| **1. Does `corede` let me work rather than get in my way?** | **Yes for 1.5 MHz–40 GHz RF-as-Code, CLI, and 5-workspace UI; blocked on `< 1 MHz` Wizard starter synthesis + minor UI polish** | All major regressions from earlier reviews (`import-s2p` circular import, `level_chain_gain` `TypeError`, `Stage Drawer` mounting, `Workspace 3/5` WebSocket disconnects, `Supply-Rail x16 ch` multiplier, `Antennas max=64`, and `agc_mitigated` `Eval ID` determinism) are **resolved**. However, testing down to `0.5 MHz` uncovered a **new High-severity bug**: `suggest_architectures` ([budget.py](file:///home/miba/Projects/corede/src/corede/engine/budget.py#L924-L935)) clamps `f_low_hz = max(1e6, 0.92 * flo)`, throwing `ValidationError` and leaving **Wizard Step 2 completely blank with zero error toast** when `f_min < ~0.55 MHz`. Minor Plotly label overlaps remain in LPI/Co-Site charts. |
| **2. Is `corede` genuinely valuable and helpful?** | **Yes — catches real RF, ELINT, co-site, and array physics traps early** | `corede` immediately surfaced non-obvious engineering limits: (a) at `0.5 MHz` (`urban` `T_ant = 9.49×10¹⁰ K`), mast-head vs shelter LNA yields `0.00 dB` MDS delta despite `-3.52 dB` IEEE NF improvement; (b) `20 m` coax at `40 GHz` hits `80.44 dB` feed loss (`MASTHEAD_LNA_REQUIRED`); (c) upgrading Band 3 Dual-Superhet `Rev1` → `Rev2-HW` with bundled `.s2p`/bench-NF data exposed a `+16.19 dB` NF jump (`26.35 dB` worst at `14 GHz`) from `lna_wb_2_18g.s2p` + IF filter roll-off; (d) `32 Ant / 16 Ch` time-mux with `2.5 kHz` Doppler exploded AOA error to `722.86°`; and (e) `1.5 kW` co-site EW caused `109.09 dB` desense and `CW_THERMAL_BURNOUT` even with C2 blanking + `38 dB` notch because wideband barrage + `-108 dBm/Hz` TX noise still enter the passband. |
| **3. Do I have confidence in the final AETHER-40X design?** | **High confidence in the physics, parity, and partitioned 4-band architecture** | Independent first-principles equations match `corede` to **`0.00e+00 dB`** on `0.5 MHz` `T_ant` MDS, **`0.00e+00 dB`** on `G_IEEE` vs `G_real`, **`0.00e+00 dB`** on complex `.s1p` + `1:2` `Balun` + dither die-pin ADC headroom, **`0.00e+00°`** on `2.0 GHz` RTBW `RF_DELAY_PHASE`, **`4.44e-16°`** on multi-corner `CLOCK_SKEW_PHASE`, and **`0.00 Ω`** on Touchstone v1.0 vs v2.0 `R_n` SI-Ohm import. Browser, CLI, Python, and isolated `--strict` replay (`Discrepancies=0`) agree identically. Clear hardware closure items are identified for each band. |

---

## 2. Mission Brief ("AETHER-40X") & Top-Down Budget Probe (`0.5 MHz – 40.0 GHz`)

### Self-Imposed High-Stress Specifications

| Parameter | Target Specification | Stress Imposed on `corede` |
| :--- | :--- | :--- |
| **Frequency Coverage** | `0.5 MHz – 40.0 GHz` (`80,000:1` / `16.3` octaves) | Spans HF `urban` ITU-R P.372 (`9.49×10¹⁰ K`), Sub-6 Direct-RF, Ku-band COTS/EVB, and Ka-band beyond `18 GHz`. |
| **Instantaneous RTBW** | `80 MHz` (B1) / `1.0 GHz` (B2) / `1.5 GHz` (B3) / `2.0 GHz` (B4) | Extreme `±1.0 GHz` RF-delay phase slope (`RF_DELAY_PHASE ≤ 2.0°`) and wide ADC noise integration bandwidths. |
| **Sensitivity Modes** | **COMINT:** `MDS ≤ -134 dBm` (`200 Hz` RBW, `10 dB` SNR); `≤ 3.0 µV/m` (Band 1)<br>**Pulsed-ELINT:** `τ_p = 15 ns` (`B_det = 66.67 MHz`), `Pd = 0.9`, `Pfa = 1e-6`, `N_p = 16`, `ELINT_MDS ≤ -74 dBm` | Dual narrowband + ultra-short `15 ns` pulse budgeting across 3 temperature corners (`-40 / +25 / +85 °C`). |
| **Linearity & ADC** | `SFDR3 ≥ 80 dB` (coherent); `0 dBm` (B1) / `-5 dBm` (B2–B4) blocker; `ADC Headroom ≥ +6.0 dB` with [adc_load_rc.s1p](file:///home/miba/Projects/corede/tests/fixtures/adc_load_rc.s1p), `1:2` `Balun`, `n_interleave = 4`, dither | Forces `agc_mitigated` gain states (`high_gain`, `mid_atten`, `blocker_survival`), die-pin complex-load clipping, and interleaving spurs. |
| **Array & Coherence** | `16 Ant / 16 Ch` simultaneous vs `32 Ant / 16 Ch` & `24 Ant / 8 Ch` time-mux (`2.5 kHz` Doppler); `1.2 ps` skew (`0.02 ps/°C`), `10 ns` TDOA sync | Tests `Antennas max=64` UI editability, 16-way `LOTree` (`×4` `Multiplier` + `÷2` `Divider`), `CalTree` directivity bias, and `x16 ch` SVG/Power scaling. |
| **Co-Site EW & Scan** | `1.5 kW (+61.8 dBm)` multi-band CW + 2-tone + barrage + `5 THz/s` chirp + TX PA harmonics at `-35 dB` coupling; `≥ 2.5 THz/s` scan rate | Tests CW burnout, multi-tone $V_{\text{peak}}/I_{\text{RMS}}$, `Switch.p_max_hot_switch_dbm`, C2 blanking/notch, and coupled `ParametricPLL` `ping_pong_lo` sweep. |

### Top-Down Budget & Wizard Full-Span Probe
- **Top-Down `compute_budget` & `check_masthead_feasibility`** ([aether_40x_engine_summary.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/aether_40x_engine_summary.json)):
  - **Band 1 (`0.5–120 MHz`):** `external_noise_limited = True`, `T_ant = 2.49×10⁴ – 9.49×10¹⁰ K`, `EXTERNAL_NOISE_EXCEEDS_MDS`, `GAIN_WINDOW_INVERTED_AGC_REQUIRED` (`16.56 dB` AGC DR).
  - **Band 2 (`0.12–6.0 GHz`):** `1` Nyquist collision at `3.20 GHz` (`fs = 6.4 GSPS`), `31.29 dB` AGC DR required.
  - **Band 3 (`6.0–18.0 GHz`):** `4` Direct-RF Nyquist collisions (`6.4, 9.6, 12.8, 16.0 GHz`), `38.47 dB` AGC DR required.
  - **Band 4 (`18.0–40.0 GHz`):** `7` Direct-RF Nyquist collisions (`19.2–38.4 GHz`), `20 m` mast coax reaches **`80.44 dB`** feed loss (`MASTHEAD_LNA_REQUIRED`).
- **Wizard `0.5 MHz` Crash vs. `1.5–40,000 MHz` Recovery:** Entering `f_min = 0.5 MHz` in Wizard Step 1 produced an **empty Step 2** (no cards, no error toast) due to `budget.py:935` clamping `f_low_hz = max(1e6, 0.92 * flo)`. Adjusting `f_min` to `1.5 MHz` restored all 3 starter cards, both `< 300 MHz` and `> 6 GHz` partitioning hints, and created `AETHER-40X-FullSpan` (`Eval 94dd6f01af28`).

---

## 3. Four-Band Architecture Trade & Design Closure

All 10 partitioned designs were built in [build_aether_40x.py](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/build_aether_40x.py), evaluated at `All Corners (-40 / +25 / +85 °C)` with `coherent` linearity, and cross-checked via `uv run corede eval` and `uv run corede compare` ([cli/](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/cli/)).

### Band 1 (`0.5 – 120 MHz`, `80 MHz` RTBW, `16 Ant / 16 Ch`, `urban` `T_ant`, `0 dBm` Blocker)

| Metric | `HF-Shelter` (A, `fa0d7f4f7f44`) | `HF-MastHead` (B, `b731b223bd54`) | Delta (`B − A`) | Engineering Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`G_T` (min)** | `-1.52 dB` | `-2.47 dB` | `-0.95 dB` | `supported` |
| **`NF_IEEE` (max)** | `17.67 dB` | **`14.15 dB`** | **`-3.52 dB`** | Mast-head LNA reduces RX NF |
| **`MDS` (max @ `0.5 MHz`)** | `-55.82 dBm` | `-55.82 dBm` | **`0.00 dB`** | Completely masked by `urban` `T_ant = 9.49×10¹⁰ K` |
| **`SFDR3` (min)** | `74.96 dB` | `74.62 dB` | `-0.35 dB` | Below `80 dB` target (`FAIL`) due to `T_ant` + LNA `IIP3` |
| **`ADC_CLIPPING_HEADROOM`** | `+36.02 dB` | `+36.30 dB` | `+0.28 dB` | `agc_mitigated` (`lna1` bypassed + `dsa1=24 dB`) |
| **`CLOCK_SKEW` / `RF_DELAY`** | `0.11°` / `0.72°` | `0.11°` / `0.72°` | `0.00°` / `0.00°` | Both `PASS` |
- **Decision (`select_b`):** [Band1-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/cli/Band1-Trade.comparison.json) — Select `MastHead` for `-3.52 dB` NF improvement at `120 MHz`, while noting `corede` exposed that `0.5 MHz` sensitivity is strictly `T_ant`-limited (`aoa_total_max_deg = 4.05×10⁶°` at `-100 dBm` signal due to linearized CRLB under `9.49×10¹⁰ K` noise floor and `d/λ = 0.004`).

### Band 2 (`120 MHz – 6.0 GHz`, `1.0 GHz` RTBW, `16 Ant / 16 Ch`, `-5 dBm` Blocker)

| Metric | `LSC-DirectRF` (A, `a8bfe3ed3987`) | `LSC-Superhet` (B, `8612eb72be87`) | Delta (`B − A`) | Engineering Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`G_T` (min)** | **`20.21 dB`** | `11.86 dB` | `-8.35 dB` | `supported` |
| **`NF_IEEE` (max)** | **`4.20 dB`** | `8.93 dB` | **`+4.72 dB`** | Direct-RF avoids mixer loss/NF |
| **`MDS` (max)** | `-121.58 dBm` | `-121.55 dBm` | `+0.03 dB` | `120 MHz` `T_ant` dominates both (`FAIL` vs `-134 dBm`) |
| **`SFDR3` (min)** | **`95.65 dB`** | `92.37 dB` | `-3.28 dB` | Both clear `80 dB` by `> 12 dB` |
| **`ADC_CLIPPING_HEADROOM`** | `+15.89 dB` | **`+35.82 dB`** | `+19.97 dB` | Both pass `+6 dB` in `agc_mitigated` |
| **`CLOCK_SKEW_PHASE` (max)** | `5.40°` | **`1.62°`** | `-3.78°` | Superhet digitizes at `1.8 GHz` IF vs `6.0 GHz` RF |
- **Decision (`select_a`):** [Band2-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/cli/Band2-Trade.comparison.json) — Carry forward `LSC-DirectRF` for its `+4.72 dB` NF and `+3.28 dB` SFDR3 advantage (and elimination of `16` mixer LO trees), while addressing `NYQUIST_DEAD_ZONE_COLLISION` (`3.2 GHz`) via `7.2 GSPS` ADC clock planning. Switching to `32 Ant / 16 Ch` time-mux ([Aether-Band2-32Ant16Ch.corede.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/workspace/Aether-Band2-32Ant16Ch.corede.json)) with `2.5 kHz` Doppler degraded `Max Total RMS AOA` from `2.04°` to **`722.86°`** (`DF_AMBIGUITY_JUMP_RISK`).

### Band 3 (`6.0 – 18.0 GHz`, `1.5 GHz` RTBW, `15 ns` Pulsed-ELINT, `16 Ant / 16 Ch`)

| Metric | `SingleSuperhet` (`a0ec2700a7c2`) | `DualSuperhet-Rev1` (`67aeeb01888b`, `same_state`) | `DualSuperhet-Rev2-HW` (`6ff628ea4d8d`, `agc_mitigated`) | Delta (`Rev2 − Single`, Common) |
| :--- | :---: | :---: | :---: | :---: |
| **`G_T` (min)** | **`21.46 dB`** | `10.82 dB` | `-6.38 dB` | **`-27.84 dB`** |
| **`NF_IEEE` (max)** | **`4.36 dB`** | `10.16 dB` | `26.35 dB` | **`+21.99 dB`** |
| **`MDS` (max)** | **`-136.61 dBm`** | `-130.81 dBm` | `-114.61 dBm` | **`+21.99 dB`** |
| **`ELINT_MDS` (`15 ns`, `N_p=16`)** | **`-87.78 dBm`** | `-81.98 dBm` | `-65.79 dBm` | **`+21.99 dB`** |
| **`SFDR3` (min)** | **`100.87 dB`** | `98.17 dB` | `92.86 dB` | **`-8.01 dB`** |
| **`ADC_CLIPPING_HEADROOM`** | `+17.55 dB` | `-2.85 dB` (`FAIL`) | **`+18.33 dB`** | `+0.78 dB` |
| **`CLOCK_SKEW_PHASE` (max)** | `2.25°` | **`1.35°`** | **`1.35°`** | **`-0.90°`** |
- **Decision (`defer`):** [Band3-Trade.comparison.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/cli/Band3-Trade.comparison.json) — Defer selection: upgrading `Rev1` (`same_state`, `-2.85 dB` ADC clip failure) to `Rev2-HW` (`agc_mitigated`, `+18.33 dB` headroom) with bundled measured/S-param parts ([lna_wb_2_18g.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/lna_wb_2_18g.s2p), [lna_wb_2_18g_nf.csv](file:///home/miba/Projects/corede/src/corede/parts/evb/lna_wb_2_18g_nf.csv), [bpf_if1_6g.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/bpf_if1_6g.s2p), [lna_if_driver.s2p](file:///home/miba/Projects/corede/src/corede/parts/cots/lna_if_driver.s2p)) exposed a **`-27.84 dB` gain drop** and **`26.35 dB` NF** at `14 GHz / +85 °C`. Cross-mode `as_evaluated` comparison ([Band3-AsEvaluated-CrossMode.comparison.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/cli/Band3-AsEvaluated-CrossMode.comparison.json)) cleanly suppressed invalid `same_state` vs `agc_mitigated` deltas.

### Band 4 (`18.0 – 40.0 GHz`, `2.0 GHz` RTBW, `15 ns` Pulsed-ELINT, `16 Ant / 16 Ch` vs `24 Ant / 8 Ch`)
- **`Aether-Band4-KKa-DualSuperhet` (`e64ebb101da4`):** `G_T min = +5.16 dB`, `NF_IEEE max = 15.10 dB` (`provisional` above `30 GHz` due to partial-noise `.s2p`), `MDS = -125.86 dBm`, `ELINT_MDS = -77.04 dBm` (`PASS` vs `-74 dBm`), `SFDR3 = 96.58 dB`, `ADC Headroom = +18.41 dB`, `RF_DELAY_PHASE = 0.90°` (`PASS` vs `2.0°`), `CLOCK_SKEW_PHASE = 1.80°`, `AOA Total RMS = 0.333°`.
- **`24 Ant / 8 Ch` Time-Mux (`958363892871`):** `2.5 kHz` Doppler degraded `AOA Total RMS` from `0.333°` to **`9.64°`** (`TIME_MUX_DF_ACTIVE`, `DF_AMBIGUITY_JUMP_RISK`).

---

## 4. Extreme Stress Audits & First-Principles Verification

### Stress Audit Highlights ([aether_40x_engine_summary.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/aether_40x_engine_summary.json))
- **1.5 kW (`+61.8 dBm`) Multi-Band Co-Site EW:** On Band 2 Direct-RF (`-35 dB` coupling), unmitigated co-site produced `survivable = False`, `CW_THERMAL_BURNOUT`, `LIMITER_CLAMPING_ACTIVE`, `TX_EMITTED_HARMONIC_INBAND`, `POI loss = 100%`, and `109.09 dB` desense. Enabling C2 blanking (`8%` duty, `45 dB` iso) + `38 dB` switched notches cut `POI loss` to **`8.0%`**, while `108.29 dB` desense persisted due to the `2.0–2.5 GHz` in-band barrage and `-108 dBm/Hz` TX noise floor. `Switch.p_max_hot_switch_dbm = 20 dBm` also triggered `CW_THERMAL_BURNOUT` on the un-limited switch test.
- **2.5 THz/s Coupled `ParametricPLL` Scan Trade:** `sweep_pll_loop_bw` (`50 kHz – 2 MHz`) found `0/15` feasible points (`max scan = 0.266 THz/s` limited by the `1 ms` FFT dwell floor at `200 Hz` RBW).
- **16-Way `LOTree` & `CalTree`:** Unbuffered 16-way split triggered `LO_UNDERDRIVE`; post-splitter `÷2` `Divider` triggered **`180.0°` hop ambiguity**; unisolated `CalTree` raised standing-wave bias to **`2.26°`**; `b4_tdoa_rms_ns = 10.06 ns` (`3.02 m` range-diff error).
- **Spurs, AGC, LPI, EVB 2x-Thru, MC (`N=1000`), Tornado & 16-Ch Rails (Band 3 `Rev2-HW`):**
  - `254` spurs (`129` in-RTBW, `78.0 dB` fixed-spur SFDR); `dwell_frozen` AGC headroom `+2.89 dB` vs `tracking` **`+6.84 dB`**.
  - LPI failed at **`-33.34 dBm`** (`blocker_survival` / `lna_bypass_worst_case` at `18 GHz` LO1).
  - `deembed_2x_thru_audited` passed (`4.16e-17` asymmetry); `apply_evb_overlays` upgraded `lna1` to `EVB_MEASURED`.
  - `N=1000` `worst_case_revA` MC: `NF_IEEE p95 = 28.40 dB`, `MDS p95 = -112.56 dBm`; Tornado #1: `lna1.gain_delta_db` (`2.99 dB` swing).
  - `16-Ch Supply-Rail Rollup`: **`79.23 W`** total input power (`67.52 W` load + `11.71 W` regulator loss), flagging `SUPPLY_RAIL_OVERCURRENT` against `VDD_5V_RF` (`4.8 A > 4.0 A`) and `AVDD_1V8` (`14.4 A`).

### First-Principles & Adversarial Verification ([verify_aether_40x.py](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/verify_aether_40x.py))

| Verification Check | `corede` Value | Independent / Expected | Abs. Error / Outcome |
| :--- | :---: | :---: | :---: |
| **HF `0.5 MHz` `urban` `T_ant` MDS** | `-55.8160 dBm` | `-55.8160 dBm` | **`0.00e+00 dB`** |
| **`G_IEEE` vs `G_real` Field MDS (`VSWR=2.5`)** | Identical | Identical | **`0.00e+00 dB`** |
| **`18–40 GHz` `tuned_if` vs spot `fixed_lo`** | — | — | `G_T: 1.78e-15 dB`, `NF: 0.0058 dB` |
| **Die-Pin ADC Headroom (`.s1p` + `1:2` Balun + dither)** | `-15.3102 dB` | `-15.3102 dB` | **`0.00e+00 dB`** |
| **Dual-Superhet 4-Leaf `NF Contrib %` Sum** | `100.0000%` | `100.0000%` | **`4e-14%`** (`im2_im1, im2_sig, sig_im1, sig_sig`) |
| **`2.0 GHz` RTBW `RF_DELAY_PHASE` (`2.5 ps`)** | `0.9000°` | `0.9000°` | **`0.00e+00°`** |
| **Multi-Corner `CLOCK_SKEW_PHASE` (`2.0 GHz` IF2)** | `1.8000°` | `1.8000°` | **`4.44e-16°`** |
| **Touchstone v1.0 (`r_n`) vs v2.0 (`R_n`) `import-s2p`** | `[18.0, 25.0] Ω` | `[18.0, 25.0] Ω` | **`0.00e+00 Ω`** |
| **CLI `eval` (`agc_mitigated`) Determinism** | `6ff628ea4d8d` | `6ff628ea4d8d` | **100% deterministic** across Python, CLI & `/tmp` |
| **Isolated `/tmp` `replay --strict`** | `Reconciled=True` | `Discrepancies=0` | **Exit `0`** (zero external `.s2p`/`.s1p`/`.csv` files) |
| **Adversarial Traps** | Missing `IIP3` → `incomplete`; Partial noise → `G_T` `assumption_qualified` / `NF` `provisional`; Mismatched `50 Ω` NF → `ACTIVE_MISMATCH_NF_UNCERTAINTY`; OOB `K < 1` → `CONDITIONAL_INSTABILITY_OOB` | All enforced | **Pass** *(note: tampering only `snapshot_b.content_revision` without altering chain/artifact bytes still reconciled because replay recomputes digests from content)* |

---

## 5. Live Browser Workbench & Defect Register

### Confirmed Remediations (Working Cleanly in Live Browser on `:8095`)
- **`uv run corede import-s2p`:** Launches cleanly with exit `0` (circular import resolved).
- **Stage Drawer:** Clicking `lna1` opens `Edit Stage: lna1` with all 20 controls and `Parameter Evidence & Active Solver Source` ([journeyA_stage_drawer.png](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/screenshots/journeyA_stage_drawer.png)).
- **Gain Leveler (`Level Gain (Preview)`):** Runs cleanly without `TypeError`; Guided 1D Sweep closest-knee banner and 2D Pareto Sweep render cleanly ([journeyB_sweep_leveler.png](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/screenshots/journeyB_sweep_leveler.png)).
- **Async Audits & Sign-Off:** Workspaces 3 & 5 complete with **zero WebSocket disconnects** and **zero sticky spinners**; `corede report --include-audits` succeeds on multi-corner Pulsed-ELINT designs.
- **32-Antenna UI & `x16 ch` Supply-Rail Rollup:** `Antennas` displays `32` cleanly without clamping, Coherence plots render, and Sign-Off Supply-Rail Rollup displays **`x16 ch` (`79.230 W`)** ([journeyC_signoff.png](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/screenshots/journeyC_signoff.png)).

### Newly Discovered Defects & UX Friction

| Severity | Component / Location | Observed Behavior & Root Cause |
| :--- | :--- | :--- |
| **High** | `suggest_architectures` / Wizard Step 2<br>[budget.py](file:///home/miba/Projects/corede/src/corede/engine/budget.py#L924-L935) & [wizard.py](file:///home/miba/Projects/corede/src/corede/ui/wizard.py) | Entering `f_min = 0.5 MHz` (explicitly in `SPEC_v10` §1 for AURIS-R0030) causes `_build_suboctave_bank` to clamp `f_low_hz = max(1e6, 0.92 * flo)` while `1.08 * fhi = 0.945 MHz < 1.0 MHz`, raising `ValidationError: Bandpass Filter requires f_low_hz < f_high_hz`. In the live Wizard, **Step 2 renders completely blank (only Back/Next buttons) with zero error notification**. |
| **Low** | Workspace 3 → **LPI / EMSEC & Co-Site Plotly Charts** | On LPI, y-axis title (`Antenna-Port Emission (dBm)`) overlaps the chart title, and the orange `Note: unevaluated emitter(s)...` annotation overlaps rotated x-axis tick labels. On Co-Site, the upper subplot x-axis title sits very close to the lower subplot title. |
| **Low** | Workspace 4 → **16-Ch SVG** & Workspace 5 → **Supply-Rail Table** | In the 16-ch Coherence SVG, `CalTree: cal_aether...16ch` text slightly crosses the right edge of its green box; in the Sign-Off Supply-Rail table, column headers have tight horizontal padding. |
| **Low** | Workspace 2 → **Tab Transition** | Switching from `Gain Leveler & Synthesis` to `1D / 2D Pareto Sweep` briefly clipped `Sweep Mode` until the next interaction settled Quasar's tab-panel layout. |

---

## 6. Prioritized Recommendations

1. **P0 — Fix Sub-1 MHz Floor in `_build_suboctave_bank` & Wizard Error Surfacing ([budget.py](file:///home/miba/Projects/corede/src/corede/engine/budget.py#L924-L935), [wizard.py](file:///home/miba/Projects/corede/src/corede/ui/wizard.py)):** Change `max(1e6, 0.92 * flo)` to `max(1e3, 0.92 * flo)` (matching `Filter` minimum frequency) and surface any `suggest_architectures` exception as an explicit inline banner/toast in Wizard Step 2 instead of rendering an empty step.
2. **P1 — Plotly Margin & Annotation Polish (Workspaces 3 & 5):** Increase top/bottom margins or move the LPI `Note: unevaluated emitter(s)...` annotation into a caption below the chart, increase vertical subplot spacing in Co-Site, and add `px-2` header padding on the Supply-Rail table.
3. **P1 — AETHER-40X Hardware Closure Actions:** (a) Replace Band 3 `lna_wb_2_18g.s2p` with a `≥ 22 dB`, `≤ 1.8 dB` NF X/Ku LNA and re-center `if1_bpf`; (b) add `3.2 GHz` Nyquist-avoidance clock (`7.2 GSPS`) in Band 2; (c) enforce `16 Ant / 16 Ch` simultaneous mode (or `≤ 100 µs` dwell) in Bands 2 & 4 to eliminate Doppler AOA blowup; (d) add `VDD_5V_RF` multi-phase LDO/buck capacity for `16`-channel `4.8 A` load; and (e) add cavity/absorber LO1 isolation to close the `-33.34 dBm` vs `-95 dBm` LPI gap.

---

## 7. Artifact & Screenshot Index

- **Scripts:** [build_aether_40x.py](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/build_aether_40x.py) · [verify_aether_40x.py](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/verify_aether_40x.py)
- **Summaries:** [aether_40x_engine_summary.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/aether_40x_engine_summary.json) · [verify_aether_40x_results.json](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/verify_aether_40x_results.json)
- **Custom Touchstone & COTS Parts:** [lna_ka_18_40g_partial_noise.s2p](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/parts/lna_ka_18_40g_partial_noise.s2p) · [lna_ka_unstable_oob.s2p](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/parts/lna_ka_unstable_oob.s2p) · [lna_v1_imported.yaml](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/parts/lna_v1_imported.yaml) · [lna_v2_imported.yaml](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/parts/lna_v2_imported.yaml)
- **Saved `.corede.json` Workspace & CLI Reports:** [workspace/](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/workspace/) · [cli/](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/cli/)
- **Host-Verified Browser Screenshots:**
  - [journeyA_stage_drawer.png](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/screenshots/journeyA_stage_drawer.png)
  - [journeyB_sweep_leveler.png](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/screenshots/journeyB_sweep_leveler.png)
  - [journeyC_signoff.png](file:///home/miba/Projects/corede/docs/reviews/aether-40x-artifacts/screenshots/journeyC_signoff.png)
