# Independent Hands-On RF Systems Engineer Review of Corede

- **Date:** 2026-12-01
- **Reviewer Perspective:** RF systems engineer new to Corede, evaluating the live browser workbench (`uv run corede ui --host 127.0.0.1 --port 8765`, `1440×900` desktop viewport)
- **Engineering Objective:** Design, configure, evaluate, refine, and trade a 2-channel coherent wideband ESM/DF receiver system (`WB-ESM-2Ch (100M-6G)`) covering **100 MHz – 6 GHz** with MDS ≤ −115 dBm (10 kHz RBW, 10 dB SNR, nominal 50 Ω / 290 K conducted plane), thermal SFDR3 ≥ 75 dB, 20 MHz instantaneous window (+2 MHz edge guards), ≤ 2 dB crossover MDS step, 0 / 25 / 55 °C corners, and ≤ 45 W chassis power.
- **Method & Independence:** Primary evaluation conducted entirely through the interactive web UI (no CLI/JSON shortcuts for design tasks). Targeted source inspection was used *only after* firsthand UI observation to verify root causes and is explicitly separated from observed UI behavior. No existing review files in `docs/reviews/` were read, and no application code or tests were modified.

---

## 1. Executive Summary

Corede is a **genuinely serious, physics-first RF receiver workbench** with an unusually disciplined approach to provenance, epistemic status (`Pass` vs. `Provisional · estimated` vs. `Open`), and frozen-brief A/B trade studies. Inside the **Member Workbench**, Corede already lets an RF engineer spot real cascade bottlenecks (e.g., immediately seeing `dsa1` + `if_amp` causing 67.5% of receiver Noise Figure), retune a frequency plan, run a 1D parametric trade sweep in ~1 second, inspect coherent channel delay/skew impacts on AOA, and propagate those changes live back to a multi-receiver **SystemSuite**.

However, **Corede is not yet ready for unsupervised practical engineering sign-off**, for two distinct reasons:

1. **High-severity physics/trust gaps right on the main path:** During a completely ordinary 100 MHz – 6 GHz Direct-RF + Single-Superhet build, Corede's own starter synthesizer placed the superheterodyne IF at **1500 MHz into a 1.5 GSPS ADC** (an exact Nyquist dead-zone collision folding the desired signal onto DC); **SystemSuite `EVALUATE` and `RECEIVERS` hid that fatal warning completely** behind `0 failed` and `Diagnostic (0)`; after I manually retuned the IF to 450 MHz (clearing `Frequency Plan`), **`Solver AuditWarnings` still emitted 7 false-positive `NYQUIST_DEAD_ZONE_COLLISION` warnings** by checking the RF band directly against the ADC sample rate; an out-of-band reflective IF filter displayed **`G_A -0.0 dB` while blaming `-59.5 dB` of loss on the downstream attenuator**; and **Chassis Power admission rejected `Modeled` receiver DC while promoting unmeasured `Engineering Judgment` to an unqualified green `Pass` (`supported`)**.
2. **A fundamental UI/UX split between the RF Workbench and the SystemSuite Governance Ledger:** The Member Workbench feels built for RF engineers; the SystemSuite `SYSTEM` and `EVALUATE` views often feel like raw CRUD forms over a systems-engineering verification schema (`p_ant`, `inst_rx1/if_inst_rx1`, `al_1_inst_rx1`, `cfg_steady`, `dwell_nom`, 12-field modals to enter 3 power numbers). Bridging RF health visibility across both layers and replacing schema-mirrored dialogs with domain-native inline tables would transform the tool's day-to-day productivity without sacrificing any of its rigor.

**Overall Readiness Verdict:**
- **Exploratory architecture & single-chain RF trade studies:** Useful *today* for experienced RF engineers who cross-check warnings and plots across tabs.
- **Multi-receiver SystemSuite engineering & trustworthy review sign-off:** **Pre-production / pilot-only** until the P0 physics/visibility defects (Nyquist budget false positives, starter IF=fs collision, hidden member health at suite level, reflective-filter stage attribution) and P1 epistemic/context bugs (Chassis Power admission, `Suite Context` temperature-range projection, tuned-IF sweep) are fixed.

---

## 2. Hands-On Engineering Journey (Chronological Log)

Every step below reflects directly observed browser behavior at `http://127.0.0.1:8765/` (`1440×900`, zero browser console errors or failed HTTP requests throughout the session).

### Phase 1: Project Hub & `New SystemSuite` Wizard
- **Project Hub:** Clean, legible dark-navy hero (`New SystemSuite`, `Open File`, `New Design`, `Try a modeled system`, `Workflow guide ↗`) plus 5 Quick-Start Standalone Receiver Presets.
- **Step 1 (`Brief & Planes`):** Entered `WB-ESM-2Ch (100M-6G)`, engineering question, `Rev 1`, `Antenna Connector`, `Main Chassis`, `Max Power (W) = 45`. Expanded `Advanced Identifiers` (`p_ant`, `b_chassis`).
- **Step 2 (`Case & Service`):** Entered `Wideband Search & DF`, `Separate Dwells`, corners `0, 25, 55`, `100–6000 MHz`, RBW `10 kHz`, RTBW `40 MHz`, Ref SNR `10 dB`, `Coherent IIP3`, `MDS <= -115 dBm`, `SFDR3 >= 75 dB`, checked `Track Open External Phase Continuity Obligation`, selected `Nominal 50 Ω (conducted)` and `Nominal 290 K (IEEE thermal)`, dwell temp `25 °C`. Setting `Centered Window = 20 MHz` dynamically disclosed guard/criterion/measured fields and cleanly validated that `Window acceptance criterion *` was required before advancing. Set guard = `2 MHz` and criterion = `<= 2 dB passband flatness, <= 3 deg channel phase spread, no aliasing`.
- **Step 3 (`Receivers`):**
  - Observed that with the inherited `100–6000 MHz` span, the Single-Superheterodyne starter proposed **`IF = 1500.0 MHz` into a `1.5 GSPS` ADC**, flagging `Nyquist collision(s): 1`.
  - Set `Starter f_min = 100`, `Starter f_max = 1200`: both cards turned green (`Nyquist clean across band`); added **`Direct-RF Sampling Architecture`** (`3.0 GSPS`, 6 stages).
  - Set `Starter f_min = 1200`, `Starter f_max = 6000`: Single-Superhet starter **again proposed `IF = 1500.0 MHz` on `fs = 1.5 GSPS`** with amber `Nyquist collision(s): 1`. No Dual-Superhet card was offered. Added **`Single-Superheterodyne (Swept-LO Tuned IF)`** (8 stages) intending to fix its IF plan inside the workbench.
- **Step 4 (`Planes & Routes`):**
  - Corede ignored the `100–1200` / `1200–6000 MHz` sub-bands entered on Step 3 and defaulted `Seam (MHz)` to the arithmetic midpoint **`3050 MHz`**.
  - Changing `Seam (MHz)` to **`1200`** cleanly auto-updated both receiver route intervals (`[100, 1200)` and `[1200, 6000]`) and the routing preview. Set `Governing seam check = MDS step` (`<= 2 dB`), confirmed `Direct same-plane match to required plane` on both receivers, and clicked `Create & Evaluate Suite`.

### Phase 2: Initial SystemSuite Evaluation & Member Workbench Dive
- **`EVALUATE` (Run `b5c5ccc9c6d9`):** Reported `Provisional · estimated`, `Open obligations · 3`, **`0 failed · 3 provisional · 1 passed`**:
  - `MDS`: `-117.4 dBm` (`+2.41 dB` margin, limiting coordinate `2460 MHz @ +55 °C` on `Starter (single_superhet) 2`)
  - `SFDR3`: `90.67 dB` (`+15.67 dB` margin)
  - `Crossover MDS step`: `1.112 dB` (`+0.8876 dB` margin at `0.0 °C`)
  - `Allocated Centers`: `Pass`
  - `Open` (3): `Instantaneous Window`, `Phase Continuity Obligation`, `Chassis <= 45 W` (`Missing upper bounds for: Starter (direct_rf) 1, Starter (single_superhet) 2`).
  - Checking `Role = Diagnostic (0)` showed **0 diagnostic findings**. Switching to `RECEIVERS` showed two clean receiver cards (`Modeled DC: 8.00 W` and `6.30 W`) with **no warning indicators**.
- **Opened `Starter (single_superhet) 2` in Member Workbench (`Suite Context`):**
  - Top Governing banner read `Provisional · partial coverage` (`PARTIAL_TEMP_COVERAGE` on `MDS` and `SFDR3`). No Nyquist warning appeared on the banner or on the `adc1` card.
  - KPIs (`Ref: 1200.00 MHz`): Gain `19.30 dB`, NF `6.40 dB` (worst `6.67 dB @ 1501.1 MHz`), MDS `-117.57 dBm` (worst `-117.31 dBm @ 1501.1 MHz` — different from Suite's `-117.41 dBm @ 2460 MHz`), SFDR3 `90.68 dB`, ADC Headroom `+22.20 dB`, DC `3.15 W`.
  - Stage Bottleneck Table immediately showed `dsa1` (`34.8%`) and `if_amp` (`32.7%`) dominating Noise Figure (`67.5%` combined), while `mix1` (`73.8%`) dominated IIP3.
  - Expanding collapsed **`Solver AuditWarnings`** at the bottom revealed: `WARNING NYQUIST_DEAD_ZONE_COLLISION (adc1, 1500.00 MHz)`, `WARNING REACTIVE_MIXER_IMAGE_TERMINATION (mix1, max |Gamma_out,im|=0.860)`, `INFO GROUP_DELAY_UNAVAILABLE`, and `INFO COMPLIANCE_PARTIAL_TEMP_COVERAGE` (`+0C/+25C/+55C` vs `RequirementSpec [-40C, +85C]`).
  - **`Frequency Plan`** confirmed `IF1 = 1500 MHz (Nyquist Zone 3, fs=1500 MHz)` and flagged `[ADC_NYQUIST_BOUNDARY]` and `[IMAGE_OVERLAPS_RF]`, while `IF-Plan Spur & Image Trade` errored about `No valid fixed-LO IF1 plans in 2450–2470 MHz... raise IF1 Min/Max or use a tuned-IF mixer`.
  - **`RF Integrity Audits`** showed `In-RTBW Spurs: 934 / 948` (dominated by `1RF + 0LO` in-band feedthrough near 1500 MHz at ~29.6 dB suppression and `2RF - 1LO` folding to 0 Hz), `LPI / EMSEC: -48.6 dBm` (limit `-90 dBm`), and `Co-Site EW: Survivable: NO, POI Loss: 19.14%`.
  - **`Coherence & Array`**: Entered realistic mismatch (`Skew Tempco = 0.2 ps/°C`, CH2 `RF Delay = 0.05 ns`, `Clock Skew = 5 ps`). Metrics updated smoothly (`Max Total RMS AOA: 0.061° → 0.476°`, `Calibrated RX Floor: 0.008° → 0.472°`, `Min Ambiguity Margin: +27.64° → +12.02°`). Observed irrelevant `IF2 Delay` / `LO2` fields on Single-Superhet (and later confirmed `IF1`, `IF2`, `LO1`, `LO2` all still rendered on zero-mixer `Starter (direct_rf) 1`).

### Phase 3: Refining the Superheterodyne Chain & Checking Trades
- **Retuned `mix1` `Nominal IF Freq` from `1500` → `450 MHz` (before retuning `if_bpf`):**
  - Total chain gain collapsed from `+19.30 dB` to `-34.41 dB` (NF jumped to `57.64 dB`, `Governing: Fail`), accurately modeling stopband attenuation.
  - **Observed anomaly:** Schematic card `if_bpf` still read **`G_A -0.0 dB NF% 0%`**, while downstream `dsa1` read **`G_A -59.5 dB NF% 57%`**. Also observed the open right-hand Stage Editor Drawer overlapping and clipping `DC POWER`, `ADC HEADROOM`, `if_amp`, `bal1`, and the Budget table.
- **Retuned `if_bpf` to `420–480 MHz` and lowered `dsa1` from `4 dB` → `0 dB`:**
  - KPIs improved substantially: Gain `23.32 dB`, NF `4.24 dB` (worst `4.34 dB`), MDS `-119.73 dBm` (worst `-119.63 dBm @ 2640 MHz`), SFDR3 `92.05 dB`, ADC Headroom `+16.52 dB`.
  - **`Frequency Plan`** showed `IF1 = 450 MHz (Nyquist Zone 1)` and cleared `[ADC_NYQUIST_BOUNDARY]` (1 issue left: `[IMAGE_OVERLAPS_RF]`).
  - **`Spurs & Image`** dropped from `934 / 948` to `361 / 532` in-RTBW spurs.
  - **Contradiction observed:** `Solver AuditWarnings` now emitted **7 `WARNING`s (`Budget · adc1`: `NYQUIST_DEAD_ZONE_COLLISION`)** at `1500, 2250, 3000, 3750, 4500, 5250, 6000 MHz`.
- **Inspected `lna1` → `Attach .s2p / Replace Part`:** Clean modal supporting `Refine Same Part` vs `Replace with Different Part`, local `.s2p` upload, `Preview Impact`, `Apply & Compare Before/After`, and 3 bundled synthetic demo `.s2p` files (no browsable COTS catalog).
- **Ran Guided 1D Sweep (`Optimize & Compare`):** Swept `dsa1.attenuation_db` `0–20 dB` (11 pts) in ~1 s; shaded `4/11 Feasible` (`0–6 dB`) green; previewed `6 dB` with explicit `Suite Impact` summary before leaving `0 dB` intact.
- **Inspected `Sign-Off & Export`:** Revealed two severe diagnostic failures hidden from earlier screens: **`IMAGE_REJECTION = 19.40 dB` (`Fail`, `-50.60 dB` vs `>= 70 dB`)** — a direct consequence of 450 MHz IF putting the image `900 MHz` away inside `presel_bank`'s wide sub-bands — and **`MAX_LPI = -31.04 dBm` (`Fail`, `-58.96 dB`)**. Also confirmed no UI editor exists here to fix `PARTIAL_TEMP_COVERAGE` (`[-40C, +85C]`), and verified the live-generated Python `.model_copy` override script accurately captured all 3 edits.

### Phase 4: SystemSuite Sync, Chassis Power, Fork, Crossover Trade & Save
- **Auto-sync back to SystemSuite (`Run 6b971204c73b`):** Without clicking `Re-evaluate`, `EVALUATE` immediately reflected the improved superhet (`-119.67 dBm`), updated suite MDS to `-118.3 dBm` (`+3.344 dB`), shifted the limiting bottleneck to `Starter (direct_rf) 1` (`690 MHz @ +55 °C`), and updated `Crossover MDS step` to `1.069 dB`.
- **Authored Chassis Power Ledger (`SYSTEM`):**
  - Added shared resource `res_clk_bp` (`Clock & Backplane`, `clk_dist`, `included`) and 3 power entries (`8 ± 4 W`, `6.3 ± 3.7 W`, `12 ± 4 W`).
  - Hit the `Modeled` vs `Engineering Judgment` admission trap (detailed in Finding #5). Once set to `Engineering Judgment`, `Chassis <= 45 W` flipped to **`Pass` (`38 W <= 45 W`, `+7 W` margin, `supported`)**, though the `Nominal (W)` column in the summary table remained blank.
- **Fork → Move Crossover → A/B Trade Comparison (`REVIEW`):**
  - Forked Candidate A into `WB-ESM-2Ch (1.0G Seam)` (Candidate B).
  - Used `SYSTEM → Move Crossover (Joint Edit)` to move the seam from `1200 MHz` to `1000 MHz`. Candidate B immediately caught the preselector roll-off below 1200 MHz: `Crossover MDS step` failed at **`6.087 dB`** (`-4.09 dB` margin) and `MDS` failed at **`-112.3 dBm`** (`-2.68 dB` margin at `1000 MHz, +55 °C`), while keeping chassis power valid (`38 W Pass`).
  - Ran `REVIEW → A/B Trade Comparison` on A's frozen brief: cleanly rendered realized routing diffs, aligned governing matrix, window coverage diff, overlaid A/B MDS plot, independent extrema + paired `B − A` deltas (`0 to +6.087 dB`, `87/96` paired points with 9 candidate-specific breakpoint reasons), and committed Decision Note `select_a`.
- **Save & Standalone Comparison:** Clicked `Save Editable Suite`, cleanly downloading `WB-ESM-2Ch__100M-6G.corede-suite.json` (`77.0 kB`) and clearing the unsaved indicator. Inspected `Starter (direct_rf) 1` and standalone `New Design` Step 1 for comparison.

---

## 3. What Works Genuinely Well

Before cataloging defects, several aspects of Corede stand out as unusually strong compared to typical RF cascade spreadsheets and commercial chain calculators:

1. **Actionable Stage-by-Stage RF Diagnostics in the Member Workbench:** The 6 KPI cards (spot + worst-case coordinates), `Ref` frequency slider, RF Level Ladder, and Closed-Sum NF/IIP3 Bottleneck Table turn cascade math into immediate design decisions. Identifying `dsa1` + `if_amp` as 67.5% of NF took seconds.
2. **Real-Time Cascade Physics Fidelity:** Wave-recurrence/Redheffer star-product evaluation immediately caught our out-of-band IF filter stopband (`-53.7 dB` gain drop), the 1000 MHz crossover roll-off (`6.09 dB` step), reactive mixer image termination (`|Gamma_out,im| = 0.860`), and coherent delay/skew AOA degradation (`0.061° → 0.476°`).
3. **Frozen-Brief A/B SystemSuite Trade Comparison:** Forking a suite, executing a joint crossover move, comparing A vs. B on one frozen brief with paired `B − A` deltas, explicit grid-overlap accounting (`87/96`), overlaid traces, and recording a decision note is a genuinely strong engineering workflow.
4. **Live Member-to-Suite Propagation & Pre-Adoption Suite Impact:** Edits inside a member receiver automatically updated the parent SystemSuite and re-identified the new governing bottleneck (`Starter (direct_rf) 1 @ 690 MHz`). Similarly, 1D Sweep preview reported exact `Suite Impact` before adopting a point.
5. **Parameter-Level Provenance Visibility in the Stage Drawer:** Showing `Active NF source consumed`, per-field `Estimated / Unknown / Consumed` badges, `Clear to Unknown`, and `Refine Same Part` vs. `Replace with Different Part` `.s2p` workflows reflects deep RF metrology discipline.
6. **RF-as-Code Round-Trip:** Automatic generation of executable Python `.model_copy(...)` overrides matching interactive UI edits, plus clean `.corede-suite.json` save/download.

---

## 4. Prioritized Findings

Each finding separates **Directly Observed Behavior** (from the live browser session) from **Verified Root Cause** (post-observation source inspection) and **Impact & Recommendation**.

### P0 — Critical (Physics Correctness & Engineering Trust)

#### P0-1. False-Positive `NYQUIST_DEAD_ZONE_COLLISION` Warnings on Superheterodyne Receivers Contradict `Frequency Plan`
- **Directly Observed Behavior:** After retuning `Starter (single_superhet) 2` (`mix1` + `if_bpf`) to `IF = 450 MHz` (cleanly inside Nyquist Zone 1 of the `1500 MSPS` ADC, `0–750 MHz`), `Frequency Plan` confirmed `ADC Input = 450.00 MHz (Nyquist Zone 1, fs=1500 MHz)` and cleared `[ADC_NYQUIST_BOUNDARY]`. Simultaneously, `Solver AuditWarnings` on `Design & Ladder` emitted **7 `WARNING` rows (`Budget · adc1`)**: `NYQUIST_DEAD_ZONE_COLLISION` at `1500.00, 2250.00, 3000.00, 3750.00, 4500.00, 5250.00, 6000.00 MHz (+/- 37.50 MHz)` — all multiples of `fs/2 = 750 MHz` across the *RF* input span (`1200–6000 MHz`).
- **Verified Root Cause:** In `src/corede/engine/budget.py` (lines 546–567), the budget check labeled `# Direct-RF Nyquist zone boundary guard: k * f_s / 2` runs unconditionally against `band.f_low_hz..band.f_high_hz` (the RF band) even when the chain is a superheterodyne architecture whose ADC sees a downconverted IF.
- **Practical Impact:** Two views of the same workbench directly contradict each other on basic superheterodyne physics. Either engineers lose trust in Corede's warnings or they learn to ignore `NYQUIST_DEAD_ZONE_COLLISION` altogether — guaranteeing real collisions will be missed.
- **Recommendation:** Gate the RF-band Nyquist check in `budget.py` to Direct-RF topologies (0 active mixers), or map the check onto the ADC's actual input domain (IF span) for superheterodyne chains.

#### P0-2. Single-Superheterodyne Starter Synthesizer Creates a Fatal `IF = fs` Nyquist Dead-Zone Collision for `f_max >= 4.6 GHz`
- **Directly Observed Behavior:** On Wizard Step 3 (`Synthesize Estimated Starter`), entering `100–6000 MHz` or `1200–6000 MHz` caused the `Single-Superheterodyne (Swept-LO Tuned IF)` starter card to synthesize `IF = 1500.0 MHz` with `fs = 1.5 GSPS` — immediately flagging `Mapped IF (1480.0–1520.0 MHz) hits Nyquist boundary near 1500.0 MHz for fs=1.5 GHz` (aliasing the 40 MHz signal straight across DC) and placing the IF inside the RF passband (resulting in `934 / 948` in-RTBW mixer spurs and `1RF + 0LO` feedthrough at ~29.6 dB suppression).
- **Verified Root Cause:** In `src/corede/engine/budget.py` (lines 1070–1075), `if_center_sh = max(500e6, min(1.5e9, 0.25 * spec.f_max_hz + 350e6))` clamps to `1.5e9` for every `f_max >= 4.6 GHz`, while `adc_sh.fs_hz` is hardcoded to `1.5e9 if if_center_sh > 300e6 else 500e6`. Thus `IF == fs` (`k=2` Nyquist boundary) is guaranteed for every wideband superhet starter above 4.6 GHz.
- **Practical Impact:** A new engineer picking Corede's own recommended superheterodyne starter gets an unusable frequency plan out of the box.
- **Recommendation:** Choose `if_center_sh` (and/or `adc_sh.fs_hz`) to sit cleanly near the center of a Nyquist zone (e.g., `(n + 0.5) * fs/2`, such as `450–500 MHz` in Zone 1 or `1125 MHz` in Zone 2 for `fs = 1.5 GSPS`, and outside the RF span where possible), avoiding `k * fs/2` by at least `RTBW/2 + guard`.

#### P0-3. Critical Member-Level RF Failures & Warnings Are Invisible at the SystemSuite Level (and Buried in the Member Workbench)
- **Directly Observed Behavior:**
  - Before retuning `mix1`, `Starter (single_superhet) 2` had an active `NYQUIST_DEAD_ZONE_COLLISION` (`IF = 1500 MHz = fs`) and `REACTIVE_MIXER_IMAGE_TERMINATION` (`max |Gamma_out,im|=0.860`).
  - After retuning `mix1` to `IF = 450 MHz`, `Sign-Off & Export` revealed **`IMAGE_REJECTION = 19.40 dB` (`Fail`, `-50.60 dB` below 70 dB)** and **`MAX_LPI = -31.04 dBm` (`Fail`, `-58.96 dB`)**.
  - Across **both** states, SystemSuite `EVALUATE` showed `0 failed · 3 provisional`, `Diagnostic (0)`, and **zero** warning notices; `RECEIVERS` showed clean receiver cards with **zero** warning badges; and inside the Member Workbench itself, the top `Governing` banner and stage cards (`adc1`, `mix1`) showed **zero** visual indication of active `AuditWarning`s (which were hidden inside a collapsed `Solver AuditWarnings` accordion at the bottom of the page).
- **Practical Impact:** A systems engineer reviewing a SystemSuite `EVALUATE` dashboard can believe a multi-receiver partition is passing sensitivity/linearity with margin while one of its receivers is literally folding its IF onto DC or suffering 19 dB image rejection.
- **Recommendation:** Roll up member-level `AuditWarning` counts (critical/warning) and failing diagnostic audits onto: (a) each stage card with active warnings, (b) the Member Workbench top banner, (c) each receiver card in `RECEIVERS`, and (d) a dedicated **Member RF Health & Diagnostics** summary strip in SystemSuite `EVALUATE`.

#### P0-4. Reflective Stopband Filter Displays `G_A -0.0 dB` on Schematic While Pinning `-59.5 dB` Loss onto the Downstream Stage
- **Directly Observed Behavior:** Immediately after changing `mix1` IF from `1500` to `450 MHz` while `if_bpf` was still tuned to `1476–1524 MHz`, total chain `G_T` dropped from `+19.30 dB` to `-34.41 dB` (physically correct). However, on the Chain Schematic, `if_bpf` displayed **`G_A -0.0 dB NF% 0%`**, whereas the next stage (`dsa1`, a 4 dB attenuator) displayed **`G_A -59.5 dB NF% 57%`**.
- **Interpretation:** Under mismatched-source available gain $G_{A,k} = |S_{21,k}|^2(1-|\Gamma_{S,k}|^2) / (|1-S_{11,k}\Gamma_{S,k}|^2(1-|\Gamma_{\text{out},k}|^2))$, a nearly lossless reflective stopband filter reflects power back to its source rather than dissipating it, producing $|\Gamma_{\text{out},k}| \to 1$ and shifting the mismatch attenuation factor $(1-|\Gamma_{S,k+1}|^2)$ onto stage $k+1$.
- **Practical Impact:** Actively misleads engineers debugging a gain collapse—pointing directly at the wrong component (`dsa1`) while making the actual culprit (`if_bpf`) look like a 0 dB thru. Also, no diagnostic warned that `if_bpf`'s passband (`1476–1524 MHz`) no longer covered `mix1`'s `450 MHz` IF.
- **Recommendation:** Display per-stage incremental transducer gain $\Delta G_T$ (or $|S_{21}|$ / insertion loss alongside $G_A$ when $|\Gamma_{\text{out}}| > 0.7$) on schematic stage cards, and emit a clear warning when a filter passband is disjoint from its local domain signal frequency.

---

### P1 — High (Workflow Integrity, Consistency & Epistemic Rigor)

#### P1-1. Chassis Power Admission Inconsistency (`Modeled` Rejected While `Engineering Judgment` Gets Unqualified `Pass`) & Discarded Nominal Value
- **Directly Observed Behavior:**
  1. Using Corede's own `Fill from receiver modeled DC power (Modeled · Nominal)` button and setting `Uncertainty ±` with `Uncertainty admissible as bound` checked resulted in `No governing credit` and the puzzling message: *"Power entry uses Modeled origin with 'nominal' bound; Modeled entries cannot establish hard upper bounds and require a Nominal value for a provisional nominal estimate"* — even though a Nominal value (`8 W`, `6.3 W`) had been entered.
  2. Switching `Origin` from `Modeled` to **`Engineering Judgment`** (still completely unmeasured) immediately promoted `Chassis <= 45 W` (`38 W <= 45 W`) to green **`Pass` (`Basis / Qualification: supported`)** — higher epistemic standing than `MDS` and `SFDR3` (`Provisional · estimated`).
  3. In the `EVALUATE` `Chassis power values by condition` table, the **`Nominal (W)` column was blank** despite all three entries being `Bound Kind = Nominal` (`8 + 6.3 + 12 = 26.3 W`).
- **Verified Root Cause:**
  - In `src/corede/engine/suite_eval.py` (`power_entry_bounds`, lines 825–829), when `bound_kind == "nominal"` and `uncertainty_admissible_as_bound` is `True`, it returns `(lo, hi, None)` — discarding `e.power_w` (`nom_v = None`). That both breaks the `Modeled` provisional-nominal fallback and leaves `Nominal (W)` blank in the table.
  - In `_origin_admitted` (lines 372–379) and line 1085, `engineering_judgment` is admitted for hard bounds (`allow_modeled=False`) and returns `ComplianceStatus.PASS` (`supported`) whenever `eff_hi <= max_power_w`.
- **Practical Impact:** Engineers get trapped by the tool's own autofill button, see a contradictory error demanding a nominal value they already entered, lose visibility of their `26.3 W` nominal subtotal, and receive an unqualified green `Pass` from unmeasured engineering guesses while physics-modeled DC is rejected.
- **Recommendation:** Preserve `e.power_w` as `nom_v` even when `uncertainty_admissible_as_bound=True` (return `(lo, hi, e.power_w)`). Distinguish measured upper bounds (`Pass / supported`) from unmeasured `Engineering Judgment` declarations (`Provisional · declared` or similar), and clearly explain in the dialog why `Fill from receiver modeled DC power` produces a provisional nominal estimate rather than a hard bound.

#### P1-2. `Suite Context` Fails to Project Suite Temperature Corners onto Member `RequirementSpec`, Causing Unfixable `PARTIAL_TEMP_COVERAGE`
- **Directly Observed Behavior:** Our SystemSuite was configured with temperature corners `0, 25, 55 °C`. Yet inside the Member Workbench (in `Suite Context` mode) for *both* `Starter (direct_rf) 1` and `Starter (single_superhet) 2`, every metric (`MDS`, `SFDR3`, `SFDR2`, `FIXED_SPUR_SFDR`, `IMAGE_REJECTION`) was marked `Provisional · partial coverage` with `COMPLIANCE_PARTIAL_TEMP_COVERAGE: Evaluated temperature corner(s) +0C/+25C/+55C do not span RequirementSpec [-40C, +85C]`. No UI control existed on `Sign-Off & Export` or elsewhere in the Member Workbench to change `[-40C, +85C]`.
- **Verified Root Cause:** In `src/corede/ui/session.py` (`build_suite_member_eval_inputs`, lines 677–683), `spec_upd` projects `f_min_hz`, `f_max_hz`, `rbw_hz`, `rtbw_hz`, `ref_snr_db`, and MDS/SFDR3 limits from the active suite service, but **omits `t_min_c` / `t_max_c` (or `target_temp_scopes`)** from the active case's `sampled_temp_corners_c`.
- **Practical Impact:** Pollutes the member compliance banner (`Why provisional?`) with a phantom temperature-coverage mismatch that contradicts the suite brief and cannot be cleared by the user.
- **Recommendation:** Project `t_min_c = min(corners)` and `t_max_c = max(corners)` (and corresponding target temperature scopes) in `build_suite_member_eval_inputs` when `Suite Context` is active.

#### P1-3. `IF-Plan Spur & Image Trade` Runs Fixed-LO Math on `tuned_if` Mixers
- **Directly Observed Behavior:** On `Frequency Plan` for `Starter (single_superhet) 2` (`mix1` explicitly configured as `tuned_if (high-side, diff)`), the `IF-Plan Spur & Image Trade` card defaulted to `IF1 Min = 2450 MHz`, `IF1 Max = 2470 MHz`, `Step = 10 MHz`, and displayed an amber error: *"No valid fixed-LO IF1 plans in 2450–2470 MHz for the 1200–6000 MHz RF span (fixed-LO requires IF1 center > 2400 MHz to keep IF positive across the full span; raise IF1 Min/Max or use a tuned-IF mixer)."*
- **Verified Root Cause:** `src/corede/ui/freq_plan_view.py` (lines 218–300) computes `min_valid_fixed_if_mhz = half_span_mhz + 50.0` (`2450 MHz` for `1200–6000 MHz`) and invokes fixed-LO `sweep_if_plan` regardless of `m1.lo_mode == "tuned_if"`.
- **Practical Impact:** Renders the IF-plan trade tool broken and self-contradictory for the exact swept-LO superheterodyne architecture Corede's own wizard synthesizes.
- **Recommendation:** Support `tuned_if` candidate IF sweeps (where LO tracks `RF ± IF1` and IF1 can validly sit anywhere inside ADC Nyquist zones, e.g., `100–750 MHz`), or explicitly detect `lo_mode == "tuned_if"` and adapt defaults and solver behavior accordingly.

#### P1-4. Grid-Resolution Discrepancy Between SystemSuite (`EVALUATE`/`RECEIVERS`) and Member Workbench (`Suite Context`)
- **Directly Observed Behavior:** For the exact same receiver (`Starter (single_superhet) 2`) under the same suite context:
  - Initial state: SystemSuite reported `Worst MDS = -117.41 dBm @ 2460 MHz` (`plan of 30 coordinates × 3 corners`), while Member Workbench reported `Worst MDS = -117.31 dBm @ 1501.1 MHz`.
  - Post-edit state: SystemSuite reported `Worst MDS = -119.67 dBm`, while Member Workbench reported `Worst MDS = -119.63 dBm @ 2640 MHz`.
- **Interpretation:** The wizard builds the suite service with a coarse linear `SampleGridSpec(n_points=11)` plus breakpoints (`30` total points across `100–6000 MHz`), whereas Member Workbench evaluates on an adaptive grid refined around switched-bank/filter transitions (`1501.1 MHz`).
- **Practical Impact:** Here the difference was only 0.04–0.10 dB, but for sharper preselector filter-bank crossovers or narrowband notches, a coarse suite grid can completely miss a multi-dB degradation that the member workbench detects—and seeing two different "Worst MDS" numbers for the same receiver undermines confidence.
- **Recommendation:** Include member filter/switched-bank transition breakpoints automatically in the SystemSuite evaluation grid (or clearly label the Suite grid resolution vs. Member adaptive grid and flag when a member's adaptive worst-case exceeds the suite sample-grid worst-case).

#### P1-5. Wizard Step 4 (`Planes & Routes`) Discards Receiver Sub-Bands Explicitly Authored on Step 3
- **Directly Observed Behavior:** On Step 3, I deliberately synthesized `Starter (direct_rf) 1` for **`100–1200 MHz`** and `Starter (single_superhet) 2` for **`1200–6000 MHz`**. Advancing to Step 4 ignored those sub-bands and defaulted `Seam (MHz)` to **`3050 MHz`**, assigning `[100, 3050)` to the 3.0 GSPS Direct-RF receiver (way above its 1.5 GHz Nyquist boundary and 1200 MHz filter!). *(Positively, once I manually changed `Seam (MHz)` to `1200`, both `f_hi` and `f_lo` auto-updated cleanly.)*
- **Verified Root Cause:** `src/corede/ui/suite_wizard.py` (`_sync_route_defaults`, lines 515–518) computes `seam = lo + (hi - lo) / 2` without consulting the `f_min_hz`/`f_max_hz` intervals of the added receivers.
- **Practical Impact:** Unnecessary rework and a trap for users who click straight through Step 4 expecting their Step 3 sub-bands to be respected.
- **Recommendation:** Seed Step 4 route intervals and default crossover seam from the added receivers' own frequency bands when they form a contiguous or overlapping partition (e.g., `1200 MHz` from `[100, 1200]` + `[1200, 6000]`).

---

### P2 — Medium (Significant Usability, Layout & Completeness Friction)

#### P2-1. Open Right-Hand Stage Editor Drawer Clips KPI Cards, Schematic Stages, and Tables
- **Directly Observed Behavior:** Clicking any stage card (e.g., `if_bpf`) at `1440×900` opened the right-hand drawer overlapping the main content without reflowing it: `DC POWER` disappeared completely behind the drawer, `ADC HEADROOM` was half-clipped, `if_amp` and `bal1` were cut off past the right edge of the schematic with a dangling connector, and the Budget table clipped `Ext Noise Limited` mid-word.
- **Impact:** Makes live parameter tweaking while watching KPIs/schematic awkward—you have to close the drawer after every edit just to see `DC POWER`, `ADC HEADROOM`, or downstream stages.
- **Recommendation:** Reflow the main content container horizontally when the drawer opens (or make the schematic horizontally scrollable with flexible KPI grid columns) and pin `Apply Changes` / `Reset` to a sticky drawer footer.

#### P2-2. Schema-Heavy Modal Friction & Raw Internal IDs Across `SYSTEM`, `BRIEF`, and Wizards
- **Directly Observed Behavior:**
  - Authoring a 3-owner chassis power budget required adding a `Shared Hardware Resource` (`res_clk_bp`, `clk_dist`, `included`) and then filling **three separate 12-field modals** (`Entry ID`, `Scope`, `Owner ID`, `Config`, `Evidence Case`, `Conditions`, `Bound Kind`, `Origin`, `Source Citation`, `Zero-draw`, `Applies to envelope`, `Nominal`, `Uncertainty ±`, `Uncertainty admissible as bound`).
  - Raw internal identifiers leak into user-facing prose everywhere: `p_ant`, `b_chassis`, `c_main`, `svc_main`, `cfg_steady`, `al_1_inst_rx1`, `inst_rx1/if_inst_rx1`, `def_rx1_2128`, `dwell_nom`, `tuned_if`, `nyquist_digital_folding`, `adc_clipping_headroom`.
  - Route `Priority: 1` vs `Priority: 2` has no inline hint explaining whether higher or lower number wins at a shared endpoint.
- **Impact:** Steep cognitive overhead for RF engineers who think in bands, receivers, and watts rather than relational-schema foreign keys.
- **Recommendation:** See Section 5 for a concrete, low-risk presentation simplification that keeps the exact underlying data model intact.

#### P2-3. SystemSuite `EVALUATE` Table Density, Monochrome Statuses & Limited Plot Metrics
- **Directly Observed Behavior:**
  - The 7-row `Requirements & Obligations Matrix` filled the entire `1440×900` first fold (pushing all performance plots below the fold) because Column 2 repeated the 4–6 line string `Wideband Search & DF / 100 MHz-6 GHz Coherent Acquisition / Antenna Connector` verbatim on every row—even when already filtered to that exact Case/Service.
  - `Status` cells (`Open`, `Provisional · estimated`, `Pass`, `Fail`) rendered as unstyled black text rather than color-coded badges.
  - The Service Performance Plot `Metric` dropdown offered only **`MDS`** and **`SFDR3`** (no stitched wideband **`NF`** or **`Gain (G_T)`**, and no log-frequency axis for multi-decade bands like 100 MHz–6 GHz).
  - The `Chassis power values by condition` table hid its `Status` (`Pass`) column behind a horizontal scrollbar due to two empty columns (`Nominal (W)`, `Incomplete nominal subtotal (W)`).
- **Recommendation:** Hide redundant Case/Service text when single-scoped, color-code matrix status pills, add `NF` and `Gain` + log-X toggle to the suite plot, and fix the Chassis Power table column sizing/nominal display.

#### P2-4. Mixer-Only IF/LO Controls Displayed on Zero-Mixer Direct-RF and Single-Superhet Receivers in `Coherence & Array`
- **Directly Observed Behavior:** On `Starter (direct_rf) 1` (0 mixers), `Coherence & Array` still displayed editable `IF1 Delay (ns)`, `IF2 Delay (ns)`, `LO1 Distribution Tree`, and `LO2 Distribution Tree` controls (plus the static chip `Dispersion: f_ADC_in (clock skew) vs RTBW/2 (IF group delay)`). On `Starter (single_superhet) 2` (1 mixer), `IF2 Delay (ns)` and `LO2 Distribution Tree` still appeared.
- **Impact:** Visual clutter and potential confusion about whether entering an IF/LO delay on a Direct-RF chain has any effect.
- **Recommendation:** Conditionally hide `IF1`/`LO1` controls when active mixers == 0, and hide `IF2`/`LO2` controls when active mixers < 2.

#### P2-5. Limited In-UI COTS Component Library & Ambiguous Fixed-Spur vs. Mixer-Spur Labeling
- **Directly Observed Behavior:**
  - `Attach .s2p / Replace Part` provided local `.s2p` upload plus only 3 bundled synthetic demo `.s2p` files—there is no browsable in-UI COTS parts library (LNAs, mixers, filters, ADCs) for swapping real parts while iterating.
  - On `RF Integrity Audits → Spurs & Image`, the summary chip `Worst Fixed-Spur SFDR: 88.0 dB` sits directly above a mixer-product table showing `1RF + 0LO` suppression of `29.6 dB` (at `-30 dBm` RF), without clearly labeling `88.0 dB` as the *ADC fixed-spur* floor versus *mixer intermodulation/feedthrough* suppression.
  - On `Frequency Plan`, there is no graphical frequency/Nyquist-zone spectrum plot—only text/table readouts—and the starter synthesizer offers no Dual-Superhet option at or below 6 GHz (`f_max <= 6 GHz` omits it, even if an engineer wants an up-converting dual-superhet to eliminate image overlap across 100 MHz–6 GHz!).
- **Recommendation:** Clarify `ADC Fixed-Spur SFDR` vs `Mixer Spur Suppression` labels; add a compact visual RF/LO/IF/Image/Nyquist-zone bar plot to `Frequency Plan`; consider exposing Dual-Superhet as an optional starter card below 6 GHz for wide-octave image-free plans; and consider surfacing bundled COTS YAML part templates inside the stage picker.

---

### P3 — Low (Visual Polish & Minor Friction)

1. **Schematic Card Wrapping & Redundant Text:** At 10 blocks (`Starter (single_superhet) 2`), cards wrap onto two disconnected rows with a dangling horizontal connector on row 1; stage cards print identical `id` and `name` twice (`lim1 / lim1`, `lna1 / lna1`); `switched_bank` badge wraps onto a second line on `presel_bank`; and `+ Restore / Add ADC` remains visible even when an ADC endpoint is already present.
2. **A/B Overlay Plot Trace Colors & Decision Input:** On `A/B Trade Comparison`, all three Candidate B temperature corners (`+0/+25/+55 °C`) share the exact same solid blue color, and all three Candidate A corners share the exact same dashed gray—making corners indistinguishable without hovering. `A seam 1200 MHz` / `B seam 1000 MHz` labels slightly crowd the data spike, and `Decisive Requirement (optional)` is a free-text field instead of a dropdown of requirement IDs/labels.
3. **Minor UI Details:**
   - Run ID appears twice ~50 px apart in `EVALUATE` with different truncation lengths (`Run b5c5ccc9c6` vs `Run: b5c5ccc9c6d9`).
   - `Inspect mix1` link on `Frequency Plan` renders in very small font (~8–9 px).
   - `- Remove Channel...` button on `Coherence & Array` truncates with ellipsis.
   - Wizard Step 2 displays both `Corners (°C)` and `Dwell temperature (°C)` without explaining how they differ (sampled targets vs. centered-window/power dwell condition).
   - `Guided 1D Sweep` has no explicit `Clear / Cancel Preview` button after `Preview Point`.
   - `Chassis Power Bounds vs. Limit` renders `Limit (W)` as a tiny floating red dot rather than a horizontal dashed threshold line matching the MDS plot next to it.

---

## 5. Fundamental UI/UX Architecture Critique (First-Principles Evaluation)

Stepping back from individual bugs, **why** did the Member Workbench feel intuitive and productive while the SystemSuite workflow felt noticeably heavier?

### Diagnosis: Two Unequal Interaction Paradigms
Corede currently couples:
- A **domain-native RF workbench** (Member Workbench: visual chain, KPI strip, frequency slider, level ladder, bottleneck Pareto, 1D sweep), with
- A **schema-mirrored verification database UI** (SystemSuite `BRIEF` / `SYSTEM` / `EVALUATE`: separate CRUD modals for `PhysicalRFPlane`, `SharedResource`, `Allocation`, `Handoff`, `ChassisPowerEntry`, `WindowObservation`, exposing internal IDs and relational plumbing directly to the engineer).

Crucially, **I do *not* believe Corede should discard its SystemSuite concepts** (physical reference planes, `Provisional` vs `Pass` vs `Open`, frozen-brief A/B comparisons, explicit power bounds). Those concepts solve real RF systems-engineering failures—such as confusing board-input MDS with antenna-port MDS, or silently hiding unmeasured assumptions. Merging `New Design` and `New SystemSuite` or dumbing down the epistemic model would be a mistake.

Instead, there are **four high-confidence structural UI/UX improvements** that keep 100% of Corede's engineering rigor and data model while making the workbench dramatically faster, clearer, and more trustworthy:

1. **Make RF Health a First-Class Cross-Layer Signal (Eliminate the Suite/Member Blind Spot):**
   - Right now, SystemSuite `EVALUATE` treats member receivers almost like black-box MDS/SFDR3 calculators. That allows catastrophic RF defects (`IF = fs` Nyquist collision, `19.4 dB` image rejection, reactive image termination) to hide behind `0 failed`.
   - **Structural fix:** Promote a unified **RF Health Rollup** across all layers: warning/failure badges on schematic stage cards → Member Governing banner → `RECEIVERS` cards → SystemSuite `EVALUATE` ("Member RF Warnings & Audits" strip alongside the Requirements Matrix). Keep governing obligations distinct from advisory member diagnostics so epistemic rigor stays intact, while guaranteeing an engineer can never miss a broken receiver at the system view.

2. **Replace Schema-Mirrored Modals on `SYSTEM` with Inline Domain Worktables (Progressive Disclosure):**
   - Today, configuring a 2-receiver partition and a 3-row power budget feels like populating database foreign keys.
   - **Structural fix:** Keep the exact Pydantic schema underneath, but present:
     - **Frequency Partition & Crossovers** as a visual horizontal band-allocation bar + compact inline table (`Receiver | Start (MHz) | Stop (MHz) | Priority | Seam Check`), with a single "Drag/Edit Seam" control rather than separate `Allocation` rows, `Handoff` records, and raw `al_1_inst_rx1` / `if_inst_rx1` references.
     - **Chassis Power Budget** as a single inline spreadsheet-style table pre-populated with every `included` receiver (showing its live modeled DC in a read-only reference column!) plus `+ Add Subsystem`, with columns `Owner | Modeled DC | Nominal (W) | Upper Bound (W) | Basis | Citation` — tucking multi-case `Config`/`Condition`/`Envelope`/`Entry ID` fields into an expandable "Advanced Scope" drawer only when needed.

3. **Rebalance `EVALUATE` Around Visual Engineering Decisions First:**
   - On `1440×900`, the engineer shouldn't have to scroll past a full screen of wrapped monochrome prose just to see the 100 MHz–6 GHz MDS curve.
   - **Structural fix:** Make the Obligations Matrix compact (eliminate repeated Case/Service/Plane strings when filtered to one scope; use compact color-coded status pills), place the stitched wideband performance plot (expanding `Metric` to `MDS`, `SFDR3`, `NF`, `Gain` + log-frequency toggle) immediately visible in the top half or side-by-side layout, and surface Member RF Warnings right beside it.

4. **Make the Member Workbench Live-Editing Loop Non-Clipped and Self-Consistent:**
   - Ensure the Stage Editor Drawer reflows the workspace instead of overlapping KPIs and downstream stages; keep the signal chain as one continuous scrollable/zoomable flow with warning badges and clear reflective-filter attribution; and keep `Suite Context` 100% consistent with the parent suite (temperature range, adaptive breakpoints, and superhet-aware Nyquist checks).

---

## 6. Review Scope & Limitations

To maintain strict transparency about what was and was not verified firsthand:

- **Directly tested in the browser:** Project Hub, `New SystemSuite` 4-step wizard (custom build from scratch), `BRIEF`, `SYSTEM`, `RECEIVERS`, `EVALUATE`, `REVIEW` (`Current Run & Fork`, `A/B Trade Comparison`, `Commit Decision Note`), `Move Crossover (Joint Edit)`, `Add Shared Hardware Resource`, `Add/Edit Chassis Power Entry`, `Save Editable Suite` download, Member Workbench (`Design & Ladder`, `Frequency Response & Budget`, `Frequency Plan`, `Optimize & Compare` Guided 1D Sweep, `RF Integrity Audits`, `Coherence & Array`, `Sign-Off & Export`), Stage Editor Drawer (`mix1`, `if_bpf`, `dsa1`, `lna1`), and `New Design` Step 1.
- **Not exercised end-to-end in the browser:**
  - Uploading a real local `.s2p` / `.s1p` Touchstone file or bench NF `.csv` file (inspected the attachment dialog only; did not execute a file upload).
  - Authoring a `WindowObservation` or closing the `Phase Continuity Obligation`.
  - Creating a `Simultaneous Independent` operating case (two simultaneous services/tuners).
  - Running a `2D Pareto Sweep`, `Gain Leveler`, `Monte Carlo (N=1000)`, or adding a persisted `AGC State`.
  - Re-opening an exported `.suite-replay.json` under `REVIEW → Strict Replay` or opening an exported Offline HTML report.
  - Loading the built-in `Try a modeled system` tutorial or `examples/coherent_bench/bench-a.corede-suite.json`.
  - Inspecting responsive behavior on smaller laptop viewports (e.g., `1280×720`) or dark mode.

---

## 7. Top-Impact Improvements (Prioritized Action Plan)

If the team focuses on the highest-leverage fixes first, these **6 items** would deliver the biggest jump in engineering trustworthiness and usability:

1. **Fix `budget.py` superheterodyne Nyquist false positives (P0-1) and starter `IF = fs` collision (P0-2):** Restores immediate physics credibility on the very first wideband superheterodyne chain a user builds.
2. **Surface Member RF Warnings & Failing Audits at the SystemSuite & Stage-Card Levels (P0-3):** Eliminates the single biggest engineering safety blind spot in the current workbench.
3. **Fix Reflective-Filter Stage Attribution on Schematic Cards (P0-4):** Stops the UI from blaming an attenuator for `-59.5 dB` when an upstream filter is out of band.
4. **Fix `power_entry_bounds` Nominal Preservation & Rationalize `Modeled` vs. `Engineering Judgment` Admission (P1-1), plus Inline Power Budget Table (P2-2):** Fixes a baffling epistemic trap and eliminates the clunkiest modal workflow in `SYSTEM`.
5. **Project Suite Temperature Corners onto Member `RequirementSpec` (P1-2) and Support `tuned_if` in `IF-Plan Spur & Image Trade` (P1-3):** Removes two immediate contradictions inside the Member Workbench.
6. **Preserve Step 3 Receiver Sub-Bands into Step 4 (P1-5), Tighten `EVALUATE` Matrix/Plots (P2-3), and Fix Stage Drawer Clipping (P2-1):** Smooths the highest-frequency daily UI interactions from wizard creation through iterative tuning.
