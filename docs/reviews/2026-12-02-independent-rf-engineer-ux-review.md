# Independent Hands-On RF Engineer & UI/UX Review of Corede

- **Date:** 2026-12-02
- **Reviewer Perspective:** RF Systems Engineer (first-time user of Corede)
- **Primary Interface Tested:** Live NiceGUI Browser Workbench (`http://127.0.0.1:8080`, `1440×900` viewport), launched via `uv run corede ui --host 127.0.0.1 --port 8080`
- **Scope:** End-to-end creation, configuration, evaluation, refinement, architectural trade, comparison, and export of a new coherent multi-receiver **SystemSuite** (`S-C Band Coherent DF Receiver (0.5-6 GHz)`), plus targeted inspection of the standalone `New Design` wizard and targeted source verification of observed discrepancies.
- **Code / Test Modifications:** None.

---

## Executive Summary

Corede already has the **physics core and member-level RF engineering workbench of a genuinely serious tool**, paired with an **unusually principled attitude toward provenance and evidence** (refusing to conflate estimated starters with measured hardware, separating IEEE 290 K noise from operating antenna noise, preserving mismatched complex terminations, and flagging reactive mixer image terminations). Within minutes of opening a receiver in the **Member Workbench**, an RF engineer can read a stage-by-stage level ladder, spot the dominant NF% and IIP3% bottlenecks on the stage cards, run a 1D parametric sweep across temperature corners, preview both local and suite-wide impact, and adopt a real design improvement with full undo and traceable run IDs.

However, **Corede currently feels like two different applications stitched together**:

1. **The Member Workbench (`Design & Ladder`, `Frequency Plan`, `Optimize & Compare`, `RF Integrity Audits`, `Coherence & Array`, `Sign-Off & Export`)** is a full-width, visual, high-signal RF engineering environment that genuinely accelerates real receiver design.
2. **The SystemSuite Shell (`BRIEF`, `SYSTEM`, `RECEIVERS`, `EVALUATE`, `REVIEW`)** behaves like a cramped, form-heavy formal-verification ledger (`1000px` centered column on a `1440px` monitor, legalistic "obligation / admissible pairs" jargon, no real RF system block diagram) whose governing scope is **too narrow** to reflect whether a coherent receiver system actually works.

Most importantly, hands-on engineering use uncovered **concrete trust-eroding defects** that an RF engineer will hit on day one:
- **Three mutually contradictory Top-Down Budgets** (`Min IIP3 = -30.48 dBm` in `SYSTEM`, `-22.50 dBm` in `Member Workbench`, and `Max NF = 6.0 dB / Min IIP3 = -23.0 dBm` in `+ New Receiver`) for the exact same service.
- **A self-contradictory 1D Parametric Sweep plot** whose green "Feasible" shading (`14/16 Feasible`) covers `dsa1 = 13 dB` while Subplot 3 of the exact same figure plots `MDS Margin < 0 dB` at `x = 13 dB` (matching the table's `13/16 PASS`).
- **Silent hiding of catastrophic member RF failures at the suite level:** the SystemSuite reported `0 failed` while its primary high-band receiver had a **`-50.63 dB` Image Rejection failure (`19.37 dB` vs `>= 70 dB`)** and a **`-59.13 dB` LPI/EMSEC failure (`-30.87 dBm` vs `<= -90 dBm`)** because SystemSuite requirements only govern `MDS` and `SFDR3`.
- **A post-wizard architectural dead end:** when trying to fix the 19.4 dB image rejection by swapping the Single-Superhet for a `Dual-Superheterodyne` starter, `+ New Receiver -> Estimated Starter` omits `Dual-Superheterodyne` entirely (even though Step 3 of the Setup Wizard offered it).
- **A misleading green `+27.56°` Ambiguity Margin** on a 2-antenna, 0.5 m baseline at 6 GHz (`d = 10λ`), caused by clamping the ambiguity threshold floor at `30°`.
- **An A/B Trade Comparison `Paired Δ range: 0 to 0 dB`** when moving a crossover seam from `1800` to `1750 MHz`, because candidate-specific seam points are dropped as "unpaired" instead of evaluated on the union grid.

**Overall Readiness Verdict:** **Strong prototype / early internal engineering tool for single-receiver chain design and exploratory trade studies; not yet ready for unsupervised, sign-off-grade multi-receiver SystemSuite engineering** until the numerical budget contradictions, sweep/comparison integrity bugs, suite-level RF health rollup, and SystemSuite UX friction are resolved.

---

## 1. Engineering Objective & Actual Hands-On Journey

Rather than following a canned tutorial, I approached Corede with a realistic RF systems engineering task:

> **Objective:** Design and evaluate a two-receiver, 2-channel coherent DF receiver SystemSuite covering **500–6000 MHz** over **-40 / +25 / +70 °C** (`RBW = 10 kHz`, `RTBW = 40 MHz`, `Ref SNR = 10 dB`, `20 MHz` instantaneous window with `2 MHz` edge guards, `Chassis <= 35 W`), targeting **`MDS <= -110 dBm`**, **`SFDR3 >= 65 dB`**, **`ADC Headroom >= 6 dB`**, and **`Crossover MDS step <= 2 dB`**. Partition into a low-band Direct-RF receiver and a high-band Superheterodyne receiver with overlap around 1.7–1.9 GHz so the crossover can be traded, refine receiver bottlenecks, and run an A/B comparison on a frozen brief.

### Chronological Journey Log

1. **Project Hub & Setup Wizard (`New SystemSuite`):**
   - Landing page loaded cleanly (`0` console/network errors). Distinguished `New SystemSuite` vs `New Design` clearly.
   - **Step 1 (`Brief & Planes`):** Entered suite name, engineering question, revision `PDR-0.1`, plane `Antenna Connector`, and `Receiver Chassis <= 35 W`. Inspected `Advanced Identifiers` (`p_ant`, `b_chassis`).
   - **Step 2 (`Case & Service`):** Entered `-40, 25, 70 °C`, `500–6000 MHz`, `10 kHz RBW`, `40 MHz RTBW`, `41` base points, `Centered Window = 20 MHz`, `MDS <= -110 dBm`, `SFDR3 >= 65 dB`, and checked `Track Open External Phase Continuity Obligation`. Setting a non-zero centered window dynamically revealed 3 fields and blocked `NEXT` with a clear red banner until `Window acceptance criterion *` was filled (`<= 2 dB passband flatness, no ADC clipping or aliasing`, edge guard `2 MHz`). Notably, **no blocker power (`max_blocker_dbm`), ADC headroom target, image rejection target, or array channel count appeared anywhere in the wizard**.
   - **Step 3 (`Receivers`):** Initially at `500–6000 MHz`, the Direct-RF card immediately flagged `Nyquist collision(s): 3` near `2, 4, 6 GHz` for `fs = 4 GSPS` — **genuinely useful live RF guidance**. Lowering `Starter f_max` to `1900 MHz` dynamically re-synthesized the Direct-RF starter (`fs = 4.75 GSPS`, `Nyquist clean across band`). Added:
     - `Starter (direct_rf) 1` (`500–1900 MHz`, `4.0 W/ch`, `8.0 W × 2 ch`)
     - `Starter (single_superhet) 2` (`1700–6000 MHz`, `3.1 W/ch`, `6.3 W × 2 ch`, `IF = 375 MHz`, `fs = 1.5 GSPS`)
   - **Step 4 (`Planes & Routes`):** Corede automatically detected the `1700–1900 MHz` overlap and proposed a `1800 MHz` seam. Enabled `Governing seam check = MDS step (<= 2 dB)` and checked `Direct same-plane match to required plane` on both receivers (noting that leaving these unchecked by default would have kept MDS/SFDR3 `Open`). Clicked `CREATE & EVALUATE SUITE`.

2. **First Suite Evaluation (`EVALUATE`, `BRIEF`, `SYSTEM`):**
   - Evaluated cleanly (`Run ad308783a0f1`, `Provisional · estimated`, `Open obligations · 3`, `0 failed · 3 provisional · 1 passed`):
     - `MDS`: `-117 dBm` (`+7.03 dB` margin)
     - `SFDR3`: `90.59 dB` (`+25.59 dB` margin)
     - `Crossover MDS step`: `0.902 dB` (`+1.10 dB` margin at `1800 MHz, -40 °C`)
     - `Chassis <= 35 W`: **`Open`** (`Missing upper bounds for: Starter (direct_rf) 1, Starter (single_superhet) 2`) despite Step 3 already displaying `8.0 W` and `6.3 W`.
     - `Instantaneous Window` and `Phase Continuity Obligation`: `Open`.
   - Expanding the collapsed amber `Member RF Health Warnings & Advisories (3 non-governing diagnostics)` immediately revealed a major RF architecture flaw on `Starter (single_superhet) 2`:
     - `REACTIVE_MIXER_IMAGE_TERMINATION` (`max |Gamma_out,im| = 0.749`)
     - `IMAGE_OVERLAPS_RF` (image band `2550–6750 MHz` overlaps RF `1800–6000 MHz`)
     - `LOW_IMAGE_REJECTION` (`19.4 dB at 2150.0 MHz`)
   - Inspected `BRIEF` and all 3 `SYSTEM` sub-tabs (`Architecture & Routing`, `Planes & Interfaces`, `Power & Evidence`). Discovered the `SYSTEM` Top-Down Budget reported `Max NF 13.98 dB` and `Min IIP3 -30.48 dBm` (which immediately looked 8 dB too loose by hand calculation), and solved the Chassis Power mystery (`Upper (W)` is locked behind `Origin = Modeled` until switched to `Eng. Judgment` or `Measured`).

3. **Deep Dive & Engineering Refinement in Member Workbench (`Starter (single_superhet) 2`):**
   - Opened `Starter (single_superhet) 2` via `RECEIVERS -> Open in Member Workbench`.
   - **`Design & Ladder`:** Immediately saw why NF was `6.59 dB` (`6.95 dB` worst): `dsa1` contributed **`35%` of NF** and `if_amp` contributed **`31%` of NF** because cumulative front-end gain ahead of `if_amp` was `-1.2 dB`. Also noted `ADC Headroom = +21.10 dB` driven by a default `-30 dBm` blocker.
   - **Stage Drawers (`presel_bank`, `mix1`, `lna1`):**
     - `presel_bank` explained the 19.4 dB image rejection: its 3 auto-generated sub-bands (`1700–2975`, `2975–5206.25`, `5206.25–6000 MHz`) are wider than `2 × IF = 750 MHz`, so the image falls inside the active preselector passband.
     - `lna1 -> Attach .s2p / Replace Part` revealed a thoughtful progressive-fidelity modal (`Refine Same Part` vs `Replace with Different Part`, origin selector, `Preview Impact`, `Apply & Compare Before/After`) with local upload and 3 synthetic demo `.s2p` files (no searchable COTS library browser).
   - **`Frequency Plan`:** Interactive RF/LO/IF/Image probe and Nyquist map worked well. Ran **`IF-Plan Spur & Image Trade`** (`150–637.5 MHz`, `High & Low`), which ranked 8 candidate plans with `Adopt Plan` buttons and proved no 1st-Nyquist IF rescues image rejection (`19.3–19.9 dB`) against the wide preselector bands.
   - **`RF Integrity Audits`:** Inspected `Spurs & Image` (515 in-channel products, `86.2 dBc` worst mixer spur, but **no image rejection display**), `AGC Sweep`, `LPI / EMSEC` (**`-30.9 dBm` vs `-90 dBm` limit**), and `Co-Site EW & PLL`.
   - **`Optimize & Compare -> 1D / 2D Pareto Sweep`:** Swept `dsa1.attenuation_db` from `0` to `15 dB` (`16` points), used guarded `Preview` (showing suite-wide re-evaluation impact) and **`Adopt Preview`** at **`1 dB`**. Immediately improved worst-case `NF` (`6.95 -> 5.12 dB`), `MDS` (`-117.03 -> -118.86 dBm`), and `SFDR3` (`90.59 -> 91.67 dB`) while keeping `ADC Headroom = +18.16 dB`. Caught the plot-vs-table feasibility contradiction at `x = 13 dB`.
   - **`Coherence & Array`:** Entered realistic `CH2` impairments (`RF Delay = 0.25 ns`, `Clock Skew = 15 ps`, `DSA Delta = 0.5 dB`) and clicked `Apply Channel Table`. KPIs updated live (`Max Total RMS AOA: 0.041° -> 0.114°`, `Calibrated RX Floor: 0.005° -> 0.108°`, `Min Ambiguity Margin: +27.56° -> +23.56°`). Verified the legible `780×308` array SVG diagram.
   - **`Sign-Off & Export` & `Frequency Response & Budget`:** Confirmed `Member Workbench` Budget showed `Min IIP3 = -22.50 dBm` (contradicting `SYSTEM`'s `-30.48 dBm`), and found `IMAGE_REJECTION` (`19.37 dB`, `-50.63 dB` Fail) and `MAX_LPI` (`-30.87 dBm`, `-59.13 dB` Fail) rendered in unstyled plain black text under `Diagnostic Audits`.

4. **Suite Propagation, Chassis Power, Forking, Crossover Trade & A/B Comparison:**
   - Returned to SystemSuite; `dsa1 = 1 dB` propagated automatically (`Suite Worst MDS: -117.03 -> -117.59 dBm`, `SFDR3: 90.59 -> 91.67 dB`, `Crossover MDS step: 0.902 -> 0.888 dB`).
   - Authored Chassis Power upper bounds in `SYSTEM -> POWER & EVIDENCE` (`Eng. Judgment`: `10 W` + `8 W` = `18 W`), clearing `Chassis <= 35 W` to `Provisional · estimated` (`+17.00 W` margin).
   - Forked suite via `REVIEW -> Fork SystemSuite...` into `S-C Band DF — 1750 MHz Crossover Fork`.
   - Ran **`SYSTEM -> Move Crossover (Joint Edit)`** (`1800 -> 1750 MHz`), updating `Crossover MDS step` to `1.036 dB` (`+0.96 dB` margin).
   - Ran **`REVIEW -> A/B Trade Comparison`** on `Frozen Brief from A`. Verified aligned governing matrix, realized routing comparison, window coverage diff, overlaid trace plot, and decision note — catching both the `Paired Δ range: 0 to 0 dB` dropped-seam-points issue and the overlapping x-axis title/legend on the overlay chart.

5. **Post-Wizard Architectural Swap Attempt, Export & Standalone Comparison:**
   - Checked `BRIEF -> Add Requirement`: confirmed sampled suite targets are restricted strictly to `MDS` and `SFDR3`.
   - Attempted to add a `1700–6000 MHz` `Dual-Superheterodyne` starter via `RECEIVERS -> + New Receiver -> Estimated Starter`: **blocked** because `Dual-Superheterodyne` is absent there (and its budget pill showed a third conflicting budget: `Max NF=6.0 dB · Min IIP3=-23.0 dBm`).
   - Added `High-Band Dual-Superhet` via `Bundled Preset -> Dual-Superhet ELINT (2-18 GHz Ku-Window)` with `Confirm direct same-plane correspondence to 'p_ant'` checked. Auto-created definition, instance, and `DIRECT MATCH` mapping, but Member Workbench erroneously displayed a red `UNMAPPED PLANE` badge.
   - Verified `Save Editable Suite` (`.corede-suite.json`, `146.0 kB`, cleared dirty dot) and `Export Offline Review HTML` triggered cleanly with zero errors. Inspected standalone `+ New Design` Step 1 (`New Design — Guided Coherent Trade Setup`) for contrast.

---

## 2. What Corede Already Does Exceptionally Well

Before detailing defects and architectural critiques, it is important to recognize where Corede is genuinely strong:

1. **Honest, High-Integrity RF Physics & Evidence Provenance:**
   - Corede refuses to pass off estimated models as verified hardware (`Provisional · estimated` everywhere), tracks parameter-level evidence provenance (`s_params`, `nf`, `iip3`, `p1db`, `p_max_cw`), discloses unevaluated emitters (`adc1 clock_kickback_dbm unset`), and distinguishes IEEE 290 K noise from external operating antenna temperature.
   - Its physics immediately caught real RF engineering hazards (`IMAGE_OVERLAPS_RF`, `LOW_IMAGE_REJECTION`, `REACTIVE_MIXER_IMAGE_TERMINATION`, `MAX_LPI`, and Nyquist collisions at 2/4/6 GHz on Step 3).
2. **Member Workbench `Design & Ladder` Productivity:**
   - The 6 KPI cards showing **both spot value and full-band worst-case coordinate (`value @ freq, temp`)**, paired with inline `G_A`, `NF%`, `P1dB mgn`, and amber warning markers on each stage card, give an RF engineer immediate diagnostic clarity.
   - The closed-sum NF%, T_sys%, and IIP3% bottleneck table (including `External Antenna T_ant` and `Image-Band Folded Noise` rows) is directly actionable.
3. **Guided 1D Trade Sweep + Guarded Preview + Suite Impact Check:**
   - Sweeping `dsa1.attenuation_db` and clicking `Preview` showed both local feasibility and downstream SystemSuite invalidation scope (`re-evaluates 1 instance(s); revalidation needed for 0 power, 0 window, 0 joint obs.`), and `Adopt Preview` gave an exact before/after delta summary with `Undo` support.
4. **Live Starter Synthesis & Nyquist Feedback on Wizard Step 3:**
   - Adjusting `Starter f_max` from `6000` to `1900 MHz` automatically re-sized the Direct-RF ADC (`4.0 -> 4.75 GSPS`) and updated the Nyquist status from `Nyquist collision(s): 3` to `Nyquist clean across band`.
5. **Reproducible Forking, Joint Crossover Edit & Frozen-Brief A/B Comparison:**
   - Every run carries cryptographic `Run ID`, `Checkpoint`, and `Frozen Brief` hashes; `Move Crossover (Joint Edit)` atomically updates adjacent route intervals and re-checks handoff evidence; `Save Editable Suite` and `Export Offline Review HTML` worked reliably with zero HTTP or JS console errors across the entire session (`0` failed requests over ~275 browser actions).

---

## 3. Prioritized Findings & Defects

Findings are prioritized by engineering and usability impact. Directly observed browser behavior is explicitly separated from verified source root causes and recommendations.

### P0 — Engineering Trust & Numerical Consistency Defects

#### P0.1 Three Mutually Contradictory Top-Down Budgets for the Same Service
- **Directly Observed:** For the exact same service (`500–6000 MHz`, `RBW = 10 kHz`, `RTBW = 40 MHz`, `Ref SNR = 10 dB`, `MDS <= -110 dBm`, `SFDR3 >= 65 dB`), three different screens inside the same SystemSuite reported three different budgets:
  1. `SYSTEM -> Top-Down Service Budget & Starter Feasibility`: **`Max NF 13.98 dB`**, **`Min IIP3 -30.48 dBm`**
  2. `Member Workbench -> Design & Ladder -> Frequency Response & Budget`: **`Max NF 13.98 dB`**, **`Min IIP3 -22.50 dBm`**
  3. `RECEIVERS -> + New Receiver -> Estimated Starter`: **`Max NF = 6.0 dB`**, **`Min IIP3 = -23.0 dBm`**
- **Verified Root Cause (Source Inspection):**
  - In [suite_system.py](file:///home/miba/Projects/corede/src/corede/ui/suite_system.py#L144-L150), the `SYSTEM` budget iterates over each requirement independently and constructs a separate `RequirementSpec` containing *either* `target_mds_dbm` *or* `sfdr3_db` — never both. Thus the `SFDR3` budget omits `-110 dBm` MDS and silently uses the model's default noise floor (~6 dB NF), understating required `IIP3` by **7.98 dB** (`-30.48 dBm` instead of `-22.50 dBm` at `13.98 dB` NF).
  - In [stage_editor.py](file:///home/miba/Projects/corede/src/corede/ui/stage_editor.py#L573-L582), `+ New Receiver` constructs `RequirementSpec` using only `f_min`, `f_max`, `rtbw`, `rbw`, and `ref_snr`, ignoring the active service's governing `MDS` and `SFDR3` targets entirely and falling back to `RequirementSpec` class defaults.
- **Engineering Impact:** Severe trust erosion. An engineer sizing an LNA/mixer from `SYSTEM`'s top-down budget could under-specify `IIP3` by 8 dB, or be confused why `+ New Receiver` demands `Max NF <= 6.0 dB` when `SYSTEM` says `13.98 dB`.
- **Recommendation:** Pass the active service's combined governing targets (`MDS` + `SFDR3`) into one `RequirementSpec` in both `SYSTEM` and `+ New Receiver`, and explicitly display the assumed NF/noise floor alongside any derived `Min IIP3`.

#### P0.2 Self-Contradictory Feasibility Shading in the 1D Parametric Trade Sweep Plot
- **Directly Observed:** Sweeping `dsa1.attenuation_db` from `0` to `15 dB` (`16` points) on `Starter (single_superhet) 2`:
  - The `Numeric Sweep Table (band worst-case across corners)` marked `0..12 dB` (`13/16`) `PASS` and `13..15 dB` `FAIL` (at `13 dB`, `Worst MDS = -109.42 dBm > -110 dBm`).
  - On the Plotly chart immediately below, the title read **`14/16 Feasible`**, and the green feasible shading and green circle marker on Subplot 1 covered **`x = 13 dB`**, **even though Subplot 3 of the exact same figure plotted `MDS Margin (dB)` visibly below `0 dB` at `x = 13 dB`**.
- **Verified Root Cause (Source Inspection):** In [plots.py](file:///home/miba/Projects/corede/src/corede/render/plots.py#L975-L1025), the green `vrect` shading and feasibility count read `sweep_result.feasible_mask[:, f]` (evaluated only at the single Ref probe frequency `1800 MHz`), while Subplot 3 plots `sweep_result.constraint_margins_db` (evaluated as band worst-case across `1800–6000 MHz`).
- **Engineering Impact:** A chart that visually marks a point "Feasible" directly over a negative margin curve on the same figure undermines confidence in the optimization tools and risks adopting an out-of-spec candidate (`13 dB`).
- **Recommendation:** Compute the green feasibility band and header count from **band worst-case feasibility** (consistent with Subplot 3 and the Numeric Sweep Table), or clearly distinguish spot-vs-band feasibility with distinct annotations rather than conflicting shading.

#### P0.3 Misleading Green `Min Ambiguity Margin: +27.56°` on a `d = 10λ` 2-Element Interferometer
- **Directly Observed:** On `Starter (single_superhet) 2 -> Coherence & Array` with default `Antennas = 2`, `Channels = 2`, `Baseline = 0.5 m` across `1800–6000 MHz` (`d/λ = 3.0` to **`10.0`**), Corede displayed a green **`Min Ambiguity Margin: +27.56°`** badge (`+23.56°` after adding realistic `CH2` delay/skew) with no ambiguity warning.
- **Verified Root Cause (Source Inspection):** In [coherence.py](file:///home/miba/Projects/corede/src/corede/engine/coherence.py#L1065-L1072), `ambig_thresh = np.clip(180.0 / (2.0 * d_over_lam), 30.0, 50.0)` clamps the phase-ambiguity threshold floor at **`30.0°`** regardless of how large `d/λ` becomes, and does not check whether a 2-element array (`n_antennas == 2`) with `d/λ > 0.5` is fundamentally spatially ambiguous without a shorter baseline.
- **Engineering Impact:** A 2-element baseline at `10λ` has unresolvable 2π spatial ambiguities; showing a green `+27.56°` "Ambiguity Margin" can mislead an engineer into believing a 2-element 0.5 m interferometer is ambiguity-free at 6 GHz.
- **Recommendation:** Flag `n_antennas == 2` with `d/λ > 0.5` explicitly as spatially ambiguous (`Not Applicable / Ambiguous 2-Element Baseline` unless multi-baseline resolution is modeled), and review the `30°` lower clamp on `ambig_thresh` (or clearly explain its physical basis as a correlative multi-baseline UCA heuristic only applicable when `n_antennas >= 3`).

#### P0.4 SystemSuite Hides Catastrophic Member RF Failures Behind "0 failed" and Collapsed Advisories
- **Directly Observed:** On `EVALUATE`, our suite displayed `0 failed · 3 provisional · 1 passed` in the main summary header while `Starter (single_superhet) 2` had:
  - **`IMAGE_REJECTION = 19.37 dB`** vs `>= 70 dB` (**`-50.63 dB` Fail** in `Sign-Off & Export`)
  - **`MAX_LPI = -30.87 dBm`** vs `<= -90 dBm` (**`-59.13 dB` Fail** in `Sign-Off & Export`)
  - **`REACTIVE_MIXER_IMAGE_TERMINATION`** (`|Gamma_out,im| = 0.749`)
  - In `EVALUATE`, the image and mixer warnings were tucked inside a **collapsed** accordion labeled `Member RF Health Warnings & Advisories (3 non-governing diagnostics)`, and `MAX_LPI` did not appear on `EVALUATE` at all.
- **Engineering Impact:** In a real design review, a suite summary reading `0 failed` when a primary wideband superhet has only 19 dB of image rejection is a dangerous false sense of security.
- **Recommendation:** Surface a visible **Member RF Health Summary** chip/count right next to the suite verdict (distinguishing `Suite Brief Verdict` from `Member RF Health Failures / Warnings`), and auto-expand or prominently summarize critical/failing member diagnostics (`LOW_IMAGE_REJECTION`, `OSCILLATION_HAZARD`, `ADC_CLIPPING`, `MAX_LPI`).

---

### P1 — Major Workflow, Scope & Feature-Parity Gaps

#### P1.1 SystemSuite Cannot Govern Core Coherent-Receiver Metrics (ADC Headroom, Image Rejection, Coherence, Blocker Level)
- **Directly Observed:**
  - `BRIEF -> Add Requirement -> Method = Sampled MDS / SFDR3` permits **only `MDS (dBm)` and `SFDR3 (dB)`**.
  - Neither Step 2 of `New SystemSuite` nor `BRIEF -> Edit Case` exposes **`max_blocker_dbm`** (silently defaulted to `-30 dBm` inside members), **ADC Clipping Headroom**, **Image Rejection**, **LPI**, or **RF Delay / Clock Skew Phase limits** — whereas the standalone `+ New Design` wizard *does* expose `Max Blocker (dBm)`, `Field Sensitivity`, `Pulsed-ELINT`, and `RF Delay Phase Excursion <= Limit`.
  - Meanwhile, `Phase Continuity Obligation` and `Instantaneous Window` in SystemSuite are purely manual/declarative tracking rows with no automated linkage to the Coherence solver or member frequency response.
- **Engineering Impact:** An RF engineer designing a coherent receiver system cannot evaluate or govern half of the core system requirements (`ADC headroom under realistic blocker`, `image rejection`, `channel phase matching`) at the SystemSuite level.
- **Recommendation:** Add explicit `Max Blocker (dBm)` (environment stimulus) to SystemSuite `Case` definitions, and allow promoting member-level `ADC_CLIPPING_HEADROOM`, `IMAGE_REJECTION`, and `RF_DELAY_PHASE` / `CLOCK_SKEW_PHASE` targets into suite-level or receiver-allocation checks.

#### P1.2 Post-Wizard Parity Bug: `Dual-Superheterodyne` Missing from `RECEIVERS -> + New Receiver -> Estimated Starter`
- **Directly Observed:** Step 3 of `New SystemSuite` offered 3 architecture starters (`Direct-RF`, `Single-Superheterodyne`, `Dual-Superheterodyne`) for `500–6000 MHz`. After creating the suite, attempting to add a `1700–6000 MHz` `Dual-Superheterodyne` starter via `RECEIVERS -> + New Receiver -> Estimated Starter` showed **only 2 cards (`Direct-RF` and `Single-Superheterodyne`)**.
- **Verified Root Cause (Source Inspection):** [stage_editor.py](file:///home/miba/Projects/corede/src/corede/ui/stage_editor.py#L581) calls `suggest_architectures(spec)` without `include_dual_sub6=True` (unlike the Setup Wizard).
- **Engineering Impact:** Blocks the single most natural architectural iteration for wideband sub-6 GHz systems (upgrading a Single-Superhet with poor image rejection to a Dual-Superhet).
- **Recommendation:** Pass `include_dual_sub6=True` in `stage_editor.py` so post-wizard starter synthesis has 100% parity with the Setup Wizard.

#### P1.3 A/B Trade Comparison Drops Candidate-Specific Seam Points (`Paired Δ range: 0 to 0 dB`)
- **Directly Observed:** Forking the suite and moving the crossover seam from `1800` to `1750 MHz` caused `REVIEW -> A/B Trade Comparison -> Sampled Comparison` to report **`Paired Δ range: 0 to 0 dB`** for both `MDS` and `SFDR3` (`Paired Pts: 156/162`, `6 candidate-specific breakpoint/seam sample(s) not shared by both grids`), even though the crossover move genuinely changed which receiver handled `1750–1800 MHz` and changed `Crossover MDS step` from `0.888 dB` to `1.036 dB`.
- **Interpretation:** Because the base grid step (`41` pts over `500–6000 MHz` = `137.5 MHz`) had no sample strictly inside `(1750, 1800) MHz`, the only samples in the changed region were the candidate-specific seam points (`1750` on B, `1800` on A), which were dropped rather than evaluated on a shared union grid (unlike standalone `common_scenario` comparison documented in `docs/SPEC.md §9.1`).
- **Engineering Impact:** For crossover trades — one of SystemSuite's flagship advertised workflows — the numerical `Paired Δ` summary can misleadingly report `0 to 0 dB` difference right when the crossover moved!
- **Recommendation:** In SystemSuite common-brief A/B comparison, evaluate both A and B on the **union of both candidates' resolved grids** (including both A's and B's seam coordinates and midpoints of changed intervals) so paired deltas actually quantify the crossover region.

#### P1.4 Inconsistent Warning Visibility Across Member Workbench Views (`1` vs `3` Warnings; Missing Image Rejection on `Spurs & Image`)
- **Directly Observed:** For the exact same `Starter (single_superhet) 2`:
  - `SystemSuite -> RECEIVERS` & `EVALUATE`: **`3 RF warnings`** (`REACTIVE_MIXER_IMAGE_TERMINATION`, `IMAGE_OVERLAPS_RF`, `LOW_IMAGE_REJECTION`).
  - `Member Workbench -> Design & Ladder`: **`1 RF warning`** (only `REACTIVE_MIXER_IMAGE_TERMINATION`, plus `GROUP_DELAY_UNAVAILABLE` INFO).
  - `Member Workbench -> Frequency Plan`: **`1 issue`** (`IMAGE_OVERLAPS_RF`).
  - `Member Workbench -> RF Integrity Audits -> Spurs & Image`: **0 image warnings, 0 image rejection KPIs, 0 image rejection plots** (only mixer spur products).
  - `Member Workbench -> Sign-Off & Export`: `IMAGE_REJECTION = 19.37 dB (Fail)` (plain unstyled black text).
- **Engineering Impact:** An RF engineer clicking from `3 RF warnings` on `RECEIVERS` into `Design & Ladder` sees `1 RF warning`, clicks `Spurs & Image` expecting image rejection, sees nothing about image rejection, and has to hunt across 4 different tabs to assemble the full warning picture.
- **Recommendation:** Show a unified warning counter and filterable warning list in `Design & Ladder` (grouped by Core / Frequency Plan / Image / Audits), and actually display the **Image Rejection vs. Frequency plot and worst-case KPI** on the `Spurs & Image` tab.

#### P1.5 Red `UNMAPPED PLANE` Badge Bug on Newly Added Receiver with Confirmed Direct Plane Match
- **Directly Observed:** Adding `High-Band Dual-Superhet` via `RECEIVERS -> + New Receiver` with `Confirm direct same-plane correspondence to 'p_ant'` checked created `if_def_1fab48` (`DIRECT MATCH`, `Maps p_ant -> p_ant`, verified on `RECEIVERS` and `SYSTEM -> PLANES & INTERFACES`), yet opening it immediately in Member Workbench displayed a red **`UNMAPPED PLANE`** badge in the top breadcrumb bar.
- **Verified Root Cause (Source Inspection):** [toolbar.py](file:///home/miba/Projects/corede/src/corede/ui/toolbar.py#L445-L482) renders `"DIRECT PLANE MATCH" if p_ok else "UNMAPPED PLANE"` from `dctx.get("plane_mapped")`, which appears to evaluate false when the receiver has no route allocation on the active service yet — conflating *unallocated* with *unmapped plane*.
- **Also Noted in `+ New Receiver`:** The dialog pre-fills `Native Plane ID = p_ant` (the required plane's own ID) while leaving `Confirm direct same-plane correspondence to 'p_ant'` **unchecked** — creating a contradictory default state.
- **Recommendation:** Distinguish `DIRECT PLANE MATCH · NOT ALLOCATED` from `UNMAPPED PLANE` in the Member Workbench header, and default `Native Plane ID` in `+ New Receiver` to a distinct native ID (e.g. `p_native_rx3`) matching Step 4 of the Setup Wizard.

#### P1.6 Single-Superhet Starter Generates Preselector Sub-Bands Wider Than `2 × IF`
- **Directly Observed:** Synthesizing a `1700–6000 MHz` Single-Superhet starter (`IF = 375 MHz`, so `2 × IF = 750 MHz`) generated a 3-branch `presel_bank` with `band_1 = 1700–2975 MHz` (`1275 MHz` wide) and `band_2 = 2975–5206.25 MHz` (`2231 MHz` wide). Consequently, the starter fails its own image rejection check out of the box (`19.37 dB` vs `>= 70 dB`).
- **Interpretation:** Sub-octave (`~1.75×`) preselector partitioning prevents 2nd-harmonic folding, not superhet image folding when `f_high - f_low > 2 × IF`.
- **Recommendation:** Either constrain Single-Superhet starter preselector branch widths to `< 1.6 × IF` (with a clear note on branch count) or flag on Step 3 that wideband `Single-Superhet` with low IF requires narrow preselector bands or `Dual-Superheterodyne`.

---

### P2 — High-Impact UX, Workflow & Information Design Friction

#### P2.1 The Chassis Power "Guaranteed-Open" Onboarding Trap
- **Directly Observed:** Step 1 of `New SystemSuite` checks `Include Chassis Power Boundary (50 W)` by default; Step 3 computes and displays `8.0 W × 2 ch` and `6.3 W × 2 ch`; Step 4 prints `chassis included`; yet `EVALUATE` immediately reports `Open: Missing upper bounds` and renders an empty half-screen chart with a floating arrow `Upper: Unknown` pointing at empty air. Resolving it required hunting into `SYSTEM -> POWER & EVIDENCE`, noticing the disabled `Upper (W)` box (`Switch Origin`), switching `Origin` from `Modeled` to `Eng. Judgment`, typing upper bounds, and clicking `Save` per row.
- **Secondary Defect Observed:** Even after resolving `Chassis <= 35 W` to `18 W <= 35 W` (`Provisional · estimated`, `+17.00 W` margin), `Finding Details: Chassis <= 35 W` still displayed the stale generic boilerplate: *"Next Action: Establish an admissible upper bound for the required chassis loads and conditions, and resolve any conflicting entries."*
- **Recommendation:** Keep the modeling discipline (modeled nominal ≠ verified upper bound), but: (1) render the modeled DC subtotal (`14.3 W`) immediately as a labeled nominal bar on the chart, (2) offer a 1-click inline action from `Finding Details` (`Adopt modeled DC + safety margin as Eng. Judgment upper bound`), and (3) tailor `Next Action` for `PROVISIONAL_ESTIMATED` rows to *"Measure hardware DC power to upgrade from engineering judgment to measured."*

#### P2.2 Narrow `1000px` SystemSuite Container & Misallocated 50/50 Plot Real Estate
- **Directly Observed (`1440×900`):**
  - `BRIEF`, `SYSTEM`, `RECEIVERS`, and `EVALUATE` are locked inside a `1000px` centered column (`440px` wasted margin), while `Member Workbench` and `REVIEW -> A/B Trade Comparison` use the full viewport width.
  - This narrow container causes widespread **label truncation** (`0.5-6 GHz Coherent DF Service · Antenna Conn...`, `cfg_steady: Steady Configurat...`, `Starter (direct_rf) 1 Input · config...`, `High-Band Dual-Superhet Instanc...`), forces a horizontal scrollbar in the `Requirements & Obligations Matrix` once `Value` holds `18 W · declared upper bound · Engineering declaration`, and squeezes the primary wideband **Service Performance Plot** into a `~460px` half-width column alongside an equally wide single-bar `Chassis Power` chart.
- **Recommendation:** Expand SystemSuite workspace width to match Member Workbench (`max-w-[1600px]`), give the wideband RF Service Performance Plot full width (or 75%+ width), and demote single-value Chassis Power to a compact summary card/progress gauge.

#### P2.3 Wrapping Grid of Disconnected Mode/Availability Dropdowns in `SYSTEM -> ARCHITECTURE & ROUTING`
- **Directly Observed:** With 2 receivers, `mode` and `configured availability` render as 4 side-by-side dropdowns separated from the route list below. Adding a 3rd receiver (`High-Band Dual-Superhet`) caused the 6 dropdowns to wrap awkwardly (4 on Row 1, 2 on Row 2), visually detaching `Starter (direct_rf) 1 Input` (Row 1 Col 4) from `Starter (single_superhet) 2 Input` (Row 2 Col 1) and truncating labels.
- **Recommendation:** Replace the floating dropdown grid + separate text allocation lines with a single structured **Receiver Routing & State Table** (one row per receiver/input: Receiver | Mode | Availability | Plane Match | Span | Priority | Actions).

#### P2.4 Formal-Verification Jargon & Raw Internal Identifiers in User-Facing Tables
- **Directly Observed:** Throughout SystemSuite and Sign-Off, user-facing prose leaks internal schema/verification vocabulary:
  - `159 admissible pairs on a plan of 53 coordinates × 3 corners · MDS meets -110 dBm on admitted estimated inputs (provisional).`
  - `Track Open External Phase Continuity Obligation` (no tooltip explaining what this tracks or how to close it)
  - Raw enum/type strings in tables: `ASSUMPTION_QUALIFIED (ESTIMATED)`, `PARTIAL_TEMP_COVERAGE`, `sampled_target`, `chassis_power`, `allocated_centers`, `instantaneous_window`, `PROVISIONAL_ESTIMATED`.
  - Default receiver names like `Starter (direct_rf) 1` produce noisy double-parenthetical strings in previews: `(Starter (direct_rf) 1 / Starter (direct_rf) 1 Input)`.
- **Recommendation:** Map all internal enum codes to clean RF engineering phrases and generate concise default receiver names (e.g., `Direct-RF Low (0.5–1.9 GHz)`). Also provide inline rename on the `RECEIVERS` tab (currently only available during wizard Step 3 or indirectly).

#### P2.5 Vertical Chrome Bloat in Member Workbench (`Design & Ladder`)
- **Directly Observed (`1440×900`):** Five stacked header/status bars above the KPIs and stage strip (global nav bar, Member Context bar, 6-tab bar, status + duplicated `Open Frequency Plan` / `Sign-Off & Report` buttons, and full-width `Why provisional?` accordion) push the RF Level Ladder chart below the fold.
- **Recommendation:** Remove the duplicate `Open Frequency Plan` and `Sign-Off & Report` buttons (those tabs are 40px directly above!), turn `Why provisional?` into a click/hover popover on the `Provisional · estimated` badge itself, and tighten stage card padding by ~10% so an 8-stage Superhet + Antenna + ADC fits at `1440px` without horizontal scrolling.

---

### P3 — Visual, Formatting & Polish Defects

1. **X-Axis Title / Legend Overlap on `A vs B Overlaid Trace` (`REVIEW -> A/B Trade Comparison`):** Visually confirmed in screenshot — `Frequency (MHz)` overlaps directly with `A: S-C Band Coherent DF Receiver (0.5-6 GHz) @ +25 °C`.
2. **Low-Contrast Amber Badges (`Provisional · estimated`, `Nyquist collision(s): 3`):** White text on pale amber/yellow background fails readability/WCAG contrast in Member Workbench (`Design & Ladder`, `Sign-Off & Export`) and `+ New Receiver`. (Compare with SystemSuite `EVALUATE`, which uses dark text on light amber — much more legible!)
3. **Unstyled Plain-Black `Fail` Statuses in `Sign-Off & Export -> Diagnostic Audits`:** `IMAGE_REJECTION (-50.63 dB | Fail)` and `MAX_LPI (-59.13 dB | Fail)` render in ordinary black body text with zero red visual emphasis, making critical failures blend into passing rows.
4. **Inconsistent `Open` Status Color on `EVALUATE`:** `Open obligations · 3` uses an orange badge in the header card while `Open` rows immediately beneath use dark slate gray.
5. **Inconsistent Significant-Figure Rounding in Matrix:** `MDS` displays `-117 dBm` vs `-110 dBm` with Margin `+7.03 dB` (value dropped `.03` via 3-sig-fig formatting while margin kept 2 decimals).
6. **KPI Chips Visually Identical to Action Buttons (`RF Integrity Audits -> Spurs & Image`):** The 4 read-only summary pills look identical to the clickable `Mixer spur blocker` and `Add spur data · mix1` buttons directly below them.
7. **Minor Input/Layout Polish:**
   - `BRIEF -> Engineering Question` is a single-line `<input>` that clips realistic engineering questions horizontally (should be a multi-line textarea).
   - Step 3 `Starter f_max` eager `on_change` validation flashes an error mid-edit if cleared while typing.
   - Step 1 `Advanced Identifiers` expansion slightly clips the bottom border of its inputs; `+ New Receiver` modal header scrolls away instead of staying sticky; `Download PDR/CDR HTML Report` uses a PDF icon; `Edit Stage: presel_bank` sticky footer slightly obscures scrolled branch cards; `Stage-by-Stage Power & Bottleneck Table` overflows horizontally at `1440px` with all 4 default column groups enabled; Level Ladder `ADC NSD@RBW` annotation slightly crosses the RBW noise trace.

---

## 4. Critical First-Principles Evaluation of the Fundamental UI/UX Approach

I deliberately questioned whether Corede's underlying UI/UX architecture is optimal — and rigorously stress-tested my own critiques to include **only** structural conclusions I am confident in beyond reasonable doubt.

### What Is Architecturally Sound (Keep It)
- **The Two-Level Hierarchy (SystemSuite Shell + Drill-Down Member Workbench) is the right fundamental model.** A multi-receiver coherent system genuinely has two distinct scales of work: (1) system-level band partitioning, crossover trades, power/evidence rollups, and frozen-brief A/B comparisons, and (2) receiver-level cascade physics, stage editing, frequency planning, sweeps, and array coherence. Flattening both into one mega-canvas would collapse under the complexity of a 3-receiver, 10-stage-per-receiver system.
- **Evidence-First / Provenance-Tracked Evaluation is a real differentiator.** Most RF cascade spreadsheets silently treat rough guesses, vendor datasheets, and VNA measurements identically. Corede's refusal to fake certainty is a genuine strength that should be preserved — just communicated in clearer RF language.

### Where the Fundamental UI/UX Approach Falls Short (High-Confidence Structural Improvements)

1. **Corede Splits "Engineering Discovery" and "Compliance Accounting" Across Two Incompatible UX Paradigms:**
   - Today, the **SystemSuite shell** is designed around *audit/compliance accounting* (forms, obligation IDs, plane IDs, allocation IDs, requirement rows) first, and *RF engineering understanding* second. You land on `EVALUATE` and see 7 text rows of formal obligations before you see a single frequency response curve or architecture schematic.
   - By contrast, an RF systems engineer thinks **visually and spatially**: *What is the signal path from Antenna Connector to ADC? Where are the band splits and crossovers? Where does NF, SFDR3, Image Rejection, or ADC Headroom break across frequency and temperature? Which receiver and which stage is the bottleneck?*
   - **High-Confidence Change:** Re-center the SystemSuite `EVALUATE` and `SYSTEM` views around an **interactive RF System Architecture & Performance Canvas**:
     - Top: compact verdict strip (**Suite Brief Verdict** + **Member RF Health Rollup** side by side, so a `-50 dB` Image Rejection failure is never masked by `0 failed`).
     - Above the fold: a **true proportional RF System Block Diagram** (Reference Plane -> Routing/Crossover -> Receiver blocks showing live worst MDS, SFDR3, Image Rejection, ADC Headroom, Modeled vs Upper DC Power, and clickable warning badges) + **full-width interactive RF Performance Sweep** (MDS, NF, Gain, SFDR3, and Image Rejection).
     - Below: the **Requirements & Obligations Matrix** and compact Chassis Power bar — keeping every bit of Corede's provenance rigor without burying the RF physics beneath compliance paperwork.

2. **Eliminate the Artificial Wall Between SystemSuite Context and Member Operating Conditions:**
   - Right now, a SystemSuite owns frequency span, RBW, RTBW, SNR, and temperature corners, while `max_blocker_dbm` (which determines ADC clipping headroom and compression), image rejection, LPI, and coherence limits live disconnected inside each member receiver. Worse, `SYSTEM`, `Member Workbench`, and `+ New Receiver` compute **three different top-down budgets**.
   - **High-Confidence Change:** Establish **one single source of truth** for the System Operating Environment (`f_min/f_max`, `RBW`, `RTBW`, `Ref SNR`, `Temp Corners`, **`Max Blocker Power`**, and active governing targets) that flows seamlessly from `BRIEF` into `SYSTEM`'s budget, `+ New Receiver`'s starter synthesis, and every Member Workbench evaluation.

3. **Unify Navigation & Layout Language Across Both Shells:**
   - Using full-width layout (`max-w-[1600px]`), consistent high-contrast status pills (dark text on tinted pill for Amber/Warning, red pill for Fail, green for Pass, slate for Open), a single unified **Receiver Routing & State Table** in `SYSTEM`, and a de-duplicated Member Workbench header bar will eliminate half of the cognitive friction immediately without sacrificing a single feature.

---

## 5. Limitations of This Review (What Was Not Tested)

To keep observed facts strictly separate from untested areas, the following workflows were **not** exercised hands-on in this session:
- Uploading real local Touchstone `.s2p`, `.s1p`, or Bench NF `.csv` files from disk via the browser file picker (only inspected the upload/demo modal UI).
- Running 2D / Pareto sweeps, `Gain Leveler & Synthesis`, `N = 1000` Monte Carlo runs, or `Synthetic Demo EVB Overlay` / `De-embed 2x Thru`.
- Authoring `Window Observations`, `Derived Receiver Allocations`, `Shared Resources`, or `LOTree / CalTree` configurations.
- Re-importing the saved `.corede-suite.json` file via `Open File`, or exporting and re-running `.suite-replay.json` in `REVIEW -> Strict Replay`.
- Opening and visually inspecting the contents of the downloaded Offline Review HTML report (the browser sandbox blocked writing `.html` downloads to disk after verifying the server triggered the download cleanly).
- Viewing `/guide/` (`Workflow guide`) or testing narrow/tablet viewports (`< 1280px`).

---

## 6. Candid Overall Assessment & Top 6 Highest-Leverage Improvements

### Overall Assessment
Corede is **genuinely impressive under the hood** — the physics engine, stage-level bottleneck attribution, live Nyquist-aware starter synthesis, guarded 1D sweep adoption, and replayable frozen-brief comparisons solve real pain points that RF engineers normally fight in brittle Excel workbooks. During this review, Corede genuinely helped me diagnose a 66% IF-stage NF bottleneck, recover 1.83 dB of sensitivity via a guarded 1D sweep, and uncover a catastrophic wideband superhet image-folding flaw.

At the same time, **the tool is not yet trustworthy enough for unsupervised multi-receiver system sign-off**, because numerical self-contradictions (three different top-down budgets, a 1D sweep plot shading an infeasible point green, a `0 to 0 dB` crossover comparison delta, and a green `+27.56°` ambiguity margin on a `10λ` 2-element baseline) and SystemSuite scope/UX blind spots (reporting `0 failed` while a receiver fails image rejection by 50 dB, missing `Dual-Superhet` post-wizard, and hiding plots in cramped half-width columns) directly undercut the engineering rigor Corede is built to deliver.

### Top 6 Improvements That Would Make the Greatest Difference

1. **Fix all numerical & visual self-contradictions first (P0):** Unify the Top-Down Budget calculation across `SYSTEM`, `Member Workbench`, and `+ New Receiver`; align 1D Sweep plot feasibility shading with band-worst-case margins; fix 2-element `d/λ > 0.5` ambiguity reporting; evaluate A/B SystemSuite comparisons on the union grid so crossover deltas aren't dropped to `0 to 0 dB`.
2. **Surface Member RF Health Failures at the SystemSuite Level & Add Suite-Level Blocker Context:** Never let `EVALUATE` show `0 failed` without prominently rolling up failing member RF checks (`Image Rejection`, `ADC Headroom`, `LPI`, `Oscillation`), and move `max_blocker_dbm` into SystemSuite `Case` settings.
3. **Fix Post-Wizard Parity & Plane-Badge Accuracy:** Pass `include_dual_sub6=True` in `+ New Receiver -> Estimated Starter`, distinguish `DIRECT PLANE MATCH · NOT ALLOCATED` from `UNMAPPED PLANE`, and unify warning visibility + add Image Rejection plots to `RF Integrity Audits -> Spurs & Image`.
4. **Upgrade SystemSuite Layout & Visual Synthesis:** Move SystemSuite off the narrow `1000px` column to full width, give the wideband RF Performance Plot primary full width, replace the floating mode/availability dropdown grid with one clean Receiver Routing & State Table, and add a true interactive RF system block diagram.
5. **Smooth the Chassis Power & Terminology Friction:** Render modeled DC as a visible nominal baseline bar with a 1-click margin-to-upper-bound shortcut, fix stale `Next Action` copy, and replace formal-verification/enum strings (`admissible pairs`, `ASSUMPTION_QUALIFIED`, `sampled_target`) with crisp RF systems language.
6. **Fix Status Contrast, Plot Overlaps & Member Header Chrome:** Fix white-on-pale-amber pills, add red badges for `Fail` in `Sign-Off & Export`, fix the `A vs B Overlay` x-axis/legend collision, and trim redundant header chrome in `Design & Ladder` so the RF Level Ladder fits above the fold.
