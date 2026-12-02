# Corede Hands-On User Review (RF Systems Engineer Perspective)

- **Review Date:** 2026-12-01
- **Reviewer Perspective:** Independent RF systems engineer new to Corede
- **Primary Interface Tested:** Corede browser workbench (`http://127.0.0.1:8085`, desktop `1440×900`) launched via `uv run corede ui --host 127.0.0.1 --port 8085 --no-show`
- **Repository Baseline:** `corede` v0.1.0 (clean working tree; no application code or tests modified)

---

## 1. Executive Summary & Candid Overall Assessment

### The Central Question
*Does Corede genuinely enable an RF systems engineer to efficiently and effectively create, configure, evaluate, refine, and reason about a complete coherent RF receiver system, and does its UI/UX make that process intuitive, productive, and trustworthy?*

**Verdict: Yes — with important caveats.** Corede is already a remarkably capable and unusually honest RF systems engineering workbench, far beyond a toy cascade spreadsheet. In a single end-to-end session, starting from a blank SystemSuite with zero CLI workarounds or manual JSON editing, I was able to:

1. Specify a realistic **100 MHz – 6 GHz, 2-channel coherent DF/surveillance receiver brief** across `-20 / +25 / +65 °C` corners with sensitivity (`MDS <= -118 dBm`), linearity (`SFDR3 >= 80 dB`), instantaneous bandwidth (`40 MHz` RTBW + `40 MHz` centered window with `2 MHz` edge guards), crossover step (`<= 2.5 dB`), chassis power (`<= 45 W`), and external phase continuity obligations.
2. Partition the architecture intelligently using Corede's live Nyquist-aware starter synthesis (`100–1500 MHz` Direct-RF low band + `1200–6000 MHz` Swept-LO Tuned-IF Single-Superhet high band, with a `1200–1500 MHz` overlap zone).
3. Diagnose a genuine system-level MDS violation (`-117.34 dBm` at `2460 MHz @ +65 °C`) by clicking directly from the suite finding into the failing receiver at the exact limiting coordinate, identifying `dsa1` (`35.9%` of NF) + `if_amp` (`32.7%` of NF) as the true bottleneck via the closed-sum attribution table, and resolving it via a Guided 1D Sweep (`dsa1 = 0 dB`) to achieve `-118.29 dBm` suite-wide MDS (`-119.59 dBm` on the high band).
4. Verify multi-channel coherence phase mechanisms (`RF_DELAY_PHASE = 3.60°` and `CLOCK_SKEW_PHASE = 3.24°` matching analytical first-principles equations to the decimal), audit receiver RF integrity (catching a real `19.3 dB` image-rejection flaw in the `375 MHz` IF plan), author a 4-owner chassis power ledger, fork a `Rev B` candidate, move the crossover seam from `1350 MHz` to `1250 MHz`, run a frozen-brief common-scenario A/B trade comparison with paired `B − A` deltas, commit a formal deferral decision, and export both `.corede-suite.json` and a `627.8 kB` `.suite-replay.json` bundle.

**However, Corede is NOT yet ready for unguarded practical engineering sign-off without fixing a handful of high-impact trust defects discovered during normal UI use.** Specifically, three concrete defects undermine engineering trust right in the middle of core workflows:
- **Guided 1D Sweep silently evaluates at the coldest temperature corner (`-20 °C`)** when given `[-20, 25, 65] °C`, shows no temperature label on its plot, and marks points "Feasible" based on best-case cold-corner noise.
- **`Quick Power Budget` silently erases user-entered `Upper (W)` values** on `Modeled` receiver rows while showing a green success toast, leaving `Evaluate` reporting optimistic nominal power margin (`+4.7 W`) instead of worst-case upper-bound margin (`+0.5 W`).
- **The primary `Stage-by-Stage Power & Closed-Sum Bottleneck Table` renders `Kind`, `G_A (dB)`, and `NF (dB)` completely blank** on every stage row, and a frequency-index cache bug breaks `AGC Sweep` and stamps red `"Audit result is unavailable."` right next to valid AOA numbers in `Coherence & Array`.

**Readiness Assessment:**
- **Ready today for:** Architecture exploration, band-partition trade studies, top-down/bottom-up RF chain diagnosis, coherent phase-mechanism modeling, and engineering team reviews *provided the engineer cross-checks multi-corner margins in `Evaluate` / `Design & Ladder` rather than relying on 1D Sweep feasibility bands or `Quick Power Budget` upper bounds*.
- **Needs fixes before serious production/program sign-off:** The P0/P1 trust and rendering defects listed in Section 5, plus clearer alignment between coarse suite grids and finer member grids.

---

## 2. Review Scope, Engineering Objective & Limitations

### Chosen Realistic Engineering Objective
To test Corede independently rather than repeating canned tutorials, I set up a realistic two-band coherent DF/surveillance receiver problem:
- **System:** `Dual-Band Coherent DF Receiver (100 MHz - 6 GHz)`, 2 synchronous channels, direct calibrated launch (`Nominal 50 Ω`, `Nominal 290 K`) at `Antenna Connector`.
- **Operating Case:** `Steady Acquisition` (`Separate Dwells`), thermal corners `-20, +25, +65 °C`, dwell reference `25 °C`.
- **Service & Governing Targets (`Wideband Surveillance & DF`, `100–6000 MHz`):**
  - `RBW = 10 kHz`, `RTBW = 40 MHz`, `Ref SNR = 10 dB`, `Linearity = Coherent IIP3`
  - `Sampled MDS <= -118 dBm` (≈ `6.0 dB` total NF allowance against `-123.98 dBm` ideal `kT_0 B + SNR`)
  - `Sampled SFDR3 >= 80 dB`
  - `Centered Window = 40 MHz` with `2 MHz` edge guard per side (`44 MHz` total), criterion: `<= 2 dB passband flatness, no aliasing or ADC clipping across 40 MHz IBW`
  - `Crossover MDS step <= 2.5 dB` at physical crossover
  - `Chassis Power <= 45 W` (`Main Chassis` boundary)
  - `External Phase Continuity Obligation`: tracked
- **Partition Strategy:**
  - `Low-Band Direct-RF`: `100–1500 MHz` Direct-RF starter (`6 stages + 3.75 GSPS ADC`)
  - `High-Band Superhet`: `1200–6000 MHz` Swept-LO Tuned-IF Single-Superhet starter (`8 stages + 1.5 GSPS ADC`)
  - Overlap `1200–1500 MHz`, initial crossover `1350 MHz` (`Rev A`), traded against `1250 MHz` (`Rev B`).

### Methodology & Separation of Evidence
- **Primary method:** Interactive browser sessions driving the real UI at `1440×900` across all SystemSuite tabs (`BRIEF`, `SYSTEM`, `RECEIVERS`, `EVALUATE`, `REVIEW`), all six Member Workbench tabs (`Design & Ladder`, `Frequency Plan`, `Optimize & Compare`, `RF Integrity Audits`, `Coherence & Array`, `Sign-Off & Export`), and the built-in `/guide/`.
- **Secondary verification:** Only *after* observing specific UI anomalies firsthand, targeted read-only source inspections were performed to confirm root causes. Every finding below separates **Directly Observed UI Behavior** from **Source-Verified Root Cause** and **Recommendations**.
- **Independence:** No files in `docs/reviews/` were read or listed.

### Explicit Limitations (What Was Not Tested Firsthand)
To avoid presenting assumptions as firsthand experience, the following workflows were **not** executed interactively in this review:
- Uploading/attaching real external `.s2p`, `.s1p`, or bench NF `.csv` files in the stage evidence drawer, or authoring custom mixer spur CSV datasets.
- Running the standalone `New Design` 4-step wizard or opening the 5 standalone presets from Project Hub.
- Launching with `--workspace-dir` to test local filesystem save/reopen and atomic writes (saves were tested via browser downloads).
- Re-importing the exported `.suite-replay.json` file back into `REVIEW → Strict Replay` to test browser-side strict reconciliation end-to-end.
- Opening and inspecting the generated standalone PDR/CDR Offline HTML report contents.
- Exercising `Simultaneous Independent` (`Joint Dwell`) multi-tuner conflict checks, `Window Observations` authoring, `2D Pareto Sweep`, `Gain Leveler & Synthesis` execution, or configuring `LOTree` / `CalTree` distribution trees.

---

## 3. Hands-On Engineering Journey

### Phase 1: Project Hub & SystemSuite Setup Wizard
- **Project Hub** loaded cleanly (`0` console errors) with a clear hero card (`New SystemSuite`, `Open File`, `New Design`, `Try a modeled system`, `Workflow guide ↗`) and five standalone quick-start presets.
- **Step 1 (`1. Brief & Planes`):** Entered suite name, engineering question, `Rev A`, `Antenna Connector`, and `Main Chassis <= 45 W`. First-impression friction: newcomers are asked for `Required Plane Label`, `Source Revision`, `Chassis Power Boundary`, and `Advanced Identifiers (Plane / Boundary IDs)` *before* specifying frequency range or RF targets, with zero inline helper text explaining what a "Required Plane" is.
- **Step 2 (`2. Case & Service`):** Entered `-20, 25, 65 °C`, `100–6000 MHz`, `10 kHz RBW`, `40 MHz RTBW`, `10 dB SNR`, `Coherent IIP3`, `MDS <= -118 dBm`, `SFDR3 >= 80 dB`, `Nominal 50 Ω / Nominal 290 K`, and `Centered Window = 40 MHz`. Setting `Centered Window = 40` dynamically revealed `Window edge guard`, required free-text `Window acceptance criterion *`, and `Window evidence must be measured`. Inline RF guidance inside `Source, Antenna Noise & Dwell Conditions` (warning about ITU sky/environmental noise below 300 MHz) was genuinely helpful.
- **Step 3 (`3. Receivers`):** Initially seeded at `100–6000 MHz`, the Direct-RF architecture card immediately flagged **`Nyquist collision(s): 3` (2, 4, 6 GHz for `fs = 4 GHz`)**, and the superhet cards surfaced an ITU-R P.372 `300 MHz` partitioning hint. Narrowing `Starter f_min / f_max` to `100–1500 MHz` dynamically updated Direct-RF to a `3.75 GSPS` ADC with **`Nyquist clean across band`**. Setting `1200–6000 MHz` dynamically shifted Single-Superhet's tuned IF from `1875 MHz` down to `375 MHz` (mapped IF `355–395 MHz`, Nyquist-clean for `fs = 1.5 GHz`). Added both starters and renamed them `Low-Band Direct-RF` and `High-Band Superhet`.
- **Step 4 (`4. Planes & Routes`):** Corede intelligently auto-selected the overlap midpoint `1350 MHz` as the initial seam and assigned `[100, 1350)` / `[1350, 6000]`. Enabled `Governing seam check = MDS step` (`<= 2.5 dB`) and checked `Direct same-plane match to required plane` on both receivers. Clicking **`Preview Routing`** produced no visible response (apparent no-op). Clicked **`CREATE & EVALUATE SUITE`** — evaluation completed in ~2.3 seconds.

### Phase 2: Initial Suite Evaluation & Diagnosing the MDS Failure
- **Initial Suite Result (`Run a608ac0f1ac5`):** `Whole suite: Fail`, `Open obligations · 3` (`Instantaneous Window`, `Phase Continuity Obligation`, `Chassis <= 45 W`), `1 failed · 2 provisional · 1 passed`:
  - `Wideband Surveillance & DF MDS`: **`Fail`** (`-117.341 dBm` vs `-118 dBm`, margin `-0.6586 dB`, limiting coordinate `2460 MHz @ +65 °C` on `High-Band Superhet`)
  - `Wideband Surveillance & DF SFDR3`: `Provisional · estimated` (`90.62 dB` vs `80 dB`, margin `+10.62 dB`)
  - `Crossover MDS step`: `Provisional · estimated` (`1.169 dB` vs `2.5 dB`, margin `+1.331 dB`)
  - `Allocated Centers`: `Pass`
- **Member RF Health Warnings** also flagged three real RF concerns on `High-Band Superhet` `mix1`: `LOW_IMAGE_REJECTION (19.4 dB at 2460 MHz)`, `IMAGE_OVERLAPS_RF ([2100, 6750] MHz)`, and `REACTIVE_MIXER_IMAGE_TERMINATION`.
- Clicked **`Inspect High-Band Superhet at limiting coordinate`** from `Finding Details`:
  - Opened `High-Band Superhet` cleanly in `Suite Context`, pinned directly to `Ref: 2460.00 MHz`, `+65 °C`, with a top dark refinement bar (`Refining · Wideband Surveillance & DF MDS` + `← Back to suite finding`).
  - **Key engineering insight:** The Closed-Sum Bottleneck Table immediately showed that the MDS failure was *not* caused by `lna1` (`11.4%` NF) or image-band folded noise (`0.5%` NF). Instead, **`dsa1` (`35.9%` of NF) + `if_amp` (`32.7%` of NF) drove `68.6%` of total NF**, because `dsa1` was initialized to `4 dB` attenuation (`G_A = -5.1 dB`) right after `presel_bank` (`-3.2 dB`), `mix1` (`-7.8 dB`), and `if_bpf` (`-1.5 dB`), dragging cumulative gain down to `-2.27 dB` before `if_amp`.

### Phase 3: Guided 1D Sweep, Adoption, Audits & Coherence Verification
- Switched to **`Optimize & Compare` → `1D / 2D Pareto Sweep`** (`Enforcing active Suite governing targets: MDS, SFDR3`). Swept `dsa1.attenuation_db` from `0` to `10 dB` (`11` pts):
  - `0–3 dB` showed as feasible (4/11), `4–10 dB` infeasible. Previewed `Point Idx = 0` (`0 dB` → `PASS` across ref & evaluated band; showed exact `Suite Impact: re-evaluates 1 instance(s); revalidation needed for 0 power, 0 window, 0 joint obs.`) and clicked **`Adopt Preview`**.
  - Member auto-reevaluated cleanly: `NF_IEEE` dropped from `6.63 dB` to **`4.35 dB`**, worst `MDS` improved from `-117.25 dBm` to **`-119.59 dBm`** (`+1.59 dB` margin across `-20/+25/+65 °C`), `SFDR3` rose to `91.99 dB`, and `ADC Headroom` remained healthy at `+16.77 dB`.
- Explored all remaining Member Workbench tabs on `High-Band Superhet`:
  - **`Frequency Plan`:** Cleanly confirmed `RF = 2460 MHz | LO1 = 2835 MHz | IF1 = 375 MHz | Image1 = 3210 MHz` — immediately explaining *why* image rejection was only `19.4 dB` (`3210 MHz` lands right inside `presel_bank` `band_2` `[2100–3675 MHz]`).
  - **`RF Integrity Audits`:** `Spurs & Image` found `271/314` in-RTBW spurs (`Worst In-Channel Mixer Spur: 85.6 dBc`, all tagged estimated); `LPI / EMSEC` flagged `-30.9 dBm` LO emission vs `-90 dBm` limit (failing by `59.1 dB`); `Co-Site EW & PLL` ran cleanly (`Survivable: NO · POI Loss: 19.14%` + PLL `f_loop` scan-rate vs reciprocal-mixing trade); **`AGC Sweep`** got stuck with red `Audit result is unavailable.`.
  - **`Coherence & Array`:** Entered realistic 2-channel mismatch (`CH2 RF Delay = 0.5 ns`, `Clock Skew = 15 ps`, `Skew Tempco = 0.2 ps/°C`) and clicked `Apply Channel Table`.
    - Verified first-principles physics:
      - `RF_DELAY_PHASE`: $360 \times (\mathrm{RTBW}/2) \times \Delta\tau_{\rm RF} = 360 \times 20\text{ MHz} \times 0.5\text{ ns} = 3.60^\circ$ → UI reported **`3.60°`** (exact).
      - `CLOCK_SKEW_PHASE`: At `f_ADC_in = 375 MHz` (mapped IF) and worst thermal delta $|-20 - 25| = 45^\circ\text{C} \Rightarrow \Delta t_{\rm clk} = 15 + 0.2 \times 45 = 24\text{ ps}$, $360 \times 375\text{ MHz} \times 24\text{ ps} = 3.24^\circ$ → UI reported **`3.24°`** (exact).
    - `Max Total RMS AOA` updated cleanly (`0.043° → 0.236°`), yet red `Audit result is unavailable.` persisted right beside those valid numbers.
  - **`Sign-Off & Export`:** Showed governing rows (`MDS +1.59 dB / 99.5% MC yield`, `SFDR3 +11.99 dB / 100.0% MC yield`), diagnostic audits (`IMAGE_REJECTION = 19.34 dB FAIL`, `MAX_LPI = -30.94 dBm FAIL`), DC rail rollup (`6.300 W` for `x2 ch`), OAT Tornado & Monte Carlo plots, live Python `.model_copy` override snippet reflecting `dsa1.attenuation_db = 0.0`, and inline System SVG diagram.

### Phase 4: Round-Trip to SystemSuite, Chassis Power Budget & A/B Crossover Trade
- Clicked **`← Back to suite finding`**: SystemSuite **automatically re-evaluated** (`Run 7728c6bdc5eb`), upgraded `Whole suite` from `Fail` to **`Provisional · estimated`**, displayed a clear refinement diff (`Since opening for refinement · Fail (-117.3 dBm) → Provisional · estimated · -118.3 dBm`), and shifted the limiting MDS coordinate to `Low-Band Direct-RF` (`690 MHz @ +65 °C`, `+0.2851 dB` margin).
- Inspected **`BRIEF`** (clean CRUD for planes, cases, services, requirements) and **`RECEIVERS`** (clean side-by-side summary cards showing `Low-Band Direct-RF: 4.00 W/ch / 8.00 W × 2 ch` and `High-Band Superhet: 3.15 W/ch / 6.30 W × 2 ch`).
- On **`SYSTEM` → `Quick Power Budget`**, authored all 4 chassis power owners (`Low-Band Direct-RF: 8 W`, `High-Band Superhet: 6.3 W`, `Clock & Sync: 4 W / Upper 5 W`, `Backplane & Processing: 22 W / Upper 23 W`). Switching to `Evaluate` auto-reevaluated `Chassis <= 45 W` from `Open` to `Provisional · estimated` (`40.3 W · nominal estimate`, `+4.7 W` margin), uncovering the `Upper (W)` disappearance bug on `Modeled` receiver rows (see P0-2 below).
- On **`REVIEW`**, forked `Rev A` into `Dual-Band DF — 1250 MHz Crossover (Rev B)`, used **`SYSTEM` → `Move Crossover (Joint Edit)`** to shift the seam cleanly from `1350 MHz` to `1250 MHz`, and ran **`A/B Trade Comparison`** on A's frozen brief:
  - Both candidates shared identical band extrema (`MDS = -118.29 dBm @ 690 MHz`, `SFDR3 = 91.985 dB @ 5410 MHz`), while paired `B − A` deltas quantified the exact `1250–1350 MHz` transition trade: `Rev B` improved sensitivity by up to **`-1.288 dB`** (`@ 1280 MHz, +65 °C`) at the cost of **`-2.312 dB`** lower SFDR3 (`@ 1280 MHz, -20 °C`) and a wider crossover MDS step (`1.11 dB → 1.35 dB`, margin `+1.39 → +1.15 dB`).
  - Committed a formal `Defer Decision` note, downloaded `.suite-replay.json` (`627.8 kB`), and saved `.corede-suite.json` via `Save Editable Suite`.
- Briefly inspected `Low-Band Direct-RF` (confirming `presel_bank` drives `57.5%` of NF across its 5 sub-octave branches, explaining the periodic NF ripple peaking near `690 MHz` and `128.8 MHz`), inspected the clean `+ Add Stage` dialog (`11` stage kinds, explicit insertion position keeping ADC terminal), and reviewed `/guide/` (13 structured sections, 15 crisp `.webp` figures, worked labs, and a practical `If you see / Check` recovery table).

---

## 4. Key Strengths (What Corede Gets Right)

1. **Closed-loop System-to-Member refinement UX:** Clicking `Inspect <Receiver> at limiting coordinate` opens the receiver pinned to the exact failing frequency and temperature corner in `Suite Context`, and clicking `← Back to suite finding` triggers automatic suite re-evaluation with an explicit `Since opening for refinement` before/after comparison. This is the strongest workflow in the application.
2. **Epistemic honesty and obligation tracking:** Corede refuses to rubber-stamp estimated designs as `Pass`. Distinguishing `Pass`, `Provisional · estimated`, `Open`, and `Fail` — and surfacing missing window evidence, phase continuity obligations, uncharacterized mixer spurs, and image-band overlap — builds genuine engineering rigor.
3. **Trustworthy core RF & coherence physics:** Where spot-checked against first-principles formulas (`RF_DELAY_PHASE = 3.60°`, `CLOCK_SKEW_PHASE = 3.24°` at mapped IF across thermal corners, closed-sum NF/IIP3 attribution), the engine produced exact, physically sound results.
4. **Live Nyquist-aware starter synthesis:** Step 3's dynamic ADC sample-rate selection, Nyquist collision count (`3` at `100–6000 MHz` → `0` at `100–1500 MHz`), automatic tuned-IF repositioning (`1875 MHz → 375 MHz`), and `300 MHz` ITU external-noise partitioning guidance meaningfully assist real RF architecture decisions.
5. **Decision-grade A/B comparison & provenance:** Frozen-brief common comparison separating independent extrema from exact paired `B − A` deltas, tracking window coverage diffs, and packaging portable `.suite-replay.json` bundles with decision rationales is well thought out for PDR/CDR reviews.
6. **Exceptionally well-crafted built-in `/guide/`:** Progressive examples, crisp screenshots, physical RF explanations (available vs. delivered power, RBW vs. RTBW vs. occupied BW + edge guards), and an `If you see / Check` troubleshooting table directly answer most conceptual questions.

---

## 5. Prioritized Findings (Defects, Trust Risks & Usability Friction)

### P0 — High-Severity Engineering Trust & Correctness Defects

#### P0-1: Guided 1D Sweep silently evaluates at the coldest temperature corner (`-20 °C`) and hides temperature scope
- **Directly Observed Behavior:** With our SystemSuite thermal corners set to `-20, +25, +65 °C` (and `High-Band Superhet` opened at the `+65 °C` failing spot), running `Guided 1D Sweep` on `dsa1.attenuation_db` (`0–10 dB`) plotted `NF_IEEE ≈ 3.95 dB` at `0 dB` and `≈ 6.1 dB` at `4 dB`, marking `0, 1, 2, 3 dB` as green (`4/11 Feasible`). Immediately after adopting `0 dB`, `Design & Ladder` at `2460 MHz @ +65 °C` reported `NF_IEEE = 4.35 dB` (`0.40 dB` higher; previously `6.63 dB` at `4 dB`). Neither the sweep banner nor the Plotly chart header stated what temperature the sweep used.
- **Practical Engineering Impact:** **High trust hazard.** On any standard ascending military/industrial corner vector (`[-20, 25, 65] °C` or `[-40, 25, 85] °C`), the first corner is the *coldest* temperature — which produces the *lowest* (best-case!) passive thermal noise (`T_e = (L-1) T_phys`). Points near the MDS limit can appear green (`Feasible`) in the 1D sweep even though they fail at hot temperature (`+65 °C`), misleading the engineer during tuning.
- **Root-Cause Verification (Source Inspection):** Confirmed in `src/corede/ui/session.py:2397-2411`: `run_guided_sweep_1d` sets `t_single = float(scen.temp_corners_c[0])` when `temp_corners_c` is non-empty, passing only that single corner into `sweep(...)`.
- **Recommendation:** Either evaluate the 1D sweep across all active scenario temperature corners (taking worst-case margin per sweep point) or default to the worst hot/cold corners and **explicitly display the evaluated temperature(s)** in both the sweep banner and chart title.

#### P0-2: `Quick Power Budget` silently erases `Upper (W)` on `Modeled` receiver rows under a green success toast
- **Directly Observed Behavior:** On `SYSTEM → Chassis Power Entries & Owner Bounds → Quick Power Budget`, the pre-populated `Low-Band Direct-RF` (`8 W`) and `High-Band Superhet` (`6.3 W`) rows defaulted to `Origin = Modeled`. Entering `Upper (W) = 9` and `7.5` respectively and clicking `Save` produced positive green toasts (`Saved power entry for ...`), but **both `Upper (W)` fields immediately cleared back to blank**. The authored entries underneath recorded `nominal 8 W ± 1 W · modeled` and `nominal 6.3 W ± 1.2 W · modeled`, yet `Evaluate → Chassis <= 45 W` reported **`40.3 W · nominal estimate` (`+4.7 W` margin)** and flagged `Upper bounds missing · Low-Band Direct-RF, High-Band Superhet` rather than evaluating the `44.5 W` (`+0.5 W` margin) worst-case upper bound. By contrast, subsystems added via `+ Add Subsystem` defaulted to `Origin = Engineering Judgment` and retained their upper bounds (`5 W`, `23 W`).
- **Practical Engineering Impact:** **High engineering safety risk.** An engineer who enters upper bounds for every chassis owner in the same inline table and receives green confirmation toasts has every reason to believe `44.5 W <= 45 W` (`+0.5 W` margin) is being enforced — instead, receiver upper bounds are silently ignored and an optimistic `+4.7 W` nominal margin is shown.
- **Root-Cause Verification (Source Inspection):** Confirmed in `src/corede/ui/suite_evidence.py:759-763`: `unc_adm = orig_v in ("measured", "engineering_judgment") and unc_q >= 0.0`. Because receiver rows default to `orig_v == "modeled"`, saving `Nom` + `Upper` sets `uncertainty_admissible_as_bound = False`, causing `power_entry_bounds()` on re-render to return `init_hi = None` (clearing the input box) without any warning.
- **Recommendation:** Never silently drop a user-entered `Upper (W)` while showing a positive toast. If policy forbids `modeled` ± uncertainty from acting as an admissible bound, either warn inline on save and offer a one-click switch to `Engineering Judgment` / explicit `Upper` bound, or disallow entering `Upper (W)` until an admissible origin is selected.

#### P0-3: `Stage-by-Stage Power & Closed-Sum Bottleneck Table` renders `Kind`, `G_A (dB)`, and `NF (dB)` completely blank
- **Directly Observed Behavior:** In Member Workbench `Design & Ladder`, the `Stage-by-Stage Power & Closed-Sum Bottleneck Table` displays column headers `Stage | Kind | G_A (dB) | NF (dB) | P_in MDS | ...`, but **every single cell under `Kind`, `G_A (dB)`, and `NF (dB)` is empty** across all rows (observed on both `High-Band Superhet` and `Low-Band Direct-RF`).
- **Practical Engineering Impact:** `G_A` and `NF` per stage are the two most fundamental columns in an RF cascade table. Leaving them blank forces the engineer to constantly scroll back and forth to the horizontally clipped stage cards above to read stage gain and noise figure, and looks immediately broken to a first-time user.
- **Root-Cause Verification (Source Inspection):** Confirmed by comparing `src/corede/ui/tabs_design.py:1246-1248` (which binds fields `"kind"`, `"g_a"`, `"nf"`) against `src/corede/render/tables.py:107-125` (`StageTableData.to_dict_rows()` never emits `"kind"`, `"g_a"`, or `"nf"` keys).
- **Recommendation:** Emit `"kind"`, `"g_a"`, and `"nf"` in `StageTableData.to_dict_rows()` (or align column field names with the row schema) and add a UI regression assertion verifying non-empty cells for active stages.

---

### P1 — Significant Workflow, Diagnostic & Correctness Defects

#### P1-1: Frequency-index cache mismatch breaks `AGC Sweep` and prints red `"Audit result is unavailable."` on `Coherence & Array`
- **Directly Observed Behavior:** After opening `High-Band Superhet` at the suite limiting coordinate (`2460 MHz`), `RF Integrity Audits → AGC Sweep` displayed red `Audit result is unavailable.` and stayed stuck on `Computing audit for Starter (single_superhet)...`. On `Coherence & Array`, valid AOA/ambiguity pills (`Max Total RMS AOA: 0.236° | Calibrated RX Floor: 0.232° | Min Ambiguity Margin: +19.99°`) rendered directly alongside red `Audit result is unavailable.` (both before and after clicking `Apply Channel Table`).
- **Practical Engineering Impact:** Renders `AGC Sweep` unusable when refining from a suite finding, and actively undermines user trust in `Coherence & Array` (where the engineer cannot tell whether the AOA numbers are stale, invalid, or evaluated at the wrong frequency).
- **Root-Cause Verification (Source Inspection):** Confirmed in `src/corede/ui/session.py`: `is_domain_fresh()` (`lines 2593, 2614`) computes the cache key using `freqs[slot.freq_idx]`, whereas `ensure_domain()` (`lines 2677, 2733, 2832`) uses `freqs[doc.reference_view.freq_idx]`. Whenever `slot.freq_idx != doc.reference_view.freq_idx` (such as opening a suite finding at `2460 MHz`), the keys never match, causing `app.py:368-369` to flag `"Audit result is unavailable."` even after computation succeeds — and causing `agc` and `coherence_extras` to run at the wrong frequency index.
- **Recommendation:** Use a single canonical reference frequency index (`slot.freq_idx`) consistently in both `is_domain_fresh()` and `ensure_domain()`.

#### P1-2: Coarse SystemSuite frequency grid vs. finer Member Workbench grid produces mismatched worst-case coordinates and margins
- **Directly Observed Behavior:** On our `100–6000 MHz` brief, SystemSuite evaluated `30` frequency coordinates (`11 base samples plus required breakpoints and handoffs`) and reported:
  - Initial `High-Band Superhet` worst MDS: **`-117.341 dBm @ 2460 MHz, +65 °C`** (Suite) vs **`-117.25 dBm @ 1466.2 MHz, +65 °C`** (Member Workbench in `Suite Context`).
  - Post-fix `Low-Band Direct-RF` worst MDS: **`-118.29 dBm @ 690 MHz, +65 °C`** (Suite) vs **`-118.27 dBm @ 128.8 MHz, +65 °C`** (Member Workbench in `Suite Context`).
- **Practical Engineering Impact:** Across a `5.9 GHz` span, `11` base samples is ~`590 MHz` spacing. Even with filter/bank breakpoints added, narrow passband ripple peaks or stopband skirt roll-offs between sample points can easily exceed a `0.1–1.0 dB` margin. In our session the difference was small (`0.09 dB` / `0.02 dB`), but in a tighter design the SystemSuite could report `Provisional` (margin `+0.05 dB`) while the Member Workbench reports `Fail` (`-0.05 dB`) under the *same* `Suite Context`.
- **Recommendation:** Increase the default suite sampling density (or expose a clear `Grid points / Adaptive sampling` control in Step 2 & `BRIEF`), and surface a clear explanation whenever member-grid extrema differ from suite-grid extrema.

#### P1-3: False-positive `REACTIVE_MIXER_IMAGE_TERMINATION` at `|Γ| = 0.068` and duplicated advisory banners on `Evaluate`
- **Directly Observed Behavior:** On SystemSuite `Evaluate`, two separate advisory panels appeared:
  1. Top collapsed banner: `Member RF Health Warnings (3 advisory diagnostics)` (`max |Gamma_out,im|=0.817`, `IMAGE_OVERLAPS_RF`, `LOW_IMAGE_REJECTION`).
  2. Middle expanded accordion: `Member & Evaluation Advisories (2 — Non-Governing)` listing *two* `REACTIVE_MIXER_IMAGE_TERMINATION` entries for the same stage `mix1` — one with `max |Gamma_out,im|=0.817` and one with **`max |Gamma_out,im|=0.068`**.
- **Practical Engineering Impact:** `|Γ| = 0.068` corresponds to a `23.3 dB` return loss (`VSWR 1.15:1`) — an *excellent* resistive match, not a reactive termination. Flagging `|Γ| = 0.068` as a reactive hazard alongside `0.817` in a duplicated panel creates noise and makes an RF engineer doubt the diagnostic engine's threshold logic.
- **Root-Cause Verification (Source Inspection):** Confirmed in `src/corede/engine/cascade.py:1495`: `if isinstance(last_active, (Filter, SwitchedBank)) or np.any(np.abs(gamma_s_m_im) > 0.7):`. Whenever a `Filter` or `SwitchedBank` precedes a passive mixer, the warning fires unconditionally regardless of `|Γ_out,im|`.
- **Recommendation:** Either gate the warning on actual image-band mismatch (e.g., `|Γ_out,im| > 0.7`), or if warning structurally on reflective filters before passive mixers even when an in-band image happens to be matched, reword the message so it does not claim `|Γ| = 0.068` is a reactive termination. Consolidate the two redundant advisory panels on `Evaluate` into one deduplicated, severity-ordered panel.

#### P1-4: `Preview Routing` button on Wizard Step 4 behaves as a silent no-op
- **Directly Observed Behavior:** Clicking `Preview Routing` on Step 4 (`4. Planes & Routes`) produced zero visual change, no modal/toast, and no network activity, because the live routing text was already populated above it.
- **Root-Cause Verification (Source Inspection):** Confirmed in `src/corede/ui/suite_wizard.py:1098-1107`: `_preview()` recomputes and writes the exact same `preview_msg` text that `_trigger_preview()` already updates automatically on every field `on_change` event.
- **Recommendation:** Remove the redundant `Preview Routing` button (keeping the live auto-updating routing preview and clearly labeling it `Live Routing Preview`) or make it open a visual interval/seam diagram preview.

#### P1-5: Guided 1D Sweep lacks governing metric traces (`MDS`, `ADC Headroom`), numeric table, and direct point selection
- **Directly Observed Behavior:** Even though the sweep banner read `Enforcing active Suite governing targets: MDS, SFDR3`, the Plotly chart only plotted `NF_IEEE`, `IIP3`, `SFDR3 Thermal`, and `Min P1dB Margin` (not `MDS` or `ADC Headroom`). There was no numeric readout table, selecting a candidate required typing an integer `Point Idx` (`0..10`) instead of clicking on the plot or picking `0.0 dB` from a list, and clicking `Adopt Preview` immediately wiped the sweep plot back to `"Click Run Sweep..."` with no post-adoption KPI summary.
- **Recommendation:** Plot `MDS` and `ADC Headroom` when active, provide a compact clickable parameter/metric table (or Plotly point click-to-preview) labeled by parameter value rather than array index, and retain a concise before/after adoption summary banner.

---

### P2 — Moderate UX, Clarity & Visualization Friction

1. **Fragmented receiver naming & raw internal ID leaks:** The same receiver appeared across screens under five different strings: `High-Band Superhet` (card/header), `inst_rx2/if_inst_rx2` (Wizard Step 4 summary & `Move Crossover`), `def_rx2_0d39` (`SYSTEM` / `EVALUATE`), `Starter (single_superhet)` (`Optimize & Compare`, `AGC Sweep`), and `Suite Starter (Single-Superhet)` (`RF Level Ladder`, `OAT Tornado`). Users should see their chosen receiver label everywhere, with internal IDs demoted to subtle secondary metadata.
2. **Chart label & legend collisions across multiple plots:**
   - **SystemSuite MDS plot:** Horizontal `Limit: Wideband Surveillance & DF MDS (-118 dBm)` text overlaps directly onto the plotted curves (`1350–2600 MHz`).
   - **SystemSuite Chassis Power plot:** X-axis condition label is clipped and covered by the legend.
   - **A/B Trade Comparison trace plot:** `A seam 1350 MHz` and `B seam 1250 MHz` labels visually cross over each other.
   - **Member RF Level Ladder:** `ADC NSD@RBW (-105.0 dBm) | Load +2.0 dB` overlaps the green `Signal MDS` trace.
   - **Member LPI / EMSEC chart:** Orange `unevaluated emitter(s)` footer note overlaps the x-axis title `Gain State & Internal Emitter`.
   - **Member Frequency Plan:** Nyquist boundary lines `k=1..4` are labeled, while `k=5..8` (`3750–6000 MHz`) have no labels.
3. **Single-channel vs. multi-channel DC power ambiguity on `Design & Ladder`:** The `DC Power` KPI card on `Design & Ladder` reads `3.15 W — Steady active chain draw` without specifying `(per channel)`, while `Sign-Off & Export` reports `6.300 W (x2 ch)` and `RECEIVERS` shows `3.15 W/ch (6.30 W × 2 ch)`. Showing `3.15 W/ch (6.30 W × 2 ch)` on `Design & Ladder` eliminates a classic multi-channel power misread.
4. **Confusing `Unknown` provenance tag on Estimated Starter `Gain (dB)`:** Opening `Edit Stage: lna1` on an Estimated Starter displays `Gain (dB) = 16` tagged **`Unknown`** (amber) right above `Noise Figure (dB) = 1.5` tagged **`Estimated`** (because `s_params` provenance is `unknown`). Either tag synthesized starter gain/loss as `Estimated` or clearly explain the `s_params` distinction.
5. **Unclear `PARTIAL_FREQ_COVERAGE` on `High-Band Superhet` in `Suite Context`:** After fixing `dsa1`, `High-Band Superhet` displayed `Provisional · partial coverage` (`PARTIAL_FREQ_COVERAGE`) even though `Evaluated Conditions` showed `1350.0-6000.0 MHz` (its full allocated span). Expanding `Why provisional?` only repeated `PARTIAL_FREQ_COVERAGE` without stating *which* frequency range or breakpoint was missing (e.g., standalone `1200–6000 MHz` requirement vs `1350–6000 MHz` suite allocation).
6. **Mixed temperature scopes inside `Stage-by-Stage` table:** At the `+65 °C` spot, `P_in MDS` reflects `+65 °C` while `P1dB Mgn`, `CW Mgn`, and `V/I Stress` display `@-20C` (worst-corner stress) without a table footnote or column header explaining why two temperatures appear on the same row.
7. **`MC Trials` input vs. hardcoded `Run MC (N=1000)` button:** On `Sign-Off & Export`, an editable `MC Trials = 200` input sits right above a button labeled `Run MC (N=1000)` (which overwrites `mc_trials` to `1000` rather than running the entered count). A button `Run Monte Carlo` that honors the input (plus optional quick chips `200` / `1000`) would be far clearer.
8. **Wizard rough edges:**
   - On Step 3, momentarily clearing `Starter f_min (MHz)` immediately unmounts all three architecture cards, causing jarring layout jump while retyping.
   - On Step 3, the added receivers list omits frequency span (`100–1500 MHz`, `1200–6000 MHz`) and modeled power — the exact two numbers an engineer checks when verifying a partition before clicking `Next`.
   - On Step 4, `Priority` (`1` vs `2`) has no inline explanation of whether lower or higher numbers win overlap ties (the route summary implies `Priority 2` / upper path owns the exact `1350 MHz` seam).
   - Wizard step pills (`1. Brief & Planes ...`) scroll out of view with the modal body on Steps 2–4 instead of staying pinned in the dialog header.

---

### P3 — Minor Polish Items

- `+ + Add Stage` button on `Design & Ladder` renders a double plus sign (icon `+` plus label `+ Add Stage`).
- `Solver AuditWarnings` accordion header at the bottom of `Design & Ladder` is missing a space (`Audit Warnings`).
- Empty `Upload .corede.json` widget on Wizard Step 3 displays raw Quasar progress text `0.0B / 0.00%`.
- `Quick Power Budget` generated citation wraps an extra parenthesis on subsystem entries (`(Subsystem budget allocation (Backplane & Processing))`).
- Mixed significant-figure formatting in `Evaluate` matrix (`-118.3 dBm` vs `+0.2851 dB`).
- Low text contrast on amber `Provisional · estimated` pills (white text on bright amber) and `Open obligations` outline badges.
- Browser `<title>` (`Coherent RF Receiver Chain Designer`) differs slightly from Project Hub hero heading (`Coherent RF System & Receiver Workbench`).
- Stage card strip on `Design & Ladder` (`8 stage(s) + ADC`) requires horizontal scrolling even at `1440px` desktop width (especially when the stage editor drawer opens, which also squeezes the stage table into horizontal scrolling).

---

## 6. Critical First-Principles Evaluation of Corede's Fundamental UI/UX Architecture

Stepping back from individual bugs, I critically evaluated whether Corede's overall interaction model — **SystemSuite (`BRIEF` / `SYSTEM` / `RECEIVERS` / `EVALUATE` / `REVIEW`) + Drill-Down Member Workbench (6 tabs)** — is fundamentally sound or needs rethinking.

### What Should *Not* Be Changed (Validated Architecture Decisions)
- **Keeping SystemSuite and Member Workbench as two distinct, tightly linked levels is the right abstraction.** An RF systems engineer genuinely switches between *system-level partitioning/obligations* (band allocation, crossovers, chassis power, cross-receiver trade-offs) and *receiver-level RF design* (stage cascade, LO/IF frequency plan, spurs, AGC, channel coherence). The `Inspect <Receiver> at limiting coordinate` → `← Back to suite finding` bridge makes this two-level model productive rather than disjointed.
- **Keeping `RECEIVERS` separate from `SYSTEM` (rather than merging them) makes sense today.** I considered recommending merging `RECEIVERS` into `SYSTEM` to cut one top-level tab, but rejected that idea: `RECEIVERS` currently acts as a clean, fast launchpad with per-receiver MDS/SFDR3/W-per-ch KPIs and direct jumps to `Member Workbench`, `Frequency Plan`, and `Coherence`. Merging it into `SYSTEM`'s dense vertical page would degrade usability.
- **Keeping `Whole suite` strictly governed by the authored Brief (not silently overridden by advisory audits) is sound.** However, severe member RF hazards (`IMAGE_REJECTION = 19.3 dB`) deserve a cleaner, non-duplicated summary strip on `Evaluate`.

### Architectural Improvements I Am Confident Beyond Reasonable Doubt Will Materially Improve Corede

1. **Sub-tab `SYSTEM` the same way `REVIEW` is already sub-tabbed.**
   - *Why:* `REVIEW` uses horizontal sub-tabs (`Current Run & Fork`, `A/B Trade Comparison`, `Read-Only Results`, `Strict Replay`) and feels calm, scannable, and purposeful. By contrast, `SYSTEM` is a 3-screen-tall vertical monolith mixing top-down budget, receiver/resource topology, physical plane mapping, case configurations, frequency routing, interactive architecture plots, chassis power budgeting, and window observations. When `Evaluate` tells a user `Manage Power & Evidence in System`, they have to hunt past four dense sections to find the power and window editors.
   - *Proposed structure:* Split `SYSTEM` into three focused sub-tabs matching the actual engineering tasks performed there:
     1. **`Architecture & Routing`** (installed receivers/resources, configurations, route intervals, crossover seams, architecture diagram, top-down budget)
     2. **`Planes & Interfaces`** (physical reference planes, direct-match vs. front-end transfer mapping, chassis membership)
     3. **`Power & Evidence`** (chassis power ledger, window observations, joint acquisition declarations — direct deep-link target from `Evaluate` open obligations!)
   - *Confidence check:* Zero data-model change, mirrors Corede's own `REVIEW` sub-tab pattern, and directly speeds up the #1 repetitive suite workflow (closing open obligations from `Evaluate`).

2. **Flip the Setup Wizard's entry framing from ontology-first to RF-mission-first (with inline domain hints).**
   - *Why:* Today, Step 1 immediately asks a brand-new user for `Required Plane Label`, `Source Revision`, `Chassis Power Boundary`, and `Advanced Identifiers (Plane / Boundary IDs)` with zero explanation. An RF engineer approaching a new system thinks first in terms of **frequency span, bandwidths, sensitivity/linearity targets, and number of channels**, and *then* qualifies physical reference planes and power boundaries.
   - *Proposed change:* Either lead Step 1 with the core RF brief (Suite Name, Band `f_min–f_max`, RBW/RTBW, MDS/SFDR3, Corners) and place Reference Planes & Chassis Boundary in Step 2 (or collapsible defaults with a one-sentence inline explanation of why Corede tracks reference planes), and add 1-line inline tooltips for `Required Plane`, `Direct same-plane match`, and `Priority` tie-breaking.
   - *Confidence check:* Preserves 100% of Corede's rigorous plane/boundary semantics while dramatically reducing first-5-minute newcomer friction (without forcing users to read `/guide/` before completing Step 1).

3. **Enforce a single canonical identity and scope contract between SystemSuite and Member Workbench.**
   - *Why:* Three separate friction points traced back to the same architectural seam: (a) five inconsistent receiver names/IDs across tabs, (b) `slot.freq_idx` vs `doc.reference_view.freq_idx` cache divergence breaking `AGC Sweep` and `Coherence & Array`, and (c) different frequency grids (`30` suite points vs finer member grid) and single-corner `-20 °C` 1D sweep evaluation vs 3-corner suite evaluation.
   - *Proposed change:* Make `Suite Context` enforce one shared receiver display label, one shared reference-frequency cursor across all domain audits, explicit multi-corner (or clearly labeled corner) evaluation in Guided 1D Sweep, and transparent grid parity (or explicit delta notice) between suite and member evaluations.

---

## 7. Prioritized Improvement Roadmap (Highest Impact First)

1. **Fix the three P0 trust/rendering bugs immediately:**
   - Fix `StageTableData.to_dict_rows()` so `Kind`, `G_A (dB)`, and `NF (dB)` populate on `Design & Ladder`.
   - Fix `run_guided_sweep_1d` so multi-corner designs never silently evaluate feasibility at `temp_corners_c[0]` (coldest corner), and label evaluated temperature(s) plus `MDS` / `ADC Headroom` traces.
   - Fix `Quick Power Budget` so entering `Upper (W)` on `Modeled` receiver rows never silently clears the field under a green success toast.
2. **Fix the P1 workflow/diagnostic bugs:**
   - Align `is_domain_fresh()` and `ensure_domain()` on `slot.freq_idx` to unblock `AGC Sweep` and eliminate spurious `Audit result is unavailable.` on `Coherence & Array`.
   - Fix `REACTIVE_MIXER_IMAGE_TERMINATION` false-positive messaging at `|Γ| = 0.068` and merge the two duplicate advisory panels on `Evaluate`.
   - Address suite-vs-member grid density parity and remove/repurpose the no-op `Preview Routing` button on Wizard Step 4.
3. **Apply high-confidence UX polish & `SYSTEM` sub-tabbing:**
   - Sub-tab `SYSTEM` into `Architecture & Routing`, `Planes & Interfaces`, and `Power & Evidence`.
   - Unify receiver display naming across all tabs, fix the 6 observed Plotly label/legend collisions, clarify single-channel vs. multi-channel DC power on `Design & Ladder`, and add clickable parameter-value selection to Guided 1D Sweep.

---

*Review completed without modifying any source code or test files. All findings are grounded in firsthand browser interaction at `http://127.0.0.1:8085` with targeted post-observation source verification clearly distinguished above.*
