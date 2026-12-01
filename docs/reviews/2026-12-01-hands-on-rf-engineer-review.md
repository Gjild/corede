# Independent Hands-On RF Engineer Review of Corede (SystemSuite & Workbench)

- **Date:** 2026-12-01
- **Reviewer Persona:** RF Systems Engineer new to Corede
- **Interface Tested:** Live NiceGUI browser workbench (`uv run corede ui --host 127.0.0.1 --port 8091 --no-show --workspace-dir <scratch_workspace>`)
- **Primary Engineering Objective:** Design, evaluate, debug, refine, and execute an architecture trade for a **50 MHz – 6 GHz dual-band coherent surveillance/DF receiver SystemSuite** (Direct-RF low-band + Tuned Single-Superheterodyne high-band, 20 MHz occupied / 24 MHz guarded instantaneous window, `-118 dBm` MDS, `78 dB` thermal SFDR3 at `10 kHz` RBW / `10 dB` SNR over `-20 / +25 / +65 °C`, `<= 2 dB` crossover MDS step, `<= 35 W` chassis DC power budget, and open cross-band phase continuity obligation).
- **Independence & Scope Note:** No previous review documents in `docs/reviews/` were read. No application code or tests were modified. Directly observed browser behavior is strictly separated from follow-up read-only source inspection and recommendations.

---

## 1. Executive Summary & Candid Overall Assessment

**Bottom line:** Corede's underlying **RF physics engine and engineering-evidence discipline are genuinely impressive and unusually trustworthy**, far ahead of typical spreadsheet or naive block-diagram RF calculators. Its selective evidence staleness, explicit physical reference plane enforcement, exact binary64 routing/gap/priority-tie checks, strict provenance tracking, and frozen-brief A/B trade comparison with paired `B − A` deltas feel like they were built by someone who has actually suffered through real RF design reviews.

**However, Corede's browser UI is not yet ready for smooth, frustration-free daily engineering work on a greenfield SystemSuite.** A new RF engineer starting from `New SystemSuite` immediately hits multiple severe defects and structural friction points that block or obscure the very physics engine that makes Corede valuable:

1. **Critical UI Bugs Caught Firsthand:**
   - **Broken `SwitchedBank` stage drawer (`AttributeError` crash):** Clicking `presel_bank` (the #1 noise contributor at 54% NF in Corede's own `Estimated Starter`) silently throws `AttributeError: 'CascadeResult' object has no attribute 'freqs_hz'` on the server (`tabs_design.py:613`), rendering a truncated drawer with **zero** editable parameters or branch views and zero error message in the browser.
   - **Broken `EVALUATE` Service Metric Plot refresh lifecycle:** Adding `MDS` after `SFDR3` left the `Metric` dropdown permanently frozen on `["SFDR3"]` even while `MDS` and `Crossover MDS step` were our two failing governing requirements. Worse, switching from an open suite to `Try a modeled system` (`Matched-source MDS example`) suppressed the **entire** Service Metric Plot because stale Plotly widget references from the previous suite were never cleared (`suite_evaluate.py:938-948, 1164-1168`).
   - **False "stale basis" error on incomplete Window Observations:** Leaving `Window (MHz)` blank in `Add Window Observation` saves silently as an incomplete draft, then reports *"Observation 'wo_...' is stale against current hardware/config basis"* instead of explaining that observed window width is unset (`suite_eval.py:461-462`), and can trigger a deleted-element UI error (`suite_evidence.py:1035`).
   - **Volatile in-memory session on NiceGUI reconnect:** Twice during normal multi-tab/undo interaction, NiceGUI showed `Connection lost. Trying to reconnect...` and reset the entire workbench back to Project Hub, discarding unsaved edits and open tabs (`app.py:197, 1198`).

2. **Severe Workflow & Mental-Model Friction:**
   - **The `|Γ_S| <= 0.05` dead-end trap in the UI:** Corede's own `Estimated Starter` and `Single-Superhet (L/S-Band)` preset both fail scalar-NF source applicability (`|Γ_S| = 0.11–0.55 > 0.05`) on **100% of coordinates**, landing a new user on a completely blank plot (`0 admissible pairs`). Yet the LNA stage drawer provides **no inputs for scalar noise parameters (`F_min`, `Γ_opt`, `R_n`)** — even though `corede.engine` supports them and Corede's own Python-built `bench-a` example relies on them!
   - **Split reality between SystemSuite and Embedded Member Workbench:** Drilling into an embedded receiver evaluates the receiver's stale **standalone** scenario (wrong frequency span, wrong RBW, wrong temperature corners, incoherent IIP3, residential antenna noise) instead of the Suite's active case/service context. Receiver 1 displayed `-98.27 dBm` MDS locally vs `-121.8 dBm` in the Suite (`23.5 dB` apart), while Receiver 2 looked completely healthy locally (`1000–2500 MHz`) even while the Suite marked it `INVALID` above `3100 MHz` — and the local scenario panel didn't even expose `f_min`/`f_max` grid controls!
   - **Extreme vertical chrome stacking (up to 11 stacked bars):** Inside `RECEIVERS -> RF INTEGRITY AUDITS`, stacked toolbars, duplicated context ribbons, misplaced receiver-local controls (rendered *above* suite-level tabs!), and three levels of horizontal tabs consume >60% of viewport height and cause horizontal clipping/overflow.

**Readiness Verdict:**
- **Engine & Verification Semantics:** High trustworthiness; ready for serious preliminary RF trade studies once inputs are valid.
- **Browser Workbench for Greenfield SystemSuite Design:** **Early-alpha / prototype usability.** Usable today by the tool author or an engineer willing to work around broken drawers, stale plot caches, and missing noise-parameter fields; **not yet ready** for an unassisted RF engineer to rely on smoothly without fixing the P0/P1 issues below.

---

## 2. Engineering Journey Log (Firsthand Browser Experience)

To evaluate Corede as a real RF engineer rather than checking off spec items, I ran a complete design-evaluate-debug-refine-trade cycle in the browser UI:

### Phase 1: First-Time Landing & Project Setup Wizard (`WB-DF-6GHz Dual-Band Receiver`)
- **Project Hub (`http://127.0.0.1:8091/`):** Clean single-viewport layout with `New SystemSuite`, `Open File`, `New Design`, `Try a modeled system`, `Workflow guide ↗`, `Workspace Files`, and 5 standalone presets. Immediately noticed poor contrast on `Try a modeled system` (dark blue text on dark navy hero card) and `WS: review_workspace` (dark teal on dark charcoal).
- **Wizard Step 1 (`1. Brief & Planes`):** Entered suite name, engineering question, `Rev 1`, `Common RF Input Bulkhead` (`p_ant`), and `Receiver Chassis 28V Inlet` (`b_chassis`, `35 W`). Exposed raw schema IDs (`p_ant`, `b_chassis`) and `Source Revision` with no inline guidance or tooltips.
- **Wizard Step 2 (`2. Case & Service`):** Entered `Wideband Search & DF`, `Separate Dwells`, corners `-20, 25, 65` (plain text box with no syntax hint, though comma-separated parsing worked), `50–6000 MHz`, `10 kHz` RBW, `20 MHz` RTBW, `10 dB` SNR, `Coherent IIP3`, `20 MHz` Centered Window, `-118 dBm` MDS, `78 dB` SFDR3, `Phase Continuity Obligation`, and `Nominal 50 Ω` / `Nominal 290 K`.
  - *Observed friction:* Entering `Centered Window = 20` dynamically inserted 3 new fields (`Window edge guard`, `Window acceptance criterion`, `Window evidence must be measured`) and **collapsed** the open `Dwell and source assumptions` accordion. Clicking `NEXT` failed with `Enter a window acceptance criterion.` — the newly revealed required field had no required indicator or format example. Entered `2 MHz` guard per side and `<= 2 dB gain flatness, no clipping or aliasing`.
- **Wizard Step 3 (`3. Receivers`):** Added `Add Estimated Starter` (`Starter (direct_rf) 1`, `inst_rx1`) and `Single-Superhet (L/S-Band)` (`inst_rx2`).
  - *Observed friction:* Heading promised `(from Workspace, Upload, Open Slot, Preset, or Starter)` though neither Workspace nor Open Slot controls were shown; `Preset` dropdown was truncated (`Direct-RF Mast-H...`); `Add Estimated Starter` gave no preview of what architecture it creates; the `Upload .corede.json` Quasar box visually dominated the modal; added cards showed no band/architecture summary.
- **Wizard Step 4 (`4. Planes & Routes`):** Configured `1100 MHz` static crossover (`MDS step <= 2 dB`, `At each physical crossover`), direct same-plane match on both receivers, and overlapping intervals (`[50, 1150]` prio 1 vs `[1100, 6000]` prio 2).
  - *Genuine win:* `Preview Routing` cleanly resolved `[50, 1100)` + `[1100, 6000]` with exact owner `inst_rx2` at `1100 MHz`. Even better, **`Resolved Input Summary` immediately caught two real RF design errors before creation**: `Single-Superhet (L/S-Band)` had a fixed `3.1 GHz` high-side LO producing non-positive IF above `3.1 GHz`, and its `2000 MHz` IF at `1100 MHz` RF exceeded `adc1`'s `600 MHz` analog bandwidth!

### Phase 2: Initial Evaluation & Hitting the Source-Applicability Wall
- Initial `EVALUATE` run (`e0e143c5224a`): `Whole suite: Invalid` (`Open obligations · 4`, `2 failed · 0 provisional · 1 passed`).
  - `Allocated Centers`: `Pass`.
  - `MDS` & `SFDR3`: `Invalid` — `0 admissible pairs on a plan of 29 coordinates × 3 corners`: 15 pairs `Invalid` (`mix1` non-positive IF), and **all remaining 72 pairs** rejected as `open_unverified_source` (`|Γ_S| = 0.108` to `0.554 > 0.05` on `lna1`, `lna2`, and `if_amp`).
  - The Service Metric Plot rendered completely empty (`No admissible mapped samples`) with meaningless default axes (`0–6 MHz`, `-1 to 4`).
- On `SYSTEM`, expanded `Top-Down Service Budget & Starter Feasibility` — **genuinely useful** exact first-principles check (`Max NF 5.98 dB`, `Min IIP3 -10.98 dBm`) — and added two shared chassis resources (`Shared Clock & LO Synth`, `Acquisition Backplane`).

### Phase 3: Re-Engineering Both Receivers in `RECEIVERS`
- **Receiver 2 (`Single-Superhet (L/S-Band)`):**
  - Inspected `Attach .s2p / Replace Part` and `Attach Bench NF Table` on `lna1`: confirmed **no built-in COTS library browser** and **no scalar noise-parameter (`F_min`, `Γ_opt`, `R_n`) fields** anywhere in the drawer.
  - Ran `IF-Plan Spur & Image Trade` on `FREQUENCY PLAN`: produced 8 ranked plans, but defaulted `IF1` to `500–2500 MHz` and ranked `#1: IF1=2000 MHz` **despite `adc1` having a `600 MHz` analog bandwidth and `500 MHz` sample rate**, with no warning!
  - Re-engineered Receiver 2 to cover `1100–6000 MHz`: widened `rf_bpf` to `1050–6050 MHz` (raw Hz input: `1050000000` to `6050000000`), switched `mix1` to `tuned_if` at `150 MHz` (1st Nyquist zone of `500 MSPS` ADC), tuned `if_bpf` to `120–180 MHz`, and shortened `coax15` from `15 m` to `1 m`.
  - Result on `EVALUATE` (Run `20e374d0c244`): `Invalid` cleared completely (`Whole suite: Open`, `0 failed`).
- **Receiver 1 (`Starter (direct_rf) 1`):**
  - Clicked `presel_bank` (`G_A -3.7 dB`, **54% of total NF!**): drawer rendered with **zero parameter sections** — could not inspect its filter bands, insertion loss, or VSWR at all (later traced in server log to `AttributeError` at `tabs_design.py:613`). Bypassed `presel_bank`.

### Phase 4: Chassis Power, Window Observations, Staleness & Unlocking Live Physics
- Authored 4 Chassis Power `Upper` bounds (`Engineering Judgment`: `8 + 10 + 4 + 10 = 32 W <= 35 W`) and 2 full-path `Usable RF intervals` Window Observations (`38–1162 MHz` and `1088–6012 MHz`, criterion manually re-typed from memory as `<= 2 dB gain flatness, no clipping or aliasing`).
  - *Observed bug:* Leaving `Window (MHz)` blank saved silently as `Incomplete Draft` and showed a false `"stale against current hardware/config basis"` matrix error. Updating to `20 MHz` correctly flagged `20 MHz < 24 MHz required (20 + 2×2 guard)`, and updating to `24 MHz` turned `Instantaneous Window` to `Pass`.
  - `Chassis <= 35 W` turned `Pass` (`32 W`, `+3 W` margin).
- Saved `WB-DF-6GHz_Dual-Band_Receiver.corede-suite.json` cleanly via `Save Editable Suite (Ctrl+S)`.
- To break past the UI's `|Γ_S| <= 0.05` dead-end without external `.s2p` files, set `VSWR = 1.05` on `lim1`/`dsa1` (Receiver 1) and `sa1`/`lim1`/`if_bpf`/`dsa1` (Receiver 2), checked `Admit estimated inputs` on `req_sfdr3`, and increased Receiver 2's `dsa1` from `2 dB` to `6 dB` (real RF pad isolation to damp `mix1`'s IF output reflection into `if_amp`!).
  - **Genuine win (Selective Staleness):** Editing `inst_rx1`/`inst_rx2` marked **only** the affected receivers' power/window evidence `Stale`, leaving `res_1` and `res_2` `Basis current`; editing only `dsa1` on `inst_rx2` staled **only** `inst_rx2`'s 2 entries! The `Revalidate` modal showed prior vs current revision hashes and required a written justification.
  - **Live RF Trade Discovery (Baseline A, Run `6c0e122655bc`):** All 36 `(coord × corner)` pairs unlocked!
    - `50 MHz - 6 GHz Surveillance SFDR3`: `Provisional · estimated`, **`89.74 dB`** vs `78 dB` (**`+11.74 dB` margin**)
    - `50 MHz - 6 GHz Surveillance MDS`: **`Fail`**, **`-116.84 dBm`** @ `6000 MHz, +65 °C` vs `-118 dBm` (**`-1.16 dB`**)
    - `Crossover MDS step`: **`Fail`**, **`3.988 dB`** @ `1100 MHz, +65 °C` vs `2 dB` (**`-1.99 dB`**)
  - *Observed bug:* Despite `MDS` and `Crossover MDS step` being our two failures, the `EVALUATE` Service Metric Plot `Metric` dropdown **only listed `["SFDR3"]`** — `MDS` could not be plotted!

### Phase 5: Fork, Hardware + Crossover Trade, A/B Comparison, Stress Tests & Modeled Example
- **Forked** Baseline A to `WB-DF-6GHz Candidate B`, increased Receiver 2 `lna1` gain from `18 dB` to `24 dB` (provenance guard rightly forced selecting `Estimated` before applying!), and used `SYSTEM -> Move Crossover (Joint Edit)` to shift the seam from `1100 MHz` to `1150 MHz`. Revalidated the 2 staled `inst_rx2` entries.
- **Candidate B Result (Run `c296fb063a27`):** `Whole suite: Provisional · estimated` (`0 failed · 3 provisional · 3 passed · 1 open`):
  - `MDS`: **`-119.97 dBm`** (`+1.97 dB` margin — **3.13 dB improvement!**)
  - `Crossover MDS step`: **`1.227 dB`** (`+0.77 dB` margin — **2.76 dB step reduction!**)
  - `SFDR3`: **`87.55 dB`** (`+9.55 dB` margin — only `-2.19 dB` trade cost!)
- **A/B Trade Comparison (`REVIEW`):** Froze A's brief (`8287d7b3b62c`), cleanly aligned all 7 governing rows, showed exact window coverage shift (`[50, 1100) -> [50, 1150)`), and computed paired `B − A` deltas over `33/39` common pairs (`MDS: -3.134 to +0 dB`, `SFDR3: -2.307 to +0 dB`). Committed a `Defer Decision` note (`req_mds`), downloaded `.suite-comparison.json` (`179.1 kB`) and `.suite-replay.json`.
  - *Observed limitation:* `Export B Offline HTML (with Decision)` triggered a download with MIME type `text/plain` (instead of `text/html`), which our agent browser sandbox blocked for `.html` downloads; thus the rendered offline HTML file could not be visually inspected inside the browser.
- **Edge-Case Stress Tests:**
  - *Priority Tie (`Priority = 2` on both allocations at `1150 MHz`):* Blocked inline with exact message `Winning primary priority tie (priority=2) on service 'svc_main' at 1150.000000 MHz between allocations: al_1_inst_rx1, al_2_inst_rx2.` — excellent!
  - *50 MHz Allocation Gap (`1150–1200 MHz`):* Immediately failed `Allocated Centers` with exact open interval `(1150, 1200) MHz`, opened `Instantaneous Window` and `Crossover MDS step`, and downgraded `MDS`/`SFDR3` to `Provisional · partial coverage` (`33` pairs) — excellent!
  - *`Undo`:* Restored `Run c296fb063a27` cleanly, immediately followed by a NiceGUI reconnect drop back to Project Hub (reopening the saved file from `Workspace Files` recovered cleanly).
- **Remaining Member Sub-Tabs (`OPTIMIZE & COMPARE`, `RF INTEGRITY AUDITS`, `SIGN-OFF & EXPORT`):**
  - Uncovered a **real RF flaw** in our widened wideband preselector (`IMAGE_REJECTION = 15.64 dB` Fail vs `>= 70 dB`, and `MAX_LPI = -29.71 dBm` Fail vs `<= -90 dBm`) — **which SystemSuite `EVALUATE` never flagged or surfaced** because it only evaluates authored suite requirements.
- **Modeled Example (`Project Hub -> Try a modeled system`) & `/guide/`:**
  - `Try a modeled system` jumped cleanly to Wizard Step 4 and evaluated `Matched-source MDS example` (`Provisional · estimated`, `-131.5 dBm` MDS, `1.5 dB` crossover step), **but the Service Metric Plot failed to render at all** (confirmed in source as stale `plot_refs` from switching suites while async evaluation was running).
  - `/guide/` (`Workflow guide`) is genuinely thorough and well-written on planes, cases, windows, and staleness, though it shows mild doc drift (`#evaluate` screenshots an MDS Service Metric Plot that broke in the live switch) and rarely defines the term "partition".

---

## 3. Prioritized Findings (Observed Behavior vs. Root Cause)

### P0 — Critical Defects (Block Core Workflows or Corrupt User Trust)

| ID | Finding | Firsthand Observed Behavior | Verified Root Cause (Read-Only Source Inspection) | Practical Engineering Impact |
|---|---|---|---|---|
| **P0-1** | **`SwitchedBank` stage drawer crashes silently, hiding all parameters & branches** | Clicking `presel_bank` (54% of Receiver 1's NF!) opens a truncated drawer with only structural buttons (`Bypass`/`Delete`) and evidence badges — zero branch list, passband, loss, or VSWR controls, and **no UI error**. | [tabs_design.py:610-615](file:///home/miba/Projects/corede/src/corede/ui/tabs_design.py#L610-L615) accesses `sl.last_cascade.freqs_hz`, raising `AttributeError: 'CascadeResult' object has no attribute 'freqs_hz'` (`CascadeResult` uses `freqs_rf_hz`). Logged repeatedly in server stdout. | Engineers cannot view or tune switched preselector banks (a staple of wideband receivers and Corede's own `Estimated Starter`) in the UI at all; only workaround is bypassing or deleting the bank. |
| **P0-2** | **Service Metric Plot freezes `Metric` dropdown and vanishes completely when switching suites** | (a) After adding `req_mds` to a suite that previously had only `req_sfdr3`, `EVALUATE`'s `Metric` dropdown stayed permanently stuck on `["SFDR3"]` — impossible to plot our failing `MDS` curve. (b) Creating `Matched-source MDS example` while another suite was open rendered **zero** Service Metric Plot card. | [suite_evaluate.py:938-948, 1164-1168](file:///home/miba/Projects/corede/src/corede/ui/suite_evaluate.py#L938-L948): (a) `_refresh_results_in_place()` calls `_update_plots()` whenever `plot_refs["sampled"] is not None`, never refreshing `suite_plot_controls_and_cards` when the set of metrics/services/corners changes. (b) Switching suites with `last_record is None` returns early before clearing `plot_refs`, leaving a stale reference to the previous suite's deleted Plotly widget. | Breaks the primary visual analysis chart in `EVALUATE` — including Corede's own flagship `Try a modeled system` tutorial when another suite is open! |
| **P0-3** | **NiceGUI websocket disconnects wipe the session and reset to Project Hub** | Twice during normal multi-tab/undo workflows, `Connection lost. Trying to reconnect...` appeared and reset the page to Project Hub, discarding unsaved edits and open suites. | [app.py:197, 1198](file:///home/miba/Projects/corede/src/corede/ui/app.py#L197): `WorkbenchSession()` is instantiated fresh inside `@ui.page("/")` per client connection with NiceGUI's default 3 s `reconnect_timeout` and no server-side session recovery across reconnects. | High risk of losing unsaved RF engineering edits, undo stack, and in-session trade decisions during long design sessions. |

### P1 — High-Impact Usability & Engineering Workflow Gaps

| ID | Finding | Firsthand Observed Behavior | Verified Root Cause / Analysis | Practical Engineering Impact |
|---|---|---|---|---|
| **P1-1** | **UI dead-end on scalar-NF source mismatch (`|Γ_S| <= 0.05` with no `F_min`/`Γ_opt`/`R_n` editor)** | Starting from Corede's own `Estimated Starter` and `Single-Superhet` preset yielded **0/72 admissible samples** (`open_unverified_source`, `|Γ_S| = 0.11–0.55 > 0.05`). Clicking `Open evidence for lna1` opened a drawer with **zero** noise-parameter fields (`F_min`, `Γ_opt`, `R_n`) and no built-in COTS `.s2p` picker. | Confirmed via grep across `src/corede/ui/`: zero UI inputs exist for `f_min_db`, `gamma_opt`, or `rn_ohm`, even though `corede.engine` supports them and [bench-a.corede-suite.json](file:///home/miba/Projects/corede/src/corede/ui/guide/bench-a.corede-suite.json#L971-L1013) relies on them to pass. Meanwhile, the empty plot hides all exploratory curves behind default `0–6 MHz` axes. | A browser user cannot evaluate realistic cascaded receivers without either uploading custom `.s2p` noise files or artificially hacking passive stage VSWRs down to `1.05` and adding pads. |
| **P1-2** | **Embedded Member Workbench evaluates stale standalone scenario instead of Suite context** | In `RECEIVERS`, Receiver 1 showed `MDS = -98.27 dBm` (residential antenna noise) vs `-121.8 dBm` in Suite (`23.5 dB` discrepancy!), and Receiver 2 looked 100% healthy on `1000–2500 MHz` while Suite flagged `INVALID` above `3100 MHz`. The mismatch pill omitted frequency span, corners, and antenna noise, and `Member Saved Standalone Scenario` had **no `f_min`/`f_max` grid fields**. | Embedded receivers reuse the standalone `OpenDesignSlot` scenario directly rather than evaluating on the active Suite service's allocated span, RBW, corners, source/noise, and linearity. | Actively misleads engineers debugging a Suite failure inside a member receiver; makes iterative tuning slow and error-prone. |
| **P1-3** | **Severe vertical chrome stacking (up to 11 bars) & inverted hierarchy** | On `RECEIVERS -> RF INTEGRITY AUDITS`, 11 stacked bars consume >60% of viewport height; suite/case/service repeat 3×; receiver-local probe slider & standalone scenario accordion render **above** the `BRIEF \| SYSTEM \| RECEIVERS \| EVALUATE \| REVIEW` tabs and `Embedded Receivers` bar; the unwrapped `Suite Member:` pill overflows horizontally (`>1015 px`), clipping left-side tabs. | [toolbar.py:346-405](file:///home/miba/Projects/corede/src/corede/ui/toolbar.py#L346-L405) places `Project Context` and `Suite Member` controls inside the global top chrome above the suite tab bar rather than inside the `RECEIVERS` view. | Severe cognitive load and cramped workspace; visually reverses parent-child navigation hierarchy. |
| **P1-4** | **Misleading `"stale against current hardware/config basis"` error on blank `Window (MHz)` + deleted-element exception** | Saving a Window Observation with blank `Window (MHz)` succeeded silently as an incomplete draft, then the `EVALUATE` matrix blamed *"Observation 'wo_...' is stale against current hardware/config basis."* Server log also recorded `An element has been deleted` in `_save_win`. | [suite_eval.py:461-462](file:///home/miba/Projects/corede/src/corede/engine/suite_eval.py#L461-L462) checks `obs.basis_revision != expected` before checking if `basis_revision` is empty (incomplete draft). [suite_evidence.py:1027-1035](file:///home/miba/Projects/corede/src/corede/ui/suite_evidence.py#L1027-L1035) calls `dlg.delete()` before `on_mutated()` inside the `try` block. | Wastes engineer debugging time chasing non-existent hardware staleness; also `Criterion` has placeholder `e.g. centered_flatness` instead of pre-filling or offering the service's authored criterion string. |
| **P1-5** | **IF-Plan Sweep ignores ADC analog bandwidth & Nyquist limits** | On Receiver 2 (`adc1`: `fs = 500 MHz`, `Analog BW = 600 MHz`), `FREQUENCY PLAN -> IF-Plan Spur & Image Trade` defaulted `IF1` to `500–2500 MHz` and recommended `#1: IF1=2000.0 MHz` (>3× ADC analog bandwidth!) with zero warning. | `IF-Plan Sweep` sweeps a fixed default range and ranks solely on mixer spurs/image without constraining or flagging against the chain's `ADC` endpoint limits. | Could mislead a junior engineer into adopting an unbuildable IF plan (`Adopt Plan`). |
| **P1-6** | **SystemSuite `EVALUATE` does not surface critical member-level RF integrity failures** | After widening `rf_bpf` to `1050–6050 MHz` with `IF = 150 MHz`, Receiver 2's standalone `SIGN-OFF & EXPORT` caught **`IMAGE_REJECTION = 15.64 dB` (Fail vs `>= 70 dB`)** and **`MAX_LPI = -29.71 dBm` (Fail vs `<= -90 dBm`)** — yet Suite `EVALUATE` showed `0 failed` on Candidate B with no advisory roll-up! | Suite `EVALUATE` strictly evaluates authored brief requirements (`MDS`, `SFDR3`, `Handoff`, `Power`, `Window`) and does not roll up severe member-level integrity diagnostics (image rejection, Nyquist/ADC bandwidth, LPI) as an advisory warning strip. | An engineer focused on Suite `EVALUATE` could sign off on a candidate with `15.6 dB` image rejection unless they manually inspect every receiver's `SIGN-OFF & EXPORT` tab. |

### P2 — Medium Friction, Communication & Polish Issues

| ID | Finding | Observed Behavior | Engineering / UX Impact |
|---|---|---|---|
| **P2-1** | **Unit inconsistency: MHz in Suite vs. raw Hz in Stage Drawers** | Suite wizard, `BRIEF`, `SYSTEM`, `FREQUENCY PLAN`, and scenario bars use MHz/kHz; stage drawers (`rf_bpf`, `if_bpf`, `mix1`, `adc1`) require raw Hz integers (`6050000000`, `120000000`) with no separators or unit selector. | High typo risk (off-by-10× zero-counting errors on GHz filter/LO entries). |
| **P2-2** | **No overlaid A vs B frequency plot in `A/B Trade Comparison`** | `A/B Trade Comparison` shows clean aligned tables and paired `B − A` deltas, but no overlaid MDS/SFDR3 frequency plot comparing Candidate A vs Candidate B across the band and crossover. Also `Extremum A/B` prints raw `assumption_qualified` enum and omits the limiting temperature corner; paired delta formats zero as `+0`. | Slows visual trade intuition across wideband spans and shifted crossovers. |
| **P2-3** | **Export destination & MIME-type inconsistencies** | `Save Editable Suite` writes to `--workspace-dir`, whereas `Save Comparison with Decision`, `Export Strict Replay`, and `Export Offline Review HTML` use browser downloads (`ui.download`), and HTML download uses `text/plain` MIME (no `media_type="text/html"`). | Artifacts split across `--workspace-dir` and browser `Downloads/`; browser security/viewers treat `.html` as plain text. |
| **P2-4** | **Built-in `Single-Superhet (L/S-Band)` preset is physically broken out of the box** | Even before editing, `Single-Superhet (L/S-Band)` maps `1000–2500 MHz` RF with a fixed `3100 MHz` LO to `600–2100 MHz` IF into a `500 MSPS / 600 MHz BW` ADC (`[ADC_BW_EXCEEDED]`, Nyquist Zone 6). | Undermines trust in built-in presets as realistic reference architectures. |
| **P2-5** | **Minor UI/display glitches & labeling leaks** | (a) Low-contrast `Try a modeled system` button and `WS:` badge; near-invisible white-on-light-grey `Rev` badge in `RECEIVERS`. (b) `Whole suite: Invalid` summary text counts `Invalid` rows as `"2 failed"`. (c) `BRIEF` requirement list hides numeric limits (`-118 dBm`, `78 dB`). (d) `mix1` drawer displays `"Passive filter NF follows modeled loss & physical temperature"` (wrong component type) and `Unknown` badge on preset Gain. (e) `Provisional · partial coverage` badge clipped on architecture card; empty-plot message clipped; `Sampled SFDR3` / `Max MDS step (dB)` inputs remain enabled when unchecked/`Declaration only`; `DC POWER` card says `@ 50.0 MHz` and wraps onto a full-width second row. (f) Embedded `OPTIMIZE & COMPARE` and `SIGN-OFF & EXPORT` expose standalone-only `Promote to Governing Target` actions that don't affect the Suite Brief. | Visual polish and clarity papercuts that erode first-impression confidence. |

---

## 4. What Corede Gets Right (Genuine Engineering Strengths)

Fairness matters as much as critique. Several design choices in Corede are genuinely excellent and should be preserved:

1. **Epistemic Rigor & Anti-Greenwashing Verdicts:** Corede refuses to turn a requirement green (`Pass`) on estimated inputs (`Provisional · estimated`), partial coverage (`Provisional · partial coverage`), unverified source impedance (`Open`), or missing bounds. An RF systems engineer reviewing a `Pass` vs `Provisional · estimated` vs `Open` matrix can immediately tell *what is proven hardware evidence* vs *what is an estimate* vs *what is unverified*.
2. **Selective Owner-Scoped Evidence Staleness & Auditable Revalidation:** Editing Receiver 2's `dsa1` staled **only** Receiver 2's power entry and window observation while keeping Receiver 1 and both shared resources `Basis current`. Requiring an explicit written applicability justification alongside prior/current basis hashes in the `Revalidate` modal is textbook systems-engineering rigor.
3. **Pre-Creation Frequency-Plan Diagnostics (`Step 4 -> Resolved Input Summary`):** Catching `mix1`'s non-positive IF and `adc1`'s bandwidth exceedance *inside the setup wizard* before the suite is even created is a genuinely helpful engineering guardrail.
4. **Exact Routing, Priority Tie & Allocation Gap Detection:** Priority ties at shared endpoints (`1150.000000 MHz`) are blocked immediately with actionable IDs; introducing a `50 MHz` gap `(1150, 1200) MHz` immediately fails `Allocated Centers`, opens dependent `Instantaneous Window` and `Crossover MDS step` checks, and scopes `MDS`/`SFDR3` down to partial coverage.
5. **Joint Crossover Editing & Frozen-Brief A/B Trade Comparison:** `Move Crossover (Joint Edit)` with live route preview makes partition trades effortless and safe, and `A/B Trade Comparison` with frozen brief, aligned rows, window-interval diffing, paired `B − A` deltas, and immutable `Trade Decision / Deferral Note` directly matches how real PDR/CDR architecture trades are defended.
6. **Top-Down Service Budget & Starter Feasibility:** Computing `Max NF 5.98 dB` and `Min IIP3 -10.98 dBm` directly from the brief's MDS/SFDR3/RBW/SNR requirements is immediately valuable for sizing front-end chains.
7. **Built-In `/guide/` Documentation:** Unusually clear, concrete, and RF-literate (especially on physical reference planes, guarded window interval math, and evidence staleness).

---

## 5. First-Principles Critique of the Fundamental UI/UX Architecture

Stepping back from individual bugs, I evaluated whether Corede's fundamental UI/UX structure is well-suited to how RF systems engineers actually design and trade multi-receiver systems. Below are **only** the structural changes I am confident beyond reasonable doubt would substantially improve Corede's effectiveness, without sacrificing any of its engineering rigor.

### 5.1 Collapse the Multi-Layer Navigation Stack & Fix the Inverted Hierarchy
- **The fundamental problem:** Corede grew by bolting the 5-tab `SystemSuite` shell (`BRIEF | SYSTEM | RECEIVERS | EVALUATE | REVIEW`) *around* the existing 6-tab standalone Member Workbench (`DESIGN & LADDER | FREQUENCY PLAN | ...`), while keeping shared context banners (`Project Context`, `Suite Member`, `Local receiver` slider, `Member Saved Standalone Scenario`) stacked in the global header above the tabs. The result is up to **11 stacked chrome bars** and an upside-down hierarchy where receiver-local controls appear *above* suite-level navigation.
- **High-confidence redesign:**
  1. **Single compact top bar** (Logo + Workspace pill + File/Undo/Save + Open Suite/Design switcher dropdown or compact tabs) — eliminating 2 full rows immediately.
  2. **Move `Case` & `Service` context selectors into the views that use them** (or a single clean right-aligned pair on the `BRIEF | SYSTEM | RECEIVERS | EVALUATE | REVIEW` tab row itself) — eliminating the redundant dark context ribbon and light-blue `Project Context` box.
  3. **Contain ALL receiver-scoped chrome strictly *inside* the `RECEIVERS` tab** (Receiver switcher -> compact Evaluation Context strip -> Member sub-tabs as a clean left sub-rail or compact wrapping pill row). Never render receiver-local sliders or standalone scenario accordions above suite-level tabs.
  - *Why this is rock-solid:* Reclaims ~250–350 px of vertical working space on every screen, eliminates horizontal overflow, and makes parent-child containment immediately obvious at a glance.

### 5.2 Make "Suite Service Context" the Default Lens Inside Embedded `RECEIVERS`
- **The fundamental problem:** Today, an embedded receiver in `RECEIVERS` is treated like an isolated standalone document whose local ladder, frequency plan, and audits run on unrelated standalone defaults (`1000–2500 MHz`, `1 kHz RBW`, `residential` noise, `+25 °C`), while `EVALUATE` runs it on the Suite's service conditions (`1100–6000 MHz`, `10 kHz RBW`, `290 K`, `[-20, 25, 65] °C`). This creates a **two-truths cognitive split**: engineers click a failing Suite finding to debug a receiver, only to see completely different numbers (or no failure at all!) in the Member Workbench.
- **High-confidence redesign:**
  - Inside `RECEIVERS`, add a prominent 2-state segmented toggle: **`Suite Context (default)` | `Standalone Defaults`**.
  - In **`Suite Context`** (read-only overlay on the receiver's evaluation scenario, without mutating saved standalone defaults): automatically bind the Member Workbench's frequency grid to the receiver's **allocated span for the active Suite service**, plus the Suite's RBW, RTBW, SNR, temperature corners, source/noise basis, and linearity mode. When clicking `Inspect this point in receiver` from `EVALUATE`, land directly on that exact frequency and temperature corner in `Suite Context`!
  - Visually distinguish (or hide behind an explicit "Standalone Document Targets" section) standalone `Promote to Governing Target` controls in `SIGN-OFF & EXPORT` so engineers never confuse member-level standalone targets with Suite Brief requirements.
  - *Why this is rock-solid:* It aligns the tool with the actual mental loop of an RF engineer (*see Suite failure -> drill into owning receiver -> see the exact same failure at the exact same frequency/corner -> tune hardware -> confirm fix -> return to Suite*) while keeping the embedded `DesignDocument`'s reusable standalone scenario cleanly preserved.

### 5.3 Separate "Governing Verdict Rigor" from "Exploratory Engineering Visibility"
- **The fundamental problem:** Corede conflates *"this result is not admissible for governing sign-off"* with *"hide the numbers/curves and give the user no UI path to enter noise parameters."* Early in a receiver design, engineers *need* to see estimated MDS/SFDR3 curves across the band to size gains, choose crossovers, and identify bottlenecks — even while Corede truthfully marks those governing rows `Open` or `Provisional`!
- **High-confidence redesign:**
  1. **Expose scalar noise parameters (`F_min (dB)`, `|Γ_opt|`, `∠Γ_opt (deg)`, `R_n (Ω)`) with explicit provenance (`Estimated`/`Datasheet`/`Measured`)** in the LNA stage drawer (closing the glaring Python-vs-UI capability gap), and consider offering Corede's bundled COTS parts (`src/corede/parts/cots/`) directly inside `Attach .s2p / Replace Part` alongside local upload.
  2. **Add an opt-in `"Show exploratory / excluded curves"` toggle on the `EVALUATE` Service Metric Plot** that renders unverified/excluded traces as clearly distinct muted dashed curves labeled `Exploratory (excluded from verdict)` (and keeps the plot X-axis on the service's actual `f_min–f_max` span even when 0 points are admissible!).
  3. **Surface severe member-level RF integrity warnings as a non-governing advisory banner on `EVALUATE`** (e.g., `IMAGE_REJECTION < 20 dB`, `OSCILLATION_HAZARD`, `ADC_BW_EXCEEDED`, `P1DB_EXCEEDED`) so engineers don't miss fatal physical flaws outside their authored MDS/SFDR3 targets.
  - *Why this is rock-solid:* Preserves 100% of Corede's strict governing compliance semantics while turning the first 30 minutes of greenfield design from a blank-plot dead-end into a productive, trustworthy iterative loop.

### 5.4 Close the Visual Trade Loop with Overlaid A vs B Curves
- **The fundamental problem:** `A/B Trade Comparison` already computes and stores full `sample_traces` for both candidates on the frozen brief, yet presents the trade purely as dense tables.
- **High-confidence redesign:** Add a compact **A vs B Overlaid Metric Plot** (MDS & SFDR3, selectable corner, dashed limit line, vertical markers for Candidate A's and Candidate B's crossover seams) directly above the `Sampled Comparison` table in `REVIEW -> A/B TRADE COMPARISON`.
  - *Why this is rock-solid:* Zero engine changes required (the data is already in the comparison record), and immediately lets an RF engineer *see* the wideband MDS/SFDR3 crossover trade in two seconds.

### 5.5 What I Intentionally Recommend *Keeping* As-Is
- **The 5-stage SystemSuite lifecycle (`BRIEF -> SYSTEM -> RECEIVERS -> EVALUATE -> REVIEW`):** Conceptually logical and mirrors real systems engineering flow (requirements -> architecture/routing -> hardware chains -> verification -> trade sign-off). Fix the chrome/hierarchy, not the conceptual stages.
- **The ordered stage block strip + right-hand drawer in `DESIGN & LADDER`:** Fast, legible, and far less fiddly than a freeform schematic canvas for RF receiver chains.
- **Strict evidence provenance, basis hashing, selective staleness, and non-passing provisional verdicts:** These are Corede's core differentiators — never dilute them for convenience.

---

## 6. Recommended Priority Roadmap (Highest-Leverage Fixes First)

1. **Immediate Bug Fixes (P0 — High ROI, Small Code Changes):**
   - Fix `sl.last_cascade.freqs_hz` -> `freqs_rf_hz` in [tabs_design.py:613](file:///home/miba/Projects/corede/src/corede/ui/tabs_design.py#L613) to restore the `SwitchedBank` editor.
   - Fix `suite_evaluate.py` plot lifecycle: clear `plot_refs` whenever `suite_empty_or_shell` runs for a new slot/context, and refresh `suite_plot_controls_and_cards` whenever the evaluated `(service_id, metric, temp_c)` option set changes.
   - Fix `suite_eval.py:461` to report missing `observed_window_hz` / incomplete draft explicitly instead of `"stale against current hardware/config basis"`, and move `dlg.delete()` after `on_mutated()` (or guard `err_lbl`) in [suite_evidence.py:1027-1035](file:///home/miba/Projects/corede/src/corede/ui/suite_evidence.py#L1027-L1035).
   - Increase NiceGUI `reconnect_timeout` and add server-side session preservation (or automatic workspace recovery) so brief websocket hiccups never wipe unsaved work.
2. **Unlock Greenfield Browser Engineering (P1):**
   - Add `F_min`, `Γ_opt`, `R_n` inputs (with provenance) to the LNA drawer, plus an exploratory dashed-curve overlay on `EVALUATE` plots.
   - Add `Suite Context` mode inside embedded `RECEIVERS` (and `f_min`/`f_max` grid controls in standalone scenario).
   - Collapse the 11-bar vertical chrome stack and place receiver-local controls *inside* `RECEIVERS`.
   - Pre-fill or offer a dropdown of the active service's authored `acceptance_criterion` in `Add Window Observation`.
   - Constrain/flag `IF-Plan Sweep` against the chain's `ADC` bandwidth and Nyquist zones, and fix the broken `Single-Superhet (L/S-Band)` preset.
3. **Elevate Trade & Handoff UX (P2):**
   - Add an overlaid A vs B frequency plot in `REVIEW -> A/B TRADE COMPARISON`.
   - Allow MHz/GHz entry (or unit selector) in stage drawers instead of raw 10-digit Hz integers.
   - Offer `"Save to Workspace"` alongside browser download for suite comparison/replay/HTML exports, and pass `media_type="text/html"` for HTML downloads.
   - Surface severe member integrity warnings (`IMAGE_REJECTION`, `ADC_BW_EXCEEDED`, `OSCILLATION_HAZARD`) as an advisory strip in Suite `EVALUATE`.

---

## 7. Review Coverage & Explicit Limitations

- **Directly tested end-to-end in the live browser:** Project Hub, New SystemSuite 4-step wizard, `BRIEF` editing (`Edit Service`, `+ Add Requirement`), `SYSTEM` (`Top-Down Service Budget`, `Add Resource`, modes, allocations, `Move Crossover (Joint Edit)`, priority ties, allocation gaps), `RECEIVERS` (`DESIGN & LADDER`, stage drawers, `SwitchedBank` bug, `FREQUENCY PLAN` + `IF-Plan Sweep`, `COHERENCE & ARRAY`, `OPTIMIZE & COMPARE`, `RF INTEGRITY AUDITS`, `SIGN-OFF & EXPORT`), `EVALUATE` (matrix, finding details, plots, Chassis Power entries, Window Observations, selective staleness & revalidation), `REVIEW` (`Fork`, `A/B Trade Comparison`, `Trade Decision / Deferral Note`, JSON/Replay export triggers), `Workspace Files` save/reopen, `Undo`, `Try a modeled system`, and `/guide/`.
- **Not directly tested / limitations:**
  - **Offline Review HTML visual rendering:** Triggered `Export B Offline HTML (with Decision)` (verified download trigger and `text/plain` MIME), but the agent browser sandbox blocks `.html` downloads, so the exported HTML document itself was not opened in a browser tab.
  - **Local `.s2p` / `.s1p` / CSV file upload flows:** Inspected the `Attach .s2p / Replace Part` and `Attach Bench NF Table` dialogs and verified their fields/options, without uploading external Touchstone files.
  - **Simultaneous Independent acquisition mode & Joint Acquisition declarations:** Observed the mode option in the wizard/brief, while executing the primary study in `Separate Dwells` mode.
  - **Strict Replay re-import (`REVIEW -> STRICT REPLAY`):** Triggered `.suite-replay.json` download; did not re-upload the downloaded bundle into `STRICT REPLAY`.
