# Corede SystemSuite hands-on review

**30 November 2026 · Corede 0.1.0 · Git `ed32fe0`**

## Overall assessment

I could build a two-receiver SystemSuite from a blank brief, find a real incompatibility in the translating path, change the mixer plan, account for shared hardware, compare two crossover choices, and hand over a decision that Corede could reproduce. That is useful work for a receiver architecture study. The tool was especially good at keeping a route allocation, a modeled result at sampled coordinates, and a hardware verification obligation separate.

I would use Corede for preliminary partitioning, sensitivity and linearity trades, and planning what to verify next. I would also use its frozen comparisons in a model-based design review, with the applicable brief and evidence visible. I would still require independent bench evidence for hardware acceptance. The larger usability concern is decision risk within work the tool already supports. A live candidate and an older capture can appear together, an incompatible frequency plan can be relegated to details under a general **Open** status, and a modeled failure can show the same rounded value as its limit. These are cases where the workbench has information the engineer needs but makes them assemble it from several different surfaces.

## Approach

I operated the local browser workbench using visible UI controls. I read the project README, relevant sections of the tool and suite specifications, and the supplied bench README. I used the CLI to start the server and inspected small portions of source after the browser work to explain observed behavior. I did not use the CLI or an engine API to author or evaluate the review candidates. I did not construct JSON inputs, read earlier reviews, or modify application code or tests. I worked at desktop width and checked one much narrower presentation when the in-app browser exposed it. [Project README](../../README.md) · [Tool specification](../SPEC.md) · [SystemSuite specification](../corede_system_suite_spec.md) · [Bench example](../../examples/coherent_bench/README.md)

## Journey 1 — Build and refine a cabled lab receiver

### Starting from the brief

My question was whether a direct-sampling path and a single-conversion path could divide a **1,200–1,800 MHz** cabled characterization span at **1,500 MHz**. I assumed a calibrated launch that mates directly with the modeled input of the selected path in separate dwells. The question was whether to keep that partition, move the seam, or defer the choice pending a change to the receiver and further evidence. This was a modeling exercise with an assumed physical correspondence. The bundled receiver presets are synthetic, and I did not have a physical instrument or measurements.

| Input | Entered in the New SystemSuite wizard |
| --- | --- |
| Suite, case, service | `Coherent lab capture partition`, `Stepped characterization`, `Cabled capture` |
| Required plane | `Calibrated 50 Ω cable launch`, nominal 50 Ω source, nominal 290 K source noise |
| Sampled analysis | 10 kHz RBW, 10 MHz RTBW, 10 dB reference SNR, coherent IIP3, 0/25/55 °C, 11 base centers plus required breakpoints and handoffs |
| Limits | MDS ≤ −119 dBm, thermal SFDR3 ≥ 80 dB, absolute static MDS step ≤ 2 dB at each physical crossover |
| Capture | 10 MHz occupied plus 0.5 MHz guard on each side, ≤2 dB gain variation and no clipping or aliasing in one 25 °C dwell, measured-only window evidence, separate external phase-continuity obligation |
| Installed model | Direct-RF Shelter LNA (L/S-Band) and Single-Superhet (L/S-Band), renamed `Direct board` and `Translated board`, both active with available RF legs, priorities 1 and 2 |
| Power | 30 W at the 12 V instrument inlet during the required steady dwell |

The wizard generated an intelligible frequency partition, `[1200, 1500)` and `[1500, 1800]` MHz, including the translated board's ownership of the exact seam. Its final preview reported 11 MHz including guards and kept that width distinct from 10 MHz RTBW. It also caught the translated path's ADC bandwidth problem before the suite was created. I kept the proposed routes to see how the workbench handled a known-incompatible candidate. The preset chooser had offered named architectures without the fixed LO, IF range, ADC bandwidth, or input-chain contents alongside the choice. In the embedded editor, the nominally reusable direct preset still contained a mast antenna and 15 m coax. I treated both presets as hypotheses. Choosing a common cabled source does not remove the modeled cable or protection stages.

### First evaluation and investigation

- **Allocated Centers passed**. The six other governing rows were open. The suite represented the desired ownership exactly, even though the initial hardware and evidence could not establish acquisition or performance.
- The translating path at 1,500 MHz used a fixed high-side 3,100 MHz LO, giving 1,600 MHz at the 500 MS/s ADC against 600 MHz analog input bandwidth. Moving the seam to 1,560 MHz still gave 1,540 MHz at that point. The **Inspect frequency plan** action opened the exact 1,560 MHz diagnostic even though the local ladder grid showed 1,600 MHz as its nearest point. The probe also showed the LO, image and Nyquist zone. The displayed spot is a direct check of the frequency mapping, while complete 11 MHz in-dwell performance needs its own evidence.
- The **MDS** finding explained a different problem. Its direct and translated path groups had 15 and 18 affected coordinates, respectively, and showed downstream scalar NF source-applicability failures despite the matched suite launch. One direct LNA example showed Γ = `0.1505 + j0.06046` after the PIN limiter against the matched scalar NF assumption, with a difference of 0.1622 and allowed 0.05. The finding linked directly to the relevant stage drawers. The distinction is physically meaningful. A 50 Ω launch does not establish 50 Ω looking back from each internal active stage.
- The member drawer required provenance before accepting an exploratory change from 22 to 20 dB scalar LNA gain. I selected **Estimated**, entered a note, and saw the local stage gain fall by 2 dB and the suite run refresh. The evidence-context banner kept the 10 kHz, 10 MHz, three-corner suite run distinct from the member's 1 kHz, 20 MHz, 25 °C standalone ladder. In **Coherence & Array** I entered 20 ps on the second member channel. The local bearing diagnostics changed and the suite's external phase-continuity obligation stayed open. The bearing output was incidental to the cabled study. I did not validate the phase solver from that output or extrapolate it to a cross-receiver phase claim.
- Later, in a fresh browser session with the saved baseline, I opened the translated mixer through **Design & Ladder**, checked that the modeled IF filter spanned 200–2,300 MHz, changed the LO mode to `tuned_if`, and entered a 450 MHz nominal IF. At 1,500 MHz the exact probe then showed a 1,950 MHz LO, 450 MHz ADC input, Nyquist zone 2, and zero frequency-plan issues at that spot. The suite recomputed. MDS and the measured window stayed open, and only the translated board's previous power entry went stale. This was a useful repair loop. It still leaves image and alias rejection, applicable noise inputs, the actual filter response, and full-window capture to establish. I undid the diagnostic edit after checking the result.

### Installed power and route controls

Under **Evaluate → Chassis finding → Add evidence for this finding**, I entered hypothetical engineering upper allocations of 9 W and 12 W, with citations explicitly describing the assumptions. With only the first entry, Corede named the missing translated owner and gave no total bound. With both, it gave **21 W, +9 W margin**. I then added and energized a shared 10 MHz reference using **System → Add Resource** and **Edit Config**. The chassis reopened and named only the newly missing owner. The finding-scoped form selected that owner on the next entry.

I entered 4 W with ±1 W uncertainty for the reference. With **Uncertainty admissible as bound** clear, the row stayed open and the 4 W appeared only in an incomplete nominal subtotal. An explicit 5 W upper allocation produced **26 W, +4 W**. In a follow-up, the original 4 W ±1 W with explicit uncertainty admission previewed an effective upper bound of 5 W and reproduced the 26 W result. Corede identified the aggregate as an upper bound with **Engineering declaration** provenance. This verified the ledger behavior under authored assumptions. It did not establish any actual power draw.

I also set the translated RF interface to **Unavailable** while its electrical mode stayed **Active**. The direct board retained `[1200, 1500]` MHz, the open interval `(1500, 1800)` and the 1,800 MHz point became uncovered, and the allocation row failed. Chassis power still counted the translated board and remained 26 W. Undo restored the original allocation and run identity. This is a system-level distinction worth preserving.

### Comparing and handing off the decision

I saved the editable baseline, forked it, and used **System → Move Crossover (Joint Edit)** to move the two route boundaries and seam together from 1,500 to 1,560 MHz. **Review → A/B Trade Comparison** showed both realized routes under A's frozen brief. Power and allocation agreed. For both MDS and SFDR3 the UI reported **0/33 paired points** with source-applicability reasons supplied. The static MDS step and measured windows remained open. I committed **Defer**, citing the ADC mapping, applicable stage-noise evidence, guarded capture, and phase transfer. I exported the strict replay bundle, reopened it through **Open File**, and ran **Strict Replay**. The captured decision survived and the UI reported **RECONCILED (ZERO DISCREPANCIES)** with matching solver revision `0.1.0+d3f01144e456`. The captured run prefixes were `fbc19e02f236` and `2e36d681021c`.

I reopened the editable baseline from **Workspace Files** in a fresh browser tab and got the original run and chassis values. I also downloaded offline HTML for the explicit-uncertainty variant. The exported file contained that variant's run ID `8a253f65ee4b`, brief, physical plane, obligations, owner, and 26 W engineering-declaration result. I inspected the file content. I did not test an offline browser session with networking disabled. The temporary editable project was moved out of the repository after the review.

## Journey 2 — Positive and numerical controls on the supplied bench

The blank study exposed obstacles but could not test meaningful sampled deltas. I opened the shipped `bench-a.corede-suite.json` from the browser workspace as a separate control. It has three receiver boards, shared timing, five services and two operating cases. In the stepped case, the UI showed provisional sampled MDS, SFDR3 and a 0.7653 dB worst static MDS step. The two guarded survey windows remained open. Switching the global **Case** to **Concurrent three-board waveform capture** exposed the three allocation passes, distinct-tuner **Pass**, separate joint acquisition **Open**, and **74 W nominal** against 75 W. The stepped-case power was **70 W nominal**. The 1 W concurrent margin therefore describes the estimated load, with engineering-declaration provenance and no established upper bound. [Bench brief and evidence limits](../../examples/coherent_bench/README.md)

### Single seam trade under a frozen brief

I forked the bench and moved the low crossover from 1,000 to 1,050 MHz for the **narrow-window survey service**. While editing, I temporarily set the two route priorities equal. The live preview named the winning tie, both allocations, and its exact frequency. I restored distinct priorities and applied the move. The separate wide-window survey service still crossed at 1,000 MHz. That was the intended controlled change for this test. The joint edit is joint across the two routes of one service. A study that intends one physical seam across multiple acquisition services requires a deliberate additional edit and a check of the resulting routes.

The comparison paired the entire common grid for each region. Here are representative values from the captured A/B view, run prefixes `da7dbb7c379b` and `9be44778cb70`. All these performance figures are assumption-qualified.

| Check | Bench A | Fork with narrow survey seam moved | Paired result |
| --- | ---: | ---: | --- |
| Low-region minimum SFDR3 | 90.418 dB | 91.582 dB | 78/78, largest increase 1.199 dB at 1,000 MHz and 0 °C |
| Middle-region worst MDS | −120.44 dBm at 6,150 MHz | −119.99 dBm at 1,025 MHz | 189/189, largest worsening 0.7703 dB at 1,025 MHz and 0 °C |
| Middle-region minimum SFDR3 | 86.287 dB | 86.287 dB | 189/189, local improvement up to 1.234 dB despite unchanged extrema |
| Upper-region worst MDS | −120.13 dBm | −120.13 dBm | 153/153, zero paired difference |

The practical result was mixed. Moving the narrow service's first seam improved its sampled low-region linearity margin, degraded the middle-region worst sensitivity, and left the limiting middle-region SFDR3 unchanged. Comparing only the extrema would have hidden local changes. The frozen comparison was valuable because it kept both the coordinates and the different route ownership available. It did not establish guarded window support or phase continuity for either alternative.

### Independent checks on equations and applicability

- **Bandwidth scaling.** In the bench fork I changed only survey RBW from 10 to 20 kHz. With fixed source, reference SNR and grid, the thermal MDS change should be `10 log10(2) = +3.0103 dB`. With unchanged intercept, thermal SFDR3 should change by `−(2/3) × 3.0103 = −2.0069 dB`. The unchanged upper-band path moved from about −120.13 to −117.1 dBm and 86.24 to 84.23 dB, consistent with both checks. The modeled static MDS step stayed about 0.78 dB. Two MDS requirements crossed their thresholds. Undo restored the previous run. This checks relative behavior under one perturbation and cannot independently establish absolute RF accuracy.
- **Physical plane gate.** In the fork I unchecked **Confirm plane mapping for Calibrated launch to Microwave dual conversion**. Upper-region MDS and SFDR3 went **Open · scope mismatch**, the surveyed allocation stayed **Pass**, and the MDS finding named the distinct required and native planes. The interface offered **Show unmapped native** for diagnostics. Undo restored the original run. A connected and eligible path can own a center while its native values are insufficient to govern at the required plane.
- **Frozen result after a live edit.** After the RBW change I reopened the comparison. It retained the old result and explicitly reported that candidate B had changed since capture, with revision identifiers. That behavior is important for a design decision. I saw a different context issue when switching to an unrelated set of candidates, detailed below.

## Prioritized findings

### High — Put the decisive engineering distinction in the first result view

**Observed.** The lab run summary said **0 failed · 0 provisional · 1 passed**, with six open obligations. The known ADC bandwidth violation was visible in the final wizard preview, in the instantaneous-window details, and at the exact frequency-plan probe. The sampled finding emphasized downstream NF applicability. The run summary did not say that the selected translating plan already had an out-of-range ADC input. In the bench bandwidth experiment, the matrix and the first details line both showed **Fail · −117 dBm · limit −117 dBm** with a −0.02497 dB margin. The next reason line resolved it to **−116.975 dBm at 1,025 MHz, 55 °C**, and a separate line said `assumption_qualified`.

**Impact and recommendation.** The ADC diagnostic signals a concrete design change, whereas unsupported or missing evidence calls for different work. Surface decisive hardware-plan diagnostics at the affected route and in the run summary, with their actual probe scope. Keep allocation and the measured-window obligation separate. For a decisive numeric comparison, render value and limit at precision consistent with the signed margin, and show modeled or measured qualification beside the verdict even on failures. The exact diagnostic and threshold data already exist. I did not observe a false governing pass for ADC capture or an incorrect numerical threshold calculation. [Sampled and governing result semantics](../corede_system_suite_spec.md#35-evidence-and-governing-results)

### High — Prevent an old comparison from looking like the newly selected pair

**Observed.** After capturing the lab A/B comparison, I opened the bench and its review fork, then visited **Review → A/B Trade Comparison**. **Candidate A/B** showed the two bench candidates, while **Captured Comparison**, the route tables, and the decision still showed the lab trade at 1,500/1,560 MHz. The captured selector did name the lab pair. Running the bench comparison correctly replaced the displayed capture. The same-candidate revision warning described above also worked.

**Impact and recommendation.** In a session with several studies, reviewing or exporting the wrong frozen trade is easy if the operator reads the top selectors as the provenance of the results below. Give the displayed capture a prominent header with the frozen candidate names, run IDs and brief. Explicitly flag when the proposed inputs above it differ. Apply that same identity to the decision and export controls. Preserving an older record is valuable and should remain available while other candidates are configured.

### Medium — Make evidence admission and scope visible at the point of action

**Observed.** A power-entry row read `upper 4 W ± 1 W` even when it had no governing bound and the finding said the owner was missing an upper bound. The explicit uncertainty checkbox and the preview explained the intended behavior once I found them. The window form launched from a scoped finding carried over its width, plane and dwell, but its criterion field was blank and the header gave the overall 1,200–1,800 MHz affected span while the default instance was the direct path.

**Impact and recommendation.** Display each evidence entry's effective contribution and exclusion reason beside the authored quantity. In this case, say that 4 W is nominal until its uncertainty is admitted as a bound. For window intake, show the exact requested criterion and that instance's pending intervals as reference next to the evidence fields. Keep the observed criterion and the asserted coverage editable and explicit. The engineering gate worked and should remain conservative. [Power and window evidence rules](../corede_system_suite_spec.md#32-coverage-and-full-window-evidence)

### Medium — Describe changes in pending coverage accurately

**Observed.** Moving the survey seam caused the comparison to say **Window coverage changed**. The expanded rows showed only **Pending** intervals whose boundaries moved with route ownership. Both candidates still had the window obligation open and neither had any demonstrated support in the changed region. The unchanged wide service was labeled **Same captured window coverage**.

**Impact and recommendation.** Reserve a change in demonstrated support for differences in supported or excluded centers. When only the pending partition changes, say that pending scope or route ownership changed. A seam can move the work for a bench team without improving acquisition. Reproduce with either lab fork or with the 1,000 to 1,050 MHz bench survey edit.

### Medium — Let receiver selection answer basic feasibility earlier

**Observed.** The wizard's receiver selection was fast and supported reuse, but the candidate list did not expose the consequential differences that sent me back through the system and member views. The final step caught the bad ADC plan, and I could repair it only after creating the suite and navigating via **Frequency Plan → Design & Ladder → mixer drawer → Frequency Plan → suite finding**. At the final wizard step, checking **Direct same-plane match** also updated the path label while **Resolved Input Summary** still said **plane match pending**. I reproduced that inconsistency with one estimated starter. **Preview Routing** refreshed the summary to **direct plane confirmed** and the lab saved the confirmed mapping.

**Impact and recommendation.** Use the existing feasibility diagnostics to give a compact receiver summary against its proposed centers as soon as they are selected. Show fixed versus tracking LO, basic ADC or IF feasibility, and the native input model, with a route to the relevant editor or an explicit reason why it needs a draft first. Keep the mapping summary reactive with the plane control. This would make the existing wizard a better vehicle for deciding what to install.

### Lower — Keep the interval and values scannable when space is limited

**Observed.** At about 305 browser pixels the main finding matrix reduced to requirement, status and Details. Candidate names wrapped across rows, and workspace tabs needed horizontal navigation. Returning to about 1,280 pixels made the value, limit, margin and scope columns visible together.

**Impact and recommendation.** A narrow pane is workable for opening one finding, but it is difficult to scan multiple numerical results there. Preserve at least the signed margin and qualification in a compact row or immediate inline disclosure. I did not conduct a full mobile or accessibility audit.

## Fundamental UI/UX assessment

The most productive sequence here was **find the limiting requirement, see who owns it at the exact condition, change one input, and inspect the revised consequence**. Corede already stores that chain of context. The stage-source deep links, exact frequency probe, chassis form launched from a finding, and Back to suite finding control are the parts of the interface that best match the engineering work. The distinction between editable design and frozen review also earned its place. Local member defaults are useful for independent ladder work if their different conditions stay visible.

The strongest change I can justify is to make **Evaluate** the primary surface for an existing suite and keep the selected finding's case, service, plane, coordinate or condition, route, qualification, and run identity visible through drill-down and return. Use the existing context header and link directly to the relevant editor, then surface what changed or went stale in the same finding. The lab mixer and power loop was the clearest case. The required information was already present, but spread between a window detail, a separate frequency-plan page, a stage editor, the run summary, and the power ledger. On return, seeing the cleared ADC diagnostic and newly stale owner alongside the still-open evidence would close the engineering loop.

For changes meant to span services, a preview that lists each affected service and its resulting seam is warranted by the observed narrow/wide split. Require the engineer to select the services intended to share the change. The bench shows why sharing a configuration and physical launch can coexist with distinct acquisition policies.

## Readiness and limits

The lab partition decision was defensibly **defer**. It would take an applicable noise assessment, a realizable frequency plan across the owned band, guarded-window and phase-transfer evidence, and real chassis bounds to select the partition for hardware. The modeled bench trade is already good enough to prioritize what to measure. Its 10 kHz SFDR3 is thermal third-order dynamic range under stated conditions. The 74 W nominal concurrent draw does not supply an upper bound, and independent tuners do not demonstrate simultaneous operation of the shared clock and backplane.

I did not exercise a measured Touchstone or NF attachment, measured-window admission, a joint-capture declaration with applicable evidence, multi-instance receiver-definition replacement, the full optimization workflows, environmental hardware qualification, or scaling beyond the supplied bench. No automated verification suite or end-to-end hardware validation was run as part of this review. The most valuable near-term improvements are the explicit separation of live and captured comparison context, qualified and sufficiently precise governing results, and visible linkage from a limiting result to its route, editor, and new evidence status after an edit.
