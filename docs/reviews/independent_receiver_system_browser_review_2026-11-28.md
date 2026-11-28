# Corede SystemSuite independent browser review

**28 November 2026 · Revision `f66e563840e6` · Desktop Chromium, 1440 × 1000**

## Verdict

Corede is useful today for drafting a receiver partition, exposing gaps in its evidence, and recording a defensible architecture deferral. I built a new two-assembly receiver project entirely through the browser, modeled a shared selector in the inventory, exercised separate and simultaneous acquisition, edited an embedded receiver, moved a crossover on a fork, and reopened and replayed the trade. I could reconstruct which path owned the exact seam and why the engineering decision remained open.

The central limitation is the trip from a system finding to the hardware work needed to resolve it. In this review the embedded Frequency Plan repeatedly opened blank. The standalone view of the same preset surfaced a decisive issue: the planned upper route translated into a band well beyond the ADC’s declared analog input bandwidth. The suite correctly withheld acquisition credit, but its normal receiver workflow hid the quickest way to diagnose why the proposed architecture could not be built as modeled.

I would use this revision for early allocation, bounded model studies, and review packages with explicit obligations. I would require a separate frequency-plan and acquisition review before using it as the primary workbench for a translating coherent system, and hardware evidence before approving a design. The highest-return work is to restore the embedded plan, carry the selected engineering coordinate and scope into the receiver bench, and make the two sides and qualification of a crossover check directly inspectable.

## Review basis

I read the README and the engineering and SystemSuite specifications. I started from an empty local workspace and chose the engineering case independently of the built-in example. Authoring, analysis, changes, uploads, downloads, and replay used ordinary browser controls. I used the browser’s rendered page and accessibility tree to capture evidence, inspected the application’s own exports, and used source and server logs after seeing specific behavior. The hand checks below use only values from the browser or its exports. No prior review files were opened. No application code or tests were changed. [README](../../README.md) · [Corede tool specification](../SPEC.md) · [SystemSuite specification](../corede_system_suite_spec.md)

I used bundled receiver models and explicitly labeled hypothetical power assertions. No measurement was created or supplied. The browser was a local Chromium instance driven through Playwright because the default browser connector expected an unavailable Chrome installation. A review harness restart interrupted the first reopen attempt. I resumed in a fresh browser session and verified save, import, and replay there. The observations apply to a small local project on one desktop setup.

## Engineering question and initial brief

I designed a hypothetical coherent L-band monitor with a direct-RF lower path and a translating upper path. The initial decision was whether to cross over at 1550 MHz or let the direct path continue to 1570 MHz. I wanted to find out whether either partition was plausible before spending effort on full-path characterization.

| Input | Authored review case |
| --- | --- |
| Required tuning centers | 1450–1650 MHz, originally with a 1550 MHz crossover and a separate-dwell case |
| Service | 20 MHz occupied, 2 MHz guard per side, 24 MHz total centered acquisition window. Criterion was full-window digitization without aliasing and at most 2 dB ripple over the occupied 20 MHz. Window evidence was measured-only. |
| Sampled RF checks | 1 kHz RBW, 20 MHz RTBW, 10 dB reference SNR, +25 °C and +50 °C sampled corners, MDS ≤ −125 dBm, SFDR3 ≥ 70 dB, and crossover MDS step ≤ 2 dB |
| Required plane | Common antenna selector input. Each receiver’s modeled native input was downstream and had its own named plane. |
| Power and coherence | Chassis ≤ 40 W at a named +25 °C steady dwell. Cross-receiver phase continuity was an explicit external obligation. |
| Receiver models | Direct-RF Mast-Head LNA (L/S-Band) and Single-Superhet (L/S-Band). I initially labeled the latter “High tuned IF” to describe my intended architecture. The supplied preset used a fixed LO. |

The wizard made it possible to embed the two presets, set the brief, and preview routing without creating intermediate files. It explained the difference between RTBW and the governing centered window. Its resolved summary showed that my two 2 MHz guards produced a 24 MHz obligation, that both prescribed temperature corners were sampled, and that the window and power used a named nominal dwell. The pair of RF corners and the single evidence dwell were deliberate. The summary was the first point at which I could verify most of the authored assumptions together.

One early source of ambiguity was that both native-plane fields initially contained `p_ant`, with both direct-match boxes clear. The wizard warned that direct correspondence means the same physical location. I assigned distinct native IDs before proceeding. A new engineer has to resolve the tension between the prefilled identifier and that warning. A distinct unknown native plane until explicit confirmation would communicate the initial state more clearly.

## What happened in the browser

### Routing and acquisition

The initial run gave Lower `[1450, 1550)` and Upper `[1550, 1650]` MHz. Priority 2 made Upper the exact owner at 1550 MHz, even though both authored eligibility intervals reached that point. The Allocated Centers row passed. Acquisition window and phase continuity stayed open. MDS, SFDR3, and the MDS step were scoped out at the common selector input because neither native input mapped directly to it. The MDS finding exposed 11 coordinates × two corners and zero admissible pairs. Turning on **Show unmapped native** exposed useful estimates, including roughly −133.98 dBm for Lower at 1450 MHz and −128.89 dBm for Upper at 1550 MHz, both at +25 °C. The sampled table labeled them native and excluded and also surfaced unverified noise source applicability for contributing stages. Those native estimates were useful for triage. The selector-plane question remained open for both reasons.

I added the selector as an included chassis resource and linked it as the driver for both RF interfaces. While its mode was unresolved, the interfaces still showed authored **Available**, but the resolved routing view showed no owned spans. It accounted for five unresolved pieces, including the endpoints and the seam, and named the unresolved driver. Setting the selector Active restored ownership under my separate-dwell routing declarations. This distinction between entered availability and resolved eligibility is valuable. It took looking below the configuration controls to reconcile the two.

Two route perturbations established how the app handled known errors. In the joint crossover editor I set both priorities to 1 at 1570 MHz. The preview identified a winning tie at that exact point and Apply left the dialog open without committing it. Restoring priority 2 allowed the move. Separately, changing only the Lower endpoint from 1550 to 1549 MHz produced an uncovered open interval `(1549, 1550)` in the preview. I committed that draft state. The allocation row failed and the crossover check stayed open because the physical seam was undetermined. These controls gave distinct outcomes for a tie, a known gap, and an unresolved driver.

### Evidence and chassis power

**Add evidence for this finding** was one of the strongest interactions. From the window finding the dialog brought over the required plane, a candidate path and condition, the exact criterion, and the 24 MHz width. It explained that usable RF edges are moved inward by half the required width. For a deliberate negative control I entered Lower RF edges of 1438–1562 MHz, which would imply centers of 1450–1550 MHz at that width, selected **Synthetic (test-only)**, and cited the review control. Even with its full-path box selected, the observation received no credit. The finding showed the inadmissible origin, both paths stayed pending, and the ledger preserved the citation.

I exercised the power ledger with these declared, hypothetical inputs:

| What I entered or changed | Browser outcome |
| --- | --- |
| Whole-boundary nominal estimate of 43 W, origin Modeled, covering the original two owners | **Provisional · estimated**, 43 W versus 40 W, margin −3 W. Details called out the estimated exceedance and missing assured upper bounds. |
| Added the selector as a third owner and configured it | The earlier whole-boundary entry was marked stale. Details named the two receivers and selector as owners lacking upper bounds. |
| Added a fresh, review-only engineering declaration that capped all three owners at 40 W for the +25 °C dwell | Chassis row **Pass**, 40 W versus 40 W, zero margin. The finding kept the input’s origin and citation. |
| Added a deliberately contradictory 41 W lower bound for the direct-RF owner at the same dwell | Chassis row **Open**, with the 41 W lower/40 W upper conflict. The bound chart marked both values as conflicting. |

An actual power conclusion would require an admissible guarantee or measurement of the current inventory in the applicable dwell. The test declarations established how the UI and evaluator handle asserted bounds.

### Embedded receiver work

The receiver bench distinguished its saved standalone scenario from the suite verdict. It showed native and required planes and the suite’s RBW, RTBW, and temperature corners. This makes it harder to confuse a member’s sign-off with a suite decision. I could open the mixer from its ladder row, inspect the actual mode and LO, and edit them with the normal stage drawer. In **Coherence & Array** I configured a modeled channel 2 RF delay of 0.8 ns and ADC clock skew of 12 ps, then applied the channel table. The member offered distinct RF-delay and ADC-clock phase plots, and its AOA view separated receiver, antenna, heading, and thermal effects. The cross-receiver phase obligation remained open, as it should: this edit described mismatch within one assembly.

My next question was whether the assigned upper route digitized a 24 MHz window. The embedded **Frequency Plan** tab and the ladder’s **Open Frequency Plan** shortcut both took me to a blank tab. In a separate browser tab I opened the same Single-Superhet preset as a standalone design. Its Frequency Plan showed a 3100 MHz high-side fixed LO, a 500 MS/s ADC, and an `ADC_BW_EXCEEDED` warning against a 600 MHz input bandwidth. The embedded mixer drawer independently confirmed the fixed 3100 MHz LO. At the assigned 1550–1650 MHz RF centers, subtraction puts the desired IF centers at 1450–1550 MHz, entirely above 600 MHz. This is a limitation of the selected starting architecture. The blank embedded view is a Corede defect that concealed the practical diagnostic. The nominal ladder headroom figures describe a different calculation and could easily distract from that diagnosis.

I tried a high-side, tuned-LO plan at 575 MHz IF in the embedded mixer drawer. The centered 24 MHz test span would then be 563–587 MHz at the ADC, inside the declared analog upper limit and within a single 500 MS/s Nyquist zone. I treated that as a feasibility screen. IF filter response, LO range, image behavior, and the full sampled acquisition path still required checks. The suite reevaluated. The excluded native MDS at 1550 MHz and +25 °C moved to −128.76 dBm, and **Undo** brought it back to approximately −128.90 dBm. In a repeat of the mixer edit and undo on a reopened draft, I confirmed the run ID sequence `81a54fe083` → `84f238f749` → `81a54fe083` and the return to the original fixed 3100 MHz LO in the drawer. The selector-plane and window checks remained open throughout.

### Concurrent acquisition

In a separate draft pass I kept the original case and added a required **Concurrent watch** case with two independently tunable services, 1470–1510 and 1590–1630 MHz. I assigned the same steady configuration and a named +25 °C joint-acquisition condition. With both services routed to the direct-RF assembly, both allocated-center rows passed and Tuner Assignment failed with the shared instance and both service IDs. Reassigning the upper service to the superhet made Tuner Assignment pass. Joint Acquisition stayed open with a missing declaration for the required combinations. Corede appropriately distinguished having two tuners from demonstrating joint use with the shared selector. The finding led to the declaration workflow. I had no joint-use basis to enter.

### Fork, decision, and recovery

On the working separate-dwell design I saved the editable suite, forked it, and moved the crossover to 1570 MHz with **Move Crossover (Joint Edit)**. The joint action updated both endpoints and the declared handoff in one operation. In **Review → A/B Trade Comparison**, I froze the original brief. Both variants passed allocation and kept the RF, window, phase, and chassis obligations open. The comparison showed both actual partitions and zero of 22 compatible pairs for each sampled metric. It suppressed MDS and SFDR3 deltas and gave incompatible physical plane mapping as the reason. I committed a deferral pending selector-plane performance, 24 MHz acquisition evidence near the seam, phase continuity, and chassis bounds.

I downloaded the reviewed-run JSON and HTML, the comparison JSON, the B offline HTML with the decision, and the strict replay bundle. After reopening the original editable suite via Workspace Files, I saw the same run `c919fc6fb937` and authoring checkpoint `549d6579c121`. I uploaded the reviewed-run JSON and found those identities again in Read-Only Results. I opened B’s HTML locally in Chromium and saw its run `9ce9ee40094f`, the frozen brief and both run references, the deferral text, and the engineering sections. I imported the strict bundle in the browser and got **RECONCILED (ZERO DISCREPANCIES)** with matching solver revisions. This independently demonstrates the browser handoff from editable design to review record to same-revision replay for this particular trade. I saw no sustained wait in the small case. One observed Workspace Files open reached the result in about 0.58 s, measured from the click to the result controls.

### Matched-plane numerical control

After the independent case, I followed the README’s built-in **Load modeled MDS example** as a positive control. In the example both receivers are referred to the same ideal matched input, with 290 K noise, 1 kHz RBW, 10 dB reference SNR, and complete estimated inputs admitted. At 1550 MHz the suite showed a **Provisional · estimated** 1.50 dB step against 3.00 dB. Worst MDS was approximately −131.48 dBm against −128 dBm, a +3.48 dB margin. Allocation passed. The 10 MHz full-window check stayed open.

The example’s two embedded ladders showed 1.00 and 2.50 dB IEEE noise figures, constant to the displayed precision over their respective spans. Independently, `10 log10(k × 290 K × 1000 Hz / 1 mW)` gives −143.975 dBm. Adding each noise figure and the 10 dB reference SNR gives −132.975 and −131.475 dBm, matching the two exact seam values in the browser’s comparison export. Their difference is 1.50 dB. This arithmetic check applies to the idealized scalar example.

On the 1570 MHz fork, the worst MDS stayed −131.48 dBm and moved from 1550 to 1570 MHz. The browser paired all 11 coordinates and displayed a B − A range of −1.5 to 0 dB. Its export showed the −1.5 dB differences specifically at 1550 and 1560 MHz, the sampled points whose owner changed. This was a good illustration of why independent worst cases and coordinate-paired deltas both belong in the trade view.

## Prioritized findings

Severity describes the decision impact in this review. P1 blocks a core engineering task in its normal context. P2 materially impairs interpretation or repeated work. P3 is a localized clarity issue.

### P1 — Embedded Frequency Plan fails silently

**Reproduce.** Create a suite with a service and embed the Single-Superhet L/S-band preset. In **Receivers**, select the embedded superhet and open **Frequency Plan** from either its tab or its ladder shortcut. The tab selects and the body stays blank. I reproduced this on the original suite and again after reopening and adding a second service context. Then open the same preset standalone and select **Frequency Plan**. The probe, mixer span, Nyquist checks, and IF trade controls appear.

**Impact.** This is the natural place to verify the frequency translation, image, and ADC constraints that determine whether the allocated band can be acquired. The standalone preset surfaced the analog bandwidth problem. Switching to standalone requires mentally rejoining a different design and scenario to the assigned route, and it cannot inspect the embedded edits in place.

**Corroboration and action.** After observing the blank screen, I checked the server trace. The view raises `AttributeError: 'Service' object has no attribute 'window'` while building its suite-context header. Restore the view for both services with a window and services without one, and expose render failures in the panel. Verify the repaired view with an embedded high-side mixer at a suite-owned frequency. [Frequency Plan view](../../src/corede/ui/freq_plan_view.py#L57)

### P2 — Handoff status and evidence basis disagree in the modeled example

**Reproduce.** Create **New SystemSuite → Load modeled MDS example**, evaluate it, and select **Details** on **Crossover MDS step**. The row and seam say **Provisional · estimated**, with 1.50 dB, a 3 dB limit, +1.50 dB margin, and a limiting spot of 1550 MHz at +25 °C. In the same finding the text says **Basis / Qualification: incomplete**. The neighboring MDS target explicitly explains its admitted estimated basis.

**Impact.** Incomplete sample coverage and complete coverage using admitted estimates have different engineering consequences. One sends me after missing data; the other lets me use the model to prioritize a trial. The seam detail also supplies the absolute difference without exposing both input MDS values beside it. I had to use the comparison export to retrieve the −132.975 and −131.475 dBm contributions at the exact spot.

**Corroboration and action.** The exported parent row pairs `PROVISIONAL_ESTIMATED` with `qualification: incomplete`. The seam summary contains both numerical inputs. The evaluator’s parent row assigns incomplete to statuses outside Pass and Fail. Carry the actual estimated basis through and display the ordered from/to values, required plane, corner, and reason for any missing pair together. I found no error in the demonstrated 1.50 dB arithmetic. [Handoff row assembly](../../src/corede/engine/suite_eval.py#L2244)

### P2 — The engineering coordinate is lost between the suite finding and the receiver bench

**Observed.** The suite presented a problem at a specific service, physical plane, span, and sometimes spot/corner. The embedded bench header retained a service label and several suite settings, but its working ladder opened at 1000 MHz and +25 °C for a suite case over 1450–1650 MHz at +25/+50 °C. Its local linearity mode also differed from the suite’s. The badge explicitly described the local ladder. I used the suite sample table, a tab switch, and the member stage drawer to work through the mixer problem. The generic member-entry buttons work at receiver definition level, whereas a route-specific result refers to a particular installed interface and selected condition.

**Impact and action.** Keeping native analysis independent protects the brief. The missing interaction is **Inspect this point in receiver**, carrying the exact path, tuning coordinate, corner, and plane into a read-only investigation context. Keep the member’s saved defaults intact when launching it. When a tool can only run a local scenario, show its actual settings beside the requested case and explain which inputs must be adjusted. Provide a direct return to the selected finding. The existing evidence dialogs already prove the value of carrying scoped fields from a finding into the next action.

### P2 — Distinct-plane findings identify the boundary but leave the next usable action broad

**Observed.** The upstream MDS finding gave the technically sound instruction to confirm direct correspondence only for the same physical location, or to verify externally or model the intervening path. This scenario had a real modeled distinction between the common selector input and the two receiver inputs. The interface editor let me name a driver and model its route eligibility. That action did not establish selector insertion loss, source/noise transformation, or the common plane. The sample view showed useful native values and a separate noise-applicability reason, but I had to join the two views to understand both barriers.

**Impact and action.** An engineer can end up inspecting a receiver for a system-path problem or overlooking member NF applicability once a plane issue has been recognized. Put the named required/native plane pair, selected route, intervening resource if declared, and all known admission blockers in the finding. Show which investigation can be done using the current member and which dependent claim needs a new model or external evidence. Keep the engineering restriction intact. I did not establish a browser workflow for closing the native sampled-target row using external upstream sensitivity evidence in this example.

### P3 — Authored and resolved values are harder to reconcile than they need to be

**Observed.** The wizard initially used the same default native-plane ID as the required plane but left confirmation clear. In System, **Available** continued to describe a route’s authored interface setting while the resolved plot marked ownership unresolved due to the selector’s electrical mode. The plot and interval text disclosed the unresolved driver correctly. The two displays were far enough apart that I initially had to work out which state each represented. Setup and comparison views also expose internal IDs where human labels are already available.

**Impact and action.** Label configured availability as such and put the effective decision and its cause alongside the interface control. Surface receiver and path labels first, with exact IDs close at hand for diagnostics and exports. Use distinct unknown native planes until the author confirms sameness. These changes would reduce avoidable errors while retaining the exact route semantics that worked well.

## Design judgment

The work starts with a decision about a path under a condition. I repeatedly needed the same objects side by side: the required plane and channel window, the selected physical route at a frequency, its translation and sampled evidence, and the next edit or verification. The current tabs organize the editable objects reasonably well. They also make the user reconstruct the decision context when moving from Evaluate to System to Receivers and back. This cost became visible as soon as the installed path included a resource and again when the second operating case arrived.

The design change I have confidence in is to make the **finding and its engineering coordinate** the shared context across the existing workspaces. Keep the matrix as a way to prioritize. From one selected result, make the exact route interval, plane, evidence, case and spot directly reachable, and carry them through to the diagnostic or edit and back. Expose rendered coverage and the consequences of the proposed edit before commitment. The joint crossover editor and the finding-scoped evidence dialogs are working examples of this approach. Both reduced steps and made a potentially misleading interpretation easier to catch.

For a frequency partition, the strongest existing visual is the shared MHz axis with separate bands for allocated centers, window support, and sampled evidence. Extend that idea where the decision already has a frequency coordinate. Selecting the seam should expose the exact owner, both checked paths and limiting corner, then the local RF/LO/IF/ADC plan. Keep the offline review anchored to the captured record and preserve the distinction between a route declaration, a model calculation, and admitted evidence. The frozen-brief comparison, explicit deferral, and strict replay are worth retaining as distinct review actions.

## Readiness and coverage limits

I reached a defensible architecture decision: **defer the crossover selection**. The current selector-plane basis was inadequate for either candidate, and the fixed-LO upper starting point was physically incompatible with its modeled ADC input bandwidth in the intended band. A 575 MHz IF was worth further study under the declared digitizer constraints. It still needed an applicable IF filter and LO plan, upstream transfer and noise context, a full-path window check, and separate phase and power evidence.

SystemSuite handled route ownership, conflicting declarations, explicit unknowns, a common brief, and review recovery well in these cases. I would prioritize, in order, the embedded Frequency Plan repair, the path from an exact finding into its bench, and consistent seam evidence qualification. These address the actual gaps between identifying a problem, determining what is wrong, and making a reproducible change.

This review covered two receiver types, a one-service crossover trade, a second simultaneous case with two services, and a controlled matched-plane comparison. It did not establish measurement applicability with real hardware, external evidence-file portability on a relocating workstation, performance on a large suite, multi-user behavior, cross-version replay, or the correctness of every standalone solver. The open cross-receiver phase and full-window findings reflect the authored evidence boundary of this study. The reproduced blank embedded plan and contradictory handoff qualification are separate software findings.

### Evidence identifiers

| Evidence | UI or exported-record reference |
| --- | --- |
| Initial separate-dwell run with two distinct native planes | Run `7cd23b84d3a5` |
| Saved realistic A and its read-only reopened run | Run `c919fc6fb937`, checkpoint `549d6579c121` |
| Realistic 1570 MHz fork, compared against A | Run `9ce9ee40094f`, frozen brief `36568ca1dfc6` |
| Strict replay of the realistic trade | Reconciled, zero discrepancies, solver `0.1.0+093678c4ef1b` |
| Built-in modeled positive control with 1550 MHz seam | Run `fbc68ae5c943`, matched-trade brief `6259cf5943c9` |
