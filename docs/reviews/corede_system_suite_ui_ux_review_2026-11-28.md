# Corede SystemSuite UI and UX review

**Date** 28 November 2026

**Review target** Current working tree over `6fae3a2`, including the local suite and browser changes.

**Verdict** The browser can build an installed two-receiver draft, author evidence, and record a defensible decision to defer a crossover change. It cannot yet complete the tested coherent receiver workflow through its normal authoring path. Adding a second service with the default grid fails. So do the default clock, LO, and calibration tree actions. The window coverage plot contradicts the governing matrix, and a simultaneous case can report joint support for a configuration it has just identified as requiring one tuner to serve two independent tunes.

## Questions evaluated

| Question | Judgment |
| --- | --- |
| Can I configure a new system efficiently? | The four-step wizard is effective for one service and a two-route crossover. Exact ownership and route previews avoid manual trial and error. Adding another service with the default sampling path fails. A manually listed exact grid bypasses the failure. Context and naming degrade as the number of cases, receivers, and observations grows. |
| Can I design it effectively? | Inventory, assignment, routing, member ladders, chassis bounds, and A/B comparison support a real partition trade. The member distribution and calibration tools failed from their blank state. The ability to record cross-receiver phase as an open obligation is appropriate for the specified model boundary. |
| Can I trust what the UI tells me? | The underlying records kept allocation, window, sampled RF, chassis power, and external obligations independent. Trust drops where two views disagree, evidence freshness is shown without applicability, or a cited cross-path check becomes inapplicable after an apparently successful move. |
| Is it helpful and intuitive? | The home page and top-level navigation are clear. The route diagnostics and stage drill-down are genuinely helpful. Completing a finding takes more interpretation and cross-checking than it should, especially for evidence scope, stage admission, and the difference between a static seam and phase continuity. |

## Method and scenarios

- Read the current [SystemSuite specification](../corede_system_suite_spec.md) and [Corede specification](../SPEC.md). The acceptance reference was the working case and workflow in suite §§1, 4, 5.2 and 6.2, with coherence boundaries from Corede §8.3. Prior review contents were excluded.
- Ran the current application in a disposable local workspace and used real Chromium through Playwright. The main walkthrough used a 1440 × 900 viewport. I also inspected the Evaluate layout at 390 × 844. The primary suite was authored through browser actions, without injecting authoring state or calling application callbacks. Browser DOM inspection, downloaded JSON, server logs, and source inspection were used to corroborate findings.
- **Blank project.** Two estimated Direct-RF starters with two coherent channels each. One required separate-dwell service from 2400 through 3000 MHz at +25 °C, 1 kHz RBW, 20 MHz RTBW, 10 dB reference SNR and a 20 MHz centered window. An initial handoff at 2700 MHz, MDS ≤ −100 dBm, SFDR3 ≥ 55 dB, MDS step ≤ 1 dB, 25 W chassis cap, and an open external phase continuity obligation. Same-plane correspondence was intentionally asserted for the fixture. Two fictional engineering declarations and a hypothetical power bound exercised admission. Those inputs are workflow controls.
- **Trade.** Forked the suite, moved the crossover from 2700 to 2720 MHz, and ran a common-brief comparison frozen from A. The move keeps the old exact-center requirement in the brief by design. It also moves part of the service onto the lower path beyond that path's declared window support, which gives a useful adverse control.
- **Prepared control.** A repository test fixture combines a Direct-RF receiver and translating high-band receiver with separate and simultaneous cases. I used it to check opened-project behavior independently of the estimated wizard starter. See the validation notes below for the exact scope.

## Walkthrough and observed outcomes

| Step | Browser action and outcome |
| --- | --- |
| Start a suite | New SystemSuite is visible on the landing page. Entered the brief, service and limits. Window width, acquisition criterion and input assumptions were under a collapsed section. On the Receivers step, two clicks on **Add Estimated Starter** created two independent definitions and two instances. |
| Establish ownership | Step 4 derived an initial midpoint, lower and upper routes with different priorities, and exact ownership at the overlap endpoint. With the lower interval ending at 2699 MHz, **Preview Routing** reported uncovered `(2699, 2700) MHz`. With touching intervals and equal priorities it reported a winning tie at 2700 MHz. Restoring priorities 1 and 2 put the exact center on the upper receiver. |
| Evaluate the draft | First completed run showed **1 passed, 6 open**. Allocated centers passed. The window, MDS, SFDR3, static MDS step, chassis power and phase obligation each stayed open with a separate reason. A completed run was visible approximately one second after clicking **Create & Evaluate Suite** on this small fixture. |
| Resolve a window | Entered usable full-path RF intervals [2390, 2710] MHz and [2690, 3010] MHz with a 20 MHz width, the matching criterion, the required dwell, and cited fixture provenance. One declaration left the result open. Both applicable declarations made the matrix report full-width support at all centers. The architecture plot still claimed no window was configured. |
| Resolve power | Entered a whole-boundary interval of 19.7–20.3 W for the two owners and the selected dwell. The matrix showed **Pass**, a 20.3 W governing upper bound, and +4.7 W margin to the 25 W cap. This required separate chassis evidence. The member ladder's 4.00 W result did not close the chassis row. |
| Diagnose and configure coherence | The first MDS finding linked to the embedded `lna1` at 2400 MHz and +25 °C. The ladder showed the standalone scenario and its calculated MDS. The two-channel editor and coherence plots loaded. Applying −4 ps clock skew to CH2 retained the signed value, and Undo restored 0 ps. Creating the default LO1, LO2, ADC clock and calibration trees left their rows unconfigured. |
| Compare architectures | **Fork SystemSuite** supplied an independent B. **Move Crossover (Joint Edit)** changed both allocations and the handoff declaration in one operation. In B, allocated centers still passed, the 20 MHz window reopened, and the fixed 2700 MHz MDS-step row became **Not applicable**. The 2720 MHz physical seam was shown separately with no governing check. A/B showed the differing window and seam results, preserved the MDS/SFDR3 limitations, and accepted a recorded deferral. |
| Save, reopen, and export | Saved the editable baseline to the temporary workspace. Reopened it from Workspace Files and via browser upload. The window pass and run identity were retained. Downloaded B's run JSON and offline HTML. Both matched the B run and authoring checkpoint, and the comparison JSON carried the same B run ID, frozen brief, and recorded rationale. |
| Extend the authored system | Added a shared clock resource and attached a clock distribution interface to the embedded ADC's clock port. The new included owner reopened chassis power after reevaluation. Undoing the interface and resource edits restored the original chassis pass. Added a simultaneous case and two services using the exact-coordinate workaround, reused the steady configuration, then assigned the services to distinct receivers. Tuner assignment passed and joint acquisition stayed open. A cited scoped fixture declaration closed joint acquisition. A subsequent edit moved both services onto the same receiver. Tuner assignment failed while joint acquisition incorrectly remained green. Undo restored the two-path routing. |

## Issue register

Severity is assigned to engineering workflow impact. **P1** blocks a required authoring task or gives contradictory evidence. **P2** creates material rework, ambiguity, or a realistic chance of the wrong decision. **P3** reduces discoverability or readability. Each item identifies browser evidence or the limits of source inspection.

### UX-14 · P1 · Adding a service fails with either the default or an explicit range grid

**Reproduce.** Create the first service in the wizard. Open **Brief → Add Case**, create a simultaneous-independent case, then open **Add Service** for that case. Enter a valid band such as 2410–2460 MHz and save. Open **Additional bands and sample grid** and retry with `2410,2460,11 points`.

**Observed.** Both attempts fail inside the dialog with `FreqGridRange · allow_point · Extra inputs are not permitted`. Entering only `2410,2435,2460` in **Exact sample centers** let the service save. Source inspection shows both range paths unpack a frequency interval into a grid-range model. The interval serialization includes `allow_point`, which the grid-range model rejects. The explicit range path is also reachable when editing a service's grid.

**Impact.** The standard workflow for authoring a second service breaks even with valid inputs. This directly affects simultaneous acquisition, multiple bands and exploratory service cases. The workaround changes the sampling specification and should be used only when those exact coordinates are the intended grid.

**Acceptance.** In Chromium, add a second service with defaults, add a counted range and a stepped range, then edit the range and reopen the saved suite. Verify the authored and actual sample coordinates, and complete a two-service case with governing routes. The existing browser-callback regression sets up its second service through the session API, leaving this form submission unexercised. [Service grid submission](../../src/corede/ui/suite_brief_editors.py#L290) · [Grid and interval models](../../src/corede/engine/suite_models.py#L31) · [Existing regression setup](../../tests/test_suite_browser_e2e.py#L586)

### UX-15 · P1 · Joint acquisition remains green after rerouting two simultaneous services onto the same tuner

**Reproduce.** Configure two independently tuned simultaneous services in one case. Assign 2410–2460 MHz to Rx1 and 2800–2900 MHz to Rx2 using separate active RF paths. Record a joint support declaration covering Rx1 and Rx2 at the case's required dwell. After both checks pass, edit the second route to Rx1 and its RF interface.

**Observed.** Route preview says all required centers are allocated, which is correct per service. After save, **Tuner Assignment** fails with an explicit conflict on `inst_rx1` for both services. **Joint Acquisition** remains **Pass** and says “All required simultaneous path combinations are jointly supported.” The aggregate recognizes the tuner failure. The joint coverage check builds sets of physical paths, so two demands on an identical path collapse to one set entry. The two-path declaration can still match that subset. Undo restores both checks to Pass for the original two-tuner case.

**Impact.** An engineer sees a green evidence-backed claim for the very combination that the adjacent row has identified as infeasible. This is a result correctness issue as well as a UI trust issue. A route preview limited to allocation also misses a consequential effect of the edit.

**Acceptance.** Preserve per-service path demands and verify that the feasible simultaneous combination and its declaration match. A case with an established tuner conflict cannot claim complete supported joint acquisition. Keep explicitly supported independent combinations and any separate measured conflicts inspectable. Preview the effect of the route change on simultaneous checks and on applicability of the declaration. [Joint evaluation](../../src/corede/engine/suite_eval.py#L676) · [Simultaneous service contract](../corede_system_suite_spec.md#23-brief-configurations-and-routes)

### UX-01 · P1 · Default LO, ADC clock, and calibration trees cannot be created

**Reproduce.** Open a receiver without distribution or calibration trees. Go to **Receivers → [member] → Coherence & Array**. Expand **ADC Clock Distribution Tree: Not Configured**, and click **Create Default ADC Clock Distribution Tree**. Repeat for **LO1**, **LO2**, and **Internal DF Calibration Tree**.

**Observed.** All four actions leave their expansions at **Not Configured** without an actionable error in the UI. The server emits `TypeError: GenericSplitter() got an unexpected keyword argument 'insertion_loss_db'` for the distribution tree constructor and the equivalent error for the calibration constructor's call to `GenericCoupler()`. These are in-assembly tools, independent of the separate spec limitation for cross-receiver phase verification.

**Impact.** An engineer starting from the estimated receiver cannot author the clock distribution and calibration topology through these controls. Existing coherence estimates can still appear on the same screen, making the failed authoring action easy to miss.

**Acceptance.** Create and reopen each default tree from an empty embedded definition, edit it, undo the edit, save and reopen the suite, and verify the authored topology. Exercise applicable receiver architectures. Verify browser-visible errors on failed authoring. Check that editing preserves zero-valued inputs and uses the correct splitter loss quantity. [Tree editors](../../src/corede/ui/coherence_trees.py#L24) · [Component factories](../../src/corede/engine/models.py#L2174)

### UX-02 · P1 · The window coverage plot contradicts the governing matrix

**Reproduce.** Configure a 20 MHz centered window and add valid observations for the selected routes. Verify **Evaluate → Instantaneous Window → Pass**, then open **System → Aligned 3-Layer Frequency Coverage** for that same suite and service.

**Observed.** The matrix says “Full 20.000 MHz window supported across all required centers and conditions.” The System plot says “No centered instantaneous window configured.” The annotation also appeared on B, where the window was configured but support was partial. The renderer looks for `details.conditions`. The run export carries `details.per_condition`.

**Impact.** The intended visual makes a false statement precisely when the engineer needs to see the difference between owned centers and demonstrated usable window. It erases the spatial reason why the seam move changed the result.

**Acceptance.** Compare the plotted support, pending, excluded and disputed ranges or points with the canonical record per condition. Exercise a passing case, an open case, a failing case, and a genuinely unconfigured service. Ensure a pending 2700–2720 MHz interval can be located visually and in text. [Coverage renderer](../../src/corede/render/suite_plots.py#L458) · [Specification §3.2](../corede_system_suite_spec.md#32-coverage-and-full-window-evidence)

### UX-03 · P1 · Wrong receiver/interface pair saves as “Fresh”

**Reproduce.** In a two-instance suite with one RF interface on each receiver, open **Add Window Observation**. Change Instance from `inst_rx1` to `inst_rx2` and leave Interface at `if_inst_rx1`. Complete the evidence fields and explicitly assert full-path coverage. Save.

**Observed.** Instance and Interface are independent lists. The inconsistent path saved as “Fresh” and the intended window remained open. The matrix gave a generic incomplete message. Correcting the interface by ordinary **Edit → Save Observation** then marked the row **Stale**. Explicitly submitting the corrected scope as a new observation let the requirement pass. Revalidate without a justification was correctly rejected.

**Impact.** A common path-selection slip survives save and receives a positive visual signal. The engine did not give credit for the intended route in this reproduction. An engineer still has to find and repair the mistake by hand.

**Acceptance.** Scope the interface list to the instance, validate incompatible pairs at intake, and show the required path alongside the entry. An observation for a valid but non-governing path should explain its nonapplication separately from its revision freshness. Preserve the requirement for explicit revalidation when applicability changes. [Window form](../../src/corede/ui/suite_evidence.py#L606) · [Window status and revalidation](../../src/corede/ui/suite_evidence.py#L786)

### UX-04 · P2 · Moving a crossover can silently drop its decision-bearing check

**Reproduce.** In the wizard select **MDS step** at 2700 MHz. Fork and use **Move Crossover (Joint Edit)** to enter 2720 MHz.

**Observed.** The move dialog contains only the two allocations, new seam frequency, and priorities. The toast says the crossover and handoff were updated. **System** later says that there is no governing verification at 2720 MHz. **Evaluate** marks the existing requirement **Not applicable** at 2700 MHz, correctly under the authored rule. The common-brief table reports 1 versus 0 applicable seams on this requirement even though both candidates have a physical seam. The wizard offers no way to choose an every-change requirement for the initial check.

**Impact.** The operation is mechanically efficient. It can make the main trade question disappear from the governing rows with little notice. Moving a seam in a candidate should preserve the common brief unless the engineer explicitly changes that brief.

**Acceptance.** Offer “At this exact frequency” and “At each physical crossover” when authoring the initial check. Before a move, show which existing checks will follow, become inapplicable, or need review. Preserve the fixed-frequency semantics for an intentionally pinned requirement. Show both physical seam and applicable checked seam counts with their meanings. [Wizard requirement creation](../../src/corede/ui/suite_wizard.py#L339) · [Joint move](../../src/corede/ui/session.py#L3557) · [Specification §3.3](../corede_system_suite_spec.md#33-handoffs)

### UX-05 · P2 · The estimated starter does not lead to a clear first sampled result

**Observed.** The wizard offered an estimated starter and enabled a governing MDS requirement. In the tested setup, all 11 MDS coordinates and their SFDR3 counterparts were open for “Unverified noise source condition on stage(s): lna1, lna2.” The standalone ladder at the linked coordinate immediately showed −129.97 dBm MDS and 102.32 dB SFDR3 while the suite remained open. The standalone banner and the suite context were visible and worth preserving. The links directed me to named stages, but the finding did not identify the precise missing source model or acceptable evidence choice in the editor.

**Impact.** A first-time user can see promising figures and reasonably assume that the starter supports a qualified suite evaluation. Discovering that the two views use distinct evidence rules currently takes domain and application knowledge. The safe admission decision should remain in force.

**Acceptance.** Before creation, explain whether an offered starter can yield a qualified preview for the enabled checks and list blockers. At each distinct blocker, show affected receiver, stage, scope, current effective evidence basis, and the relevant control or next measurement. A workflow control should reach at least one properly qualified sampled result without relying on a private file. [Finding inspector](../../src/corede/ui/suite_evaluate.py#L424) · [Suite source admission](../../src/corede/engine/suite_adapter.py#L574)

### UX-06 · P2 · The inspector hides the actionable details of some open results

**Observed.** Window Details displayed “pending/incomplete” and pointed to a generic observation list. B's export identifies the pending 2700–2720 MHz interval and required dwell. Those data were absent from the live inspector. For MDS, the inspector showed five of eleven inadmissible coordinates. All five were on the lower route, with the same LNA reasons and repeated inspection buttons. There was no way in the inspector to reveal subsequent pairs or group failures by path. A static MDS-step finding also offers **Review window observations**, a remedy for a different check.

**Impact.** The next action can be correct in the abstract and still leave the engineer searching for the affected receiver, band or evidence. More samples or cases amplify this problem.

**Acceptance.** Show required and affected center intervals, exact endpoints where relevant, conditions, physical path, basis eligibility, and the cited observations. Group repeated sampled failures by route and reason and allow a complete list or export by scope. Choose evidence actions based on the actual handoff check kind. [Inspector](../../src/corede/ui/suite_evaluate.py#L355) · [Specification §3.5](../corede_system_suite_spec.md#35-evidence-and-governing-results)

### UX-07 · P2 · Window and power forms ask the engineer to reconstruct the finding

**Observed.** Jumping from a finding scrolls to the right evidence section. **Add Window Observation** then starts from the first instance/interface/plane with empty condition, width and criterion, even though the service and required condition are known. `usable_rf_intervals` and `verified_centers` expose the same `f_lo` / `f_hi` inputs. The UI has no control to author exact isolated centers or additional observation intervals in one declaration. The form preserves existing model entries of those shapes. The power dialog showed both **Owner ID (owner scope)** and **Covered Owners (whole)** even when Scope was Whole Boundary, and global checkboxes for exactness and uncertainty beside an explicit interval.

**Impact.** Copying a string criterion and multiple IDs creates avoidable entry errors. Units exist, but the observation modes give little help on whether frequencies describe usable RF edges or verified tuning centers. The power form makes it easy to misread which fields determine the verdict.

**Acceptance.** Open **Add evidence for this finding** with applicable context preselected and visible for review. Keep the evidence assertion, origin, and citation explicit. Use shape-specific inputs for RF edges, verified centers/ranges, exclusions and exhaustive bounds. Display supported center intervals when erosion applies. In power, expose the relevant fields and preview the effective lower/upper bounds and uncovered owners. [Window editor](../../src/corede/ui/suite_evidence.py#L550) · [Power editor](../../src/corede/ui/suite_evidence.py#L315)

### UX-08 · P2 · Evidence revalidation shows hashes rather than the change the engineer must judge

**Observed.** The revalidation dialog gave a scope label and two full revision hashes. It appropriately required a justification. In the tested correction it did not show that the observation's prior interface was `if_inst_rx1` and current interface was `if_inst_rx2`. The observation list did not show the frequency interval, window width, criterion, or source citation. Those were available by opening each form.

**Impact.** The interface asks for an engineering assertion without laying out its subject. An engineer comparing multiple observations has to reopen entries or inspect JSON. A current revision and an applicable observation are distinct facts.

**Acceptance.** Present a before/after summary for the path, hardware/state and condition that changed, alongside the original observation content and citation. Where a previous value is unavailable, identify what must be checked before revalidation. Keep hashes available as provenance. [Revalidation dialog](../../src/corede/ui/suite_evidence.py#L130) · [Observation listing](../../src/corede/ui/suite_evidence.py#L786)

### UX-09 · P2 · The wizard hides consequential defaults and commits to one service shape

**Observed.** The first brief requests a plane ID and boundary ID before the user sees a topology. Case & Service initially hides window, source, noise, and dwell controls. Both native planes were initially filled with the required plane ID while both same-plane confirmations were unchecked. The last screen's “Resolved Input Summary” showed RBW, RTBW, SNR, temperature and source/noise identifiers. It omitted the 11-point grid, declared window width and criterion, seam admission, and initial configuration choices that the review later depends on. The wizard offers a simultaneous-independent mode with only one service authorable there. The estimated starter action creates a receiver immediately with the same generic name each time.

**Impact.** The wizard is fast for the happy path. Some of its convenience comes from assumptions the engineer first meets during troubleshooting. Simultaneous systems and variant receiver hardware begin with extra work after leaving the flow. In System, a new route for the 2410–2460 MHz service proposed 2000–6000 MHz rather than deriving a starting interval from that service. I had to re-enter both endpoints. [New allocation defaults](../../src/corede/ui/suite_system.py#L615)

**Acceptance.** Show a first-run review with cases, services, owners, window/evidence rules, sample policy, reference planes and direct-match state. Allow meaningful candidate labels during intake. Offer a direct path from the initial simultaneous selection to a second service. Treat nominal assumptions as editable engineering choices, with the units and scopes visible. [Wizard defaults and validation](../../src/corede/ui/suite_wizard.py#L79) · [Wizard review](../../src/corede/ui/suite_wizard.py#L795)

### UX-10 · P2 · Prepared member topology and installed system topology are difficult to reconcile

**Observed in browser and source.** Within **Coherence & Array**, the tabs identify common-path channels, distribution/calibration trees, and external obligations at different scopes. That distinction is helpful. In **System**, I added a shared reference clock as an included resource and associated it with `inst_rx1 → adc1:clk`. The clock interface showed **UNMAPPED**, the RF plane mapping badge, even though I had selected its clock attachment. Modes and availability were shown as independent controls. The installed diagram primarily shows selected RF allocations. I found no integrated view that shows the clock/LO/calibration dependencies from the platform resource through installed interfaces into the members, or whether those declarations drive a supported calculation. The member controls display LO1 and LO2 actions for a Direct-RF starter without explaining when those trees are relevant.

**Impact.** The engineer must mentally connect the external topology and the within-assembly design. The brief permits descriptive interfaces and reserves additional modeling for a concrete working case. That model boundary is reasonable, and the browser should expose it.

**Acceptance.** Show resource-to-endpoint associations, current mode, affected instances, and modeled-versus-declared scope next to the topology. Indicate architecture-specific applicability of member tree controls. Keep phase continuity and transition verification as visibly open obligations wherever no applicable method exists. [System interface editor](../../src/corede/ui/suite_system.py#L291) · [Coherence scopes](../../src/corede/ui/tabs_coherence.py#L261) · [Specification §2.2](../corede_system_suite_spec.md#22-definitions-instances-and-interfaces)

### UX-11 · P2 · Review artifacts preserve the run, but a single-run export omits the frozen brief

**Browser and artifact evidence.** Exported B's JSON and offline HTML identify the same run and authoring snapshot. JSON exposes evaluated case IDs, effective member inputs, governing rows, and observations. The isolated run JSON has no frozen brief object or equivalent complete brief fields. The A/B comparison JSON does carry `frozen_brief`. The single-run reviewer therefore needs the editable design or a comparison to recover the full authored requirement context, despite the canonical-record contract.

**Impact.** A reviewer can reproduce the identity of the record and read its findings. They cannot inspect the complete captured brief from its reviewed-run JSON alone.

**Acceptance.** Read a single exported run in a clean workbench and inspect the frozen labels, limits, grid, assumptions, required service/window definitions and scope. Render that run after a subsequent authoring edit and verify the original brief and engineering values are still recoverable. [Spec §4.1](../corede_system_suite_spec.md#41-save-export-and-identity) · [Canonical record model](../../src/corede/engine/suite_eval.py#L227)

### UX-12 · P3 · IDs and status vocabulary add reading cost

**Observed.** The aggregate says `UNEVALUATED` beside a real run ID and positive rows. The corresponding matrix entries say **Open** while the comparison switches back to `UNEVALUATED`. The architecture diagram and route preview use `svc_main`, `c_main`, and generated instance/interface names as the primary labels. Both receivers had the same displayed starter name. The plot legend named only the first selected path, although it showed the ownership of two.

**Acceptance.** Use human labels as the primary identifiers and expose stable IDs alongside them or on demand. Label the completed run as having open governing obligations while retaining the precise status in the record. Use consistent display terms in Review, Evaluate and reports. Make both paths identifiable directly in the coverage graphic. [Evaluate summary](../../src/corede/ui/suite_evaluate.py#L121) · [Coverage legend](../../src/corede/render/suite_plots.py#L383)

### UX-13 · P3 · Dense layout makes the final action and evidence details easy to miss

**Observed.** At 1440 × 900, the route setup dialog's footer was partially below the visible card at its initial scroll position. Scrolling exposed it and both creation actions worked. Evaluate is readable on desktop but the chart and authoring controls sit below the findings. At 390 px there was no document-wide horizontal overflow. The tabs use a scrolling strip and the findings table suppresses secondary columns at the narrow breakpoint. Desktop design remains the better fit for evidence-driven analysis.

**Acceptance.** Keep wizard navigation reachable in a sticky footer at typical laptop heights. Keep the currently selected finding and the destination evidence form easy to switch between. At narrow widths make case, service, limit, margin and reason available from Details when table columns are hidden. [Wizard dialog](../../src/corede/ui/suite_wizard.py#L495) · [Responsive table CSS](../../src/corede/ui/app.py#L53)

## Behaviors worth retaining

- Preserve uncovered spans and exact endpoint ownership as first-class feedback. The wizard correctly distinguished an intentional draft with a gap from a structural winning tie.
- Keep route ownership, full-window support, sampled performance, chassis power, and external phase as separate governing questions. The tested controls changed individual results without turning an incomplete suite into a pass.
- Keep explicit physical-plane confirmation, provenance, and evidence revalidation. The source and revision requirements prevented an ordinary edit from implicitly reasserting applicability.
- Retain finding-to-member drill-down with the owning suite, exact frequency, temperature and local scenario banner. The two scopes need more guidance, and carrying the context into the receiver is already useful.
- Preserve atomic crossover moves and frozen-brief comparisons. A/B made the impact of the move visible, kept both candidates' conclusions independently, and captured an explicit deferral.

## Recommended acceptance sequence

1. Repair **Add Service** and default LO, ADC clock, and calibration creation. Exercise the real browser through creation, meaningful edit, undo, and reopen.
2. Correct joint acquisition for conflicting tuner assignments. Repeat the two-service journey with a shared clock/LO resource. Verify the distinction between assembly channels, tuner assignment, joint acquisition, and cross-receiver phase. A phase obligation may correctly remain open.
3. Check window evidence path integrity at save and drive the chart and inspector from the same canonical window result. Test pass, partial, conflicting and missing evidence in one case with two selected paths.
4. Make the first run and evidence remediation a coherent journey. A two-receiver draft should surface its highest-priority missing decisions, let users act from the individual row, and show which results changed.
5. Preserve the semantics of a crossover trade in the UI. The engineer should be able to set an exact or every-change rule up front, preview what a seam move does to the check, and explain the result from the A/B screen and exported review.

## Validation notes and limits

### Prepared project check

Opened the repository's 2–8 GHz worked journey fixture from Workspace Files. The first matrix was visible in about 0.8 seconds on the local test machine. The fixture exercises both a Direct-RF and a translating path, and two cases in a configuration. The simultaneous case showed Tuner Assignment **Pass** and Joint Acquisition **Open** because required joint condition IDs were absent. In the separate-dwell case, the matrix independently identified source/extrapolation limitations for MDS and a missing linearity assumption for SFDR3. These are sampled observations on local fixtures. I did not benchmark a heavy measured workspace or sustained concurrent edits. [Prepared fixture](../../tests/test_suite_e2e_journey.py#L25)

### Regression checks

Ran the existing tests through `uv run`. The browser-callback suite passed 10 tests, the routing and window suite passed 7, and 5 of the 6 suite UI workflow tests passed in a run excluding the combined drill-context and async-save test. That remaining test did not finish in the combined run or in a bounded isolated retry. The isolated retry timed out while running the test, so it supplies no pass result. Browser save, reopen, and drill-down were independently observed for the fixture, without exercising delayed overlapping saves.

### Boundaries

This is a product review of the current workbench using local test designs and hypothetical declarations. Hardware acceptance, physical verification, strict replay, and a multi-user or assistive technology audit were outside this run. Findings described as source-backed have narrower evidence than those reproduced in Chromium. The repository changes from this review consist of this Markdown document.
