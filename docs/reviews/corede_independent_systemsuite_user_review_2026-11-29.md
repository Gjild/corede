# Corede SystemSuite hands-on review

29 November 2026 · Independent first-use review from the perspective of an RF systems engineer

## Overall assessment

Corede is useful today for architecture studies, documenting assumptions, and deciding what to model or measure next. I created a two-receiver suite in the browser, evaluated it, refined a member, tested a different crossover against a common brief, and saved a defensible deferral. I reopened the result and the decided comparison, and the strict replay of the captured trade reconciled with zero discrepancies. In an independent control, Corede correctly distinguished a 1.5 dB local improvement from zero change in the system’s worst sampled sensitivity.

I would use this build for exploratory design reviews with an engineer checking the decisive findings and the exported decision. I would withhold design approval on its own. Two reproduced application behaviors have direct review consequences. A new comparison inherited an unrelated decision draft and accepted it as its own. Selecting a mixer mode committed and evaluated incomplete settings while the editor still offered **Apply Changes**. The largest productivity gap was the time required to connect the system decision to physical path feasibility and to see what evidence had changed between alternatives that shared the same verdict.

## Review setup

I launched Corede locally on Linux and used the actual Chromium-based Codex browser at desktop size, with an empty scratch workspace. The checkout was `37e0e67` (`UI/UX Rework #6`) plus the pre-existing working-tree changes. The reviewed records reported solver revision `0.1.0+8fb0d6614d7e`. I read both specifications for the intended engineering model and used the modeled example as a control after the main exercise. I did not read any earlier reviews. [Corede tool specification](../SPEC.md) · [SystemSuite specification](../corede_system_suite_spec.md) · [Corede README](../../README.md)

I authored the suites, edits, bounds, observation, comparison, and decision in the UI. Shell work was limited to launching the app, inspecting its own exported files, and copying exported bytes into the scratch workspace for Workspace Files intake. The power and window inputs were disclosed hypothetical declarations used to exercise the software. No measurements, bench data, or claims about actual installed hardware were introduced. The reference-plane mapping assumed a lossless correspondence to each modeled input in its selected dwell. I did not establish the applicability of that assumption to any real selector, splitter, feeder, or distribution network.

## Engineering journey

### 1. Start with the receiver decision

From **Project Hub → New SystemSuite**, I created **Harbor Interferometer**, a coherent survey receiver study. I wanted to choose a frequency partition that could acquire a centered window in one dwell, preserve a bounded sensitivity step across the seam, and stay within the chassis power budget. I also wanted the review to retain the requirement for phase continuity across the two assemblies.

| Brief item | Authored value |
| --- | --- |
| Required service and physical plane | L-band survey, 1200–1800 MHz tuning centers, at **Chassis RF input** |
| Acquisition and operating temperature | Separate steady dwells, sampled corners −20, +25 and +55 °C, named window and power dwell at +25 °C |
| Bandwidths and criterion | 1 kHz RBW, 20 MHz RTBW, 20 MHz centered window including any guard, complete sampled window in one steady dwell |
| RF assumptions | Nominal 50 Ω source, nominal 290 K antenna noise, 10 dB reference SNR, coherent IIP3 assumption |
| Limits | MDS ≤ −126 dBm, SFDR3 ≥ 70 dB, absolute MDS step ≤ 1 dB at each physical crossover, chassis power ≤ 35 W |
| Other governing obligation | Cross-receiver phase continuity, tracked as external |
| Receiver choices | **Direct-RF Shelter LNA (L/S-Band)** below the seam and **Single-Superhet (L/S-Band)** above it |
| Route ownership | First seam at 1500 MHz, priority 1 for direct RF and 2 for the upper path. Both active, their interfaces available, and the upper path owns the exact seam. |

The wizard helped me distinguish tuning span, instantaneous window, and RBW. It required explicit same-plane confirmation. The preview showed `[1200, 1500)` and `[1500, 1800]` MHz, with the exact owner visible. The resolved input summary listed the three corners, the named dwell, 11 base samples plus required coordinates, and the chosen source assumptions. Receiver selection gave me useful entry points, although the architecture names alone gave little indication of feasibility on these assigned spans.

### 2. Diagnose the first result and examine coherence

The first run, `3d8490f6a67d`, reported one passed check and six open obligations. Center allocation passed. The MDS details reported **0 of 33** admissible frequency–temperature pairs. SFDR3 was also open. The crossover excluded all three required corner pairs. The other open rows were the 20 MHz window, chassis power, and phase continuity.

The noise detail identified concrete stage-level causes. On the direct path at 1260 MHz and −20 °C, the first LNA’s scalar NF expected a matched source, but the modeled source after the limiter was `Γ = 0.1505 + j0.06046` at 50 Ω. The magnitude of the difference was 0.1622 against an allowed 0.05. The detail distinguished the superhet’s RF and image-side evaluations, including a 4700 MHz stage coordinate for the 1500 MHz seam. Both are useful explanations for withholding the MDS and SFDR3 numbers. Matching the suite input to 50 Ω does not determine the source reflection at the downstream stages.

From the crossover finding I opened the upper path’s **Frequency Plan**. At the exact 1500 MHz suite spot, Corede showed a fixed high-side 3100 MHz LO, a 1600 MHz IF, a 4700 MHz image, and a 1600 MHz ADC input at 500 MS/s. `ADC_BW_EXCEEDED` identified a 600 MHz modeled ADC analog input bandwidth. The exact-spot diagnostic kept the separate ladder coordinate visible. It was 1450 MHz on that visit, and the member analysis used +25 °C and incoherent IIP3 where the brief used three corners and coherent IIP3.

The member’s **Coherence & Array** screen showed two channels and explicitly scoped common-path coherence to the upper receiver. I entered 0.4 ns of relative RF delay and 8 ps of relative clock skew on the second channel and applied the channel table. The local **Calibrated RX Floor** moved from 0.010° to 0.578°, and the displayed **Max Total RMS AOA** moved from 0.062° to 0.581°. Those changes demonstrated a usable local what-if under the displayed scenario. I did not independently verify the bearing calculation or infer system phase continuity from it. The suite kept cross-receiver phase continuity open. The **Back to suite finding** shortcut returned me to the crossover finding.

### 3. Add scoped evidence and test the crossover move

I started the power and window forms from their open findings. For the same named dwell I entered hypothetical engineering-judgment lower bounds of 20 W and 18 W on the two physical owners, each with an explicit source describing the exercise. One lower bound left the power check open. Together they yielded **Fail, 38 W lower bound, 35 W limit, −3 W margin**. Both upper bounds were still missing. A lower bound above the limit is sufficient to establish a failure on the admitted declaration. Actual power remained unknown.

I entered one hypothetical engineering declaration for the direct path’s usable RF interval, 1210–1520 MHz, tied to the named dwell, acquisition setting, criterion, required plane, and full path. The 20 MHz aperture shrinks that interval to `[1220, 1510]` MHz of supported centers on that path. Corede intersected it with selected ownership and showed `[1220, 1500)` MHz supported under the declaration. The rest was pending, including the entire selected upper span. Corede left the overall window obligation open.

I saved the baseline, forked it in **Review → Current Run & Fork**, and opened **System → Move Crossover (Joint Edit)**. I deliberately gave both routes priority 1 at 1540 MHz. Corede named the exact winning tie and blocked the commit. I restored distinct priorities and applied the move. The upper receiver owned the new exact seam, allocation still covered the whole service, and the window finding now showed the following change.

| Candidate | Direct-RF selected centers | Supported direct-RF centers under the declaration | Pending direct-RF centers |
| --- | --- | --- | --- |
| A, seam 1500 MHz | `[1200, 1500)` MHz | `[1220, 1500)` MHz | `[1200, 1220)` MHz |
| B, seam 1540 MHz | `[1200, 1540)` MHz | `[1220, 1510]` MHz | `[1200, 1220)` and `(1510, 1540)` MHz |

The move also reassigns part of A’s pending upper span to the direct path. The declaration thus narrows the overall pending center set over `[1500, 1510]` MHz while creating a new direct-path evidence obligation over `(1510, 1540)` MHz. The engineering meaning depends on which path and setting must establish support, as well as the net extent of supported centers.

### 4. Compare, defer, save, and replay

I froze A’s brief in **A/B Trade Comparison** and compared run A `4c9832d1dd2d` with run B `1daa9d2319b1`. The comparison showed both realized routes and their different seam locations. Both candidates failed on the admitted power lower bounds, both retained five open obligations, and the sampled comparison reported **0/33** paired values for each RF metric, with reasons and no numeric deltas. The window row displayed **Open / Open**. I had to return to the candidate findings to recover the path-specific interval change above.

I recorded **Defer** with the 20 MHz window and chassis power as decisive requirements. I cited the hypothetical bounds, the direct-path interval needing evidence on B, the missing admitted sensitivity step, and the need to repair the frequency plan. This preserved what the current models could support without selecting hardware. The ordinary trade JSON exported before the note had a null note. After the recorded decision appeared in the UI, **Save Comparison with Decision** downloaded a JSON that contained the note and both original run IDs. I reopened that file through Workspace Files and saw the route and recorded deferral in the read-only comparison. The later B HTML also contained the deferral and B’s captured run and snapshot IDs. The baseline result JSON and HTML both identified A’s captured run and snapshot.

I reopened the baseline reviewed-run JSON as read-only and the editable B suite as an editable document. The reviewed-run view retained the 38 W power result. The editable B reopening reproduced its run and also created an indistinguishable second open slot for the same file, discussed below. The browser’s native file-chooser automation stalled during the first replay intake attempt. I copied the unmodified replay export into the scratch workspace, used **Workspace Files → Open**, and ran **Strict Replay**. Corede reported **RECONCILED (ZERO DISCREPANCIES)**. The replay was the numerical trade captured before the decision note. The decided comparison’s separate reopen tested the finalized note.

### 5. Extend and refine the system

I extended a sandbox copy of B with a required **Cold startup survey** case and a **Cold calibration receive** service at 1450–1470 MHz, with a −20 °C sampled corner and dwell. With neither an assigned configuration nor an authored route, the service had a known allocation gap. After adding the full-span direct route, center allocation was **Open** because no configuration was assigned. Assigning the shared steady configuration made it **Pass**. This was a coverage exercise. I did not add a separate cold-case MDS, power, or window requirement.

From the cold case I marked the direct interface unavailable while leaving the receiver electrically active. Corede identified the interface as ineligible and showed uncovered centers in the cold case and in the existing survey when I switched context. The System view indicated that the configuration was shared, using case IDs. Undo restored the availability. This was a useful confirmation that tuner selection and electrical mode are independent and that edits to a shared configuration have consequences elsewhere.

I also tried to repair B’s ADC frequency plan. At the 1540 MHz spot the original LO gave 1560 MHz at the ADC. In **Design & Ladder → RF->IF Mixer**, I chose tuned IF and set 300 MHz. The member frequency-plan view then showed a 1840 MHz LO, 300 MHz at the ADC, a 2140 MHz image, and zero frequency-plan issues at that inspected spot. This was a partial repair. It did not establish IF filter compatibility, full-band LO or image feasibility, an admissible noise model, or full-window support. The suite’s noise-dependent findings remained open.

Corede invalidated the upper receiver’s prior power entry and retained the current basis of the other receiver’s entry. The chassis verdict reopened. One undo restored an intermediate `tuned_if` revision at the old 1500 MHz nominal IF. The second restored the original fixed-LO run and the 38 W lower-bound failure. I reproduced the intermediate commit independently by changing the mode alone and waiting without applying. The run changed, as detailed in finding 2. I undid that trial in the scratch copy.

### 6. Run a clean numerical control

I used **Try a modeled system** for the packaged **Matched-source MDS example**, a separate 1500–1600 MHz case at +25 °C with a nominal matched source, nominal 290 K noise, 1 kHz RBW and 10 dB reference SNR. It uses idealized receivers and still requires evidence for the separate 10 MHz acquisition window.

| Cross-check | Browser result | Independent check |
| --- | --- | --- |
| Sensitivity at the 1550 MHz seam | From −132.975 dBm, to −131.475 dBm | The 290 K thermal floor is about −173.975 dBm/Hz. Adding 30 dB for 1 kHz and 10 dB SNR gives −133.975 dBm before NF. The two displayed MDS values imply effective NFs of 1.0 and 2.5 dB in this ideal model. |
| Crossover limit and sign | Absolute step 1.500 dB, +1.5 dB margin to a 3 dB maximum, provisional estimated | −131.475 − (−132.975) = +1.500 dB signed. The absolute step is 1.500 dB. |
| Move seam to 1570 MHz | Worst MDS about −131.48 dBm on both, at 1550 MHz for A and 1570 MHz for B. Extrema delta 0 dB, paired B − A range −1.5 to 0 dB, max absolute delta at 1550 MHz and +25 °C, 11/11 pairs. | With the upper path owning the exact seam and a 10 MHz grid, 1550 and 1560 MHz change from the higher-MDS path to the lower-MDS path. Unchanged worst MDS is plausible since B still uses the higher-MDS path above the new seam. |
| Window | Open in both variants despite complete center allocation and numerical MDS coverage | The modeled scalar noise calculation says nothing about usable downstream capture bandwidth. |

This control made the trade distinction tangible. Moving a seam can improve a region while leaving the worst case unchanged. It also exposed the decision draft defect below.

## Prioritized findings

The priorities reflect the potential to misstate an engineering decision, create unintended project state, or prevent an efficient design iteration. The behavior is from browser observation. Impact and recommendations are engineering judgments.

### 1. High · A new comparison can adopt the previous trade’s rationale

**Observed.** Commit the Harbor deferral in **Review → A/B Trade Comparison**. In the same app session, create and fork the matched-source example and run the 1550/1570 MHz comparison. The captured comparison selector and result correctly identify the new candidates. Its uncommitted decision form is prefilled with Harbor’s decisive requirement, coverage limitations, and rationale, including a 35 W chassis limit and the unrelated 1540 MHz seam. I deliberately clicked **Commit Decision Note** as a test. Corede displayed **Recorded Decision: defer** on the matched-source capture with Harbor’s text. The recorded panel offered save and export controls and I found no edit control there. I did not persist or export the incorrect control note.

**Impact.** Valid numerical and replay records can carry the wrong engineering justification if an engineer overlooks the inherited form content. A mathematically reconciled trade is compatible with this error.

**Recommendation.** Bind decision draft state to the captured comparison identity. Initialize a new draft empty. Display the capture’s candidate names and run IDs with the commit action. A correction path should preserve the original note and show which note supersedes it.

### 2. High · Mixer mode selection commits an incomplete hardware revision

**Observed.** In Harbor B, follow **Crossover MDS step → Inspect to path frequency plan → Design & Ladder → Edit stage RF->IF Mixer**. Select `tuned_if` while keeping the displayed nominal IF of 1500 MHz. Before clicking **Apply Changes**, the suite run changes from `d3efe4dfa6` to `03a49ab897` and reflects that intermediate state. Complete and apply the intended 300 MHz IF change and the first Undo returns to the intermediate revision. The second Undo restores the original run and power-evidence applicability. The mode-only behavior reproduced after restoring the original.

**Impact.** Inspecting a mode in a form is enough to change installed hardware, invalidate evidence, and trigger evaluation. The visible Apply action suggests a transactional edit. The user can leave the workbench with unintended member settings or review an intermediate design after a single Undo.

**Recommendation.** Stage the dependent mode, frequencies and limits together in the drawer. Preview the mapped IF and affected evidence if helpful. Apply the complete mixer change as one authoring revision and one Undo step.

### 3. High · Very useful RF diagnostics arrive after the first design commitment

**Observed.** The wizard offered L/S-band presets within an L-band brief and showed a successful route preview. The completed suite had zero usable MDS samples with the chosen assumptions. The MDS finding gave excellent stage-source evidence for that outcome. A different, decisive constraint appeared only after I followed the upper crossover link to the member frequency plan, where the ADC’s modeled analog input bandwidth was exceeded. The suite window row showed pending support with a generic next action to record or revalidate an observation. It did not surface the already calculable ADC warning I found at that spot. Several absent-input messages used stage IDs such as `lna1` and `if_amp` before the details resolved them to labels, planes and coordinates.

**Impact.** The engineer can spend time editing requirements or looking for window evidence before seeing that the selected member needs a frequency-plan repair. A lack of full acquisition evidence is a valid outcome, and 0/33 admitted samples is credible given the reported model applicability. The problem is discovery and triage. The source and window limitations do not establish a defect in the sampled MDS math or prove hardware performance.

**Recommendation.** During receiver assignment and again at the top of a finding, surface already calculable path feasibility observations with the tested coordinate, setting, scope and link to the relevant edit. An ADC center or translated-edge violation can be useful as a scoped diagnostic even when the end-to-end window verdict stays open. For sampled metrics, lead with admitted pairs and the dominant missing model input per selected path. Preserve the stage- and corner-level detail behind that summary.

### 4. Medium-high · A/B review obscures evidence changes when the verdict is unchanged

**Observed.** The Harbor comparison showed the moved seam, power margin and no admitted paired MDS or SFDR3 values. The window line gave the same **Open** status on both sides and showed no path-specific coverage difference. The relevant interval detail was available in the respective candidate findings. The useful distinction between independent extrema and paired numerical deltas was present in the matched-source comparison. There was no equivalent visible path-and-condition comparison for the observed window change in the aligned matrix.

**Impact.** The consequential difference between two incomplete candidates can be where, and on which path, the engineer must produce the next evidence. That difference can disappear from the surface where the decision is recorded. A change in evidence and a change in physical performance are separate claims.

**Recommendation.** Put the supported, pending and excluded interval changes next to each affected comparison row, keyed by path and dwell, with a link to each captured finding. Apply the same principle to changes in missing power owners, evidence admission, and required coordinates when those determine the choice.

### 5. Medium-high · Opening an already-open editable suite creates a second ambiguous editor

**Observed.** Save B, keep its editor open, load the reviewed-run JSON, then open B’s exact saved filename through Workspace Files. Two B buttons and two corresponding close buttons appeared with the same label. I subsequently edited the reloaded B, and one tab had a dirty dot while the other retained the same name without it. The saved file remained readable and both slots initially showed the same run. I did not test an overwrite race or observe lost edits.

**Impact.** A user can mistake an older or saved copy for the candidate just edited. Independent editors for one save target also create a plausible overwrite risk.

**Recommendation.** Focus the existing slot when the same workspace file is opened and offer a deliberate reload with explicit handling of pending edits. Give a deliberate independent copy a distinct identity and save target. Treat saved path and capture identity as visible provenance wherever duplicate display names are possible.

### 6. Medium · The link to a finding travels further than the navigation back up

**Observed.** Suite finding links correctly carried the member, path and requested spot into Frequency Plan. The result, editor and local scenario labels made their scopes identifiable. In Evaluate, details sat below the matrix and finding actions scrolled to them. After following the window evidence and MDS details, the Brief/System/Receivers/Evaluate/Review tabs were above the viewport and the sticky strip had no equivalent suite navigation. I used **Back to matrix row** and repeatedly returned to the top to switch tasks. At desktop width, long names and IDs also left the case selector and matrix filters truncated in places. The cold-case experiment exposed four distinguishable contexts, namely the whole-suite run, current project case/service, matrix filter and possibly a member’s separate local analysis.

**Impact.** The central loop repeatedly moves between requirement, route, receiver, and evidence. Each transition can make the engineer re-establish what is filtered, which result is current, or which controls mutate a shared configuration. The model needs these distinctions. Their current placement adds avoidable navigation and scope-checking work.

**Recommendation.** Keep project navigation and a compact case/service/plane/run breadcrumb available through drill-down. Preserve the originating finding and selected coordinate on return. Put the matrix scope on the matrix and show shared configuration usage with case names near the controls that modify it. Keep the member-local label and the exact suite probe distinction.

### 7. Medium · Planning declarations and evidence provenance are too easy to flatten in review

**Observed.** The evidence forms deliberately began unasserted. The power form exposed bound type, origin, citation and applicability, and the results showed the source in Details. The matrix’s leading power result was simply **Fail, 38 W**, with a lower-bound explanation in Notes. The judgment provenance was another level down. The window detail displayed **Supported** for intervals backed by my engineering declaration, and the cited origin appeared above those intervals. I also authored a 0.4 ns relative delay which later displayed as `0.4000000000000001` in an editable field.

**Impact.** A reader skimming the matrix or copying a number can miss whether the bound is declared, modeled, or measured. The bound logic itself behaved correctly under the explicit assertion. The displayed conversion tail suggests more precision than the user supplied.

**Recommendation.** Carry evidence kind and origin alongside the headline value in the matrix, comparison and reports, for example a declared chassis lower bound. Reserve numeric precision for the engineering units and input resolution appropriate to the control.

## UI direction supported by this exercise

The current tabs map reasonably well to authoring responsibilities. Keep the separation between an installed suite and a reusable receiver definition. Keep routing, evidence admission, model assumptions and verdicts explicit. The evidence from this review supports changing the organizing surface of the everyday engineering loop, while keeping the deeper editors.

The persistent working context should be **case → service → physical path and plane**, with the selected coordinate when one matters. From that context, put allocation intervals, demonstrated acquisition windows, governing sampled results, and open qualifications in a single linked result view. Selecting a seam or failed coordinate should reuse that context in both receiver inspection and comparison. Put editable controls close to the decision they change, with a direct path to the full configuration or receiver editor. The strong joint crossover edit is already an instance of the right interaction. It keeps both sides and the constraint visible while one change is being made.

Harbor provides a concrete acceptance scenario for that direction. From its crossover finding I should be able to learn that the seam is exactly owned by B, see the two receiver inputs and the ADC limit at that spot, identify the unadmitted noise pairs, and see the changed window evidence interval before recording the trade. A compact linked route and finding view can support that sequence using information the application already displayed across several screens. I would validate this scenario before considering a broader rearrangement of the workbench.

## Boundaries of this review

- I tested at one desktop viewport on Linux. I did not evaluate mobile layout, assistive-technology conformance, another operating system, or performance under a large suite or slow solver. The file-chooser interruption was in the browser exercise and is unconfirmed as a Corede defect.
- I verified normal local save and reopen, capture identity across JSON and HTML, a decided comparison round trip, and replay for one trade. I did not verify stale export contents, moved external evidence files, Touchstone or measured NF intake, or concurrent writes. I did not run the regression or physics verification suites. No application code or tests were changed.
- I exercised two operating cases sharing a configuration and two physical route owners. I did not establish simultaneous independent acquisition, transition timing, full suite-level shared LO and clock modeling, blocker headroom at the chassis input, or a complete cross-receiver calibration design. The external phase obligation remained open as expected. The observed member coherence calculation, current route, and static seam result each speak to their own scope.
- The Harbor RF models never produced admitted system sensitivity or SFDR3 values under the tested inputs. The modeled example supplied an MDS and crossover arithmetic control, with no comparable SFDR3 control. The reviewed run therefore supports a measurement and modeling decision for Harbor, and the modeled example supports a qualified numerical trade in its own assumptions.

## Readiness and order of work

Fix decision-draft isolation and atomic mixer edits first. Both affect the integrity of the work the engineer believes is captured. Next, connect findings and A/B review to the existing path diagnostics and evidence differences, with admitted coverage and provenance visible where the trade is decided. Resolve duplicate editable slots before expecting repeated save-and-reopen cycles on live projects.

Corede already provides credible building blocks for serious architecture work. Exact endpoint ownership, conservative evidence gating, scope-aware power bounds, and transferable captures all contributed directly to the review. The next gain is making the chain of reasoning easy to follow from requirement to physical path to evidence to recorded decision. That is the difference between a useful specialist workbench and one I would rely on routinely in a receiver design review.
