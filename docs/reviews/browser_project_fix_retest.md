# Browser project fixes retest

Reviewed November 27, 2026 at `3e5eb1b`. I used real Playwright/Chromium interactions and inspected the saved suites and exported records. The working inputs were the previous two-receiver Aegis suite and small controlled cases. [Previous implementation review](browser_project_implementation_review.md) · [Project workflow](coherent_receiver_project_workflow.md)

## Verdict

The ordinary browser workflow is substantially better. Blank power and joint forms now stay open, a new receiver can be built from an empty chain, a missing Touchstone reference can be recovered, and a new case can be assigned, routed and evaluated. The remaining release blocker is **evidence admission through other paths**. Editing the citation on a stale measured power bound restored PASS without restating its applicability. Opening a legacy file containing an uncited bound also gave PASS. A separate route edit can lose an authored frequency interval.

## Previous findings retested

| Finding | Status | Evidence |
| --- | --- | --- |
| **BR-01 · Evidence defaults** | Original repro fixed. Admission still incomplete. | Saving untouched power and joint forms produced `unknown`, `unasserted` entries with no basis revision. Both verdicts stayed `UNEVALUATED` and the result ledgers marked the entries incomplete. Editing stale evidence and intake of old artifacts still present problems described below. |
| **BR-02 · New Receiver and Add Preset** | Prior crashes gone on the exercised paths. | The Suite wizard added a bundled preset. **New Receiver** opened from the suite after reload. I created an empty receiver, inserted a generic LNA, reached the member ladder and evaluation, and verified the LNA in the saved suite. |
| **BR-03 · Post-wizard authoring** | Basic path works. Existing multi-interval editing has a defect. | In the browser I added a Field Case and Field Service. System displayed **Unassigned** until I created and assigned a configuration. I added a service allocation and the governing **Allocated Centers** row passed. |
| **BR-04 · Spec intake** | Prior repro fixed. | Import opened a preview and preserved an unresolved clause for a 4° high-temperature phase requirement, including the source ID, proposed service and original text. Evaluate showed **Incomplete Brief Mapping** and the exported JSON retained the full row. This flag is separate from the verdict for configured checks. |
| **BR-05 · Exact numerical authoring** | Prior repro fixed on the tested fields. | The wizard rejected a reversed band. The saved draft held reference SNR **0 dB**, priorities **0 and −1**, and a **6000.5 MHz** seam. |
| **BR-06 · Missing receiver dependency** | Prior draft blocker gone. | The uploaded receiver with a missing relative Touchstone file saved and reopened. The unresolved entry referred to the actual embedded definition ID. I used the repair queue to attach a controlled Touchstone file explicitly labeled synthetic. The saved suite had zero unresolved assets and retained the synthetic classification. |
| **BR-07 · Acceptance coverage** | Improved. | The new tests exercise real NiceGUI callbacks via ASGI, including incomplete evidence, wizard validation, post-wizard configuration and spec import. They still do not drive a real browser, and their positive revalidation test uses the dedicated button. [New acceptance tests](../../tests/test_suite_browser_e2e.py#L232) |

## Remaining findings

### P0 · RT-01 · Saving an edit revalidates stale evidence without the required justification

**Reproduced in Playwright.** Open a one-owner suite with a 25 W limit and an old cited measured 20 W upper bound. The hardware has changed, so the observation is marked stale and the power requirement is `UNEVALUATED`. Choose **Edit**, change only the citation from “Measured before the LNA change” to “Measured before the LNA change, page 1,” and click **Save Power Entry**. The requirement becomes **PASS**. The exported ledger calls the entry fresh, lists it as used by the governing row, and has `revalidation_note: null`. The browser's separate **Revalidate** dialog requires a justification.

All three evidence forms rebuild the record with no basis revision and request a current basis if the form has complete-looking values. Consequently, saving an ordinary edit treats existing evidence like newly submitted evidence. The live control verified the power path. The same save pattern is present for window and joint records. [Power save](../../src/corede/ui/suite_evidence.py#L305) · [Window save](../../src/corede/ui/suite_evidence.py#L497) · [Joint save](../../src/corede/ui/suite_evidence.py#L666) · [Explicit revalidation](../../src/corede/ui/suite_evidence.py#L62)

**Acceptance.** Preserve the existing subject basis and prior verification metadata on ordinary edits. When the current hardware or scope differs, keep the entry stale until the engineer records why the evidence still applies or submits a new observation. Test both ordinary Save and explicit Revalidate through the browser, checking the governing record and exported provenance after each action.

### P1 · RT-02 · Reopening an older suite can still admit the uncited bound from the previous failure

**Reproduced in Playwright.** Open a v1 suite containing the same evidence shape the old browser produced: a measured 20 W upper bound with a matching basis revision and an empty citation. The browser opened normally, reported governing **PASS** on the 25 W limit and exported a fresh entry with an empty source. The current intake dialog applies an explicit citation check for new entries. Existing loaded entries reach evaluation with their previous basis. [New-entry citation check](../../src/corede/ui/suite_evidence.py#L285) · [Chassis bound evaluation](../../src/corede/engine/suite_eval.py#L834)

**Acceptance.** Establish an explicit treatment for legacy unverified provenance. Keep the records editable and visible. Show which entries need review and whether they can govern. Verify by reopening an actual old-format artifact produced with the former defaults and checking the displayed and exported verdict basis.

### P1 · RT-03 · Editing route priority can remove a disjoint eligible interval

**Reproduced in Playwright.** The allocation model supports multiple eligible intervals and the System overview displays all of them. I opened a route with `2000–3000 MHz` and `4000–6200 MHz` and changed only its priority from 1 to 0. The dialog showed only the first interval. The preview reported `Valid=True` with two uncovered routing entries. After saving, the suite contained only `2000–3000 MHz` on that route. The exported allocated-centers verdict was **FAIL**, with the point at 4000 MHz and the open interval to 6200 MHz uncovered. [Allocation editor initial state](../../src/corede/ui/suite_system.py#L511) · [Allocation candidate and preview](../../src/corede/ui/suite_system.py#L550)

**Acceptance.** Round-trip all intervals and show them in the editor. A priority or role edit must preserve unrelated fields. Preview added and removed coverage using exact spans. Verify with a saved disjoint-route fixture before and after a priority-only change.

## Verification

- Full host run of `uv run --offline --no-sync pytest -q` passed **282 tests in 54.89 s**. All five locked fixture hashes passed and the locked benchmark test and fixture directory were unchanged since the previous review.
- The live retest used a disposable workspace, previous Aegis design artifacts, and controlled power, phase, and routing inputs. It covered the original defects and the evidence and route edit scenarios above. The scope is browser workflow and recorded-result behavior for the exercised cases.
