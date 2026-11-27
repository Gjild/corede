# Browser project fixes retest 3

Reviewed the working tree on `5319dcb` with the pending evidence editor, evaluator and test changes. November 27, 2026. I used Playwright with Chromium against a disposable local workspace and inspected saved suites and browser-exported records. [Previous retest](browser_project_fix_retest_2.md)

## Verdict

Both release blockers from the previous retest are closed in their live reproduction cases. The stale power bound stays open through an incomplete save and a fresh browser session. The partial-path window observation stays partial after editing its citation, and the ordinary edit form rejects an attempt to broaden it. I found one remaining report discrepancy. A window observation that is too narrow for a requirement can appear under **Used By Rows** with no exclusion note. The governing verdict stayed open.

## Live retest

| Check | Observed result |
| --- | --- |
| **RT2-01 · Clear, save, reopen, restore the citation** | Cleared the citation on a stale 20 W upper bound against a 25 W limit. The disk file and downloaded record retained the old basis. Reloaded the app, reopened the saved suite, restored the original citation, and saved. Power remained **UNEVALUATED**. The entry was still stale and no governing row used it. |
| **RT2-01 · Explicit revalidation** | After restoring the citation, submitted the revalidation form without a justification and saw the validation error. Entered a justification for the controlled test. The power row then passed and the downloaded record contained the justification. |
| **RT2-02 · Citation-only edit of partial-path evidence** | Edited the citation on a preselector-only observation in the 100–200 MHz service with a 20 MHz window. After saving, the window row remained **UNEVALUATED**. The saved observation retained `covers_full_path: false`, its basis, the acquisition setting, the jointly usable group and the typed temperature match. |
| **RT2-02 · Attempted scope expansion** | Checked **Covers full acquisition path** on that observation and tried to save without **Submit as new observation**. The form blocked the edit and explained the need for new full-path evidence. |
| **RT-02 and RT-03 · Prior regression checks** | A legacy uncited power bound remained **UNEVALUATED** and exported as `unverified_provenance`. Changing only the disjoint route's priority to zero retained both 2000–3000 MHz and 4000–6200 MHz intervals in the saved suite. The preview showed no uncovered range and allocated centers remained **PASS**. |

The shared evidence edit helper now preserves the prior basis even if an existing observation is incomplete. Window edits preserve the existing fields and check for an explicit scope expansion. [Basis handling](../../src/corede/ui/suite_evidence.py#L37) · [Window edit and scope check](../../src/corede/ui/suite_evidence.py#L625)

## Remaining finding

### P2 · RT3-01 · The report credits a window observation it rejected for insufficient width

**Reproduced in Playwright.** A cited, current full-path observation establishes a **5 MHz** window. The service requires **20 MHz**. The browser and offline report correctly leave the governing window row **UNEVALUATED** and give the width mismatch as the reason. The exported observation ledger still lists that row under **Used By Rows** and has no exclusion note. Its basis is fresh, but the observation supplies no accepted support for this requirement. This makes the ledger less reliable for deciding what evidence remains to be acquired.

The evaluator adds the observation ID to the requirement reference list before checking whether the observed width meets the requirement. The ledger uses the resulting reference list to report consumption. [Window qualification order](../../src/corede/engine/suite_eval.py#L382) · [Offline ledger](../../src/corede/render/suite_report.py#L199)

**Acceptance.** Separate observations considered from evidence that contributed support or exclusion. For the 5 MHz control, preserve freshness, record the rejection for the 20 MHz row, and leave the list of contributing rows empty. Test an observation that contributes to one requirement and is rejected by another, with the reason next to the affected requirement.

## Verification

- The full test suite passed **287 tests in 60.37 s**. All five locked fixture hashes verified. The two new regressions also cover stale power, window and joint records through NiceGUI callbacks and include a positive full-path control. [Stale evidence regression](../../tests/test_suite_browser_e2e.py#L1025) · [Window scope regression](../../tests/test_suite_browser_e2e.py#L1219)
- The live tests checked decision behavior and persisted state for the exercised controls. The revalidation was an explicit test input and establishes no hardware claim.
