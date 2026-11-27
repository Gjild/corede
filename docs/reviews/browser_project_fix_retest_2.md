# Browser project fixes retest 2

Reviewed November 27, 2026 at `5319dcb`. I reran the three prior reproduction paths in Playwright/Chromium against an isolated local workbench, then exercised two adjacent evidence-edit paths. I checked the browser result, downloaded JSON and, where indicated, the saved editable suite. [Previous retest](browser_project_fix_retest.md) · [Evidence contract](../corede_system_suite_spec.md#35-evidence-and-governing-results)

## Verdict

**All three original reproductions are fixed. I would still hold release on governing evidence integrity.** Two different ordinary edits can still turn an open requirement into PASS. One loses the original evidence basis when the entry temporarily becomes incomplete. The other replaces a stored partial-path declaration with the model's full-path default.

## Original reproductions

| Finding | Live result |
| --- | --- |
| **RT-01 · Ordinary edit restamping stale evidence** | Changing a stale 20 W bound's citation directly preserved its old basis and left the 25 W requirement `UNEVALUATED`. The dedicated **Revalidate** action rejected a blank justification. After I entered a justification for the controlled test, the row passed and the exported ledger preserved the note. |
| **RT-02 · Legacy uncited evidence** | The original uncited v1 power control opened with **Needs Citation**. Its basis still matched, but the verdict stayed `UNEVALUATED`. Export marked the entry `unverified_provenance` and listed zero governing rows using it. |
| **RT-03 · Priority-only edit of a disjoint route** | The editor displayed both intervals. Changing priority from 1 to 0 previewed 2000–3000 and 4000–6200 MHz on the edited route, with no uncovered spans. Both bounds and the new priority survived the save. **Allocated Centers** remained PASS. |

## Release blockers

### P0 · RT2-01 · Temporarily incomplete evidence loses the stale basis and can govern when completed

**Reproduced in Playwright.** Open the stale power control with an old measured 20 W upper bound and a 25 W limit. Clear only **Source Citation / Ref** and save. The bound stays open and is labeled incomplete, but the export already shows its prior basis replaced by `null`. Edit again, restore the exact original citation, and save. The same entry now has the current basis and gives **PASS**. Its `revalidation_note` is still `null`. Neither the **Revalidate** action nor **Submit as new observation** was used.

This matters during ordinary draft editing. Temporarily removing an input should suspend use of existing evidence while retaining its history. The current handlers use the presence of a prior basis to distinguish existing evidence from new evidence, and clear that basis when required fields are incomplete. Power was confirmed in the browser. Window and joint declaration saves use the same branch structure. [Power save](../../src/corede/ui/suite_evidence.py#L333) · [Window save](../../src/corede/ui/suite_evidence.py#L586) · [Joint declaration save](../../src/corede/ui/suite_evidence.py#L811)

**Acceptance.** Preserve the prior basis, source history and recorded applicability state across ordinary incomplete saves, reloads and subsequent completion. Gate admission independently on completeness. Use explicit revalidation or an explicitly submitted new observation when the old evidence no longer applies. Retest clear → save → reopen → restore → save for power, window, and joint evidence.

### P0 · RT2-02 · A citation-only edit broadens a partial-path observation into proof of the full window

**Reproduced in Playwright and saved JSON.** Open a 100–200 MHz acquisition service with a 20 MHz window and a cited observation covering the preselector only. The record has `covers_full_path: false` and a matching basis. Corede initially leaves **Instantaneous Window** `UNEVALUATED` and explains that the observation does not cover the full acquisition path. Edit only the citation to append “page 1,” then save. The exported window row becomes **PASS**. The saved observation now has `covers_full_path: true`, with the same basis revision. The source citation still describes the preselector-only evidence.

The edit form rebuilds the observation without carrying `covers_full_path`, so the model default of `True` silently changes the scope. The constructor also omits existing acquisition setting, condition matching, and the grouping used to determine jointly usable intervals. Those omissions were identified in source. The full-path change and resulting verdict were verified in the live browser. [Edit constructor](../../src/corede/ui/suite_evidence.py#L603) · [Window observation defaults](../../src/corede/engine/suite_models.py#L568) · [Full-path admission check](../../src/corede/engine/suite_eval.py#L351)

**Acceptance.** Make ordinary edits patch the existing record and preserve all untouched scope fields. Show whether the observation covers the full path and which acquisition setting and conditions it supports. Require an explicit scope assertion and applicable evidence to broaden an observation. Retest citation-only changes against both partial- and full-path evidence and check the serialized fields and governing row.

## Verification

- The full test suite passed **285 tests in 57.88 s**. The five locked fixture hashes verified and the locked benchmark and fixtures have no changes from the previous commit.
- CLI evaluation of the browser-saved partial-window control also returned PASS. The authored change persisted independently of the browser view.
- Live browser checks used controlled power, window and disjoint-route inputs. These results establish browser and record behavior for the exercised paths. No installed-hardware claims are based on the controls.
