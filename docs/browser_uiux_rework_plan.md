Analyzed system_suite_ux_review.md:L1-156
Analyzed coherent_receiver_project_workflow.md:L1-157
Analyzed SPEC.md:L1-518
Ran list repository files
Analyzed corede_system_suite_spec.md:L1-358
Analyzed SPEC.md:L1-518
Ran list UI, render, and engine files
Analyzed corede_system_suite_spec.md:L1-358
Analyzed suite_overview.py:L1-221
Analyzed suite_plots.py:L1-140
Analyzed suite_diagram.py:L1-103
Analyzed suite_report.py:L1-252
Analyzed workspace_io.py:L1-204
Analyzed toolbar.py:L1-595
Analyzed app.py:L1-631
Analyzed tabs_coherence.py:L1-177
Analyzed stage_editor.py:L1-318
Analyzed session.py:L1-250
Analyzed session.py:L870-1120
Analyzed session.py:L2900-3247
Analyzed session.py:L2680-2910
Analyzed suite_exports.py:L1-100
Analyzed suite_eval.py:L1-260
Analyzed suite_models.py:L310-620
Analyzed tabs_design.py:L395-560
Analyzed suite_routing.py:L170-260
Analyzed suite_codec.py:L150-350
Analyzed suite_compare.py:L1-200
Analyzed wizard.py:L1-130
Analyzed test_suite_ui_workflow.py:L1-130
Viewed suite_eval.py:1900-150
Analyzed suite_eval.py:L1850-2017
Analyzed suite_models.py:L1-315
Analyzed suite_models.py:L620-907
Analyzed tabs_optimize.py:L1-120
Analyzed tabs_signoff.py:L1-120
Analyzed tabs_audits.py:L1-120
Analyzed session.py:L250-450
Analyzed document.py:L155-260
Analyzed suite_eval.py:L1550-1760
Analyzed suite_eval.py:L1200-1550
Analyzed suite_eval.py:L850-1200
Analyzed suite_codec.py:L1-150
Analyzed suite_codec.py:L350-550

Here is a rigorous, end-to-end plan that resolves all 15 findings from [system_suite_ux_review.md](file:///home/miba/Projects/corede/docs/reviews/system_suite_ux_review.md) (`UX-01`–`UX-15`) and delivers the full project workflow rework from [coherent_receiver_project_workflow.md](file:///home/miba/Projects/corede/docs/reviews/coherent_receiver_project_workflow.md), while respecting [docs/SPEC.md](file:///home/miba/Projects/corede/docs/SPEC.md), [docs/corede_system_suite_spec.md](file:///home/miba/Projects/corede/docs/corede_system_suite_spec.md), and the strict layer/physics boundaries in [AGENTS.md](file:///home/miba/Projects/corede/AGENTS.md).

---

## 1. Architectural Strategy & Guiding Principles

Rather than patching the temporary `suite_overview.py` tab and then rewriting the UI a second time, the work is sequenced so every increment builds directly toward the target architecture:

1. **Fix trust and data-integrity defects first (Phase 1)** — eliminate split undo, unreadable saves, misleading 0 W power bounds, false continuity across gaps, unlabeled stale JSON exports, destructive coherence vector clobbering, and disruptive full-page rebuilds.
2. **Elevate `SystemSuite` to the unified 5-workspace project shell (`Brief` · `System` · `Receivers` · `Evaluate` · `Review`) while preserving standalone receiver mode (Phase 2)** — opening a `.corede.json` or preset remains first-class for bench work and reuse, while opening or creating a `SystemSuite` activates the project navigation bar and persistent `Suite › Case › Service › Route › Stage` context breadcrumb.
3. **Preserve strict layer purity and backward compatibility** — zero `nicegui` imports inside `src/corede/engine/` or `src/corede/render/`; zero changes to `tests/test_physics_benchmarks.py` or `tests/fixtures/`; all schema additions are optional with v1-compatible defaults so existing `.corede.json`, `.corede-suite.json`, `.suite-result.json`, `.suite-comparison.json`, and `.suite-replay.json` files remain loadable and v1 `DesignDocument.content_revision` digests stay bit-identical.
4. **No silent promotion of new governing physics** — Phases 1–4 expose and organize verified existing engine capabilities plus authoring/provenance records; any future governing physics methods (e.g., suite-level blocker headroom, cross-assembly phase) remain explicitly gated in Phase 5 behind independent verification and `/rf-physics-guard`.

---

## 2. Traceability Matrix (Findings & Workflow Pillars → Phases)

| Source Item | Summary | Target Phase | Primary Modules |
| :--- | :--- | :--- | :--- |
| **UX-03 (P1)** | Member/suite Undo split & drill-slot history leak | Phase 1 | `ui/session.py`, `ui/toolbar.py`, `ui/app.py` |
| **UX-09 (P1)** | Priority-tie stepper saves unreadable file | Phase 1 | `ui/session.py`, `engine/suite_routing.py`, `ui/suite_overview.py` |
| **UX-04 (P1)** | Power plot turns unknown bounds into `0 W`; unclosed `+30` margin | Phase 1 | `engine/suite_eval.py`, `render/suite_plots.py`, `ui/suite_overview.py` |
| **UX-07 (P1)** | Sampled plot draws through gaps, hides traces, mixes invalid points | Phase 1 | `render/suite_plots.py`, `ui/suite_overview.py` |
| **UX-10 (P1)** | Stale JSON download identical to current run | Phase 1 | `engine/suite_eval.py`, `engine/suite_exports.py`, `ui/session.py` |
| **UX-13 (P2)** | Ambiguous Save / Export / Close / overwrite scope | Phase 1 | `ui/toolbar.py`, `ui/app.py`, `ui/session.py` |
| **UX-15 (P2)** | Whole-view rebuilds, delayed stale badge, narrow-layout overflow | Phase 1 | `ui/app.py`, `ui/suite_overview.py`, `render/suite_diagram.py` |
| **Workflow §4 (bug)** | Coherence channel-count/scalar edits wipe IF/DSA/RF vectors | Phase 1 | `engine/document.py`, `ui/tabs_coherence.py`, `ui/session.py` |
| **Workflow §1 (bug)** | Diagnostic target promotion injects silent fallback limits | Phase 1 | `ui/session.py`, `ui/tabs_signoff.py` |
| **UX-01 (P0)** | No browser path to create a `SystemSuite` from receiver files | Phase 2 | `ui/suite_wizard.py`, `ui/suite_brief.py`, `ui/toolbar.py`, `ui/app.py` |
| **UX-02 (P1)** | Route editor cannot move crossover, edit modes/planes/handoffs | Phase 2 | `engine/suite_routing.py`, `ui/suite_system.py` |
| **UX-05 (P1)** | Cases, planes & standalone vs suite member conditions misread | Phase 2 | `ui/toolbar.py`, `ui/session.py`, `ui/app.py`, `ui/tabs_design.py` |
| **UX-06 (P1)** | Governing findings lack scope, evidence, diagnostic rows & links | Phase 2 | `engine/suite_eval.py`, `ui/suite_evaluate.py` |
| **UX-08 (P1)** | Evidence repair & power editing stop at scalar values | Phase 2 | `ui/suite_evidence.py`, `ui/session.py`, `engine/suite_codec.py` |
| **UX-11 (P2)** | Architecture diagram drops >4 spans, hides seams/endpoints/gaps | Phase 2 | `render/suite_diagram.py`, `render/suite_plots.py`, `ui/suite_system.py` |
| **Workflow §1–§2** | `Brief` & `System` workspaces (clauses, cases, budget, inventory, planes) | Phase 2 | `engine/suite_models.py`, `ui/suite_brief.py`, `ui/suite_system.py` |
| **Workflow §3** | In-suite receiver creation, typed block/bank editor, `None`=`Unknown`, Frequency Plan | Phase 3 | `ui/stage_editor.py`, `ui/tabs_design.py`, `ui/freq_plan_view.py`, `ui/wizard.py` |
| **Workflow §4** | Per-channel coherence table, LO/Cal tree editors, 4 coherence scopes | Phase 3 | `ui/tabs_coherence.py`, `ui/coherence_trees.py`, `ui/session.py` |
| **Workflow §5** | Part catalog/custom part, origin-preserving evidence & replacement preview | Phase 3 | `ui/evidence_dialog.py`, `engine/stage_evidence.py`, `ui/stage_editor.py` |
| **UX-12 (P2)** | Suite fork & common-brief comparison live outside browser | Phase 4 | `ui/suite_review.py`, `ui/session.py`, `ui/app.py` |
| **UX-14 (P2)** | Offline report omits provenance/window intervals; `.suite-result.json` rejected | Phase 4 | `engine/suite_eval.py`, `render/suite_report.py`, `ui/session.py`, `ui/suite_review.py` |
| **Workflow §6–§7** | Finding-driven diagnostics/adopt, Review package, read-only intake & strict replay | Phase 4 | `ui/suite_evaluate.py`, `ui/suite_review.py`, `render/suite_report.py` |
| **Worked Journey** | Full browser E2E acceptance, CLI parity & future governing physics gate | Phase 5 | `tests/test_suite_ui_workflow.py`, `tests/test_suite_e2e_journey.py` |

---

## 3. Detailed Phased Implementation Plan

### Phase 1 — Trustworthy Edit, Undo, Validation, Plotting & Export Lifecycle

**Goal:** Eliminate every defect that can corrupt an edit, strand a saved file, misrepresent an engineering bound/trace, or lose user state during reevaluation.

#### 1.1 Unified Suite/Member Undo & Scoped Drill History (`UX-03`)
- **Root causes in current code:**
  - [toolbar.py](file:///home/miba/Projects/corede/src/corede/ui/toolbar.py#L80-L95) binds Undo/Redo exclusively to `session.undo(active_slot)` / `session.redo(active_slot)`, which never touches the parent `OpenSuiteSlot`.
  - [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py#L908-L937) pushes to `slot.undo_stack` *and* calls `edit_suite_member_definition` (pushing a second stack on the suite), creating divergent histories.
  - [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py#L2997-L3030) reuses `drilled_member_slot_id` when switching from LB to HB without clearing `undo_stack`/`redo_stack`, causing Undo in HB to overwrite the slot with LB's document.
- **Exact changes:**
  1. In [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py):
     - In `update_doc`, when `slot.parent_suite_slot_id` and `slot.parent_definition_id` are set, commit strictly through `edit_suite_member_definition(...)` (single atomic suite history entry capturing definition + affected `InternalAttachment`/`UnresolvedAttachment` mutations) and do **not** push to `slot.undo_stack`.
     - Update `_sync_drilled_member_from_suite` so `undo_suite` / `redo_suite` also refreshes `m_slot.suite_drill_context`, clears `m_slot.selected_stage_id` if the stage vanished, and marks `m_slot` stale for re-evaluation.
     - In `drill_into_suite_member`, clear `m_slot.undo_stack` and `m_slot.redo_stack` whenever switching definitions, and recompute `suite_drill_context`.
     - Add `session.can_undo_context(active_workspace)` / `session.undo_context(active_workspace)` / `session.redo_context(active_workspace)` routing cleanly: if `active_workspace` is a suite workspace OR `active_slot.parent_suite_slot_id` is set → operate on `active_suite_slot`; otherwise → operate on standalone `active_slot`.
  2. In [toolbar.py](file:///home/miba/Projects/corede/src/corede/ui/toolbar.py) and [app.py](file:///home/miba/Projects/corede/src/corede/ui/app.py):
     - Wire Undo/Redo buttons (and enabled state) to `undo_context` / `redo_context`. After suite undo/redo, schedule both `_schedule_suite_eval` and (if a linked member is open) `_schedule_slot_eval`, and refresh chrome + active workspace + drawer.

#### 1.2 Draft-Safe Reopen & Validated Route Edits (`UX-09`)
- **Root causes in current code:**
  - [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py#L3124-L3134) calls `evaluate_suite(suite)` unconditionally inside `prepare_open_json_payload`; any priority tie raises `ValueError` and blocks opening the file.
  - [suite_overview.py](file:///home/miba/Projects/corede/src/corede/ui/suite_overview.py#L161-L183) commits priority immediately on every `ui.number` step without tie pre-validation.
- **Exact changes:**
  1. In [suite_routing.py](file:///home/miba/Projects/corede/src/corede/engine/suite_routing.py):
     - Add `RoutingValidationIssue` and `RoutingDiffPreview` models plus `preview_routing_edit(current_suite, candidate_suite, service_ids=None)` which computes before/after selected spans, seams, uncovered/unresolved spans, and catches winning-priority ties as structured `RoutingValidationIssue` entries (naming both allocations, priority, service, and exact Hz coordinate/interval) instead of throwing raw exceptions.
  2. In [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py):
     - In `prepare_open_json_payload` for `format == "corede.suite"`, after `load_system_suite(raw_text)` validates JSON & structural schema, wrap `evaluate_suite(suite)` in `try/except`: on evaluation error, still return `kind="suite"` with `record=None` and `eval_error=str(exc)`.
     - In `commit_prepared_open`, install `last_error=prepared.get("eval_error")` and `result_stale=True` when `record is None`, opening the suite directly into an editable repairable state with an actionable banner. (Structurally malformed JSON, duplicate keys, nonfinite floats, or dangling live IDs still raise at `load_system_suite`.)
     - Add `session.validate_suite_draft(suite)` helper returning structured pre-save / pre-commit routing warnings & errors.
  3. In UI route editor (Phase 1 interim hardening in [suite_overview.py](file:///home/miba/Projects/corede/src/corede/ui/suite_overview.py), promoted to full editor in Phase 2):
     - Replace on-tick priority mutation with staged Apply + pre-commit tie check; keep editor expanded on validation/evaluation error and preserve Undo.
     - If a user attempts to save a draft with an active evaluation error (e.g., tie), show an explicit confirmation dialog warning that the draft has an unresolved routing/evaluation error and will reopen in repair mode.

#### 1.3 Faithful Power Bounds & Margin Representation (`UX-04`)
- **Root causes in current code:**
  - [suite_plots.py](file:///home/miba/Projects/corede/src/corede/render/suite_plots.py#L101-L140) replaces `None` with `0.0` for lower/upper bounds, lacks nominal estimates, and keys categories only by `case_id:condition_id`.
  - [suite_eval.py](file:///home/miba/Projects/corede/src/corede/engine/suite_eval.py#L978-L989) populates `signed_margin = limit - eff_lo` even when `status == UNEVALUATED` and `upper_bound_w is None`.
- **Exact changes:**
  1. In [suite_eval.py](file:///home/miba/Projects/corede/src/corede/engine/suite_eval.py):
     - Extend `SuitePowerScopeSummary` with backward-compatible defaults: `missing_upper_owners: list[str] = Field(default_factory=list)`, `has_conflict: bool = False`, `value_kind: Literal["complete_upper_bound", "lower_bound_violation", "lower_subtotal_incomplete", "nominal_estimate", "interval_open", "conflict", "unavailable"] = "unavailable"`, and `owner_breakdown: list[dict[str, Any]] = Field(default_factory=list)` (each owner's ID, mode, membership, lower/upper/nominal W, entry refs).
     - On `SuiteComplianceRow` for `chassis_power`: set `signed_margin = None` whenever `status == ComplianceStatus.UNEVALUATED` (e.g., incomplete lower subtotal or conflicting bounds — never imply positive headroom when upper bound is unknown!), while storing `details["value_kind"]`, `details["lower_bound_w"]`, `details["upper_bound_w"]`, `details["nominal_estimate_w"]`, `details["missing_upper_owners"]`, `details["unresolved_owners"]`, `details["has_conflict"]`. Keep `signed_margin` populated for `PASS`, `FAIL`, and `PROVISIONAL_ESTIMATED` (labeled provisional). Verify all existing power tests in `tests/test_suite_adapter_and_eval.py` against this contract.
  2. In [suite_plots.py](file:///home/miba/Projects/corede/src/corede/render/suite_plots.py):
     - In `plot_suite_chassis_power`: pass `None` (never `0.0`) when `lower_bound_w`, `upper_bound_w`, or `nominal_estimate_w` is `None`. Distinctly annotate explicit `0.0 W` (zero-draw declaration) vs `Unknown` (annotated callout / marker on the category stating `"Upper bound unknown — missing: <owners>"` or `"Conflicting bounds"`).
     - Add a **Nominal Estimate (W)** marker/bar series.
     - Disambiguate x-axis labels with `requirement_id` when multiple power requirements share `(case_id, condition_id)` (`f"{p.requirement_id} · {p.case_id}:{p.condition_id}"` or show requirement ID in subtitle/label).
     - Encode bound semantics cleanly in hover templates (`Lower Subtotal (Incomplete)` vs `Complete Upper Bound` vs `Interval [lo, hi]` vs `Nominal Estimate` vs `CONFLICT`).

#### 1.4 Discontinuous, Honest Sampled-Performance Plotting (`UX-07`)
- **Root causes in current code:**
  - [suite_plots.py](file:///home/miba/Projects/corede/src/corede/render/suite_plots.py#L24-L88) connects consecutive admissible samples on the same route even when an uncovered/unresolved routing span sits between them, mixes `status == "invalid"` into the admissible line, duplicates legend names across multiple requirements, and draws blank default axes when all points are open.
- **Exact changes:**
  1. In [suite_plots.py](file:///home/miba/Projects/corede/src/corede/render/suite_plots.py):
     - Extend `plot_suite_sampled_metric` signature with backward-compatible keyword args: `requirement_id: str | None = None`, `include_unmapped_native: bool = False`, `show_limits: bool = True`.
     - Consult `record.routing_by_service.get(service_id)`: before connecting `pt_prev` and `pt_cur`, check whether ANY `uncovered_spans` or `unresolved_spans` interval/point (or gap between disjoint intervals in `normalized_union_hz`) falls strictly between `pt_prev.freq_hz` and `pt_cur.freq_hz`. If so, insert `(None, None)` to break the line even if `(instance_id, interface_id)` is identical!
     - **Separate invalid points**: admissible finite mapped points go into the continuous-segment trace; `status == "invalid"` points go into a dedicated markers-only trace (`symbol="x"`, red, `mode="markers"`, never line-connected to admissible points).
     - **Optional native-plane unmapped diagnostic overlay**: when `include_unmapped_native=True`, render points with `not pt.plane_mapped and pt.value is not None` as open dashed/hollow markers labeled `"Native plane (unmapped — non-governing)"`.
     - **Unique legend labels & limit lines**: when multiple requirements exist for `(service_id, metric)`, prefix trace names with the requirement label/ID and draw distinct labeled limit lines matched to each requirement.
     - **Explicit empty/open annotation**: if no admissible points exist, render a clear centered Plotly annotation summarizing why (counts of extrapolated, unverified-source, unmapped-plane, uncovered, or invalid points) instead of blank axes.
     - **Seam markers**: filter `seam_summaries` by `service_id`, `metric`, optional `requirement_id`, and optional `temp_c`; only emit `Seam (From)` / `Seam (To)` traces when non-empty, with hover showing exact route IDs, signed step `to - from`, and temperature corner.

#### 1.5 Explicit Stale Export Context for Both JSON & HTML (`UX-10`)
- **Exact changes:**
  1. In [suite_eval.py](file:///home/miba/Projects/corede/src/corede/engine/suite_eval.py):
     - Add `SuiteExportContext(BaseModel)` (`extra="forbid"`): `export_state: Literal["fresh", "stale_edited", "stale_eval_pending", "stale_eval_failed"]`, `is_stale: bool`, `stale_reason: str | None = None`, `current_authoring_checkpoint: str | None = None`, `last_eval_error: str | None = None`.
     - Add optional `export_context: SuiteExportContext | None = None` to `SuiteEvaluationRecord` (defaults to `None`, excluded from `suite_run_id` and from `suite_compare.py` strict replay comparison so CLI/replay determinism is 100% preserved).
  2. In [suite_exports.py](file:///home/miba/Projects/corede/src/corede/engine/suite_exports.py):
     - Update `export_suite_result_json(record, path=None, *, export_context=None)` so callers can attach `export_context` without mutating the canonical cached record.
  3. In [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py):
     - Add `session.describe_suite_export_context(slot_id) -> SuiteExportContext` and `session.build_suite_result_json(slot_id) -> tuple[str, str]` (mirroring `build_suite_report_html`), automatically distinguishing `fresh`, `stale_eval_pending`, `stale_eval_failed`, and `stale_edited`, and adding `_stale` to the download filename when stale.
     - Update `build_suite_report_html` to use the exact same `SuiteExportContext` text so JSON and HTML stale banners/metadata always agree.
  4. In UI: visually mark export actions as `"Export Stale Run JSON"` / `"Export Stale Run HTML"` (orange outline + tooltip explaining why it's stale) whenever `is_stale` is true.

#### 1.6 Explicit Document Action Scope & Safe Workspace Persistence (`UX-13`)
- **Exact changes:**
  1. In [toolbar.py](file:///home/miba/Projects/corede/src/corede/ui/toolbar.py) and [app.py](file:///home/miba/Projects/corede/src/corede/ui/app.py):
     - Make the primary Save button and `Ctrl+S` strictly context-explicit:
       - Whenever working in a SystemSuite OR inside a suite-drilled member (`active_slot.parent_suite_slot_id is not None`), `Ctrl+S` and the primary green button execute **Save SystemSuite** (showing suite filename & suite dirty state — never silently writing a loose standalone `.corede.json` copy!).
       - Provide **Export Member Copy (.corede.json)** explicitly inside the Receiver context menu / toolbar kebab, and **Export Reviewed Run (JSON / HTML)** inside the Evaluate/Review header (visually separated from authoring Save).
       - Add **Close Suite** (with dirty-discard confirmation), **Rename Suite**, **Save Suite As...**, and **overwrite confirmation** when saving an uploaded suite (`workspace_rel_path is None`) whose default filename collides with an existing file in `workspace_io`.
     - Clearly show destination path and independent dirty indicators for the open suite vs any standalone receiver slots.

#### 1.7 Immediate Stale/Pending Feedback, Incremental UI Updates & Responsive Layout (`UX-15`)
- **Exact changes:**
  1. In [app.py](file:///home/miba/Projects/corede/src/corede/ui/app.py):
     - In `_schedule_suite_eval`: **immediately** call `session.begin_suite_evaluation(suite_slot_id)` (which sets `result_stale = True`, stores the target checkpoint on `SuiteRunTicket`, and increments `active_run_token`) AND immediately refresh the compact status bar (`Evaluating rev <checkpoint[:8]>...` + `Stale` badge on retained run) *before* spawning the background task.
     - Add lightweight coalescing (e.g., 150 ms debounce for rapid typing/stepper inputs if any remain, plus latest-wins token checking on completion so superseded runs never flash or overwrite newer state).
  2. In [suite_overview.py](file:///home/miba/Projects/corede/src/corede/ui/suite_overview.py) (and carried into Phase 2 modular views):
     - Eliminate full-page `container.clear()` on routine evaluation completions: split into independent `@ui.refreshable` islands (status header, diagram, findings matrix, plots with in-place `update_figure`, persistent editor state object tracking expanded panels, selected case/service/requirement, and active filter).
     - Sort findings by engineering consequence (`INVALID` → `FAIL` → `UNEVALUATED_CONDITION_MISMATCH` → `UNEVALUATED` → `PROVISIONAL_*` → `PASS` → `NOT_APPLICABLE`) and place key findings above the fold at `1440 × 960`.
     - Make SVG containers responsive (`width="100%"` with `viewBox` + horizontal zoom/scroll fallback) and provide compact stacked/expandable row presentation at narrow viewports (`768 × 900`) while keeping full keyboard-accessible table access.

#### 1.8 Non-Destructive Coherence Vectors & Guarded Target Promotion (Workflow §1 & §4 Fixes)
- **Exact changes:**
  1. In [document.py](file:///home/miba/Projects/corede/src/corede/engine/document.py) (or helper imported by [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py)):
     - Add `resize_coherence_channels(coh: CoherenceSetup, new_n_channels: int, *, remove_indices: Sequence[int] | None = None) -> CoherenceSetup`: preserves every existing element of `per_channel_rf_delay_s`, `per_channel_if1_delay_s`, `per_channel_if2_delay_s`, `per_channel_clock_skew_ps`, and `per_channel_dsa_step_delta_db` (appending `0.0` on grow, removing chosen indices on shrink, never zeroing or wiping IF1/IF2/DSA vectors), and resizes `lo1_tree`, `lo2_tree`, `adc_clk_tree`, `cal_tree` consistently.
     - Update [tabs_coherence.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_coherence.py#L60-L119) to call `session.resize_coherence_channels(...)` instead of clobbering vectors.
  2. In [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py#L1034-L1068) and [tabs_signoff.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_signoff.py):
     - Update `promote_diagnostic_target` to accept explicit user-confirmed `limit`, `temp_scope_c`, and `rtbw_hz` parameters (keeping backward-compatible default behavior for Python callers if needed, while the browser UI opens a confirmation dialog pre-filled with proposed values so engineers explicitly review limits and scopes before promoting a diagnostic to governing).

**Phase 1 Exit Gate:** Browser & session tests verify edit → undo → return → reevaluate → save → reopen (including deleted tapped stage + two shared instances), priority-tie prevention + draft-safe reopen, faithful `None` vs `0 W` power bounds, gap-broken sampled traces with isolated invalid markers, stale JSON/HTML export metadata, immediate pending/stale status under delayed evaluation, and preserved coherence vectors across channel add/undo.

---

### Phase 2 — Unified Project Shell, First Complete Authoring Path, Brief, System & Evaluate Workspaces

**Goal:** Deliver the complete browser-only path from incoming specification + receiver files to an evaluated installed system (`UX-01`, `UX-02`, `UX-05`, `UX-06`, `UX-08`, `UX-11`, and Workflow `§1`, `§2`, `§5 (system)`, `§6 (core)`).

#### 2.1 Minimal Backward-Compatible Schema Extensions (`engine/suite_models.py`, `engine/suite_eval.py`)
Add strictly optional fields (defaulting to `None` / `[]`, ignored by `suite_run_id` when unset so all v1 fixtures and run IDs stay valid):
- On `SuiteBrief`:
  - `source_revision: str | None = None`
  - `source_documents: list[SourceDocumentRef] = Field(default_factory=list)` (`doc_id`, `label`, `ref`, `revision`, `note`)
  - `unmapped_clauses: list[BriefClauseDraft] = Field(default_factory=list)` (`clause_id`, `source_ref`, `raw_text`, `proposed_method`, `ambiguity_note`, `status: Literal["unmapped", "needs_confirmation", "deferred"]`) — allows importing/pasting messy spec rows and making progress while keeping ambiguous clauses visible!
  - `derived_allocations: list[DerivedAllocationRef] = Field(default_factory=list)` (`allocation_ref_id`, `parent_requirement_id`, `target_definition_id`, `target_metric`, `allocated_limit`, `unit`, `rationale`) — keeps customer requirement, engineering allocation, and evaluation input explicitly distinct.
- On `SuiteRequirement` variants:
  - `source_text: str | None = None` (preserves original spec wording alongside typed interpretation)
  - `verification_method_note: str | None = None`
- On `ReceiverDefinition`:
  - `stage_groups: list[StageGroupMeta] = Field(default_factory=list)` (`group_id`, `label`, `stage_ids`, `collapsed_default`) — navigational/review grouping with zero solver impact.
- On `SuiteEvaluationRecord`:
  - `observation_ledger: list[dict[str, Any]] = Field(default_factory=list)` (structured provenance, scope, freshness, and usage for every window observation, power entry, and joint acquisition declaration).
- On `SuiteComplianceRow.details`:
  - Populate structured actionable fields during `evaluate_suite`: `required_scope_summary`, `evaluated_scope_summary`, `inadmissible_pairs` (capped/summarized with exact `(freq_hz, temp_c, instance_id, interface_id, reason, stage_ids)`), `next_action`, `missing_owners`, `window_intervals_by_condition`.

#### 2.2 Unified Project Navigation Shell & Persistent Context (`UX-05`, `app.py`, `toolbar.py`)
- **Dual-mode top shell** in [app.py](file:///home/miba/Projects/corede/src/corede/ui/app.py) and [toolbar.py](file:///home/miba/Projects/corede/src/corede/ui/toolbar.py):
  - **Mode Switch / Entry Points in Header:** `New SystemSuite`, `New Receiver`, `Open File`, `Workspace Files`, `Presets`, plus context-scoped `Undo`/`Redo` and `Save SystemSuite` / `Save Design`.
  - **When a `SystemSuite` project is active:** Render the 5 primary project tabs:
    1. **Brief** (`suite_brief`)
    2. **System** (`suite_system`)
    3. **Receivers** (`suite_receivers` — hosts the embedded receiver workbench sub-tabs: `Design & Ladder`, `Frequency Plan`, `Coherence & Array`, `RF Integrity Audits`, `Optimize`, `Sign-Off`)
    4. **Evaluate** (`suite_evaluate`)
    5. **Review** (`suite_review`)
  - **Persistent Context Bar** directly below the project tabs:
    - Shows `Suite [selector / active candidate] › Case [selector with label & role] › Service [selector] › Route / Instance › Stage`.
    - Hides the standalone global **Operating Scenario & Corners** bar on `Brief`, `System`, `Evaluate`, and `Review` (fixing `UX-05`'s unrelated 1750 MHz bar!).
    - Inside `Receivers`, shows a two-part context header:
      - **Suite Evaluation Context (read-only)**: active Case, Service, Instance(s) sharing this definition, Required Plane vs Installed Native Plane + explicit `DIRECT MATCH` / `UNMAPPED` status badge, resolved RBW/RTBW/SNR/linearity/corners/source/noise/RF state, and Suite Run ID.
      - **Member Saved Standalone Scenario (editable)**: clearly labeled collapsible bar for bench/local editing, plus a one-click **"Probe at Suite Conditions"** toggle (non-destructive display/diagnostic probe without silently clobbering saved standalone scenario defaults!).
  - **When working standalone (no active suite, or user activates a standalone `.corede.json` slot):** Retain the existing 5 receiver workspaces (`Design & Ladder`, `Optimize & Compare`, `RF Integrity Audits`, `Coherence & Array`, `Sign-Off & Export`) plus an action **"Assemble into New SystemSuite..."** to promote standalone files straight into a project.

#### 2.3 `New SystemSuite` Entry Point & Resumable Draft Creation (`UX-01`)
- Create [src/corede/ui/suite_wizard.py](file:///home/miba/Projects/corede/src/corede/ui/suite_wizard.py):
  - Reachable from the top header (**New SystemSuite**), the empty project state, and the standalone design menu (**Promote to SystemSuite**).
  - Resumable guided setup (any step can save directly as an editable incomplete draft with explicit open obligations):
    1. **Project & Brief**: Name, engineering question, source revision, first required RF plane(s) & optional chassis boundary.
    2. **First Case & Service**: Case label/role, `separate_dwells` vs `simultaneous_independent`, temperature corners, named steady dwell(s), service tuning intervals, occupied window + edge guard + criterion, RBW/RTBW/SNR/source-noise basis, and initial governing requirements (including external obligations).
    3. **Installed Receivers & Shared Resources**: Import existing `.corede.json` from Workspace Files or upload (using `import_design_into_suite` with containment & unresolved-asset capture), copy an already-open design slot, pick a preset, or create an estimated starter / empty receiver. Create `ReceiverInstance`s, shared resources, and chassis membership.
    4. **Physical Interfaces, Planes & Initial Routes**: Declare RF interfaces, confirm physical plane correspondence (`direct_plane_correspondence` — explicit engineer confirmation required, never silently assumed!), initial `OperatingConfiguration` (active/standby/off + interface availability), `CaseAssignment`, primary `Allocation`s, and static `Handoff`s.
    5. **Create & Evaluate**: Opens immediately into the project shell and runs the first evaluation (even if evidence/routes are incomplete, surfacing open obligations cleanly).

#### 2.4 `Brief` Workspace (`src/corede/ui/suite_brief.py` — Workflow §1)
- Project metadata editor (name, engineering question, source revision, source document references).
- **Incoming Specification & Clause Intake**:
  - Manual requirement authoring form (all 4 `SuiteRequirement` types: `sampled_target`, `static_handoff`, `chassis_power`, `external_obligation`).
  - Paste / CSV / TSV table importer with column mapping preview, unit/scope normalization, and ambiguity flagging (`unmapped_clauses` survive visibly until confirmed or converted to typed requirements).
  - Displays original `source_text` + `source_ref` beside typed interpretation, comparator, unit, scope, plane, evidence policy (`default` / `measured_only` / `admit_estimated`), and role (`governing` / `diagnostic`).
- **Cases, Conditions & Services Editor**:
  - Grouped editor for `OperatingCase` (required/exploratory, separate dwells vs simultaneous independent, exact temperature corners, named `OperatingCondition`s distinguishing `steady_dwell` vs `bounded_envelope`).
  - `Service` editor clearly separating tuning range, occupied window + edge guard + acceptance criterion, solver RTBW, detection RBW, reference SNR, linearity mode, sample grid, and `SourceNoiseBasis` (source reflection, antenna noise, stimulus mode).
  - Case cloning/reuse with visible overrides.
- **Derived Allocations Panel**: Link receiver-level NF/gain/feeder budgets back to parent suite requirements without mutating the source requirement.
- **Brief Revision Diff**: Compare current brief against any frozen brief from a saved comparison/fork before intentionally rerunning candidates.

#### 2.5 `System` Workspace (`src/corede/ui/suite_system.py` — `UX-02`, `UX-11`, Workflow §2)
- **Top-Down System Budget Card**: Per-service or candidate-band budget invoking `compute_budget` and `suggest_architectures` (showing allowable NF/loss, feasible ADC gain window, Nyquist warnings, and infeasibility reasons before detailing parts).
- **Installed Inventory & Physical Planes**:
  - Editable tables/cards for `ReceiverDefinition`s (with affected-instance badges, Clone-and-Reassign, and Open in Receivers), `ReceiverInstance`s (native plane, chassis membership), `SharedResource`s (clock/LO/cal/switch/power roles + chassis membership), and `SystemInterface`s (source endpoint, target instance / internal attachment, driver resource, exposed planes, explicit `direct_plane_correspondence` editor with intervening-element status: modeled / separately evidenced / unresolved).
  - Simple **Chassis Owner Ledger** showing active, standby, off, excluded, and unresolved membership independently of RF routing.
- **Coordinated Configuration, Assignment, Route & Handoff Editor (`UX-02`)**:
  - Select Case → edit its `CaseAssignment` and linked `OperatingConfiguration` (per-instance electrical mode, per-resource mode, per-interface availability, per-instance RF state) alongside the service's `Allocation`s (intervals in MHz/Hz, primary vs diagnostic role, integer priority, instance/interface) and `Handoff`s.
  - **Joint Crossover Move Action**: Guided modal/inline transaction that adjusts adjacent allocations' endpoints/priorities AND updates/creates/moves the associated `Handoff` atomically in a single undoable transaction.
  - **Live Pre-Commit Preview**: Uses `preview_routing_edit(...)` to display old vs new ownership, exact endpoint ownership (`[` vs `(`), priority ties (blocking commit with exact Hz & allocation IDs), new/closed gaps, missing assignments, and routes made unavailable by mode or interface availability.
- **3-Layer Frequency-Aligned Coverage View & Accessible Interval Table (`UX-11`)**:
  - Upgraded [suite_diagram.py](file:///home/miba/Projects/corede/src/corede/render/suite_diagram.py): removes the 4-span cap (multi-row wrapping or overflow count + proportional frequency axis), renders exact `[`/`(` endpoint ownership, displays uncovered gaps, unresolved spans, and physical seams independently (never `elif`), and scales responsively.
  - Interactive 3-layer frequency-aligned Plotly/SVG track + keyboard-accessible interval table aligning (1) **Allocated Centers**, (2) **Demonstrated Instantaneous Window Support** (per condition), and (3) **Sampled Performance Scope**. Clicking any span/gap/seam navigates directly to the relevant allocation, interface, mode, or handoff editor.

#### 2.6 `Evaluate` Workspace & System Evidence Repair (`src/corede/ui/suite_evaluate.py` & `suite_evidence.py` — `UX-06`, `UX-08`)
- **Three-Dimension Status Header**: Separately displays (1) **Calculation State** (`Evaluated` / `Evaluating rev ...` / `Stale` / `Error`), (2) **Engineering Verdict** (`PASS` / `FAIL` / `INVALID` / `OPEN OBLIGATIONS` / `PROVISIONAL`) with pill counts (`N failed · M open · K provisional · P passed`), and (3) **Run & Draft Identity** (`suite_run_id`, `authoring_checkpoint`, selected case scope).
- **Case-Aware Requirements Matrix (`UX-06`)**:
  - Filter by Case (default selected case + "All Required Cases" toggle), Role (`Governing` / `Diagnostic` / `Exploratory` — exposing the diagnostic field MDS row!), and Status.
  - Authored requirement label (`scope_label`) and human-readable scope first, followed by Case, Service/Boundary, Config/Corner/Condition, Owner/Route, Plane, Status, Value (with bound kind), Limit, Signed Margin, Limiting Coordinate, Qualification, and Evidence Refs.
  - **Finding Details Drawer/Panel**: Clicking any row opens required vs evaluated scope, exact inadmissible `(freq, corner, route, stage, reason)` list, verdict basis, plain-language next action, and one-click deep-links (`Open Stage in Receivers`, `Inspect Plane Mapping`, `Edit Route/Handoff`, `Repair Power/Window Evidence`, `Run Focused Diagnostic`).
- **Interactive Evaluation Plots**:
  - Sampled Performance panel with Case / Service / Requirement / Metric / Corner selectors and `"Show unmapped native-plane samples"` toggle (backed by Phase 1's hardened `plot_suite_sampled_metric`).
  - Chassis Power Bounds panel + Owner Breakdown table (backed by Phase 1's hardened `plot_suite_chassis_power`).
- **System Evidence & Repair Panel (`UX-08`, `src/corede/ui/suite_evidence.py`)**:
  - **Chassis Power Entries Editor**: Full CRUD for `whole_boundary` and `owner` entries supporting all `bound_kind` values (`upper`, `lower`, `interval`, `nominal`, `exact`), `uncertainty_plus_minus_w`, `uncertainty_admissible_as_bound`, `is_zero_draw_declaration`, `applies_to_envelope`, `config_id`, `condition_ids`, `origin`, `source_ref`, freshness indicator (`Fresh` vs `Stale — basis changed`), and explicit **Revalidate** action (previewing which checks reopen/close).
  - **Window Observations Editor**: Full CRUD for `WindowObservation` (`verified_centers`, `usable_rf_intervals`, `explicit_exclusion`, `exhaustive_support_bound`, intervals/centers, criterion, `observed_window_hz`, `covers_full_path`, provenance, revalidation).
  - **Joint Acquisition Declarations Editor**: Full CRUD for simultaneous-case `JointAcquisitionDeclaration`s (`supported`/`conflict`, path pairs, shared resources, conditions, provenance, revalidation).
  - **Unresolved Assets & Broken Attachments Queue**: Lists every `suite.unresolved_assets` item (direct upload/attach calling `attach_asset_to_suite_definition` with declared `evidence_origin` + `source`) and every `iface.unresolved_attachment` (picker to rebind to a valid stage/port in the current definition).

**Phase 2 Exit Gate:** Starting from a blank browser session with only the two Aegis `.corede.json` files (and no Python scripting), an engineer can create the 2–8 GHz two-receiver suite, configure both cases/services/planes/chassis boundary, evaluate it, move the 6 GHz crossover to 6.2 GHz (with live tie/gap preview), inspect the diagnostic field row, drill into HB with visible plane/condition context, add a `20.0 ± 0.3 W` power bound, repair a broken attachment, save, and reopen cleanly.

---

### Phase 3 — In-Suite Receiver Construction, Frequency Plan, Coherence & Block Evidence

**Goal:** Enable building and refining complete Direct-RF and translating receiver chains directly inside the browser project without dropping to Python (`Workflow §3`, `§4`, `§5`).

#### 3.1 In-Suite Receiver Creation & Complete Block Authoring (`stage_editor.py`, `tabs_design.py`, `wizard.py`)
- **Create Receiver Inside Suite**: In the `Receivers` workspace (and `System` inventory), allow adding a new `ReceiverDefinition` via:
  1. **Empty chain** (Antenna + ADC optional, blank stage list ready for manual construction)
  2. **Estimated starter** (reuses `suggest_architectures` pre-seeded from the selected Suite Service's band/RTBW/RBW/SNR, showing budget & Nyquist preview before adopting)
  3. **Bundled preset** or **Import `.corede.json` / Copy open design**.
- **Upgraded Stage Picker & Part Catalog (`src/corede/ui/stage_editor.py`)**:
  - Expand `STAGE_KIND_OPTIONS` to include all supported chain components: `LNA`, `Filter`, `Mixer`, `DSA`, `Balun`, `Limiter`, `Switch`, `TransmissionLine` (Cable), `SwitchedBank`, `SurgeArrestor`, `BiasTee`, plus Antenna/ADC endpoint editors.
  - Add a **Searchable Part Catalog** tab backed by packaged COTS YAML (`src/corede/parts/cots/` via `corede.engine.parts`) plus **Project-Local Custom Part** creation (capturing datasheet ratings + optional `.s2p`/CSV + explicit `evidence_origin`), showing electrical/model implications before insertion.
  - **Opaque / Unsupported Assembly Placeholder**: Allow inserting a clearly marked estimated/placeholder block (e.g., loss/gain estimate with `data_origin="estimated"`, explicit purpose/planes note, and automatic open-obligation tracking for unmodeled dependencies).
  - **Section Grouping**: Allow grouping contiguous stages into named collapsible sections (e.g., `Front End`, `IF Strip`, `ADC Driver`) stored in `ReceiverDefinition.stage_groups`, preserving flat solver topology, stage IDs, and individual evidence, with **"Duplicate Section as Copy"** (allocating fresh stage IDs).
- **Dedicated `SwitchedBank` Editor**:
  - Extend [tabs_design.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_design.py#L441-L489) to support adding/removing/reordering branches, editing branch ID/name/band/priority, adding/editing/deleting sub-stages inside each branch, editing switch loss / isolation floor / `c_junc_f`, and displaying which branch is active for the selected tune & image scope.
- **Typed Grouped Stage Inspector & Explicit `Unknown` State (`tabs_design.py`)**:
  - Fix [tabs_design.py](file:///home/miba/Projects/corede/src/corede/ui/tabs_design.py#L502-L506) (which currently skips any scalar field whose value is `None`, hiding missing ratings like `iip3_dbm`, `p1db_dbm`, `p_max_cw_dbm`, `dc_power_w`!).
  - Group fields into collapsible sections: **Identity & Ports**, **Frequency & Transfer**, **Noise & Linearity**, **Operating States & Ratings**, **Power**, and **Evidence**.
  - Mark which fields the active evaluation method consumes; render unset applicable fields with an explicit `Unknown` badge + **"Set value with provenance..."** control; distinguish `0`, `Unknown`, `Inherited`, `Estimated`, and `Measured`.
  - Support staged multi-field Apply with unit-aware validation (no partial intermediate failures on blur).

#### 3.2 Coordinated Frequency Plan View for Translating Receivers (`src/corede/ui/freq_plan_view.py`)
- Add a dedicated **Frequency Plan** sub-view inside `Receivers` (and linked from `Design & Ladder` when active mixers > 0):
  - Displays required RF centers + occupied window edges (from active suite service or standalone scenario), mixer `fixed_lo` vs `tuned_if` behavior, computed local RF / IF1 / IF2 / LO1 / LO2 / image frequencies, and ADC Nyquist zones & usable analog bandwidth.
  - **Display Probe Slider** kept strictly separate from saved LO/IF plan inputs.
  - Highlights out-of-range IF, Nyquist boundary collisions, image-band crossings, or unsupported bank/mixer frequency coverage, with click-through to the responsible `Mixer`, `SwitchedBank`, or `ADC`.
  - Integrates an interactive **IF-Plan Trade** panel calling the existing `sweep_if_plan` solver ([spurs.py](file:///home/miba/Projects/corede/src/corede/engine/spurs.py#L621)) with preview → adopt.
  - Displays configured gain / blocker `AGCState` effects per stage alongside which requirements consume each state.

#### 3.3 Dedicated Coherence & Distribution View (`tabs_coherence.py`, `src/corede/ui/coherence_trees.py`)
- Clearly separate and label all four coherence scopes in the UI:
  1. **Common-Path Channel Coherence (within one receiver assembly)**: Replace scalar-rebuilding inputs with an editable **Per-Channel Table** (Channel ID, Reference Channel indicator, signed RF delay [ns/ps], IF1 delay, IF2 delay, Clock skew [ps], DSA step delta [dB], provenance). Add/remove channels preserves all existing rows with a removal preview of affected branches/couplings; keep an explicit **"2-Channel Quick Mode"** toggle for the common 2-channel case. Clearly annotate which mechanism terms use `f_ADC_in` vs `RTBW/2`.
  2. **Distribution & Calibration Trees (`LOTree` / `CalTree`)**: Add structured browser editors for `lo1_tree`, `lo2_tree`, `adc_clk_tree`, and `cal_tree` (source LO/clock, splitter ways/loss, per-channel branch stages & path delays, coupler directivity/isolation), backed directly by existing `document.py` / `models.py` schemas, showing branch connectivity, drive margin, delay, and uncalibrated vs calibrated vs antenna/heading terms.
  3. **Simultaneous Independent Acquisition (suite-scoped)**: When drilled from a simultaneous suite case, surface a read-only summary card linking back to `System`/`Evaluate` showing tuner assignment & joint acquisition status and explicitly distinguishing `CoherenceSetup.n_channels` (coherent channels inside this assembly) from independently tunable receiver instances.
  4. **Cross-Receiver / Handoff Phase Obligations (suite-scoped)**: Surface any linked `external_obligation` or `static_handoff` requirements clearly labeled as external/open until an applicable checked method and evidence exist.

#### 3.4 Progressive Block Evidence & Explicit Replacement Flows (`evidence_dialog.py`, `stage_evidence.py`)
- Upgrade [evidence_dialog.py](file:///home/miba/Projects/corede/src/corede/ui/evidence_dialog.py):
  - Capture explicit `evidence_origin` (`measured`, `modeled`, `synthetic`, `engineering_judgment`, `unknown`), source reference, temperature/supply/impedance conditions, and uncertainty at intake for `.s2p`, `.s1p`, and bench NF CSV uploads (preserving `evidence_origin` through `apply_bench_nf_update` and `EvidenceBinding`).
  - For IF-domain blocks in translating chains, show **both local IF frequency coverage and its mapped RF center coverage** against the active service/scenario.
  - Clarify parameter-specific qualification (e.g., S2P gain coverage does not qualify noise or IIP3).
  - **Explicit Same-Part Refinement vs Different-Part Replacement**: Before applying a replacement in a suite member, preview all affected `ReceiverDefinition`s, `ReceiverInstance`s, and `SuiteRequirement`s/observations that will become stale (`basis_revision` impact). Retain superseded evidence summary as historical context and require explicit revalidation of reopened suite observations.

**Phase 3 Exit Gate:** Build a translating superheterodyne receiver (switched preselector bank + mixer + IF filter + ADC) inside a suite from the browser; leave an applicable IIP3 field `Unknown`, then populate it with provenance; inspect the computed RF/IF/LO/image frequency plan; enter nonuniform signed multi-channel coherence values, add a channel, undo it, and confirm all RF/IF/skew/DSA rows and suite state agree.

---

### Phase 4 — Traceable Diagnostics, Suite Trade Comparison, Offline Report & Read-Only Intake/Replay

**Goal:** Close the investigate → preview → adopt → compare → decide → export → reopen/replay loop completely in the browser (`UX-12`, `UX-14`, Workflow `§6` & `§7`).

#### 4.1 Finding-Driven Diagnostics & Scoped Edit Previews (`suite_evaluate.py`, `tabs_design.py`, `tabs_optimize.py`)
- Clicking a limiting/failing row in `Evaluate` carries `(case_id, service_id, instance_id, freq_hz, temp_c, stage_id)` into `Receivers`:
  - Opens the level ladder sliced to that exact frequency and corner (or closest evaluated sample, clearly labeled), highlights the limiting stage, and keeps selection synchronized between plot point, stage table row, and stage inspector.
  - Exposes one-click diagnostic actions directly from a finding: **Run 1D/2D Sweep**, **Run Gain Leveler**, **Run IF-Plan Trade**, **Open RF Integrity Audit** (Spurs / AGC / LPI / Co-Site / PLL).
  - In preview cards (gain leveler, sweep adoption, IF-plan adoption), explicitly show analytical scope assumptions, what improves/regresses locally, and which suite obligations/observations will need reevaluation/revalidation upon adoption. Adoption commits as one suite undo transaction and triggers full suite reevaluation.

#### 4.2 `Review` Workspace — Suite Fork, Common-Brief Comparison & Decision Capture (`UX-12`, `src/corede/ui/suite_review.py`)
- **Fork SystemSuite** action (from header menu, `System`, or `Review`): invokes `fork_system_suite(suite, new_name=...)`, opens as a new `OpenSuiteSlot` with preserved `lineage_id` and inherited brief/object IDs.
- **Common-Brief Comparison Panel**:
  - Select Candidate A & Candidate B (from open `OpenSuiteSlot`s or workspace `.corede-suite.json` files) and choose frozen brief source (`Brief from A` or `Brief from B`, with a brief-diff preview if A and B briefs diverged).
  - Run `compare_suites(suite_a, suite_b, brief_from=...)` off-loop via `run.io_bound`.
  - Display:
    1. **Frozen Brief & Run Identities** (`frozen_brief_id`, `run_id_a`, `run_id_b`, candidate verdicts).
    2. **Aligned Governing Matrix**: side-by-side status, value, limit, margin, coverage/gap diffs, and per-candidate seam comparisons under shared parent requirement IDs (verifying that an omitted band in B still fails against A's frozen brief!).
    3. **Sampled Comparison**: independent limiting extrema (with coordinates, corners, qualifications) + paired `B - A` deltas over common exact coordinates + extra cross-evaluated decisive points + explicit missing-pair reasons.
    4. **Decision / Deferral Capture**: Form to commit an immutable `SuiteDecisionNote` (`select_a`, `select_b`, `defer`, mandatory rationale, decisive requirement, coverage limitations) against the two captured runs, plus open verification actions. Later edits to either candidate leave the captured comparison intact and display a "Changes since captured decision" diff.
  - **Exports**: `Export Comparison (.suite-comparison.json)`, `Export Strict Replay Bundle (.suite-replay.json)` (via `create_suite_replay_bundle`), and `Export Offline Review HTML`.

#### 4.3 Complete Evidence Chains in Offline HTML/JSON & Read-Only Artifact Intake (`UX-14`)
- **Enriched `SuiteEvaluationRecord` & Offline HTML Report (`suite_eval.py`, `suite_report.py`)**:
  - Populate `observation_ledger` in `evaluate_suite` for every window observation, power entry, and joint acquisition declaration: `id`, `kind`, `origin`, `source_ref`, `scope` (case/config/conditions/plane/owner/intervals), `freshness` (`fresh` vs `stale` with basis comparison), `used_by_rows`, and `rejection_reason` if excluded.
  - Expand [suite_report.py](file:///home/miba/Projects/corede/src/corede/render/suite_report.py) to include:
    1. Upgraded responsive SVG diagram (no 4-span cap, exact endpoints, gaps + unresolved + seams).
    2. **Exact Coverage & Endpoint Ownership Table** per service.
    3. **Per-Condition Window Support Intervals** (supported, excluded, pending intervals/points from `row.details`).
    4. **Chassis Power Owner Breakdown & Partial Bounds** (expected/unresolved owners, electrical modes, per-owner bounds, conflicts).
    5. **Evidence & Observation Provenance Ledger** (origin, source citations, effective scope, freshness, admission/usage).
    6. Recorded decision/deferral context when rendered from a comparison or review package.
- **Read-Only Artifact Intake & Strict Replay in Browser (`session.py`, `app.py`, `suite_review.py`)**:
  - Update `prepare_open_json_payload` and `commit_prepared_open` in [session.py](file:///home/miba/Projects/corede/src/corede/ui/session.py#L3113-L3247) to dispatch:
    - `format == "corede.suite_result"` (`.suite-result.json`) → loads via `load_suite_result_json` into a clearly badged **Read-Only Suite Result** viewer inside `Review` (with full findings, plots, provenance ledger, stale-export banner if `export_context.is_stale`, and **Regenerate Offline HTML** button).
    - `format == "corede.suite_comparison"` (`.suite-comparison.json`) → loads via `load_suite_comparison_json` into the read-only Comparison viewer in `Review`.
    - `format == "corede.suite_replay"` (`.suite-replay.json`) → loads via `load_suite_replay_json` into `Review` with an explicit **"Run Strict Replay"** button calling `replay_suite_bundle` off-loop and displaying reconciliation status, solver revision comparison, recorded decision, and any discrepancies.
  - Improve error messages for truly unrecognized files so users know exactly which formats are supported in browser vs CLI.

**Phase 4 Exit Gate:** Complete the full A/B trade (baseline vs 6.2 GHz gap/unmapped fork) strictly from the browser: fork → edit → compare on frozen brief A → verify B fails omitted band → record deferral → export `.suite-result.json`, `.suite-comparison.json`, `.suite-replay.json`, and offline HTML → reopen all three read-only artifacts in a fresh session → regenerate identical HTML → run Strict Replay with zero discrepancies.

---

### Phase 5 — Worked Acceptance Journey, E2E Verification & Governing Physics Boundary

**Goal:** Prove end-to-end reliability across the complete worked acceptance journey from [coherent_receiver_project_workflow.md](file:///home/miba/Projects/corede/docs/reviews/coherent_receiver_project_workflow.md#L125-L140), verify browser-vs-CLI canonical parity, and lock the governance boundary for future physics methods.

1. **Automated Worked-Journey E2E Suite (`tests/test_suite_e2e_journey.py`)**:
   - Exercises all 7 worked-journey tasks on a deterministic fixture (2–8 GHz two-receiver system with a browser-built translating candidate containing a switched preselector, typed mixer, IF/ADC path, nonuniform 2+ channel coherence offsets, and a separate simultaneous independent-tuning case):
     1. Register brief with ambiguous clause + duplicate-metric distinct-scope limits.
     2. Partition with 6 GHz seam, test equal-priority overlap recovery, narrow sub-grid gap, and unmapped external feeder (native samples visible, upstream check open).
     3. Build/refine receiver with `Unknown` IIP3 → populated with provenance, bank state-dependent evidence, and part replacement preview.
     4. Nonuniform signed coherence vectors + add channel + undo + simultaneous control (tuner assignment PASS, joint acquisition UNEVALUATED).
     5. Evidence upgrade (wrong corner/impedance → valid evidence), missing chassis upper bound (never `0 W`), `20.0 ± 0.3 W` uncertainty bound before/after tightening limit.
     6. Trace failed row → diagnostic preview/adopt → fork & compare against frozen brief → verify static seam ≠ transition/phase continuity.
     7. Capture decision/exports, reopen in fresh session, regenerate offline HTML, run strict replay, test stage deletion + undo, superseded in-flight run cancellation, suite relocation, and simulated failed write (verifying prior file and checkpoint survive).
2. **Browser-vs-CLI Canonical Parity Test**:
   - Export `.corede-suite.json` authored through session/UI flows, run `uv run corede eval --suite ...` and `uv run corede replay ... --strict`, and assert byte/ID equality of `suite_run_id`, `authoring_checkpoint`, governing statuses, and coverage intervals between browser and CLI.
3. **Interactive Usability & Performance Benchmark**:
   - Measure open, first-result, drill-down, and edit-to-refresh latencies on the historical Aegis two-receiver suite; verify layout at `1440 × 960` and `768 × 900`, keyboard navigation, focus/scroll/zoom retention, and zero console/server errors.
4. **Scope Boundary for Future Governing Methods (Increment 5 from Workflow Doc)**:
   - Additional governing suite methods (e.g., suite-scoped blocker headroom, cross-assembly phase continuity, configuration transition switching, condition-envelope solvers) are **not** bundled into Phases 1–4. Each future governing method must follow a dedicated physics increment: explicit coverage/evidence contract → independent verification oracle → `/rf-physics-guard` sign-off → UI exposure.

---

## 4. Verification Commands & Mandatory Quality Gates

At the end of every phase, verify using `uv run`:

1. **Layer purity & unit/workflow suite:**
   - `uv run pytest tests/test_suite_codec_and_identity.py tests/test_suite_routing_and_window.py tests/test_suite_adapter_and_eval.py tests/test_suite_compare_replay_cli_report.py tests/test_suite_ui_workflow.py -v`
2. **Existing standalone workbench & regression parity:**
   - `uv run pytest tests/test_ui_smoke.py tests/test_ui_viz_regressions.py tests/test_workbench_workflows.py tests/test_m1_unified_workbench.py tests/test_m2_workbench_session.py tests/test_m3_evidence_attachment.py tests/test_m3_export_replay_and_e2e.py -v`
3. **Full test suite:**
   - `uv run pytest -v`
4. **Locked benchmark & fixture integrity:**
   - `sha256sum -c tests/fixture_hashes.sha256`
   - `git diff --stat tests/test_physics_benchmarks.py tests/fixtures/` (must be empty)
5. **Live browser walkthrough (Phase 1, 2, 4, 5 milestones):**
   - Launch `uv run corede ui --no-show --workspace-dir <tmp>` and verify live rendering, interactions, `1440 × 960` and `768 × 900` viewports, downloads, and reload/reopen round trips.

---

## 5. Key Decisions to Confirm Before Starting Execution

Before I begin implementing **Phase 1**, please confirm or adjust these three design choices:

1. **Default Landing State on Fresh Launch:** Currently `app.py` opens a default standalone preset (`sub6_baseline`) in `Design & Ladder`. Should we keep that default for standalone quick-start (with prominent **New SystemSuite** / **Open Project** actions in the header), or start on a clean **Project Hub / Welcome** view offering *New SystemSuite*, *Open Workspace File*, and *Standalone Receiver / Presets*?
2. **Stale Power Margin in `SuiteComplianceRow` (`UX-04`):** When `chassis_power` is `UNEVALUATED` due to a missing upper bound (only a lower subtotal exists, e.g., `20 W` vs `50 W` limit), I propose setting `SuiteComplianceRow.signed_margin = None` (so `+30` is never emitted as misleading headroom) while preserving `lower_bound_w = 20.0` in `SuitePowerScopeSummary` and `details`. Any existing test asserting `signed_margin` on an incomplete lower subtotal would be updated to assert `signed_margin is None`. Does that match your intended contract?
3. **Delivery Cadence:** Would you like me to execute **Phase 1 first** and pause for your verification/review before moving into the larger **Phase 2** project shell rework, or proceed straight through Phases 1 → 4 continuously with phase-gate tests?

---

Project owner answer: ">Default Landing State on Fresh Launch: Currently app.py opens a default standalone preset (sub6_baseline) in Design & Ladder. Should we keep that default for standalone quick-start (with prominent New SystemSuite / Open Project actions in the header), or start on a clean Project Hub / Welcome view offering New SystemSuite, Open Workspace File, and Standalone Receiver / Presets?

Clean project hub.

>Stale Power Margin in SuiteComplianceRow (UX-04): When chassis_power is UNEVALUATED due to a missing upper bound (only a lower subtotal exists, e.g., 20 W vs 50 W limit), I propose setting SuiteComplianceRow.signed_margin = None (so +30 is never emitted as misleading headroom) while preserving lower_bound_w = 20.0 in SuitePowerScopeSummary and details. Any existing test asserting signed_margin on an incomplete lower subtotal would be updated to assert signed_margin is None. Does that match your intended contract?

Yes, I agree.

>Delivery Cadence: Would you like me to execute Phase 1 first and pause for your verification/review before moving into the larger Phase 2 project shell rework, or proceed straight through Phases 1 → 4 continuously with phase-gate tests?

Start with Phase 1 then pause."