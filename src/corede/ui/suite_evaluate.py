"""SystemSuite Evaluate Workspace — Case-aware Findings Matrix, Finding Details, Plots & Evidence Repair (UX-06, UX-08).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.render``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import json
from typing import Any

from nicegui import ui

from corede.engine import ComplianceStatus, StaticHandoffRequirement, SuitePowerScopeSummary, reduce_suite_statuses
from corede.engine.suite_eval import chassis_power_next_action
from corede.render import (
    plot_empty_state,
    plot_suite_chassis_power,
    plot_suite_sampled_metric,
    render_suite_svg,
)
from corede.render.suite_presentation import (
    WINDOW_BUCKETS, evidence_origin_label, finding_value_label, frequency_mhz, governing_open_count,
    noise_source_diagnostic_lines, nominal_power_subtotal_label, path_center_plan_issues,
    route_reason_label, route_span_label, suite_path_label,
    suite_seam_label, suite_status_label, window_conditions, window_interval_label,
)
from corede.ui.suite_route_ui import crossover_control_anchor, route_control_anchor
from corede.ui.suite_evidence import WindowEvidenceTask, build_suite_evidence_panel
from corede.ui.toolbar import WorkbenchUIContext

_SEVERITY_ORDER: dict[ComplianceStatus, int] = {
    ComplianceStatus.INVALID: 0,
    ComplianceStatus.FAIL: 1,
    ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH: 2,
    ComplianceStatus.UNEVALUATED: 3,
    ComplianceStatus.PROVISIONAL_EXTRAPOLATED: 4,
    ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE: 5,
    ComplianceStatus.PROVISIONAL_ESTIMATED: 6,
    ComplianceStatus.PASS: 7,
    ComplianceStatus.NOT_APPLICABLE: 8,
}


def _power_decision_value(scope: SuitePowerScopeSummary) -> float | None:
    if scope.status == ComplianceStatus.FAIL:
        return scope.lower_bound_w
    if scope.status == ComplianceStatus.PASS:
        return scope.upper_bound_w
    if scope.status == ComplianceStatus.PROVISIONAL_ESTIMATED:
        if scope.value_kind == "declared_upper_bound" and scope.upper_bound_w is not None:
            return scope.upper_bound_w
        return scope.nominal_estimate_w
    return None


def _add_inspection_action(table: ui.table, open_point: Callable[[int], None]) -> None:
    table.add_slot("body-cell-inspect", """
        <q-td :props="props">
            <q-btn v-if="props.row.inspectable !== false" flat dense no-caps color="primary"
                label="Inspect this point in receiver"
                @click.stop="$parent.$emit('inspectCoordinate', props.row.id)" />
        </q-td>
    """)
    table.on("inspectCoordinate", lambda e: open_point(int(e.args)))


def build_suite_evaluate_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Evaluate workspace with incremental refresh islands and return its refresh callable."""
    session = ctx.session
    ui_state_by_slot: dict[str, dict[str, Any]] = {}
    plot_refs: dict[str, Any] = {
        "sampled": None,
        "power": None,
        "power_badges": None,
        "sampled_text": None,
        "power_text": None,
        "signature": None,
    }
    shell_context: tuple[str, str | None, str | None] | None = None
    shell_pending = False
    refresh_results: Callable[[], None] | None = None

    def _get_state(slot_id: str) -> dict[str, Any]:
        st = ui_state_by_slot.get(slot_id)
        if st is None:
            st = {
                "case_filter": "selected",
                "role_filter": "governing",
                "status_filter": "all",
                "selected_row_id": None,
                "returning_to_finding": False,
                "service_id": None,
                "metric": None,
                "temp_c": "all",
                "include_unmapped": False,
                "include_exploratory": False,
                "log_freq": False,
            }
            ui_state_by_slot[slot_id] = st
        return st

    @ui.refreshable
    def suite_empty_or_shell() -> None:
        nonlocal shell_context, shell_pending, refresh_results
        shell_pending = False
        s_slot = session.active_suite_slot
        shell_context = (s_slot.slot_id, s_slot.active_case_id, s_slot.active_service_id) if s_slot else None
        ctx.suite_status_refreshers.clear()
        refresh_results = None
        plot_refs["sampled"] = None
        plot_refs["power"] = None
        plot_refs["sampled_text"] = None
        plot_refs["power_text"] = None
        plot_refs["signature"] = None
        if s_slot is None:
            ui.label("No SystemSuite open. Use New SystemSuite, Open File, or Workspace Files.").classes(
                "text-sm text-slate-500 p-4"
            )
            return

        st = _get_state(s_slot.slot_id)
        st["service_id"] = s_slot.active_service_id

        @ui.refreshable
        def suite_status_bar() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None:
                return
            suite = cur_slot.suite
            rec = cur_slot.last_record
            exp_ctx = session.describe_suite_export_context(cur_slot.slot_id)

            with ui.card().classes("w-full p-3 bg-slate-50 border border-slate-200"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    with ui.column().classes("gap-0.5"):
                        with ui.row().classes("items-center gap-2 flex-wrap"):
                            ui.label(suite.name).classes("text-base font-bold text-slate-900")
                            if cur_slot.is_dirty:
                                ui.badge("Unsaved", color="amber").props("dense")
                            if cur_slot.is_evaluating:
                                ui.spinner(size="xs", color="primary")
                                cp_short = (
                                    cur_slot.active_evaluation.input_key[:8]
                                    if cur_slot.active_evaluation is not None
                                    else ""
                                )
                                ui.label(f"Evaluating rev {cp_short}...").classes("text-xs text-blue-700 font-medium")
                            if exp_ctx.is_stale and rec is not None:
                                ui.badge("Stale Result", color="orange").props("dense").tooltip(
                                    exp_ctx.stale_reason or "Result is stale."
                                )
                        if suite.brief.engineering_question:
                            ui.label(suite.brief.engineering_question).classes("text-xs text-slate-600")
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        if rec is not None:
                            ui.label("Whole suite").classes("text-xs font-semibold text-slate-700")
                            color_map = {"PASS": "positive", "FAIL": "negative", "INVALID": "negative"}
                            prov_statuses = {
                                ComplianceStatus.PROVISIONAL_ESTIMATED.value,
                                ComplianceStatus.PROVISIONAL_EXTRAPOLATED.value,
                                ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE.value,
                            }
                            ov_is_prov = rec.overall_status.value in prov_statuses
                            ui.badge(
                                suite_status_label(rec.overall_status),
                                color="amber-3" if ov_is_prov else color_map.get(rec.overall_status.value, "warning"),
                                text_color="dark" if ov_is_prov else "white",
                            ).props("dense")
                            counts = {
                                "invalid": sum(
                                    1 for r in rec.governing_rows if r.status == ComplianceStatus.INVALID
                                ),
                                "fail": sum(
                                    1 for r in rec.governing_rows if r.status == ComplianceStatus.FAIL
                                ),
                                "open": governing_open_count(rec),
                                "prov": sum(
                                    1
                                    for r in rec.governing_rows
                                    if r.status
                                    in (
                                        ComplianceStatus.PROVISIONAL_ESTIMATED,
                                        ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
                                        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE,
                                    )
                                ),
                                "pass": sum(1 for r in rec.governing_rows if r.status == ComplianceStatus.PASS),
                            }
                            if counts["open"]:
                                ui.badge(f"Open · {counts['open']}", color="blue-grey-8").props("dense outline")
                            crit_hdr = sum(1 for d in rec.member_diagnostics if d.severity == "critical")
                            warn_hdr = sum(1 for d in rec.member_diagnostics if d.severity == "warning")
                            if crit_hdr:
                                crit_codes = sorted({d.code for d in rec.member_diagnostics if d.severity == "critical"})
                                ui.badge(
                                    f"RF Health Blocker: {crit_hdr} critical" + (f" · {warn_hdr} warn" if warn_hdr else ""),
                                    color="negative",
                                ).props("dense").tooltip(
                                    f"Critical member RF fault(s) ({', '.join(crit_codes)}); resolve before sign-off."
                                )
                            elif warn_hdr:
                                ui.badge(
                                    f"RF Health: {warn_hdr} warning{'s' if warn_hdr != 1 else ''}",
                                    color="amber-3",
                                    text_color="dark",
                                ).props("dense").tooltip("Advisory RF diagnostics on embedded receiver(s); inspect below.")
                            else:
                                ui.badge("RF Health: Clean", color="teal-1", text_color="teal-10").props("dense")
                            count_parts = []
                            if counts["invalid"]:
                                count_parts.append(f"{counts['invalid']} invalid")
                            if crit_hdr:
                                count_parts.append(
                                    f"{counts['fail']} governing failed · {crit_hdr} critical RF fault{'s' if crit_hdr != 1 else ''}"
                                )
                            else:
                                count_parts.append(f"{counts['fail']} failed")
                            count_parts.extend([
                                f"{counts['prov']} provisional",
                                f"{counts['pass']} passed",
                            ])
                            ui.label(" · ".join(count_parts)).classes("text-xs text-slate-600")

                            exp_col = "orange" if exp_ctx.is_stale else "primary"
                            ui.button(
                                "Open Review & Exports",
                                icon="fact_check",
                                on_click=lambda: ctx.on_switch_suite_tab("review"),
                            ).props(f"outline dense size=sm no-caps color={exp_col}")
                            if ctx.workspace_io is not None:
                                def _save_run_ws() -> None:
                                    try:
                                        j_txt, j_fn = session.build_suite_result_json(cur_slot.slot_id)
                                        h_txt, h_fn = session.build_suite_report_html(cur_slot.slot_id)
                                        ctx.workspace_io.atomic_write_text(j_fn, j_txt)
                                        ctx.workspace_io.atomic_write_text(h_fn, h_txt)
                                        ui.notify(f"Saved '{j_fn}' and '{h_fn}' to workspace.", type="positive")
                                    except Exception as exc:
                                        ui.notify(f"Workspace save failed: {exc}", type="negative")
                                ui.button(
                                    "Save Run to Workspace",
                                    icon="save",
                                    on_click=_save_run_ws,
                                ).props("outline dense size=sm no-caps color=teal")
                        ui.button(
                            "Re-evaluate",
                            icon="refresh",
                            on_click=lambda: ctx.on_schedule_suite_eval(cur_slot.slot_id),
                        ).props("unelevated color=primary dense size=sm no-caps")

                if cur_slot.last_error:
                    ui.label(f"Evaluation Error (Draft Repair Mode): {cur_slot.last_error}").classes(
                        "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mt-2 w-full"
                    )
                if rec is not None and (rec.member_diagnostics or rec.warnings):
                    crit_m = [d for d in rec.member_diagnostics if d.severity == "critical"]
                    warn_m = [d for d in rec.member_diagnostics if d.severity == "warning"]
                    # Deduplicate plain string warnings already represented in member_diagnostics
                    diag_keys = {(d.code, d.instance_id, d.stage_id or "", d.message) for d in (*crit_m, *warn_m)}
                    extra_warnings: list[str] = []
                    seen_extra: set[str] = set()
                    for w_txt in rec.warnings:
                        if w_txt in seen_extra:
                            continue
                        if any(
                            code and f"[{code}]" in w_txt and f"({iid})" in w_txt and (not sid or f"stage '{sid}'" in w_txt)
                            for code, iid, sid, _msg in diag_keys
                        ):
                            continue
                        seen_extra.add(w_txt)
                        extra_warnings.append(w_txt)
                    n_total = len(crit_m) + len(warn_m) + len(extra_warnings)
                    if n_total > 0:
                        hdr_cls = (
                            "bg-red-50 border-red-300 text-red-900"
                            if crit_m
                            else "bg-amber-50 border-amber-300 text-amber-950"
                        )
                        hdr_title = (
                            f"Member RF Health Alerts ({len(crit_m)} critical, {len(warn_m) + len(extra_warnings)} advisory)"
                            if crit_m
                            else f"Member RF Health Warnings & Advisories ({n_total} non-governing diagnostic{'s' if n_total != 1 else ''})"
                        )
                        with ui.expansion(hdr_title, icon="warning", value=bool(crit_m or warn_m)).classes(
                            f"w-full mt-2 border rounded text-xs {hdr_cls}"
                        ).props('data-suite-anchor="suite-member-health"'):
                            for diag in (crit_m + warn_m)[:12]:
                                d_col = "negative" if diag.severity == "critical" else "amber-3"
                                d_txt = "white" if diag.severity == "critical" else "dark"
                                with ui.row().classes("w-full items-center justify-between gap-2 py-0.5 border-b border-black/5 flex-wrap"):
                                    with ui.row().classes("items-center gap-1.5 flex-wrap flex-1 min-w-0"):
                                        ui.badge(diag.code, color=d_col, text_color=d_txt).props("dense")
                                        ui.label(
                                            f"{diag.instance_label}"
                                            + (f" · {diag.stage_id}" if diag.stage_id else "")
                                            + f": {diag.message}"
                                        ).classes("text-xs text-slate-800")
                                    sub_t = (
                                        "audits"
                                        if diag.source == "diagnostic_audit"
                                        else (
                                            "freq_plan"
                                            if diag.source == "frequency_plan"
                                            else ("coherence" if diag.source == "coherence" else "design")
                                        )
                                    )
                                    target_stage = "__adc__" if diag.source == "adc" else diag.stage_id
                                    ui.button(
                                        "Inspect Receiver",
                                        icon="open_in_new",
                                        on_click=lambda d_id=diag.definition_id, st_t=sub_t, st_id=target_stage: ctx.on_drill_into_suite_member(
                                            cur_slot.slot_id,
                                            d_id,
                                            sub_tab=st_t,
                                            stage_id=st_id if st_t == "design" else None,
                                        ),
                                    ).props("flat dense size=xs no-caps color=indigo")
                            for warn_txt in extra_warnings[:20]:
                                ui.label(f"• {warn_txt}").classes("text-xs text-amber-950 py-0.5")
                            if len(extra_warnings) > 20:
                                ui.label(f"… and {len(extra_warnings) - 20} more advisory warning(s).").classes("text-[11px] text-amber-900")

        @ui.refreshable
        def suite_findings_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            active_cid = cur_slot.active_case_id
            active_sid = cur_slot.active_service_id
            selected_service = cur_st["case_filter"] == "service" and active_sid is not None
            selected_case = cur_st["case_filter"] != "all" and active_cid is not None
            brief = rec.frozen_brief or cur_slot.suite.brief
            case_names = {c.case_id: c.label for c in brief.cases}
            service_names = {svc.service_id: svc.label for svc in brief.services}
            plane_names = {plane.plane_id: plane.label for plane in brief.physical_planes}
            condition_names = {(case.case_id, c.condition_id): c.label for case in brief.cases for c in case.conditions}

            def _set_matrix_filter(key: str, value: str) -> None:
                cur_st[key] = value
                cur_st["returning_to_finding"] = False
                suite_findings_panel.refresh()

            with ui.card().classes("w-full p-3 suite-findings-grid"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-1 suite-matrix-controls"):
                    ui.label("Requirements & Obligations Matrix").classes(
                        "text-sm font-bold text-slate-800"
                    )
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.select(
                            options={
                                "selected": "All services in selected case",
                                "service": "Selected service",
                                "all": "All Cases",
                            },
                            value=cur_st["case_filter"],
                            label="Case Scope",
                            on_change=lambda e: _set_matrix_filter("case_filter", str(e.value)),
                        ).props("outlined dense").classes("w-full sm:w-60")
                        ui.select(
                            options={
                                "governing": f"Governing ({len(rec.governing_rows)})",
                                "diagnostic": f"Diagnostic ({len(rec.diagnostic_rows)})",
                                "exploratory": f"Exploratory ({len(rec.exploratory_rows)})",
                                "all": "All Roles",
                            },
                            value=cur_st["role_filter"],
                            label="Role",
                            on_change=lambda e: _set_matrix_filter("role_filter", str(e.value)),
                        ).props("outlined dense").classes("w-44")
                        ui.select(
                            options={"all": "All Statuses", "issues": "Failed / Open / Provisional", "pass": "Passing Only"},
                            value=cur_st["status_filter"],
                            label="Status",
                            on_change=lambda e: _set_matrix_filter("status_filter", str(e.value)),
                        ).props("outlined dense").classes("w-44")

                rf_val = cur_st["role_filter"]
                if rf_val == "governing":
                    raw_rows = list(rec.governing_rows)
                elif rf_val == "diagnostic":
                    raw_rows = list(rec.diagnostic_rows)
                elif rf_val == "exploratory":
                    raw_rows = list(rec.exploratory_rows)
                else:
                    raw_rows = [*rec.governing_rows, *rec.diagnostic_rows, *rec.exploratory_rows]

                scopes_by_requirement = {
                    row.parent_requirement_id: [
                        item for item in rec.power_summaries
                        if item.requirement_id == row.parent_requirement_id
                        and (not selected_case or item.case_id == active_cid)
                    ]
                    for row in raw_rows if row.method == "chassis_power"
                }
                if selected_case:
                    case_rows = []
                    for row in raw_rows:
                        if row.method == "chassis_power":
                            scopes = scopes_by_requirement[row.parent_requirement_id]
                            if not scopes:
                                continue
                            status = reduce_suite_statuses([scope.status for scope in scopes])
                            representative = max(
                                (scope for scope in scopes if scope.status == status),
                                key=lambda scope: value if (value := _power_decision_value(scope)) is not None else -1.0,
                            )
                            value = _power_decision_value(representative)
                            case_rows.append(row.model_copy(update={
                                "status": status, "case_id": active_cid, "value": value,
                                "signed_margin": representative.limit_w - value if value is not None else None,
                                "reason": representative.reason,
                                "limiting_condition_id": representative.condition_id,
                                "evidence_refs": sorted({ref for scope in scopes for ref in scope.evidence_refs}),
                                "qualification": {
                                    ComplianceStatus.PASS: "supported", ComplianceStatus.FAIL: "supported",
                                    ComplianceStatus.PROVISIONAL_ESTIMATED: "assumption_qualified",
                                }.get(status, "incomplete"),
                                "details": {**row.details, "value_kind": representative.value_kind},
                            }))
                        elif row.case_id in (active_cid, None):
                            case_rows.append(row)
                    raw_rows = case_rows
                if selected_service:
                    raw_rows = [row for row in raw_rows if row.service_id in (None, active_sid)]
                scoped_rows = raw_rows
                if cur_st["status_filter"] == "issues":
                    raw_rows = [r for r in raw_rows if r.status not in (ComplianceStatus.PASS, ComplianceStatus.NOT_APPLICABLE)]
                elif cur_st["status_filter"] == "pass":
                    raw_rows = [r for r in raw_rows if r.status == ComplianceStatus.PASS]

                sorted_rows = sorted(raw_rows, key=lambda r: (_SEVERITY_ORDER.get(r.status, 99), r.row_id))
                scope = case_names.get(active_cid, active_cid) if selected_case else "Whole suite"
                if selected_service:
                    scope = f"{scope} / {service_names.get(active_sid, active_sid)} and shared findings"
                ui.label(f"{len(sorted_rows)} findings shown · {scope}").classes("w-full text-xs text-slate-600")
                retained_row = None
                selected_id = cur_st.get("selected_row_id")
                if cur_st["returning_to_finding"] and not any(r.row_id == selected_id for r in sorted_rows):
                    retained_row = next((r for r in scoped_rows if r.row_id == selected_id), None)
                    if retained_row is None:
                        retained_row = next((r for r in (*rec.governing_rows, *rec.diagnostic_rows, *rec.exploratory_rows)
                                             if r.row_id == selected_id), None)
                    if retained_row is None:
                        ui.label("The original finding is absent from this run.").classes("text-xs text-amber-800")
                single_case_svc = selected_case and len({r.service_id for r in sorted_rows if r.service_id}) <= 1
                cols = [
                    {"name": "scope_label", "label": "Requirement", "field": "scope_label", "align": "left"},
                    {
                        "name": "case_svc",
                        "label": "Plane / Scope" if single_case_svc else "Case / Service / Plane",
                        "field": "case_svc",
                        "align": "left",
                    },
                    {"name": "status", "label": "Status", "field": "status", "align": "left"},
                    {"name": "value", "label": "Value", "field": "value", "align": "right"},
                    {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                    {"name": "margin", "label": "Margin", "field": "margin", "align": "right"},
                    {"name": "reason", "label": "Notes / Open Reason", "field": "reason", "align": "left"},
                    {"name": "details", "label": "", "field": "row_id", "align": "right"},
                ]
                for col in cols:
                    extra_cls = ""
                    if col["name"] in ("status", "value", "limit", "margin"):
                        extra_cls = "whitespace-nowrap"
                    if col["name"] not in ("scope_label", "status", "details"):
                        cls_val = f"suite-findings-extra {extra_cls}".strip()
                        col.update(classes=cls_val, headerClasses=cls_val)
                    elif extra_cls:
                        col.update(classes=extra_cls, headerClasses=extra_cls)
                    if col["name"] == "reason":
                        col.update(classes="suite-findings-extra suite-finding-note", headerClasses="suite-findings-extra suite-finding-note")
                rows_data = []
                owner_labels = {**rec.instance_labels, **{item.resource_id: item.label for item in cur_slot.suite.resources}}
                for r in [*sorted_rows, *([retained_row] if retained_row else [])]:
                    notes = [note for note in (r.details.get("evaluated_scope_summary"), r.reason) if note]
                    notes.extend(f"{gap['status'].capitalize()} · {route_span_label(gap)}" for gap in r.details.get("routing_gaps", []))
                    if r.method == "chassis_power":
                        notes.extend(
                            f"{case_names.get(scope.case_id, scope.case_id)} / {scope.condition_id} · {subtotal}"
                            for scope in scopes_by_requirement.get(r.parent_requirement_id, ())
                            if (subtotal := nominal_power_subtotal_label(scope, owner_labels))
                            and scope.nominal_subtotal_w > scope.limit_w
                        )
                    if single_case_svc:
                        scope_txt = (
                            plane_names.get(r.plane_id, r.plane_id)
                            if r.plane_id
                            else ("Chassis" if r.method == "chassis_power" else "Selected service")
                        )
                    else:
                        scope_txt = " / ".join(x for x in (
                            case_names.get(r.case_id, r.case_id), service_names.get(r.service_id, r.service_id), plane_names.get(r.plane_id, r.plane_id)
                        ) if x) or ("Whole suite" if r.method in ("external_obligation", "chassis_power") else "Scope unavailable")
                    status_color = {
                        ComplianceStatus.PASS: "positive",
                        ComplianceStatus.FAIL: "negative",
                        ComplianceStatus.INVALID: "negative",
                        ComplianceStatus.PROVISIONAL_ESTIMATED: "amber-3",
                        ComplianceStatus.PROVISIONAL_EXTRAPOLATED: "amber-3",
                        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE: "amber-3",
                    }.get(r.status, "blue-grey-7")
                    status_text_color = (
                        "dark"
                        if r.status
                        in (
                            ComplianceStatus.PROVISIONAL_ESTIMATED,
                            ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
                            ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE,
                        )
                        else "white"
                    )
                    mgn_unit = "W" if r.unit == "W" else "dB"
                    rows_data.append(
                        {
                            "row_id": r.row_id,
                            "scope_label": r.scope_label,
                            "case_svc": scope_txt,
                            "status": suite_status_label(r.status),
                            "status_color": status_color,
                            "status_text_color": status_text_color,
                            "value": finding_value_label(rec, r, compact=True),
                            "limit": f"{r.limit:g} {r.unit or ''}".strip() if r.limit is not None else "n/a",
                            "margin": f"{r.signed_margin:+.2f} {mgn_unit}" if r.signed_margin is not None else "n/a",
                            "reason": " · ".join(notes),
                        }
                    )
                tbl = ui.table(
                    columns=cols, rows=rows_data[:len(sorted_rows)], row_key="row_id",
                    pagination={"rowsPerPage": 0},
                ).props("dense flat bordered wrap-cells hide-bottom data-suite-anchor=suite-findings-matrix").classes("w-full min-w-0 suite-findings-table")
                tbl.add_slot("body-cell-status", """
                    <q-td :props="props">
                        <q-badge :color="props.row.status_color" :text-color="props.row.status_text_color" :label="props.row.status" dense class="px-1.5 py-0.5 text-[11px]" />
                    </q-td>
                """)
                tbl.add_slot("body-cell-details", """
                    <q-td :props="props">
                        <q-btn flat dense no-caps color="primary" label="Details"
                            :data-suite-anchor="'suite-finding-row-' + props.row.row_id"
                            :aria-label="'Details for ' + props.row.scope_label"
                            @click.stop="$parent.$emit('findingDetails', props.row.row_id)" />
                    </q-td>
                """)

                def _choose_finding(row_id: str, *, move_focus: bool) -> None:
                    cur_st["selected_row_id"] = row_id
                    cur_st["returning_to_finding"] = False
                    suite_findings_panel.refresh()
                    if move_focus:
                        ui.run_javascript("window.__coredeFocusSuite('suite-finding-inspector')")

                tbl.on("findingDetails", lambda e: _choose_finding(str(e.args), move_focus=True))
                tbl.on(
                    "rowClick",
                    lambda e: _choose_finding(e.args[1]["row_id"], move_focus=False) if isinstance(e.args, list)
                    and len(e.args) > 1 and isinstance(e.args[1], dict) else None,
                )
                if not sorted_rows:
                    ui.label("No results match these filters. Choose All Cases to inspect the complete run.").classes("text-xs text-slate-600")

                # Finding Details Inspector Card
                sel_rid = cur_st.get("selected_row_id")
                sel_row = retained_row or next((r for r in sorted_rows if r.row_id == sel_rid), None)
                if sel_row is None and not cur_st["returning_to_finding"] and sorted_rows:
                    sel_row = sorted_rows[0]
                if sel_row is not None:
                    routing = rec.routing_by_service.get(sel_row.service_id)
                    routing_gaps = sel_row.details.get("routing_gaps", [])
                    route_labels = {**rec.instance_labels, **rec.interface_labels,
                                    **{r.resource_id: r.label for r in cur_slot.suite.resources}}
                    route_anchor = "suite-routes"
                    unmapped = sel_row.details.get("plane_unmapped_instances") or []
                    if unmapped:
                        route_anchor = "suite-plane-mapping"
                        if routing:
                            interface_id = next((span["interface_id"] for span in routing.selected_spans
                                                 if span["instance_id"] in unmapped), None)
                            if interface_id:
                                route_anchor = route_control_anchor("plane", interface_id)
                    elif routing:
                        for span in routing_gaps or (*routing.uncovered_spans, *routing.unresolved_spans):
                            reason = span.get("reason") or ""
                            kind, _, object_id = reason.split("; ", 1)[0].partition(":")
                            control = {
                                "interface_unavailable": "interface_availability",
                                "unresolved_interface_availability": "interface_availability",
                                "instance_off": "instance_modes", "instance_standby": "instance_modes",
                                "missing_instance_mode": "instance_modes",
                                "driver_inactive": "resource_modes", "missing_driver_mode": "resource_modes",
                            }.get(kind)
                            if control and object_id:
                                route_anchor = route_control_anchor(control, object_id)
                                break
                    inspector_classes = "w-full min-w-0 p-2.5 bg-slate-50 border border-slate-200 suite-finding-inspector"
                    if sel_rid == sel_row.row_id:
                        inspector_classes += " suite-inspector-selected"
                    with ui.card().classes(inspector_classes):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                            ui.label(f"Finding Details: {sel_row.scope_label}").tooltip(sel_row.row_id).props(
                                'data-suite-anchor=suite-finding-inspector tabindex=-1 role=heading aria-level=3'
                            ).classes("text-xs font-bold text-slate-900 focus-visible:outline focus-visible:outline-indigo-700")
                            if retained_row:
                                ui.label("Returned finding · outside the current matrix filters").classes("text-xs text-amber-900")
                            table_anchor = "suite-findings-matrix" if retained_row else f"suite-finding-row-{sel_row.row_id}"
                            ui.button(
                                "Back to matrix row", icon="list",
                                on_click=lambda: ui.run_javascript(f"window.__coredeFocusSuite({json.dumps(table_anchor)})"),
                            ).props("flat dense size=sm no-caps")
                            with ui.row().classes("gap-1.5 flex-wrap"):
                                instances = {i.instance_id: i for i in cur_slot.suite.instances}
                                if sel_row.method == "sampled_target" and sel_row.instance_id in instances:
                                    inst = instances[sel_row.instance_id]
                                    ui.button(
                                        f"Inspect {inst.label} at limiting coordinate", icon="open_in_new",
                                        on_click=lambda i=inst: _open_receiver(
                                            i.definition_id, i.instance_id, sel_row.limiting_freq_hz,
                                            sel_row.limiting_temp_c, None,
                                        ),
                                    ).props("outline dense size=sm no-caps")
                                if sel_row.method in ("allocated_centers", "tuner_assignment", "joint_acquisition", "static_handoff") or unmapped or routing_gaps:
                                    ui.button(
                                        "Inspect routing and configuration", icon="alt_route",
                                        on_click=lambda: ctx.on_focus_suite_object("system", {
                                            "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                            "anchor": route_anchor, "finding_id": sel_row.row_id,
                                            "finding_label": sel_row.scope_label, "baseline_record": rec,
                                        }),
                                    ).props("outline dense size=sm no-caps")
                                requirement = next((
                                    req for req in brief.requirements if req.requirement_id == sel_row.parent_requirement_id
                                ), None)
                                window_check = sel_row.method == "instantaneous_window" or (
                                    isinstance(requirement, StaticHandoffRequirement) and requirement.check_kind == "window"
                                )
                                evidence_actions = {
                                    "chassis_power": ("Review chassis power evidence", "suite-power-evidence"),
                                    "joint_acquisition": ("Review joint declarations", "suite-joint-evidence"),
                                }
                                action = ("Review window observations", "suite-window-evidence") if window_check else evidence_actions.get(sel_row.method)
                                if action:
                                    label, anchor = action
                                    ui.button(
                                        label, icon="fact_check",
                                        on_click=lambda section=anchor: ctx.on_focus_suite_object("system", {
                                            "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                            "anchor": section, "finding_id": sel_row.row_id,
                                            "finding_label": sel_row.scope_label, "baseline_record": rec,
                                        }),
                                    ).props("outline dense size=sm no-caps")
                                    ui.button(
                                        "Add evidence for this finding", icon="add",
                                        on_click=lambda row=sel_row: ctx.on_open_suite_evidence(row),
                                    ).props("outline dense size=sm no-caps color=primary")
                                if sel_row.method == "external_obligation":
                                    ui.button(
                                        "Review brief obligation",
                                        on_click=lambda: ctx.on_focus_suite_object("brief", {
                                            "anchor": route_control_anchor("requirement", sel_row.parent_requirement_id),
                                            "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                            "finding_id": sel_row.row_id, "finding_label": sel_row.scope_label,
                                            "baseline_record": rec,
                                        }),
                                    ).props("outline dense size=sm no-caps")

                        def _open_receiver(definition_id: str, instance_id: str, freq_hz: float | None,
                                           temp_c: float | None, stage_id: str | None,
                                           *, interface_id: str | None = None, diagnostic: dict[str, Any] | None = None,
                                           sub_tab: str = "design") -> None:
                            ctx.on_focus_suite_object("receivers", {
                                "definition_id": definition_id, "instance_id": instance_id,
                                "interface_id": interface_id or sel_row.interface_id,
                                "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                "condition_id": sel_row.limiting_condition_id,
                                "freq_hz": freq_hz, "temp_c": temp_c, "stage_id": stage_id,
                                "sub_tab": sub_tab,
                                "finding_id": sel_row.row_id, "finding_label": sel_row.scope_label,
                                "baseline_record": rec, "noise_source_diagnostic": diagnostic,
                            })

                        context = next(item for item in rows_data if item["row_id"] == sel_row.row_id)
                        ui.label(context["case_svc"]).classes("text-xs text-slate-700")
                        ui.label(
                            f"{context['status']} · Value {context['value']} · Limit {context['limit']} · Margin {context['margin']}"
                        ).classes("text-xs font-semibold")
                        if evaluated_scope := sel_row.details.get("evaluated_scope_summary"):
                            ui.label(evaluated_scope).classes("text-xs font-semibold text-slate-800")
                        ui.label(sel_row.reason).classes("text-xs text-slate-800")
                        service = next((svc for svc in brief.services if svc.service_id == sel_row.service_id), None)
                        if routing and service and not cur_slot.result_stale:
                            plan_spans = []
                            if sel_row.method == "instantaneous_window":
                                plan_spans = routing.selected_spans
                            elif sel_row.method == "static_handoff":
                                plan_spans = [
                                    {"instance_id": iid, "interface_id": ifid,
                                     "f_lo_hz": seam.seam_freq_hz, "f_hi_hz": seam.seam_freq_hz}
                                    for seam in rec.seam_summaries if seam.requirement_id == sel_row.parent_requirement_id
                                    for iid, ifid in ((seam.from_instance_id, seam.from_interface_id),
                                                     (seam.to_instance_id, seam.to_interface_id))
                                ]
                            if plan_spans and (issues := path_center_plan_issues(cur_slot.suite, service, plan_spans)):
                                ui.label("Frequency-plan diagnostics at checked RF centers · base receiver state").classes(
                                    "text-xs font-semibold text-amber-900"
                                )
                                for iid, ifid, center, message in issues:
                                    inst = instances[iid]
                                    ui.label(f"{suite_path_label(rec, iid, ifid)} · {frequency_mhz(center)} MHz RF · {message}").classes(
                                        "text-xs text-amber-900"
                                    )
                                    ui.button(
                                        f"Inspect frequency plan at {frequency_mhz(center)} MHz",
                                        on_click=lambda d=inst.definition_id, i=iid, f=center, interface=ifid: _open_receiver(
                                            d, i, f, None, None, interface_id=interface, sub_tab="freq_plan",
                                        ),
                                    ).props("flat dense size=sm no-caps")
                        refinement = ctx.suite_finding_returns.get(cur_slot.slot_id, {})
                        baseline = refinement.get("baseline_record")
                        if baseline is not None and refinement.get("finding_id") == sel_row.row_id:
                            previous = next((row for row in (
                                *baseline.governing_rows, *baseline.diagnostic_rows, *baseline.exploratory_rows,
                            ) if row.row_id == sel_row.row_id), None)
                            if cur_slot.result_stale:
                                ui.label("Showing the previous finding while the edited suite awaits a current evaluation.").classes("text-xs text-amber-900")
                            elif previous is not None and baseline.authoring_checkpoint != rec.authoring_checkpoint:
                                was = suite_status_label(previous.status)
                                prior_value = f" ({previous.value:.4g} {previous.unit or ''})" if previous.value is not None else ""
                                ui.label(
                                    f"Since opening for refinement · {was}{prior_value} → {context['status']} · {context['value']}"
                                ).classes("text-xs font-semibold text-indigo-900")
                                if previous.reason != sel_row.reason:
                                    ui.label(f"Previous reason · {previous.reason}").classes("text-xs text-slate-600")
                                previously_fresh = {item['id'] for item in baseline.observation_ledger if item.get('freshness') == 'fresh'}
                                reopened = [item['id'] for item in rec.observation_ledger
                                            if item.get('freshness') == 'stale' and item['id'] in previously_fresh
                                            and item.get('case_id') in (None, sel_row.case_id)]
                                if reopened:
                                    ui.label(f"Evidence now stale · {', '.join(reopened)}").classes("text-xs text-amber-900")
                        for gap in routing_gaps:
                            ui.label(
                                f"{gap['status'].capitalize()} · {route_span_label(gap)} · {route_reason_label(gap.get('reason'), route_labels)}"
                            ).classes("text-xs text-amber-900")
                        if routed := sel_row.details.get("routed_spans"):
                            ui.label("Allocated portions of required scope").classes("text-xs font-semibold")
                            for span in routed:
                                path = suite_path_label(rec, span["instance_id"], span["interface_id"])
                                ui.label(f"{route_span_label(span)} · {path}").classes("text-xs")
                        if routing and sel_row.method in ("allocated_centers", "static_handoff"):
                            for title, spans in (("Uncovered", routing.uncovered_spans), ("Unresolved", routing.unresolved_spans)):
                                for span in spans:
                                    ui.label(f"{title} · {route_span_label(span)} · {route_reason_label(span.get('reason'), route_labels)}").classes("text-xs")
                            if sel_row.method == "static_handoff":
                                for seam in rec.seam_summaries:
                                    if seam.requirement_id == sel_row.parent_requirement_id:
                                        ui.label(f"{suite_seam_label(rec, seam.model_dump())} · {suite_status_label(seam.status)} · {seam.reason}").classes("text-xs")
                                        if not cur_slot.result_stale:
                                            anchor = crossover_control_anchor(seam.service_id, seam.model_dump())
                                            ui.button(
                                                f"Open {frequency_mhz(seam.seam_freq_hz)} MHz crossover control",
                                                on_click=lambda anchor=anchor: ctx.on_focus_suite_object("system", {
                                                    "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                                    "anchor": anchor, "finding_id": sel_row.row_id,
                                                    "finding_label": sel_row.scope_label, "baseline_record": rec,
                                                }),
                                            ).props("flat dense no-caps size=sm")
                                        if seam.check_kind == "window" and seam.status not in (ComplianceStatus.PASS, ComplianceStatus.NOT_APPLICABLE):
                                            service = next((svc for svc in brief.services if svc.service_id == seam.service_id), None)
                                            if service and service.window_spec:
                                                with ui.expansion("Add evidence by side and condition").classes("w-full"):
                                                    for cid in service.window_spec.required_condition_ids:
                                                        condition = condition_names.get((sel_row.case_id, cid), cid)
                                                        for side, iid, ifid in (
                                                            ("From", seam.from_instance_id, seam.from_interface_id),
                                                            ("To", seam.to_instance_id, seam.to_interface_id),
                                                        ):
                                                            task = WindowEvidenceTask(iid, ifid, cid, seam.seam_freq_hz, side)
                                                            path = suite_path_label(rec, iid, ifid)
                                                            ui.button(
                                                                f"{side} · {condition} · {path}", icon="add",
                                                                on_click=lambda task=task: ctx.on_open_suite_evidence(sel_row, task),
                                                            ).props("flat dense no-caps size=sm").props.update({
                                                                "aria-label": f"Add window evidence at {frequency_mhz(seam.seam_freq_hz)} MHz · {side} · {condition} · {path}",
                                                            })
                                        if seam.check_kind == "metric_step":
                                            unit = "dBm" if seam.metric == "MDS" else "dB"
                                            ui.label(
                                                f"Required plane · {plane_names.get(sel_row.plane_id, sel_row.plane_id or '—')}"
                                                + (f" · {seam.limiting_temp_c:+g} °C" if seam.limiting_temp_c is not None else "")
                                            ).classes("text-xs text-slate-700")
                                            for side, iid, ifid, value in (
                                                ("From", seam.from_instance_id, seam.from_interface_id, seam.from_value),
                                                ("To", seam.to_instance_id, seam.to_interface_id, seam.to_value),
                                            ):
                                                path = suite_path_label(rec, iid, ifid)
                                                inst = instances.get(iid)
                                                with ui.row().classes("items-center gap-2"):
                                                    reading = f"{value:.3f} {unit}" if value is not None else "No admitted pair"
                                                    ui.label(f"{side} · {path} · {seam.metric} {reading}").classes("text-xs")
                                                    if inst:
                                                        ui.button(
                                                            f"Inspect {side.lower()} path frequency plan",
                                                            on_click=lambda i=inst, iface=ifid, s=seam: _open_receiver(
                                                                i.definition_id, i.instance_id, s.seam_freq_hz, s.limiting_temp_c,
                                                                None, interface_id=iface, sub_tab="freq_plan",
                                                            ),
                                                        ).props("flat dense no-caps size=sm").tooltip(path)
                                            for issue in seam.pair_issues:
                                                reasons = " · ".join(
                                                    f"{side}: {reason}" for side, reason in (
                                                        ("From", issue.from_reason), ("To", issue.to_reason)
                                                    ) if reason
                                                )
                                                ui.label(f"Pair excluded at {issue.temp_c:+g} °C · {reasons}").classes("text-xs text-amber-900")
                            elif routing.seams:
                                for seam in routing.seams:
                                    ui.label(f"Crossover · {suite_seam_label(rec, seam)}").classes("text-xs")
                        if sel_row.evidence_refs:
                            refs = {item.get("id"): item for item in rec.observation_ledger}
                            for reference in sel_row.evidence_refs:
                                entry = refs.get(reference)
                                if entry is None:
                                    ui.label(f"Evidence · {reference}").classes("text-xs")
                                    continue
                                with ui.row().classes("items-center gap-1"):
                                    origin = entry["origin"].replace("_", " ")
                                    ui.label(f"Evidence · {origin} · {entry['source_ref'] or reference}").classes("text-xs")
                                    anchor = route_control_anchor("evidence", reference)
                                    ui.button(
                                        f"Inspect evidence {reference}",
                                        on_click=lambda target=anchor: ctx.on_focus_suite_object("system", {
                                            "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                            "anchor": target, "finding_id": sel_row.row_id,
                                            "finding_label": sel_row.scope_label, "baseline_record": rec,
                                        }),
                                    ).props("flat dense no-caps size=sm")
                        case = next((item for item in brief.cases if item.case_id == sel_row.case_id), None)
                        condition_names = {condition.condition_id: condition.label for condition in case.conditions} if case else {}
                        window_basis = evidence_origin_label(rec, sel_row.evidence_refs)
                        for condition_id, coverage in window_conditions(sel_row).items():
                            ui.label(condition_names.get(condition_id, condition_id)).classes("text-xs font-semibold")
                            path_scopes = coverage.get("paths", [])
                            if path_scopes:
                                for path in path_scopes:
                                    iid, ifid = path["instance_id"], path["interface_id"]
                                    ui.label(
                                        f"{rec.instance_labels.get(iid, iid)} / {rec.interface_labels.get(ifid, ifid)}"
                                    ).classes("text-xs text-slate-700")
                                    for status, label, _ in WINDOW_BUCKETS:
                                        spans = [route_span_label(segment) for segment in path["segments"] if segment["status"] == status]
                                        if spans:
                                            ui.label(f"{label} · " + ", ".join(spans)).classes("text-xs ml-3")
                                    for reason in path.get("notes", []):
                                        ui.label(reason).classes("text-xs ml-3 text-amber-900")
                            else:
                                for status, label, _ in WINDOW_BUCKETS:
                                    if intervals := coverage.get(status):
                                        ui.label(f"{label} · " + ", ".join(
                                            window_interval_label(lo, hi) for lo, hi in intervals
                                        )).classes("text-xs ml-3")
                        if window_conditions(sel_row) and window_basis:
                            ui.label(f"Window evidence in this finding · {window_basis}").classes("text-xs font-medium")
                        ui.label(f"Basis / Qualification: {sel_row.qualification} | Method: {sel_row.method}").classes("text-[11px] text-slate-700")
                        if sel_row.details.get("required_scope_summary"):
                            ui.label(f"Required Scope: {sel_row.details['required_scope_summary']}").classes("text-[11px] text-slate-700")
                        if sel_row.limiting_freq_hz is not None:
                            lim_path = suite_path_label(rec, sel_row.instance_id, sel_row.interface_id or "") if sel_row.instance_id else ""
                            ui.label(
                                f"Limiting Coordinate: {frequency_mhz(sel_row.limiting_freq_hz)} MHz"
                                + (f" @ {sel_row.limiting_temp_c:+g} °C" if sel_row.limiting_temp_c is not None else "")
                                + (f" ({lim_path})" if lim_path else "")
                            ).classes("text-[11px] font-semibold text-slate-800")
                        if (
                            sel_row.method == "sampled_target"
                            and sel_row.status == ComplianceStatus.FAIL
                            and any("EXTERNAL_NOISE_EXCEEDS_MDS" in w or "external noise" in w.lower() for w in rec.warnings)
                        ):
                            with ui.row().classes("w-full items-center justify-between gap-2 bg-amber-50 border border-amber-300 rounded px-2 py-1.5 mt-1 flex-wrap"):
                                ui.label(
                                    "External antenna noise (T_ant) dominates system sensitivity here. "
                                    "For a conducted 50 Ω / 290 K reference test, switch Antenna noise in Brief → Service."
                                ).classes("text-xs text-amber-950 flex-1")
                                ui.button(
                                    "Edit Brief source/noise",
                                    icon="tune",
                                    on_click=lambda: ctx.on_focus_suite_object("brief", {
                                        "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                        "finding_id": sel_row.row_id, "finding_label": sel_row.scope_label,
                                        "baseline_record": rec,
                                    }),
                                ).props("outline dense size=sm color=amber-9 no-caps")
                        if sel_row.method == "chassis_power":
                            aggregate = next((row for row in rec.governing_rows if row.row_id == sel_row.row_id), None)
                            if selected_case and aggregate is not None:
                                ui.label(f"Across required cases · {aggregate.status.value} · {aggregate.reason}").classes("text-xs text-slate-600")
                            scopes = scopes_by_requirement.get(sel_row.parent_requirement_id, ())
                            for scope in scopes:
                                cond_lbl = condition_names.get((scope.case_id, scope.condition_id), scope.condition_id)
                                ui.label(
                                    f"{case_names.get(scope.case_id, scope.case_id)} · {cond_lbl} · "
                                    f"{suite_status_label(scope.status)} · {scope.reason}"
                                ).classes("text-xs text-slate-800")
                                if scope.missing_upper_owners and scope.upper_bound_w is None:
                                    names = ", ".join(route_labels.get(owner, owner) for owner in scope.missing_upper_owners)
                                    ui.label(f"Upper bounds missing · {names}").classes("text-xs text-amber-900")
                                    # 1-click convenience shortcut for modeled receiver DC -> Eng. Judgment +25% upper bound
                                    def _adopt_modeled_dc_margin(sc=scope) -> None:
                                        import uuid
                                        from corede.engine import ChassisPowerEntry

                                        s_cur = cur_slot.suite
                                        def_by_id = {d.definition_id: d for d in s_cur.designs}
                                        inst_by_id = {i.instance_id: i for i in s_cur.instances}
                                        assigned_cfg = next(
                                            (ca.config_id for ca in s_cur.case_assignments if ca.case_id == sc.case_id),
                                            s_cur.configurations[0].config_id if s_cur.configurations else "cfg_steady",
                                        )
                                        added = 0
                                        for oid in sc.missing_upper_owners:
                                            inst_o = inst_by_id.get(oid)
                                            if inst_o is None:
                                                continue
                                            def_o = def_by_id.get(inst_o.definition_id)
                                            if def_o is None:
                                                continue
                                            ch = def_o.design.chain
                                            dc_ch = sum(
                                                float(getattr(st, "dc_power_w", 0.0) or 0.0)
                                                for st in ch.stages
                                                if not getattr(st, "bypassed", False)
                                            ) + (float(getattr(ch.adc, "dc_power_w", 0.0) or 0.0) if ch.adc is not None else 0.0)
                                            n_ch = max(1, int(getattr(def_o.design.coherence, "n_channels", 1) or 1))
                                            nom_w = round(dc_ch * n_ch, 3)
                                            if nom_w <= 0.0:
                                                continue
                                            unc_w = round(nom_w * 0.25, 3)
                                            entry = ChassisPowerEntry(
                                                entry_id=f"pe_{uuid.uuid4().hex[:6]}",
                                                boundary_id=sc.boundary_id,
                                                scope_kind="owner",
                                                owner_id=oid,
                                                config_id=assigned_cfg,
                                                case_id=sc.case_id,
                                                condition_ids=[sc.condition_id],
                                                bound_kind="nominal",
                                                power_w=nom_w,
                                                uncertainty_plus_minus_w=unc_w,
                                                uncertainty_admissible_as_bound=True,
                                                origin="engineering_judgment",
                                                source_ref=f"Modeled DC + 25% margin ({inst_o.label})",
                                            )
                                            session.upsert_suite_power_entry(cur_slot.slot_id, entry, auto_compute_basis=True)
                                            added += 1
                                        if added:
                                            ctx.on_schedule_suite_eval(cur_slot.slot_id)
                                            ui.notify(f"Recorded Eng. Judgment (+25% margin) upper bounds for {added} receiver(s).", type="positive")
                                        else:
                                            ui.notify("No modeled receiver DC power available; enter bounds in System → Power & Evidence.", type="warning")

                                    if any(owner in instances for owner in scope.missing_upper_owners):
                                        ui.button(
                                            "Adopt Modeled DC + 25% Margin (Eng. Judgment)",
                                            icon="bolt",
                                            on_click=_adopt_modeled_dc_margin,
                                        ).props("outline dense size=sm no-caps color=indigo").classes("my-0.5")
                                stale_unchanged = session.stale_unchanged_power_entries(
                                    cur_slot.slot_id,
                                    boundary_id=scope.boundary_id,
                                    case_id=scope.case_id,
                                    condition_id=scope.condition_id,
                                )
                                if stale_unchanged:
                                    def _reconfirm_scope(sc=scope) -> None:
                                        cnt = session.reconfirm_unchanged_suite_power_entries(
                                            cur_slot.slot_id,
                                            boundary_id=sc.boundary_id,
                                            case_id=sc.case_id,
                                            condition_id=sc.condition_id,
                                        )
                                        if cnt:
                                            ctx.on_schedule_suite_eval(cur_slot.slot_id)
                                            ui.notify(
                                                f"Re-confirmed unchanged DC power bound(s) for {cnt} receiver(s).",
                                                type="positive",
                                            )
                                    lbl_bits = ", ".join(
                                        f"{route_labels.get(e.owner_id or '', e.owner_id or '')} ({dc:g} W)"
                                        for e, dc in stale_unchanged
                                    )
                                    ui.button(
                                        f"Re-confirm unchanged DC power ({lbl_bits})",
                                        icon="verified",
                                        on_click=_reconfirm_scope,
                                    ).props("unelevated dense size=sm no-caps color=teal").classes("my-0.5")
                                if subtotal := nominal_power_subtotal_label(scope, owner_labels):
                                    ui.label(subtotal).classes("text-xs font-semibold text-amber-900")
                            next_action = chassis_power_next_action(
                                sel_row.status, sel_row.signed_margin,
                                adverse_nominal_subtotal=any(
                                    scope.nominal_subtotal_w is not None and scope.nominal_subtotal_w > scope.limit_w
                                    for scope in scopes
                                ),
                                value_kind=sel_row.details.get("value_kind"),
                            )
                        else:
                            next_action = sel_row.details.get("next_action")
                        if next_action:
                            ui.label(f"Next Action: {next_action}").classes("text-xs text-indigo-900 font-medium mt-0.5")
                        inadm = sel_row.details.get("inadmissible_pairs") or []
                        if inadm:
                            failures = defaultdict(list)
                            noise_diagnostics = defaultdict(list)
                            native_points = defaultdict(list)
                            for trace in rec.sample_traces:
                                if trace.requirement_id == sel_row.parent_requirement_id:
                                    for point in trace.points:
                                        if not point.plane_mapped and point.instance_id and point.interface_id:
                                            native_points[point.instance_id, point.interface_id].append(point)
                            interfaces = {item.interface_id: item for item in cur_slot.suite.interfaces}
                            for diagnostic in sel_row.details.get("noise_source_diagnostics", []):
                                noise_diagnostics[diagnostic["instance_id"]].append(diagnostic)
                            for pair in inadm:
                                key = (
                                    pair.get("instance_id"), pair.get("interface_id"), pair.get("status"),
                                    pair.get("reason"), tuple(pair.get("stage_ids") or ()),
                                )
                                failures[key].append(pair)
                            ui.label(f"Open or inadmissible coordinates · {len(inadm)} recorded").classes("text-xs font-bold")
                            if len(inadm) < sel_row.details.get("total_inadmissible_count", len(inadm)):
                                ui.label("This older run captured only a subset. Re-evaluate for the complete list.").classes("text-xs")
                            for (iid, ifid, status, reason, stage_ids), pairs in failures.items():
                                inst = instances.get(iid)
                                path_name = rec.instance_labels.get(iid, iid or "Unresolved path")
                                interface_name = rec.interface_labels.get(ifid, ifid or "")
                                first = pairs[0]
                                with ui.column().classes("w-full gap-1 border-t py-1"):
                                    inputs = rec.effective_member_inputs.get(f"{sel_row.service_id}:{iid}", {})
                                    display_pairs = pairs
                                    if status == "plane_unmapped" and inst:
                                        ui.label(f"{path_name} / {interface_name} · {len(pairs)} required centers").tooltip(
                                            f"{iid} / {ifid}"
                                        ).classes("text-xs font-semibold")
                                        native = inputs.get("native_plane_id") or inst.native_plane_id
                                        required = sel_row.plane_id
                                        ui.label(
                                            f"Required plane · {plane_names.get(required, required)} · "
                                            f"Native plane · {plane_names.get(native, native)}"
                                        ).tooltip(f"{required} / {native}").classes("text-xs text-slate-700")
                                        iface = interfaces.get(ifid)
                                        if iface and iface.driver_resource_id:
                                            driver = iface.driver_resource_id
                                            ui.label(f"Declared driver · {route_labels.get(driver, driver)}").tooltip(driver).classes("text-xs")
                                        ui.label(
                                            "Inspect native receiver evidence here. To establish performance upstream, "
                                            "confirm direct plane correspondence in System (if no intervening feeder/switch exists), "
                                            "or model the intervening RF path."
                                        ).classes("text-xs text-indigo-900")
                                        ui.button(
                                            "Confirm plane mapping in System",
                                            icon="settings_input_component",
                                            on_click=lambda: ctx.on_focus_suite_object("system", {
                                                "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                                "finding_id": sel_row.row_id, "finding_label": sel_row.scope_label,
                                                "baseline_record": rec,
                                            }),
                                        ).props("flat dense size=sm color=indigo no-caps")
                                        frequencies = {pair["freq_hz"] for pair in pairs}
                                        points = [point for point in native_points[iid, ifid] if point.freq_hz in frequencies]
                                        display_pairs = [
                                            {
                                                "freq_hz": point.freq_hz, "temp_c": point.temp_c,
                                                "reason": point.reason or ("Exact sample unavailable." if point.value is None else ""),
                                                **({"exploratory_value": point.value} if point.value is not None else {}),
                                            }
                                            for point in sorted(points, key=lambda p: (p.freq_hz, p.temp_c))
                                        ] or pairs
                                        blockers = list(dict.fromkeys(
                                            point.reason or ("Exact sample unavailable." if point.value is None else point.status)
                                            for point in points if point.status != "admissible"
                                        ))
                                        if getattr(requirement, "admit_estimated", True) is False and any(
                                            point.is_estimated and point.status == "admissible" for point in points
                                        ):
                                            blockers.append("Estimated inputs excluded by this requirement.")
                                        for blocker in blockers:
                                            ui.label(f"Additional native evidence blocker · {blocker}").classes("text-xs text-amber-900")
                                    else:
                                        ui.label(f"{path_name} {interface_name} · {len(pairs)} coordinates · {reason}").classes("text-xs")
                                    if status == "open_unverified_source" or (
                                        status == "plane_unmapped" and noise_diagnostics.get(iid)
                                    ):
                                        if inputs:
                                            source = str(inputs.get("source_mode", "unknown")).replace("_", " ")
                                            noise = str(inputs.get("noise_mode", "unknown")).replace("_", " ")
                                            ui.label(f"Effective source · {source} · Antenna noise · {noise}").classes("text-xs text-slate-600")
                                        diagnostics = noise_diagnostics[iid]
                                        if diagnostics:
                                            ui.label("Limiting stage-source comparisons from the evaluated cascade").classes("text-xs font-semibold")
                                        for item in diagnostics:
                                            scope, comparison = noise_source_diagnostic_lines(item)
                                            ui.label(f"{item['stage_label']} · {scope}").classes("text-xs")
                                            ui.label(comparison).classes("text-xs text-amber-900")
                                        ui.label(
                                            "Use noise parameters or evidence applicable to the source at the stage input. "
                                            "A matching impedance at the suite plane does not establish the source at downstream stages."
                                        ).classes("text-xs text-slate-700")
                                    if inst and status not in ("plane_unmapped", "route_unresolved"):
                                        for stage_id in stage_ids or (None,):
                                            captured = next((item for item in noise_diagnostics[iid] if item["stage_id"] == stage_id), None)
                                            point = captured or first
                                            name = captured["stage_label"] if captured else stage_id
                                            label = f"Open evidence for {name}" if stage_id else f"Inspect {path_name}"
                                            ui.button(
                                                label,
                                                on_click=lambda i=inst, pair=point, stage=stage_id, iface=ifid, d=captured: _open_receiver(
                                                    i.definition_id, i.instance_id, pair["freq_hz"], pair.get("temp_c"), stage,
                                                    interface_id=iface, diagnostic=d,
                                                ),
                                            ).props("flat dense size=sm no-caps").props.update({"aria-label": f"{label} in {path_name}"})
                                    has_exploratory = any("exploratory_value" in pair for pair in display_pairs)
                                    with ui.expansion("Show coordinates").classes("w-full"):
                                        coordinate_table = ui.table(
                                            columns=[
                                                {"name": "f", "label": "Frequency (MHz)", "field": "f"},
                                                {"name": "t", "label": "Temperature (°C)", "field": "t"},
                                                *([{"name": "v", "label": f"Exploratory ({sel_row.unit}) · excluded from verdict", "field": "v"}] if has_exploratory else []),
                                                *([{"name": "basis", "label": "Native evidence", "field": "basis"}] if status == "plane_unmapped" else []),
                                                *([{"name": "inspect", "label": "", "field": "inspect"}] if inst else []),
                                            ],
                                            rows=[
                                                {"id": idx, "f": frequency_mhz(pair["freq_hz"]), "t": pair.get("temp_c"),
                                                 "v": f"{pair['exploratory_value']:.4g}" if "exploratory_value" in pair else "—",
                                                 "basis": pair.get("reason") or "—"}
                                                for idx, pair in enumerate(display_pairs)
                                            ],
                                            row_key="id", pagination=10,
                                        ).props("dense flat").classes("w-full")
                                        if inst:
                                            _add_inspection_action(
                                                coordinate_table,
                                                lambda index, i=inst, iface=ifid, rows=display_pairs: _open_receiver(
                                                    i.definition_id, i.instance_id, rows[index]["freq_hz"], rows[index].get("temp_c"),
                                                    None, interface_id=iface,
                                                ),
                                            )

        @ui.refreshable
        def suite_members_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None:
                return
            suite = cur_slot.suite
            with ui.card().classes("w-full p-3"):
                ui.label("Installed Receiver Definitions & Instances").classes("text-sm font-bold text-slate-800 mb-1")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    for def_obj in suite.designs:
                        insts = [i for i in suite.instances if i.definition_id == def_obj.definition_id]
                        inst_lbl = ", ".join(i.instance_id for i in insts) or "none"
                        with ui.card().classes("p-2.5 border border-slate-200 bg-white min-w-[260px]"):
                            ui.label(f"{def_obj.label} ({def_obj.definition_id})").classes("text-xs font-bold text-slate-900")
                            ui.label(f"Instances: {inst_lbl}").classes("text-[11px] text-slate-600")
                            ui.button(
                                "Open in Member Workbench",
                                icon="open_in_new",
                                on_click=lambda did=def_obj.definition_id: ctx.on_drill_into_suite_member(
                                    cur_slot.slot_id, did
                                ),
                            ).props("flat dense size=sm no-caps color=primary").classes("mt-1")

        @ui.refreshable
        def suite_diagram_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            with ui.card().classes("w-full p-3"):
                ui.label("SystemSuite Routing & Architecture · All Evaluated Cases").classes("text-sm font-bold text-slate-800 mb-1")
                ui.html(render_suite_svg(rec), sanitize=False).classes("w-full overflow-x-auto")
                with ui.expansion("Routing intervals and crossover points").classes("w-full"):
                    brief = rec.frozen_brief or cur_slot.suite.brief
                    service_labels = {service.service_id: service.label for service in brief.services}
                    labels = {**rec.instance_labels, **rec.interface_labels}
                    for sid, route in rec.routing_by_service.items():
                        ui.label(service_labels.get(sid, sid)).classes("text-xs font-semibold")
                        for span in route.selected_spans:
                            ui.label(f"{route_span_label(span)} · {suite_path_label(rec, span['instance_id'], span['interface_id'])}").classes("text-xs")
                        for title, spans in (("Uncovered", route.uncovered_spans), ("Unresolved", route.unresolved_spans)):
                            for span in spans:
                                ui.label(f"{title} · {route_span_label(span)} · {route_reason_label(span.get('reason'), labels)}").classes("text-xs")
                        for seam in route.seams:
                            ui.label(f"Crossover · {suite_seam_label(rec, seam)}").classes("text-xs")

        def _sample_services(cur_slot: Any) -> dict[str, str]:
            traced = {trace.service_id for trace in cur_slot.last_record.sample_traces}
            return {
                svc.service_id: f"{svc.label} ({svc.service_id})"
                for svc in cur_slot.suite.brief.services if svc.service_id in traced
                and (cur_slot.active_case_id is None or svc.case_id == cur_slot.active_case_id)
            }

        def _update_plots() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            svc_ids = _sample_services(cur_slot)
            if svc_ids and plot_refs["sampled"] is not None:
                if cur_st["service_id"] not in svc_ids:
                    cur_st["service_id"] = (
                        cur_slot.active_service_id if cur_slot.active_service_id in svc_ids else next(iter(svc_ids))
                    )
                all_plot_traces = [*rec.sample_traces, *rec.diagnostic_traces]
                metrics = sorted({t.metric for t in all_plot_traces if t.service_id == cur_st["service_id"]})
                if cur_st["metric"] not in metrics:
                    cur_st["metric"] = metrics[0]
                t_val = None if cur_st["temp_c"] == "all" else float(cur_st["temp_c"])
                fig = plot_suite_sampled_metric(
                    rec,
                    cur_st["service_id"],
                    cur_st["metric"],
                    temp_c=t_val,
                    include_unmapped_native=bool(cur_st["include_unmapped"]),
                    include_exploratory=bool(cur_st.get("include_exploratory", False)),
                    log_freq=bool(cur_st.get("log_freq", False)),
                )
                plot_refs["sampled"].update_figure(fig)
            elif plot_refs["sampled"] is not None:
                plot_refs["sampled"].update_figure(plot_empty_state("Sampled Performance", "No sampled traces recorded."))

            if rec.power_summaries and plot_refs["power"] is not None:
                plot_refs["power"].update_figure(plot_suite_chassis_power(rec))
            elif plot_refs["power"] is not None:
                plot_refs["power"].update_figure(plot_empty_state("Chassis Power", "No chassis power scopes evaluated."))
            for key in ("sampled_text", "power_text", "power_badges"):
                if refresh := plot_refs.get(key):
                    refresh()

        def _plot_signature(cur_slot: Any) -> tuple[Any, ...] | None:
            if cur_slot is None or cur_slot.last_record is None:
                return None
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            svc_ids = _sample_services(cur_slot)
            sel_svc = cur_st["service_id"] if cur_st["service_id"] in svc_ids else (
                cur_slot.active_service_id if cur_slot.active_service_id in svc_ids else next(iter(svc_ids), None)
            )
            all_plot_traces = [*rec.sample_traces, *rec.diagnostic_traces]
            metrics = tuple(sorted({t.metric for t in all_plot_traces if sel_svc and t.service_id == sel_svc}))
            sel_metric = cur_st["metric"] if cur_st["metric"] in metrics else (metrics[0] if metrics else None)
            temps = tuple(sorted({
                t.temp_c for t in all_plot_traces if sel_svc and t.service_id == sel_svc and t.metric == sel_metric
            }))
            return (tuple(svc_ids.items()), metrics, temps, bool(rec.power_summaries))

        @ui.refreshable
        def suite_plot_controls_and_cards() -> None:
            cur_slot = session.active_suite_slot
            plot_refs["sampled"] = None
            plot_refs["power"] = None
            plot_refs["power_badges"] = None
            plot_refs["sampled_text"] = None
            plot_refs["power_text"] = None
            plot_refs["signature"] = None
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            svc_ids = _sample_services(cur_slot)
            plot_refs["signature"] = _plot_signature(cur_slot)
            with ui.column().classes("w-full gap-2"):
                if svc_ids:
                    if cur_st["service_id"] not in svc_ids:
                        cur_st["service_id"] = (
                            cur_slot.active_service_id if cur_slot.active_service_id in svc_ids else next(iter(svc_ids))
                        )
                    all_plot_traces = [*rec.sample_traces, *rec.diagnostic_traces]
                    metrics = sorted({t.metric for t in all_plot_traces if t.service_id == cur_st["service_id"]})
                    if cur_st["metric"] not in metrics:
                        cur_st["metric"] = "MDS" if "MDS" in metrics else metrics[0]
                    metric_labels = {
                        "MDS": "MDS",
                        "SFDR3": "SFDR3",
                        "NF_IEEE": "NF (IEEE)",
                        "G_T": "Gain (G_T)",
                        "IMAGE_REJECTION": "Image Rejection (dB)",
                    }
                    metric_opts = {m: metric_labels.get(m, m) for m in metrics}
                    temps = sorted(
                        {t.temp_c for t in all_plot_traces if t.service_id == cur_st["service_id"] and t.metric == cur_st["metric"]}
                    )
                    temp_opts: dict[str, str] = {"all": "All Corners"}
                    for t in temps:
                        temp_opts[str(t)] = f"{t:+g} °C"
                    if cur_st["temp_c"] not in temp_opts:
                        cur_st["temp_c"] = "all"

                    with ui.card().classes("w-full p-2.5"):
                        with ui.row().classes("w-full items-center gap-2 flex-wrap mb-1"):
                            ui.select(
                                options=svc_ids,
                                value=cur_st["service_id"],
                                label="Plot service",
                                on_change=lambda e: (cur_st.__setitem__("service_id", str(e.value)), cur_st.__setitem__("temp_c", "all"), suite_plot_controls_and_cards.refresh()),
                            ).props("outlined dense").classes("min-w-56")
                            ui.select(
                                options=metric_opts,
                                value=cur_st["metric"],
                                label="Metric",
                                on_change=lambda e: (cur_st.__setitem__("metric", str(e.value)), cur_st.__setitem__("temp_c", "all"), suite_plot_controls_and_cards.refresh()),
                            ).props("outlined dense").classes("w-44")
                            ui.select(
                                options=temp_opts,
                                value=cur_st["temp_c"],
                                label="Corner",
                                on_change=lambda e: (cur_st.__setitem__("temp_c", str(e.value)), _update_plots()),
                            ).props("outlined dense").classes("w-32")
                            ui.checkbox(
                                "Log Freq",
                                value=bool(cur_st.get("log_freq", False)),
                                on_change=lambda e: (cur_st.__setitem__("log_freq", bool(e.value)), _update_plots()),
                            ).classes("text-xs")
                            ui.checkbox(
                                "Show unmapped native",
                                value=bool(cur_st["include_unmapped"]),
                                on_change=lambda e: (cur_st.__setitem__("include_unmapped", bool(e.value)), _update_plots()),
                            ).classes("text-xs")
                            ui.checkbox(
                                "Show exploratory (excluded)",
                                value=bool(cur_st.get("include_exploratory", False)),
                                on_change=lambda e: (cur_st.__setitem__("include_exploratory", bool(e.value)), _update_plots()),
                            ).classes("text-xs").tooltip("Overlay excluded/provisional samples as dashed curves (never affects governing verdicts).")
                        sel_traces = [
                            t for t in all_plot_traces
                            if t.service_id == cur_st["service_id"] and t.metric == cur_st["metric"]
                        ]
                        n_unmapped = sum(
                            1 for t in sel_traces for pt in t.points if not pt.plane_mapped
                        )
                        n_mapped = sum(
                            1 for t in sel_traces for pt in t.points if pt.plane_mapped
                        )
                        if n_unmapped > 0 and n_mapped == 0 and not cur_st["include_unmapped"]:
                            with ui.row().classes(
                                "w-full items-center justify-between gap-2 px-2.5 py-1.5 mb-1.5 bg-amber-50 border border-amber-200 rounded flex-wrap"
                            ):
                                ui.label(
                                    f"No mapped samples yet ({n_unmapped} native samples awaiting physical plane mapping to the RF reference plane)."
                                ).classes("text-xs text-amber-950")
                                with ui.row().classes("items-center gap-1.5"):
                                    ui.button(
                                        "Preview Unmapped Native Curves",
                                        icon="visibility",
                                        on_click=lambda: (
                                            cur_st.__setitem__("include_unmapped", True),
                                            suite_plot_controls_and_cards.refresh(),
                                        ),
                                    ).props("outline dense size=sm no-caps color=amber-9")
                                    ui.button(
                                        "Map Planes in System",
                                        icon="cable",
                                        on_click=lambda: (
                                            ctx.on_select_suite_system_subtab("planes"),
                                            ctx.on_focus_suite_object("system", {"anchor": "suite-plane-mapping"}),
                                        ),
                                    ).props("unelevated dense size=sm no-caps color=primary")
                        t_val = None if cur_st["temp_c"] == "all" else float(cur_st["temp_c"])
                        fig = plot_suite_sampled_metric(
                            rec,
                            cur_st["service_id"],
                            cur_st["metric"],
                            temp_c=t_val,
                            include_unmapped_native=bool(cur_st["include_unmapped"]),
                            include_exploratory=bool(cur_st.get("include_exploratory", False)),
                            log_freq=bool(cur_st.get("log_freq", False)),
                        )
                        plot_refs["sampled"] = ui.plotly(fig).classes("w-full h-80")
                        with ui.expansion("Sampled values and scope").classes("w-full") as sampled_details:
                            @ui.refreshable
                            def _sampled_text() -> None:
                                record = cur_slot.last_record
                                if not sampled_details.value or record is None:
                                    return
                                traces = [trace for trace in (*record.sample_traces, *record.diagnostic_traces) if (
                                    trace.service_id == cur_st["service_id"] and trace.metric == cur_st["metric"]
                                    and (cur_st["temp_c"] == "all" or trace.temp_c == float(cur_st["temp_c"]))
                                )]
                                finding_rows = {row.parent_requirement_id: row for row in (
                                    *record.governing_rows, *record.diagnostic_rows, *record.exploratory_rows,
                                ) if row.method == "sampled_target" and row.service_id == cur_st["service_id"]}
                                instances = {inst.instance_id: inst for inst in cur_slot.suite.instances}
                                brief = record.frozen_brief or cur_slot.suite.brief
                                policy = {req.requirement_id: req.admit_estimated for req in brief.requirements if req.method == "sampled_target"}
                                values = []
                                inspect_points = {}
                                for trace in traces:
                                    finding = finding_rows.get(trace.requirement_id)
                                    for point in trace.points:
                                        if not point.plane_mapped and not cur_st["include_unmapped"]:
                                            continue
                                        admission = "Admissible" if point.status == "admissible" else "Exploratory · excluded"
                                        reason = point.reason
                                        if not point.plane_mapped:
                                            admission = "Native plane · excluded"
                                        elif point.value is None:
                                            admission = "No value"
                                        elif point.is_estimated and point.status == "admissible":
                                            if policy.get(trace.requirement_id, True):
                                                admission += " · estimated"
                                            else:
                                                admission = "Exploratory · excluded"
                                                reason = "Estimated inputs excluded by this requirement."
                                        idx = len(values)
                                        if finding is not None and point.instance_id in instances and point.interface_id:
                                            inspect_points[idx] = (finding, point)
                                        values.append({
                                            "id": idx, "scope": finding.scope_label if finding else trace.requirement_id,
                                            "f": frequency_mhz(point.freq_hz), "t": f"{point.temp_c:+g}",
                                            "path": suite_path_label(record, point.instance_id, point.interface_id)
                                            if point.instance_id and point.interface_id else "—",
                                            "v": f"{point.value:.5g} {trace.unit}" if point.value is not None else "—",
                                            "basis": admission, "reason": reason or "—",
                                            "inspectable": idx in inspect_points,
                                        })
                                table = ui.table(
                                    columns=[{"name": name, "field": name, "label": label, "align": "left"}
                                             for name, label in (("scope", "Requirement"), ("f", "MHz"), ("t", "°C"),
                                                                 ("path", "Path"), ("v", "Value"), ("basis", "Basis"),
                                                                 ("reason", "Reason"), ("inspect", ""))],
                                    rows=values, row_key="id", pagination=10,
                                ).props("dense flat wrap-cells").classes("w-full")

                                def inspect_sample(index: int) -> None:
                                    if index not in inspect_points:
                                        return
                                    finding, point = inspect_points[index]
                                    instance = instances[point.instance_id]
                                    ctx.on_focus_suite_object("receivers", {
                                        "definition_id": instance.definition_id,
                                        "instance_id": point.instance_id, "interface_id": point.interface_id,
                                        "case_id": finding.case_id, "service_id": finding.service_id,
                                        "condition_id": finding.limiting_condition_id,
                                        "freq_hz": point.freq_hz, "temp_c": point.temp_c,
                                        "finding_id": finding.row_id, "finding_label": finding.scope_label,
                                        "baseline_record": record,
                                    })

                                _add_inspection_action(table, inspect_sample)

                            _sampled_text()
                            sampled_details.on_value_change(lambda _: _sampled_text.refresh())
                            plot_refs["sampled_text"] = _sampled_text.refresh

                else:
                    ui.label("No sampled traces in the selected case.").classes("text-xs text-slate-600 py-2")

                if rec.power_summaries:
                    with ui.card().classes("w-full p-2.5"):
                        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap mb-1"):
                            ui.label("Chassis Power Summary · All Evaluated Cases").classes("text-xs font-bold text-slate-800")

                            @ui.refreshable
                            def _power_summary_badges() -> None:
                                sl_p = session.active_suite_slot
                                rec_p = sl_p.last_record if sl_p is not None else None
                                if rec_p is None:
                                    return
                                with ui.row().classes("items-center gap-1.5 flex-wrap"):
                                    for p_sc in rec_p.power_summaries:
                                        hi_w = p_sc.upper_bound_w
                                        lim_w = p_sc.limit_w
                                        if hi_w is not None:
                                            p_txt = f"Upper {hi_w:.1f} W / {lim_w:g} W ({suite_status_label(p_sc.status)})"
                                        elif p_sc.nominal_estimate_w is not None:
                                            p_txt = f"Upper Unknown · Nominal {p_sc.nominal_estimate_w:.1f} W / {lim_w:g} W"
                                        elif p_sc.nominal_subtotal_w is not None:
                                            n_miss = len(p_sc.missing_nominal_owners)
                                            p_txt = (
                                                f"Upper Unknown · Partial Subtotal {p_sc.nominal_subtotal_w:.1f} W "
                                                f"({n_miss} owner{'s' if n_miss != 1 else ''} missing/stale) / {lim_w:g} W"
                                            )
                                        else:
                                            p_txt = f"Upper Unknown / {lim_w:g} W"
                                        p_col = "positive" if p_sc.status == ComplianceStatus.PASS else (
                                            "negative" if p_sc.status == ComplianceStatus.FAIL else (
                                                "amber-3" if p_sc.status == ComplianceStatus.PROVISIONAL_ESTIMATED else "blue-grey-8"
                                            )
                                        )
                                        p_tcol = "dark" if p_col == "amber-3" else "white"
                                        ui.badge(p_txt, color=p_col, text_color=p_tcol).props("dense")

                            _power_summary_badges()
                            plot_refs["power_badges"] = _power_summary_badges.refresh
                        fig_p = plot_suite_chassis_power(rec)
                        plot_refs["power"] = ui.plotly(fig_p).classes("w-full h-[340px]")
                        with ui.expansion("Chassis power values by condition").classes("w-full") as power_details:
                            @ui.refreshable
                            def _power_text() -> None:
                                record = cur_slot.last_record
                                if not power_details.value or record is None:
                                    return
                                brief = record.frozen_brief or cur_slot.suite.brief
                                labels = {(case.case_id, condition.condition_id): f"{case.label} / {condition.label}"
                                          for case in brief.cases for condition in case.conditions}
                                rows = [
                                    {"id": idx, "scope": labels.get((scope.case_id, scope.condition_id), scope.condition_id),
                                     "lower": scope.lower_bound_w, "upper": scope.upper_bound_w,
                                     "nominal": scope.nominal_estimate_w, "subtotal": scope.nominal_subtotal_w, "limit": scope.limit_w,
                                     "status": suite_status_label(scope.status)}
                                    for idx, scope in enumerate(record.power_summaries)
                                ]
                                has_subtotal = any(scope.nominal_subtotal_w is not None for scope in record.power_summaries)
                                p_cols_spec = [
                                    ("scope", "Condition"),
                                    ("lower", "Lower (W)"),
                                    ("upper", "Upper (W)"),
                                    ("nominal", "Nominal (W)"),
                                    *([("subtotal", "Incomplete Subtotal (W)")] if has_subtotal else []),
                                    ("limit", "Limit (W)"),
                                    ("status", "Status"),
                                ]
                                ui.table(
                                    columns=[{"name": name, "field": name, "label": label, "align": "left"}
                                             for name, label in p_cols_spec],
                                    rows=rows, row_key="id", pagination=10,
                                ).props("dense flat wrap-cells").classes("w-full")

                            _power_text()
                            power_details.on_value_change(lambda _: _power_text.refresh())
                            plot_refs["power_text"] = _power_text.refresh

        @ui.refreshable
        def suite_incomplete_brief_banner() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None:
                return
            clauses = list(cur_slot.suite.brief.unmapped_clauses)
            if not clauses:
                return
            with ui.card().classes("w-full p-2.5 bg-amber-50 border border-amber-300"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    ui.label(
                        f"Incomplete Brief Mapping: {len(clauses)} unmapped/unconfirmed source clause(s) remain outside configured requirement checks."
                    ).classes("text-xs font-bold text-amber-900")
                    ui.button(
                        "Review Unmapped Clauses in Brief",
                        icon="edit_note",
                        on_click=lambda: ctx.on_focus_suite_object("brief", {}),
                    ).props("outline dense size=sm no-caps color=warning")
                for cl in clauses[:3]:
                    ui.label(
                        f"• {cl.clause_id}: {cl.raw_text}" + (f" (src={cl.source_ref})" if cl.source_ref else "")
                    ).classes("text-[11px] text-amber-900 ml-2")

        @ui.refreshable
        def suite_advisories_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            if not rec.warnings:
                return
            with ui.expansion(
                f"Member & Evaluation Advisories ({len(rec.warnings)} — Non-Governing)",
                icon="warning_amber",
                value=len(rec.warnings) <= 4,
            ).classes("w-full bg-amber-50/70 border border-amber-300 rounded"):
                with ui.column().classes("w-full p-2 gap-1"):
                    for warn_txt in rec.warnings[:25]:
                        ui.label(f"• {warn_txt}").classes("text-xs text-amber-950")
                    if len(rec.warnings) > 25:
                        ui.label(f"… and {len(rec.warnings) - 25} more advisory warning(s).").classes("text-[11px] text-amber-900")

        suite_status_bar()
        suite_incomplete_brief_banner()
        suite_findings_panel()
        suite_diagram_panel()
        suite_plot_controls_and_cards()
        suite_members_panel()

        with ui.row().classes("w-full items-center justify-between gap-2 bg-slate-50 border border-slate-200 rounded px-3 py-2 flex-wrap"):
            ui.label(
                "Chassis Power Entries, Window Observations, and Joint Acquisition Declarations are authored in System."
            ).classes("text-xs text-slate-700")
            with ui.row().classes("items-center gap-2"):
                ui.button(
                    "Manage Power & Evidence in System",
                    icon="fact_check",
                    on_click=lambda: ctx.on_focus_suite_object("system", {"anchor": "suite-power-evidence"}),
                ).props("outline dense size=sm color=primary no-caps")
                ui.button(
                    "Back to finding", icon="arrow_upward",
                    on_click=lambda: ui.run_javascript("window.__coredeFocusSuite('suite-finding-inspector')"),
                ).props("flat dense size=sm no-caps")

        def _refresh_status() -> None:
            if not shell_pending:
                suite_status_bar.refresh()

        ctx.suite_status_refreshers[:] = [_refresh_status]

        def _refresh_results_in_place() -> None:
            suite_status_bar.refresh()
            suite_incomplete_brief_banner.refresh()
            suite_findings_panel.refresh()
            suite_advisories_panel.refresh()
            suite_diagram_panel.refresh()
            cur_slot = session.active_suite_slot
            cur_sig = _plot_signature(cur_slot)
            if (
                (plot_refs["sampled"] is not None or plot_refs["power"] is not None)
                and cur_sig is not None
                and cur_sig == plot_refs["signature"]
            ):
                _update_plots()
            else:
                suite_plot_controls_and_cards.refresh()
            suite_members_panel.refresh()

        refresh_results = _refresh_results_in_place

    suite_empty_or_shell()

    def select_finding(row_id: str) -> None:
        slot = session.active_suite_slot
        if slot is not None:
            state = _get_state(slot.slot_id)
            state.update(selected_row_id=row_id, returning_to_finding=True)
            _refresh()

    ctx.on_select_suite_finding = select_finding

    def _refresh() -> None:
        nonlocal shell_pending
        if shell_pending:
            return
        s_slot = session.active_suite_slot
        context = (s_slot.slot_id, s_slot.active_case_id, s_slot.active_service_id) if s_slot else None
        if shell_context != context:
            shell_pending = True
            suite_empty_or_shell.refresh()
        elif refresh_results is not None:
            refresh_results()

    return _refresh
