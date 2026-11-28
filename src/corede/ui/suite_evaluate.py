"""SystemSuite Evaluate Workspace — Case-aware Findings Matrix, Finding Details, Plots & Evidence Repair (UX-06, UX-08).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any

from nicegui import ui

from corede.engine import ComplianceStatus, SuitePowerScopeSummary, reduce_suite_statuses
from corede.render import (
    plot_empty_state,
    plot_suite_chassis_power,
    plot_suite_sampled_metric,
    render_suite_svg,
)
from corede.ui.suite_evidence import build_suite_evidence_panel
from corede.ui.toolbar import WorkbenchUIContext

_STATUS_LABELS = {
    ComplianceStatus.UNEVALUATED: "Open",
    ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH: "Open · scope mismatch",
    ComplianceStatus.PROVISIONAL_EXTRAPOLATED: "Provisional · extrapolated",
    ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE: "Provisional · partial coverage",
    ComplianceStatus.PROVISIONAL_ESTIMATED: "Provisional · estimated",
}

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
        return scope.nominal_estimate_w
    return None


def build_suite_evaluate_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Evaluate workspace with incremental refresh islands and return its refresh callable."""
    session = ctx.session
    ui_state_by_slot: dict[str, dict[str, Any]] = {}
    plot_refs: dict[str, Any] = {"sampled": None, "power": None, "context": None}

    def _get_state(slot_id: str) -> dict[str, Any]:
        st = ui_state_by_slot.get(slot_id)
        if st is None:
            st = {
                "case_filter": "selected",
                "role_filter": "governing",
                "status_filter": "all",
                "selected_row_id": None,
                "service_id": None,
                "metric": None,
                "temp_c": "all",
                "include_unmapped": False,
            }
            ui_state_by_slot[slot_id] = st
        return st

    @ui.refreshable
    def suite_empty_or_shell() -> None:
        s_slot = session.active_suite_slot
        if s_slot is None:
            plot_refs["sampled"] = None
            plot_refs["power"] = None
            plot_refs["context"] = None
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
                            color_map = {"PASS": "positive", "FAIL": "negative", "INVALID": "negative"}
                            ui.badge(
                                rec.overall_status.value,
                                color=color_map.get(rec.overall_status.value, "warning"),
                            ).props("dense")
                            counts = {
                                "fail": sum(
                                    1 for r in rec.governing_rows if r.status in (ComplianceStatus.FAIL, ComplianceStatus.INVALID)
                                ),
                                "open": sum(
                                    1
                                    for r in rec.governing_rows
                                    if r.status in (ComplianceStatus.UNEVALUATED, ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH)
                                ),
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
                            ui.label(
                                f"{counts['fail']} failed · {counts['open']} open · {counts['prov']} provisional · {counts['pass']} passed"
                            ).classes("text-[11px] text-slate-600")
                            ui.label(f"Run: {rec.suite_run_id[:12]}").classes("text-xs font-mono text-slate-600")

                            j_lbl = "Export Stale Run JSON" if exp_ctx.is_stale else "Export Reviewed Run JSON"
                            h_lbl = "Export Stale Run HTML" if exp_ctx.is_stale else "Export Offline Review HTML"
                            exp_col = "orange" if exp_ctx.is_stale else "primary"
                            ui.button(
                                j_lbl,
                                icon="download",
                                on_click=lambda: (
                                    lambda txt, fn: ui.download(txt.encode("utf-8"), filename=fn)
                                )(*session.build_suite_result_json(cur_slot.slot_id)),
                            ).props(f"outline dense size=sm no-caps color={exp_col}")
                            ui.button(
                                h_lbl,
                                icon="description",
                                on_click=lambda: (
                                    lambda h, fn: ui.download(h.encode("utf-8"), filename=fn)
                                )(*session.build_suite_report_html(cur_slot.slot_id)),
                            ).props(f"outline dense size=sm no-caps color={exp_col}")
                        ui.button(
                            "Re-evaluate",
                            icon="refresh",
                            on_click=lambda: ctx.on_schedule_suite_eval(cur_slot.slot_id),
                        ).props("unelevated color=primary dense size=sm no-caps")

                if cur_slot.last_error:
                    ui.label(f"Evaluation Error (Draft Repair Mode): {cur_slot.last_error}").classes(
                        "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mt-2 w-full"
                    )

        @ui.refreshable
        def suite_findings_panel() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            active_cid = cur_slot.active_case_id
            selected_case = cur_st["case_filter"] == "selected" and active_cid is not None
            case_names = {c.case_id: c.label for c in cur_slot.suite.brief.cases}
            service_names = {svc.service_id: svc.label for svc in cur_slot.suite.brief.services}

            with ui.card().classes("w-full p-3"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-1"):
                    ui.label("Requirements & Obligations Matrix").classes(
                        "text-sm font-bold text-slate-800"
                    )
                    with ui.row().classes("items-center gap-1.5 flex-wrap"):
                        ui.select(
                            options={"selected": f"Selected Case ({case_names.get(active_cid, active_cid) or 'all'})", "all": "All Cases"},
                            value=cur_st["case_filter"],
                            label="Case Scope",
                            on_change=lambda e: (
                                cur_st.__setitem__("case_filter", str(e.value)),
                                suite_findings_panel.refresh(),
                            ),
                        ).props("outlined dense").classes("w-48")
                        ui.select(
                            options={
                                "governing": f"Governing ({len(rec.governing_rows)})",
                                "diagnostic": f"Diagnostic ({len(rec.diagnostic_rows)})",
                                "exploratory": f"Exploratory ({len(rec.exploratory_rows)})",
                                "all": "All Roles",
                            },
                            value=cur_st["role_filter"],
                            label="Role",
                            on_change=lambda e: (
                                cur_st.__setitem__("role_filter", str(e.value)),
                                suite_findings_panel.refresh(),
                            ),
                        ).props("outlined dense").classes("w-44")
                        ui.select(
                            options={"all": "All Statuses", "issues": "Failed / Open / Provisional", "pass": "Passing Only"},
                            value=cur_st["status_filter"],
                            label="Status",
                            on_change=lambda e: (
                                cur_st.__setitem__("status_filter", str(e.value)),
                                suite_findings_panel.refresh(),
                            ),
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
                                "qualification": {
                                    ComplianceStatus.PASS: "supported", ComplianceStatus.FAIL: "supported",
                                    ComplianceStatus.PROVISIONAL_ESTIMATED: "assumption_qualified",
                                }.get(status, "incomplete"),
                                "details": {**row.details, "value_kind": representative.value_kind},
                            }))
                        elif row.case_id in (active_cid, None):
                            case_rows.append(row)
                    raw_rows = case_rows
                if cur_st["status_filter"] == "issues":
                    raw_rows = [r for r in raw_rows if r.status not in (ComplianceStatus.PASS, ComplianceStatus.NOT_APPLICABLE)]
                elif cur_st["status_filter"] == "pass":
                    raw_rows = [r for r in raw_rows if r.status == ComplianceStatus.PASS]

                sorted_rows = sorted(raw_rows, key=lambda r: (_SEVERITY_ORDER.get(r.status, 99), r.row_id))
                cols = [
                    {"name": "scope_label", "label": "Requirement", "field": "scope_label", "align": "left"},
                    {"name": "case_svc", "label": "Case / Service / Plane", "field": "case_svc", "align": "left"},
                    {"name": "status", "label": "Status", "field": "status", "align": "left"},
                    {"name": "value", "label": "Value", "field": "value", "align": "right"},
                    {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                    {"name": "margin", "label": "Margin", "field": "margin", "align": "right"},
                    {"name": "reason", "label": "Notes / Open Reason", "field": "reason", "align": "left"},
                    {"name": "details", "label": "", "field": "row_id", "align": "right"},
                ]
                for col in cols:
                    if col["name"] not in ("scope_label", "status", "details"):
                        col.update(classes="suite-findings-extra", headerClasses="suite-findings-extra")
                rows_data = []
                for r in sorted_rows:
                    val_str = f"{r.value:.4g} {r.unit or ''}".strip() if r.value is not None else "n/a"
                    if r.method == "chassis_power" and r.value is not None:
                        vk = r.details.get("value_kind")
                        if vk == "lower_subtotal_incomplete":
                            val_str += " (lower subtotal)"
                        elif vk == "nominal_estimate":
                            val_str += " (nominal est.)"
                    rows_data.append(
                        {
                            "row_id": r.row_id,
                            "scope_label": f"{r.scope_label} [{r.row_id}]",
                            "case_svc": " / ".join(x for x in (
                                case_names.get(r.case_id, r.case_id), service_names.get(r.service_id, r.service_id), r.plane_id
                            ) if x) or "—",
                            "status": _STATUS_LABELS.get(r.status, r.status.value.replace("_", " ").capitalize()),
                            "value": val_str,
                            "limit": f"{r.limit:.4g} {r.unit or ''}".strip() if r.limit is not None else "n/a",
                            "margin": f"{r.signed_margin:+.4g}" if r.signed_margin is not None else "n/a",
                            "reason": r.reason,
                        }
                    )
                tbl = ui.table(
                    columns=cols, rows=rows_data, row_key="row_id",
                    pagination={"rowsPerPage": 0},
                ).props("dense flat bordered wrap-cells hide-bottom").classes("w-full min-w-0 suite-findings-table")
                tbl.add_slot("body-cell-details", """
                    <q-td :props="props">
                        <q-btn flat dense no-caps color="primary" label="Details"
                            :aria-label="'Details for ' + props.row.scope_label"
                            @click.stop="$parent.$emit('findingDetails', props.row.row_id)" />
                    </q-td>
                """)

                def _choose_finding(row_id: str, *, move_focus: bool) -> None:
                    cur_st["selected_row_id"] = row_id
                    suite_findings_panel.refresh()
                    if move_focus:
                        ui.run_javascript("""
                            requestAnimationFrame(() => requestAnimationFrame(() =>
                                document.getElementById('suite-finding-inspector')?.focus()))
                        """)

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
                sel_row = next((r for r in sorted_rows if r.row_id == sel_rid), sorted_rows[0] if sorted_rows else None)
                if sel_row is not None:
                    with ui.card().classes("w-full p-2.5 mt-2 bg-slate-50 border border-slate-200"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                            ui.label(f"Finding Details: {sel_row.scope_label} ({sel_row.row_id})").props(
                                'id=suite-finding-inspector tabindex=-1 role=heading aria-level=3'
                            ).classes("text-xs font-bold text-slate-900 focus-visible:outline focus-visible:outline-indigo-700")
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
                                if sel_row.method in ("allocated_centers", "tuner_assignment", "joint_acquisition", "static_handoff") or sel_row.details.get("plane_unmapped_instances"):
                                    ui.button(
                                        "Inspect routing and configuration", icon="alt_route",
                                        on_click=lambda: ctx.on_focus_suite_object("system", {
                                            "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                            "anchor": "suite-routes",
                                        }),
                                    ).props("outline dense size=sm no-caps")
                                for methods, label, anchor in (
                                    (("chassis_power",), "Review chassis power evidence", "suite-power-evidence"),
                                    (("instantaneous_window", "static_handoff"), "Review window observations", "suite-window-evidence"),
                                    (("joint_acquisition",), "Review joint declarations", "suite-joint-evidence"),
                                ):
                                    if sel_row.method in methods:
                                        ui.button(
                                            label, icon="fact_check",
                                            on_click=lambda section=anchor: ui.run_javascript(
                                                f"document.getElementById({json.dumps(section)})?.scrollIntoView({{block:'start'}})"
                                            ),
                                        ).props("outline dense size=sm no-caps")
                                if sel_row.method == "external_obligation":
                                    ui.button(
                                        "Review brief obligation",
                                        on_click=lambda: ctx.on_focus_suite_object("brief", {"anchor": "suite-brief-requirements"}),
                                    ).props("outline dense size=sm no-caps")

                        def _open_receiver(definition_id: str, instance_id: str, freq_hz: float | None,
                                           temp_c: float | None, stage_id: str | None) -> None:
                            ctx.on_focus_suite_object("receivers", {
                                "definition_id": definition_id, "instance_id": instance_id,
                                "case_id": sel_row.case_id, "service_id": sel_row.service_id,
                                "freq_hz": freq_hz, "temp_c": temp_c, "stage_id": stage_id,
                            })

                        ui.label(f"Basis / Qualification: {sel_row.qualification} | Method: {sel_row.method}").classes("text-[11px] text-slate-700")
                        if sel_row.details.get("required_scope_summary"):
                            ui.label(f"Required Scope: {sel_row.details['required_scope_summary']}").classes("text-[11px] text-slate-700")
                        if sel_row.details.get("evaluated_scope_summary"):
                            ui.label(f"Evaluated Scope: {sel_row.details['evaluated_scope_summary']}").classes("text-[11px] text-slate-700")
                        if sel_row.limiting_freq_hz is not None:
                            ui.label(
                                f"Limiting Coordinate: {sel_row.limiting_freq_hz / 1e6:.6f} MHz"
                                + (f" @ {sel_row.limiting_temp_c:+g} °C" if sel_row.limiting_temp_c is not None else "")
                                + (f" ({sel_row.instance_id}/{sel_row.interface_id})" if sel_row.instance_id else "")
                            ).classes("text-[11px] font-semibold text-slate-800")
                        if sel_row.method == "chassis_power":
                            aggregate = next((row for row in rec.governing_rows if row.row_id == sel_row.row_id), None)
                            if selected_case and aggregate is not None:
                                ui.label(f"Across required cases · {aggregate.status.value} · {aggregate.reason}").classes("text-xs text-slate-600")
                            for scope in scopes_by_requirement[sel_row.parent_requirement_id]:
                                ui.label(
                                    f"{case_names.get(scope.case_id, scope.case_id)} · {scope.condition_id} · {scope.status.value} · {scope.reason}"
                                ).classes("text-xs text-slate-800")
                        if sel_row.details.get("next_action"):
                            ui.label(f"Next Action: {sel_row.details['next_action']}").classes("text-xs text-indigo-900 font-medium mt-0.5")
                        inadm = sel_row.details.get("inadmissible_pairs") or []
                        if inadm:
                            ui.label(
                                f"Inadmissible / Open Coordinates ({sel_row.details.get('total_inadmissible_count', len(inadm))} total, showing {min(5, len(inadm))}):"
                            ).classes("text-[11px] font-bold text-amber-900 mt-1")
                            for ip in inadm[:5]:
                                f_m = ip["freq_hz"] / 1e6
                                t_s = f"{ip['temp_c']:+g}°C" if ip.get("temp_c") is not None else "all"
                                with ui.row().classes("w-full items-center gap-2 flex-wrap ml-2"):
                                    inst = instances.get(ip.get("instance_id"))
                                    path_label = inst.label if inst else "No resolved receiver"
                                    ui.label(
                                        f"{f_m:.4f} MHz ({t_s}) · {path_label} · {ip.get('reason')}"
                                    ).classes("text-[11px] text-slate-700")
                                    if inst and ip.get("status") not in {"plane_unmapped", "route_unresolved"}:
                                        stage_ids = ip.get("stage_ids") or ([ip["stage_id"]] if ip.get("stage_id") else [None])
                                        for stage_id in stage_ids:
                                            ui.button(
                                                f"Inspect stage {stage_id}" if stage_id else f"Inspect {path_label}",
                                                on_click=lambda i=inst, pair=ip, stage=stage_id: _open_receiver(
                                                    i.definition_id, i.instance_id, pair["freq_hz"], pair.get("temp_c"), stage,
                                                ),
                                            ).props("flat dense size=sm no-caps")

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
            with ui.card().classes("w-full p-3"):
                ui.label("SystemSuite Routing & Architecture · All Evaluated Cases").classes("text-sm font-bold text-slate-800 mb-1")
                ui.html(render_suite_svg(cur_slot.last_record), sanitize=False).classes("w-full overflow-x-auto")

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
                metrics = sorted({t.metric for t in rec.sample_traces if t.service_id == cur_st["service_id"]})
                if cur_st["metric"] not in metrics:
                    cur_st["metric"] = metrics[0]
                t_val = None if cur_st["temp_c"] == "all" else float(cur_st["temp_c"])
                fig = plot_suite_sampled_metric(
                    rec,
                    cur_st["service_id"],
                    cur_st["metric"],
                    temp_c=t_val,
                    include_unmapped_native=bool(cur_st["include_unmapped"]),
                )
                plot_refs["sampled"].update_figure(fig)
            elif plot_refs["sampled"] is not None:
                plot_refs["sampled"].update_figure(plot_empty_state("Sampled Performance", "No sampled traces recorded."))

            if rec.power_summaries and plot_refs["power"] is not None:
                plot_refs["power"].update_figure(plot_suite_chassis_power(rec))
            elif plot_refs["power"] is not None:
                plot_refs["power"].update_figure(plot_empty_state("Chassis Power", "No chassis power scopes evaluated."))

        @ui.refreshable
        def suite_plot_controls_and_cards() -> None:
            cur_slot = session.active_suite_slot
            if cur_slot is None or cur_slot.last_record is None:
                return
            rec = cur_slot.last_record
            cur_st = _get_state(cur_slot.slot_id)
            svc_ids = _sample_services(cur_slot)
            plot_refs["sampled"] = None
            plot_refs["power"] = None
            with ui.row().classes("w-full gap-2 flex-wrap"):
                if svc_ids:
                    if cur_st["service_id"] not in svc_ids:
                        cur_st["service_id"] = (
                            cur_slot.active_service_id if cur_slot.active_service_id in svc_ids else next(iter(svc_ids))
                        )
                    metrics = sorted({t.metric for t in rec.sample_traces if t.service_id == cur_st["service_id"]})
                    if cur_st["metric"] not in metrics:
                        cur_st["metric"] = metrics[0]
                    temps = sorted(
                        {t.temp_c for t in rec.sample_traces if t.service_id == cur_st["service_id"] and t.metric == cur_st["metric"]}
                    )
                    temp_opts: dict[str, str] = {"all": "All Corners"}
                    for t in temps:
                        temp_opts[str(t)] = f"{t:+g} °C"
                    if cur_st["temp_c"] not in temp_opts:
                        cur_st["temp_c"] = "all"

                    with ui.card().classes("flex-1 min-w-0 basis-80 p-2"):
                        with ui.row().classes("w-full items-center gap-2 flex-wrap mb-1"):
                            ui.select(
                                options=svc_ids,
                                value=cur_st["service_id"],
                                label="Service",
                                on_change=lambda e: (cur_st.__setitem__("service_id", str(e.value)), cur_st.__setitem__("temp_c", "all"), suite_plot_controls_and_cards.refresh()),
                            ).props("outlined dense").classes("w-36")
                            ui.select(
                                options=metrics,
                                value=cur_st["metric"],
                                label="Metric",
                                on_change=lambda e: (cur_st.__setitem__("metric", str(e.value)), cur_st.__setitem__("temp_c", "all"), suite_plot_controls_and_cards.refresh()),
                            ).props("outlined dense").classes("w-28")
                            ui.select(
                                options=temp_opts,
                                value=cur_st["temp_c"],
                                label="Corner",
                                on_change=lambda e: (cur_st.__setitem__("temp_c", str(e.value)), _update_plots()),
                            ).props("outlined dense").classes("w-32")
                            ui.checkbox(
                                "Show unmapped native",
                                value=bool(cur_st["include_unmapped"]),
                                on_change=lambda e: (cur_st.__setitem__("include_unmapped", bool(e.value)), _update_plots()),
                            ).classes("text-xs")
                        t_val = None if cur_st["temp_c"] == "all" else float(cur_st["temp_c"])
                        fig = plot_suite_sampled_metric(
                            rec,
                            cur_st["service_id"],
                            cur_st["metric"],
                            temp_c=t_val,
                            include_unmapped_native=bool(cur_st["include_unmapped"]),
                        )
                        plot_refs["sampled"] = ui.plotly(fig).classes("w-full h-80")

                else:
                    ui.label("No sampled traces in the selected case.").classes("text-xs text-slate-600 py-2")

                if rec.power_summaries:
                    with ui.card().classes("flex-1 min-w-0 basis-80 p-2"):
                        ui.label("Chassis power · all evaluated cases").classes("text-xs font-semibold")
                        fig_p = plot_suite_chassis_power(rec)
                        plot_refs["power"] = ui.plotly(fig_p).classes("w-full h-80")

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

        suite_status_bar()
        suite_incomplete_brief_banner()
        suite_findings_panel()
        suite_diagram_panel()
        suite_plot_controls_and_cards()
        suite_members_panel()

        refresh_evidence_fn = build_suite_evidence_panel(
            ctx,
            on_mutated=lambda sid: ctx.on_schedule_suite_eval(sid),
        )

        ctx.suite_status_refreshers[:] = [suite_status_bar.refresh]

        def _refresh_results_in_place() -> None:
            suite_status_bar.refresh()
            suite_incomplete_brief_banner.refresh()
            suite_findings_panel.refresh()
            suite_diagram_panel.refresh()
            if plot_refs["sampled"] is not None or plot_refs["power"] is not None:
                _update_plots()
            else:
                suite_plot_controls_and_cards.refresh()
            suite_members_panel.refresh()
            refresh_evidence_fn()

        ctx.suite_result_refreshers[:] = [_refresh_results_in_place]

    suite_empty_or_shell()

    def _refresh() -> None:
        s_slot = session.active_suite_slot
        context = (s_slot.slot_id, s_slot.active_case_id, s_slot.active_service_id) if s_slot else None
        if plot_refs["context"] != context:
            plot_refs["context"] = context
            suite_empty_or_shell.refresh()
        elif ctx.suite_result_refreshers:
            ctx.suite_result_refreshers[0]()
        else:
            suite_empty_or_shell.refresh()

    return _refresh
