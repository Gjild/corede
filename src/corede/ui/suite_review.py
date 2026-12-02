"""SystemSuite Review Workspace — Snapshot, Fork, Common-Brief A/B Comparison, Decision, Read-Only Intake & Strict Replay (UX-12, UX-14).

Zero RF physics math: delegates strictly to ``WorkbenchSession``, ``corede.engine``, and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from nicegui import run, ui

from corede.engine.suite_eval import SuiteEvaluationRecord
from corede.render import (
    plot_empty_state,
    plot_suite_chassis_power,
    plot_suite_comparison_metric,
    plot_suite_sampled_metric,
)
from corede.render.suite_presentation import (
    display_frequency_mhz, evidence_origin_label, finding_value_label, frequency_mhz, governing_open_count,
    nominal_power_subtotal_label, render_frozen_brief, route_span_label, suite_method_label, suite_path_label,
    suite_seam_label, suite_status_label, window_coverage_by_path,
)
from corede.ui.suite_route_ui import crossover_control_anchor
from corede.ui.toolbar import WorkbenchUIContext


def build_suite_review_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Phase 4 Review workspace and return its refresh callable."""
    session = ctx.session
    local_state: dict[str, Any] = {
        "subtab": "current",
        "slot_a_id": None,
        "slot_b_id": None,
        "allow_self_comparison": False,
        "brief_from": "a",
        "comparing": False,
        "compare_error": None,
        "replaying": False,
        "replay_error": None,
        "res_service_id": None,
        "res_metric": None,
        "cmp_plot_service": None,
        "cmp_plot_metric": None,
        "cmp_plot_temp": "all",
    }
    decision_drafts: dict[str, dict[str, str]] = {}

    def _download_json(contents: str, filename: str) -> None:
        ui.download(contents.encode("utf-8"), filename=filename, media_type="application/json; charset=utf-8")

    def _download_html(contents: str, filename: str) -> None:
        ui.download(contents.encode("utf-8"), filename=filename, media_type="text/html; charset=utf-8")

    def _save_export_to_workspace(contents: str, filename: str) -> None:
        if ctx.workspace_io is None:
            return
        try:
            ctx.workspace_io.atomic_write_text(filename, contents)
            ui.notify(f"Saved '{filename}' to workspace.", type="positive")
        except Exception as exc:
            ui.notify(f"Workspace save failed: {exc}", type="negative")

    def _download_comparison(entry_id: str) -> None:
        contents, filename = session.build_suite_comparison_json(entry_id)
        _download_json(contents, filename)
        if entry_id in session.suite_comparisons:
            session.suite_comparisons[entry_id].mark_decision_saved()
            _refresh_panel()

    def _run_status(record: SuiteEvaluationRecord) -> None:
        color = {"PASS": "positive", "FAIL": "negative", "INVALID": "negative"}.get(record.overall_status.value, "warning")
        ui.badge(suite_status_label(record.overall_status), color=color).props("dense")
        if count := governing_open_count(record):
            ui.badge(f"Open obligations · {count}", color="warning").props("dense outline")

    def _workspace_key() -> tuple[Any, ...]:
        return (
            session.active_suite_slot_id,
            tuple((key, id(slot.suite), slot.saved_checkpoint, slot.workspace_rel_path, slot.source_filename)
                  for key, slot in session.suite_slots.items()),
            session.active_suite_comparison_id, session.active_imported_suite_result_id, session.active_suite_replay_id,
            len(session.suite_comparisons), len(session.imported_suite_results), len(session.imported_suite_replays),
        )

    def _run_key() -> tuple[Any, ...] | None:
        slot = session.active_suite_slot
        if slot is None:
            return None
        return id(slot.last_record), slot.result_stale, slot.is_evaluating, slot.last_error

    rendered_workspace: tuple[Any, ...] | None = None
    rendered_run: tuple[Any, ...] | None = None
    refresh_run: Callable[[], None] | None = None
    panel_pending = False

    @ui.refreshable
    def _panel() -> None:
        nonlocal rendered_workspace, rendered_run, refresh_run, panel_pending
        rendered_workspace = _workspace_key()
        rendered_run = None
        refresh_run = None
        panel_pending = False
        with ui.tabs(value=local_state["subtab"]).props(
            "dense inline-label align=left"
        ).classes("w-full bg-slate-50 border border-slate-200 rounded mb-2").mark("suite-review-tabs") as rev_tabs:
            t_cur = ui.tab("current", label="Current Run & Fork", icon="fact_check")
            t_cmp = ui.tab("compare", label=f"A/B Trade Comparison ({len(session.suite_comparisons)})", icon="compare_arrows")
            t_art = ui.tab("artifacts", label=f"Read-Only Results ({len(session.imported_suite_results)})", icon="inventory_2")
            t_rep = ui.tab("replay", label=f"Strict Replay ({len(session.imported_suite_replays)})", icon="replay")

        def _change_subtab(value: str) -> None:
            local_state["subtab"] = value
            if value == "current" and ctx.reviewing_suite_artifact:
                ctx.reviewing_suite_artifact = False
                ctx.refresh_chrome()

        rev_tabs.on_value_change(lambda e: _change_subtab(str(e.value)))

        with ui.tab_panels(rev_tabs, value=local_state["subtab"]).props("animated=false").classes("w-full p-0"):
            # ------------------------------------------------------------------
            # 1. Current Suite Run Snapshot, Fork & Exports
            # ------------------------------------------------------------------
            with ui.tab_panel(t_cur).classes("p-0"):
                s_slot = session.active_suite_slot
                if s_slot is None:
                    ui.label(
                        "No live SystemSuite open. Open a suite or inspect read-only artifacts in the adjacent tabs."
                    ).classes("text-sm text-slate-500 p-4")
                else:
                    with ui.card().classes("w-full p-4"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                            ui.label(f"Review Package — {s_slot.suite.name}").classes("text-base font-bold text-slate-900")

                            def _open_fork_dialog() -> None:
                                box = {"name": f"{s_slot.suite.name} (Fork)", "switch": True}
                                with ui.context.client.content, ui.dialog() as dlg, ui.card().classes("w-96 p-4 bg-white"):
                                    ui.label("Fork SystemSuite Candidate").classes("text-base font-bold text-slate-900 mb-1")
                                    ui.label("Creates an independent candidate preserving lineage_id and brief/object IDs for common-brief comparison.").classes("text-xs text-slate-600 mb-2")
                                    ui.input("Fork Name", value=box["name"], on_change=lambda e: box.__setitem__("name", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                                    ui.checkbox("Activate forked candidate after creation", value=True, on_change=lambda e: box.__setitem__("switch", bool(e.value))).classes("text-xs mb-2")

                                    def _do_fork() -> None:
                                        forked_slot = session.fork_suite_slot(
                                            s_slot.slot_id,
                                            new_name=str(box["name"] or "").strip() or None,
                                            evaluate=False,
                                        )
                                        dlg.close()
                                        ctx.on_schedule_suite_eval(forked_slot.slot_id)
                                        local_state["slot_a_id"] = s_slot.slot_id
                                        local_state["slot_b_id"] = forked_slot.slot_id
                                        if box["switch"]:
                                            ctx.on_activate_suite_slot(forked_slot.slot_id)
                                        else:
                                            ctx.on_activate_suite_slot(s_slot.slot_id)
                                        ui.notify(f"Forked '{forked_slot.suite.name}'.", type="positive")

                                    with ui.row().classes("w-full justify-end gap-2"):
                                        ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                        ui.button("Fork Suite", icon="call_split", on_click=_do_fork).props("unelevated color=primary dense")
                                dlg.on("hide", dlg.delete)
                                dlg.open()

                            ui.button("Fork SystemSuite...", icon="call_split", on_click=_open_fork_dialog).props(
                                "outline dense no-caps color=indigo"
                            )

                        @ui.refreshable
                        def _current_run() -> None:
                            nonlocal rendered_run
                            rendered_run = _run_key()
                            rec = s_slot.last_record
                            exp_ctx = session.describe_suite_export_context(s_slot.slot_id)
                            if rec is None:
                                ui.label("Evaluate the suite to capture a reviewed run record.").classes("text-xs text-slate-600")
                            else:
                                with ui.row().classes("items-center gap-2 mb-2"):
                                    _run_status(rec)
                                ui.label(
                                    f"Run ID: {rec.suite_run_id[:12]} · Authoring Snapshot: {rec.authoring_checkpoint[:12]}"
                                ).classes("text-xs font-mono text-slate-700 mb-2").tooltip(
                                    f"Full Run ID: {rec.suite_run_id}\nAuthoring Snapshot: {rec.authoring_checkpoint}"
                                )
                                if exp_ctx.is_stale:
                                    ui.label(f"Stale Notice: {exp_ctx.stale_reason}").classes(
                                        "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2"
                                    )
                                with ui.row().classes("gap-2 flex-wrap"):
                                    ui.button(
                                        "Export Stale Run JSON" if exp_ctx.is_stale else "Export Reviewed Run JSON (.suite-result.json)",
                                        icon="download",
                                        on_click=lambda: _download_json(*session.build_suite_result_json(s_slot.slot_id)),
                                    ).props("outline dense no-caps color=primary")
                                    ui.button(
                                        "Export Stale Run HTML" if exp_ctx.is_stale else "Export Offline Review HTML",
                                        icon="description",
                                        on_click=lambda: _download_html(*session.build_suite_report_html(s_slot.slot_id)),
                                    ).props("unelevated dense no-caps color=deep-purple")
                                    if ctx.workspace_io is not None:
                                        ui.button(
                                            "Save Run & HTML to Workspace",
                                            icon="save",
                                            on_click=lambda: (
                                                _save_export_to_workspace(*session.build_suite_result_json(s_slot.slot_id)),
                                                _save_export_to_workspace(*session.build_suite_report_html(s_slot.slot_id)),
                                            ),
                                        ).props("outline dense no-caps color=teal")

                        _current_run()
                        refresh_run = _current_run.refresh

            # ------------------------------------------------------------------
            # 2. Common-Brief A/B Comparison & Decision Capture (UX-12)
            # ------------------------------------------------------------------
            with ui.tab_panel(t_cmp).classes("p-0"):
                suite_opts = {
                    sid: f"{sl.suite.name} · {sl.workspace_rel_path or sl.source_filename or 'Unsaved draft'}"
                         f" · {sid.removeprefix('suite_')}"
                         + (" · active" if sid == session.active_suite_slot_id else "")
                         + (" · edited" if sl.is_dirty and sl.saved_checkpoint else "")
                    for sid, sl in session.suite_slots.items()
                }
                if suite_opts:
                    if local_state["slot_a_id"] not in suite_opts:
                        local_state["slot_a_id"] = session.active_suite_slot_id or next(iter(suite_opts))
                    a_id = local_state["slot_a_id"]
                    b_opts = dict(suite_opts)
                    if not local_state["allow_self_comparison"]:
                        b_opts.pop(a_id, None)
                    if local_state["slot_b_id"] not in b_opts:
                        local_state["slot_b_id"] = next((sid for sid in b_opts if sid != a_id), None)
                    b_id = local_state["slot_b_id"]

                    with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
                        ui.label("Common-Brief A/B Suite Comparison").classes("text-sm font-bold text-slate-800 mb-1")
                        with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                            ui.select(
                                options=suite_opts,
                                value=local_state["slot_a_id"],
                                label="Candidate A",
                                on_change=lambda e: (local_state.__setitem__("slot_a_id", str(e.value)), _refresh_panel()),
                            ).props("outlined dense").classes("min-w-[260px] flex-1")
                            ui.select(
                                options=b_opts,
                                value=local_state["slot_b_id"],
                                label="Candidate B",
                                on_change=lambda e: (local_state.__setitem__("slot_b_id", str(e.value)), _refresh_panel()),
                            ).props("outlined dense").classes("min-w-[260px] flex-1")
                            ui.select(
                                options={"a": "Frozen Brief from A", "b": "Frozen Brief from B"},
                                value=local_state["brief_from"],
                                label="Frozen Brief Source",
                                on_change=lambda e: local_state.__setitem__("brief_from", str(e.value)),
                            ).props("outlined dense").classes("w-52")

                            async def _run_cmp() -> None:
                                if not b_id or local_state["comparing"]:
                                    return
                                active_comparison = session.active_suite_comparison_id
                                local_state["comparing"] = True
                                local_state["compare_error"] = None
                                _refresh_panel()
                                try:
                                    sa = session.suite_slots[a_id].suite
                                    sb = session.suite_slots[b_id].suite
                                    bf: Literal["a", "b"] = local_state["brief_from"]
                                    entry = await run.io_bound(
                                        session.run_suite_comparison,
                                        sa,
                                        sb,
                                        brief_from=bf,
                                        slot_a_id=a_id,
                                        slot_b_id=b_id,
                                        activate=False,
                                    )
                                    if session.active_suite_comparison_id == active_comparison:
                                        session.active_suite_comparison_id = entry.entry_id
                                except Exception as exc:
                                    local_state["compare_error"] = str(exc)
                                finally:
                                    local_state["comparing"] = False
                                    _refresh_panel()

                            run_button = ui.button("Run Common-Brief Comparison", icon="compare_arrows", on_click=_run_cmp).props(
                                "unelevated color=primary dense no-caps"
                            )
                            run_button.set_enabled(bool(b_id) and not local_state["comparing"])
                            if ctx.workspace_io is not None:
                                ui.button("Open Candidate from Workspace...", on_click=ctx.on_open_workspace_picker).props(
                                    "flat dense size=sm no-caps"
                                )

                        ui.checkbox(
                            "Allow diagnostic self-comparison", value=local_state["allow_self_comparison"],
                            on_change=lambda e: (local_state.__setitem__("allow_self_comparison", e.value), _refresh_panel()),
                        ).classes("text-xs")
                        if not b_id:
                            ui.label("Open or fork a second candidate, then select it as B.").classes("text-xs text-slate-600")
                        b_diffs = session.diff_suite_briefs(session.suite_slots[a_id].suite, session.suite_slots[b_id].suite) if b_id else []
                        if b_diffs:
                            with ui.card().classes("w-full bg-amber-50 border border-amber-200 p-2 gap-0.5"):
                                ui.label(f"Brief Divergence Preview ({len(b_diffs)} difference(s) between A and B):").classes(
                                    "text-xs font-bold text-amber-900"
                                )
                                for d_txt in b_diffs[:6]:
                                    ui.label(f"• {d_txt}").classes("text-[11px] text-amber-900")

                        if local_state["comparing"]:
                            ui.spinner(size="sm")
                        if local_state["compare_error"]:
                            ui.label(str(local_state["compare_error"])).classes("text-xs text-red-700")

                if session.suite_comparisons:
                    cmp_opts = {
                        cid: f"{'Imported' if entry.inspection_only else 'Session capture'} · {entry.label}"
                        f" · A {entry.comparison.run_id_a[:8]} / B {entry.comparison.run_id_b[:8]} · {cid[-8:]}"
                        for cid, entry in session.suite_comparisons.items()
                    }
                    if session.active_suite_comparison_id not in cmp_opts:
                        session.active_suite_comparison_id = next(iter(cmp_opts))
                    cmp_entry = session.suite_comparisons[session.active_suite_comparison_id]
                    cmp_rec = cmp_entry.comparison

                    with ui.card().classes("w-full p-3 border border-slate-200"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                ui.select(
                                    options=cmp_opts,
                                    value=cmp_entry.entry_id,
                                    label="Captured Comparison",
                                    on_change=lambda e: (
                                        setattr(session, "active_suite_comparison_id", str(e.value)),
                                        _refresh_panel(),
                                    ),
                                ).props("outlined dense").classes("w-full max-w-xl")
                                if cmp_entry.inspection_only:
                                    ui.badge("READ-ONLY IMPORTED COMPARISON", color="blue-grey").props("dense")
                            with ui.row().classes("gap-1.5 flex-wrap items-center"):
                                if cmp_entry.has_unsaved_decision:
                                    ui.badge("Decision in session · save a copy to keep it", color="amber-8").props("outline")
                                elif cmp_rec.decision_note and not cmp_entry.inspection_only:
                                    ui.badge("Decision saved", color="positive").props("outline dense")
                                ui.button(
                                    "Save Comparison with Decision" if cmp_entry.has_unsaved_decision else "Export .suite-comparison.json",
                                    icon="download",
                                    on_click=lambda eid=cmp_entry.entry_id: _download_comparison(eid),
                                ).props('outline dense size=sm no-caps color=primary data-suite-anchor="suite-review-comparison"')
                                if cmp_entry.snapshot_a is not None and cmp_entry.snapshot_b is not None:
                                    ui.button(
                                        "Export Strict Replay (.suite-replay.json)",
                                        icon="replay",
                                        on_click=lambda eid=cmp_entry.entry_id: _download_json(
                                            *session.build_suite_replay_bundle_json(eid)
                                        ),
                                    ).props("outline dense size=sm no-caps color=indigo")
                                ui.button(
                                    "Export A Offline HTML (with Decision)",
                                    icon="description",
                                    on_click=lambda rec_a=cmp_rec.record_a, dn=cmp_rec.decision_note, cs={
                                        "frozen_brief_id": cmp_rec.frozen_brief_id,
                                        "run_id_a": cmp_rec.run_id_a,
                                        "run_id_b": cmp_rec.run_id_b,
                                    }: _download_html(
                                        *session.build_suite_report_html_from_record(
                                            rec_a, decision_note=dn, comparison_summary=cs
                                        )
                                    ),
                                ).props("outline dense size=sm no-caps color=deep-purple")
                                ui.button(
                                    "Export B Offline HTML (with Decision)",
                                    icon="description",
                                    on_click=lambda rec_b=cmp_rec.record_b, dn=cmp_rec.decision_note, cs={
                                        "frozen_brief_id": cmp_rec.frozen_brief_id,
                                        "run_id_a": cmp_rec.run_id_a,
                                        "run_id_b": cmp_rec.run_id_b,
                                    }: _download_html(
                                        *session.build_suite_report_html_from_record(
                                            rec_b, decision_note=dn, comparison_summary=cs
                                        )
                                    ),
                                ).props("unelevated dense size=sm no-caps color=deep-purple")
                                if ctx.workspace_io is not None:
                                    def _save_trade_artifacts(
                                        eid: str = cmp_entry.entry_id,
                                        rec_b: SuiteEvaluationRecord = cmp_rec.record_b,
                                        dn: Any = cmp_rec.decision_note,
                                        cs: dict[str, Any] = {
                                            "frozen_brief_id": cmp_rec.frozen_brief_id,
                                            "run_id_a": cmp_rec.run_id_a,
                                            "run_id_b": cmp_rec.run_id_b,
                                        },
                                        has_rep: bool = (cmp_entry.snapshot_a is not None and cmp_entry.snapshot_b is not None),
                                    ) -> None:
                                        _save_export_to_workspace(*session.build_suite_comparison_json(eid))
                                        if has_rep:
                                            _save_export_to_workspace(*session.build_suite_replay_bundle_json(eid))
                                        _save_export_to_workspace(
                                            *session.build_suite_report_html_from_record(
                                                rec_b, decision_note=dn, comparison_summary=cs
                                            )
                                        )
                                        if eid in session.suite_comparisons:
                                            session.suite_comparisons[eid].mark_decision_saved()
                                            _refresh_panel()

                                    ui.button(
                                        "Save Trade Artifacts to Workspace",
                                        icon="save",
                                        on_click=_save_trade_artifacts,
                                    ).props("outline dense size=sm no-caps color=teal")

                        ui.label(f"Frozen Brief: {cmp_rec.frozen_brief_id[:12]} (from {cmp_rec.brief_from.upper()})").classes("text-xs font-mono text-slate-700 mb-2")
                        for side, record in (("A", cmp_rec.record_a), ("B", cmp_rec.record_b)):
                            with ui.row().classes("items-center gap-2"):
                                ui.label(f"Run {side} ({record.suite_name}) · {record.suite_run_id[:12]}").classes("text-xs font-mono text-slate-700")
                                _run_status(record)
                        if cmp_rec.frozen_brief.engineering_question:
                            ui.label(f"Frozen engineering question · {cmp_rec.frozen_brief.engineering_question}").classes("text-xs text-slate-700")
                        def _open_crossover(slot_id: str, service_id: str, anchor: str) -> None:
                            ctx.on_activate_suite_slot(slot_id)
                            ctx.on_focus_suite_object("system", {"service_id": service_id, "anchor": anchor})

                        for service in cmp_rec.frozen_brief.services:
                            with ui.card().classes("w-full gap-1 p-2 bg-slate-50 border border-slate-200"):
                                ui.label(f"Realized routing · {service.label}").classes("text-xs font-semibold")
                                with ui.row().classes("w-full gap-2"):
                                    for side, record, source_id in (
                                        ("A", cmp_rec.record_a, cmp_entry.source_slot_a_id),
                                        ("B", cmp_rec.record_b, cmp_entry.source_slot_b_id),
                                    ):
                                        live = session.suite_slots.get(source_id or "")
                                        live_route = live.last_record.routing_by_service.get(service.service_id) if live and live.last_record and not live.result_stale else None
                                        with ui.column().classes("min-w-48 flex-1 gap-0.5"):
                                            ui.label(f"{side} · {record.suite_name}").classes("text-xs font-semibold")
                                            routing = record.routing_by_service.get(service.service_id)
                                            if routing is None:
                                                ui.label("No routing captured").classes("text-xs")
                                                continue
                                            for span in routing.selected_spans:
                                                path = suite_path_label(record, span["instance_id"], span["interface_id"])
                                                ui.label(f"{route_span_label(span)} · {path}").classes("text-xs")
                                            for seam in routing.seams:
                                                ui.label(f"Crossover · {suite_seam_label(record, seam)}").classes("text-xs text-indigo-900")
                                                if live and live_route and seam in live_route.seams:
                                                    anchor = crossover_control_anchor(service.service_id, seam)
                                                    ui.button(
                                                        f"Open {side} crossover at {frequency_mhz(seam['seam_freq_hz'])} MHz",
                                                        on_click=lambda sid=live.slot_id, svc=service.service_id, anchor=anchor: _open_crossover(sid, svc, anchor),
                                                    ).props("flat dense size=sm no-caps")
                                            for title, spans in (("Uncovered", routing.uncovered_spans), ("Unresolved", routing.unresolved_spans)):
                                                for span in spans:
                                                    ui.label(f"{title} · {route_span_label(span)}").classes("text-xs text-amber-900")

                        chg = session.describe_changes_since_comparison(cmp_entry.entry_id)
                        if chg["summary"]:
                            with ui.card().classes("w-full bg-amber-50 border border-amber-300 p-2 mb-2 gap-0"):
                                ui.label("Changes Since Captured Comparison/Decision (captured record remains intact):").classes(
                                    "text-xs font-bold text-amber-900"
                                )
                                for line in chg["summary"]:
                                    ui.label(f"• {line}").classes("text-[11px] text-amber-900")

                        # Aligned Governing Matrix
                        ui.label("Aligned Governing Matrix").classes("text-xs font-bold text-slate-800 mt-1 mb-1")
                        al_cols = [
                            {"name": "req", "label": "Requirement", "field": "req", "align": "left"},
                            {"name": "method", "label": "Method", "field": "method", "align": "left"},
                            {"name": "st_a", "label": "Status A", "field": "st_a", "align": "left"},
                            {"name": "mgn_a", "label": "Margin A", "field": "mgn_a", "align": "right"},
                            {"name": "st_b", "label": "Status B", "field": "st_b", "align": "left"},
                            {"name": "mgn_b", "label": "Margin B", "field": "mgn_b", "align": "right"},
                            {"name": "physical_seams", "label": "Physical Crossovers A / B", "field": "physical_seams", "align": "center"},
                            {"name": "checked_seams", "label": "Checks in Scope A / B", "field": "checked_seams", "align": "center"},
                        ]
                        def physical_seams(record, row) -> str:
                            routing = record.routing_by_service.get(row.service_id) if row and row.service_id else None
                            return str(len(routing.seams)) if routing else "—"

                        al_rows = [
                            {
                                "req_id": ar.parent_requirement_id,
                                "req": ar.scope_label,
                                "method": suite_method_label(ar.method),
                                "st_a": suite_status_label(ar.row_a.status) if ar.row_a else "Missing",
                                "mgn_a": f"{ar.row_a.signed_margin:+.3g}" if (ar.row_a and ar.row_a.signed_margin is not None) else "n/a",
                                "st_b": suite_status_label(ar.row_b.status) if ar.row_b else "Missing",
                                "mgn_b": f"{ar.row_b.signed_margin:+.3g}" if (ar.row_b and ar.row_b.signed_margin is not None) else "n/a",
                                "physical_seams": (
                                    f"{physical_seams(cmp_rec.record_a, ar.row_a)} / {physical_seams(cmp_rec.record_b, ar.row_b)}"
                                ) if ar.method == "static_handoff" else "—",
                                "checked_seams": (
                                    f"{len(ar.seams_a)} / {len(ar.seams_b)}"
                                ) if ar.method == "static_handoff" else "—",
                            }
                            for ar in cmp_rec.aligned_rows
                        ]
                        aligned_table = ui.table(columns=al_cols, rows=al_rows, row_key="req_id", pagination={"rowsPerPage": 0}).props(
                            "dense flat bordered hide-bottom wrap-cells"
                        ).classes("w-full mb-2")
                        aligned_table.add_slot("body-cell-req", """
                            <q-td :props="props">{{ props.value }}<q-tooltip>{{ props.row.req_id }}</q-tooltip></q-td>
                        """)
                        if getattr(cmp_rec, "member_hardware_diffs", None):
                            hw_diffs = cmp_rec.member_hardware_diffs
                            any_hw_change = any(
                                d.status != "unchanged"
                                or d.rf_health_crit_a != d.rf_health_crit_b
                                or d.rf_health_warn_a != d.rf_health_warn_b
                                or (d.adc_headroom_delta_db is not None and abs(d.adc_headroom_delta_db) > 1e-6)
                                for d in hw_diffs
                            )
                            with ui.expansion(
                                f"Embedded Receiver Hardware & RF Health Diff ({len(hw_diffs)} receiver(s))",
                                icon="memory",
                                value=any_hw_change,
                            ).classes("w-full border border-slate-200 rounded mb-2"):
                                for d in hw_diffs:
                                    lbl_d = d.label_b or d.label_a or d.definition_id
                                    st_badge_col = {
                                        "modified": "indigo",
                                        "added_in_b": "positive",
                                        "removed_in_b": "negative",
                                    }.get(d.status, "blue-grey")
                                    with ui.column().classes("w-full py-1.5 border-b border-slate-100 last:border-b-0 gap-0.5"):
                                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                                            ui.label(lbl_d).classes("text-xs font-bold text-slate-900")
                                            ui.badge(d.status.replace("_", " ").capitalize(), color=st_badge_col).props("dense outline")
                                            ui.label(
                                                f"RF Health: A ({d.rf_health_crit_a} crit / {d.rf_health_warn_a} warn) vs "
                                                f"B ({d.rf_health_crit_b} crit / {d.rf_health_warn_b} warn)"
                                            ).classes("text-[11px] text-slate-700")
                                            if d.adc_headroom_a_db is not None or d.adc_headroom_b_db is not None:
                                                ha_s = f"{d.adc_headroom_a_db:+.2f} dB" if d.adc_headroom_a_db is not None else "n/a"
                                                hb_s = f"{d.adc_headroom_b_db:+.2f} dB" if d.adc_headroom_b_db is not None else "n/a"
                                                hd_s = f" (Δ {d.adc_headroom_delta_db:+.2f} dB)" if d.adc_headroom_delta_db is not None else ""
                                                ui.label(f"ADC Headroom: A {ha_s} vs B {hb_s}{hd_s}").classes("text-[11px] font-medium text-slate-800")
                                        if d.stages_reordered:
                                            ui.label(
                                                f"Stage reorder: {' → '.join(d.order_a)} ⇒ {' → '.join(d.order_b)}"
                                            ).classes("text-[11px] font-mono text-indigo-900")
                                        if d.stages_added:
                                            ui.label(f"Stages added in B: {', '.join(d.stages_added)}").classes("text-[11px] text-emerald-800")
                                        if d.stages_removed:
                                            ui.label(f"Stages removed in B: {', '.join(d.stages_removed)}").classes("text-[11px] text-red-800")
                                        if d.stage_param_changes:
                                            shown_pc = d.stage_param_changes[:8]
                                            more_pc = len(d.stage_param_changes) - len(shown_pc)
                                            pc_txt = "; ".join(shown_pc) + (f" (+{more_pc} more)" if more_pc > 0 else "")
                                            ui.label(f"Parameter changes: {pc_txt}").classes("text-[11px] font-mono text-slate-700")
                        compared_sides = (("A", cmp_rec.record_a), ("B", cmp_rec.record_b))
                        for aligned in cmp_rec.aligned_rows:
                            row_a, row_b = aligned.row_a, aligned.row_b
                            if aligned.method == "chassis_power":
                                with ui.row().classes("w-full gap-3 flex-wrap"):
                                    for (side, record), row in zip(compared_sides, (row_a, row_b), strict=True):
                                        if row is not None:
                                            ui.label(f"{row.scope_label} · {side} · {finding_value_label(record, row)}").classes("text-xs")
                            if aligned.method != "instantaneous_window":
                                continue
                            coverage_a = window_coverage_by_path(row_a)
                            coverage_b = window_coverage_by_path(row_b)
                            if not (coverage_a or coverage_b):
                                continue
                            changed = coverage_a != coverage_b
                            with ui.expansion(
                                f"{aligned.scope_label} · {'Window coverage changed' if changed else 'Same captured window coverage'}",
                                value=changed,
                            ).classes("w-full border border-slate-200 rounded"):
                                row = row_a or row_b
                                case = next((c for c in cmp_rec.frozen_brief.cases if c.case_id == row.case_id), None)
                                conditions = {c.condition_id: c.label for c in case.conditions} if case else {}
                                for (side, record), finding in zip(compared_sides, (row_a, row_b), strict=True):
                                    if finding and (origins := evidence_origin_label(record, finding.evidence_refs)):
                                        ui.label(f"{side} · Window evidence · {origins}").classes("text-xs text-slate-700")
                                for key in sorted(coverage_a.keys() | coverage_b.keys()):
                                    cid, iid, ifid = key
                                    if changed and coverage_a.get(key) == coverage_b.get(key):
                                        continue
                                    path_labels = list(dict.fromkeys(
                                        suite_path_label(record, iid, ifid)
                                        for (_, record), coverage in zip(compared_sides, (coverage_a, coverage_b), strict=True)
                                        if key in coverage and iid
                                    ))
                                    ui.label(" · ".join([conditions.get(cid, cid), *path_labels])).classes("text-xs font-semibold mt-1")
                                    with ui.row().classes("w-full flex-wrap border-b border-slate-200 pb-1"):
                                        for (side, _), coverage in zip(compared_sides, (coverage_a, coverage_b), strict=True):
                                            with ui.column().classes("flex-1 min-w-56 gap-0.5"):
                                                lines = coverage.get(key) or ("No selected coverage captured",)
                                                for line in lines:
                                                    ui.label(f"{side} · {line}").classes("text-xs")
                        for side, record in (("A", cmp_rec.record_a), ("B", cmp_rec.record_b)):
                            for scope in record.power_summaries:
                                if subtotal := nominal_power_subtotal_label(scope, record.instance_labels):
                                    ui.label(f"{side} · {scope.case_id} / {scope.condition_id} · {subtotal}").classes("text-xs text-amber-900")

                        # Overlaid A vs B Sampled Metric Plot + Sampled Comparison Table
                        if cmp_rec.sampled_comparisons:
                            traced_svcs = {
                                t.service_id: next((s.label for s in cmp_rec.frozen_brief.services if s.service_id == t.service_id), t.service_id)
                                for t in (*cmp_rec.record_a.sample_traces, *cmp_rec.record_b.sample_traces)
                            }
                            if traced_svcs:
                                if local_state["cmp_plot_service"] not in traced_svcs:
                                    local_state["cmp_plot_service"] = next(iter(traced_svcs))
                                sel_c_svc = local_state["cmp_plot_service"]
                                cmp_metrics = sorted({
                                    t.metric
                                    for t in (*cmp_rec.record_a.sample_traces, *cmp_rec.record_b.sample_traces)
                                    if t.service_id == sel_c_svc
                                })
                                if cmp_metrics:
                                    if local_state["cmp_plot_metric"] not in cmp_metrics:
                                        local_state["cmp_plot_metric"] = cmp_metrics[0]
                                    sel_c_m = local_state["cmp_plot_metric"]
                                    cmp_temps = sorted({
                                        t.temp_c
                                        for t in (*cmp_rec.record_a.sample_traces, *cmp_rec.record_b.sample_traces)
                                        if t.service_id == sel_c_svc and t.metric == sel_c_m
                                    })
                                    c_temp_opts = {"all": "All Corners", **{str(t): f"{t:+g} °C" for t in cmp_temps}}
                                    if local_state["cmp_plot_temp"] not in c_temp_opts:
                                        local_state["cmp_plot_temp"] = "all"
                                    with ui.card().classes("w-full p-2.5 mb-2 border border-slate-200 bg-white"):
                                        with ui.row().classes("w-full items-center gap-2 flex-wrap mb-1"):
                                            ui.label("A vs B Overlaid Trace").classes("text-xs font-bold text-slate-800")
                                            ui.select(
                                                options=traced_svcs,
                                                value=sel_c_svc,
                                                label="Service",
                                                on_change=lambda e: (
                                                    local_state.__setitem__("cmp_plot_service", str(e.value)),
                                                    local_state.__setitem__("cmp_plot_temp", "all"),
                                                    _refresh_panel(),
                                                ),
                                            ).props("outlined dense").classes("w-48")
                                            ui.select(
                                                options=cmp_metrics,
                                                value=sel_c_m,
                                                label="Metric",
                                                on_change=lambda e: (
                                                    local_state.__setitem__("cmp_plot_metric", str(e.value)),
                                                    local_state.__setitem__("cmp_plot_temp", "all"),
                                                    _refresh_panel(),
                                                ),
                                            ).props("outlined dense").classes("w-28")
                                            ui.select(
                                                options=c_temp_opts,
                                                value=local_state["cmp_plot_temp"],
                                                label="Corner",
                                                on_change=lambda e: (
                                                    local_state.__setitem__("cmp_plot_temp", str(e.value)),
                                                    _refresh_panel(),
                                                ),
                                            ).props("outlined dense").classes("w-32")
                                        t_cmp_val = None if local_state["cmp_plot_temp"] == "all" else float(local_state["cmp_plot_temp"])
                                        cmp_fig = plot_suite_comparison_metric(
                                            cmp_rec.record_a,
                                            cmp_rec.record_b,
                                            sel_c_svc,
                                            sel_c_m,  # type: ignore[arg-type]
                                            temp_c=t_cmp_val,
                                            label_a=cmp_rec.suite_a_name,
                                            label_b=cmp_rec.suite_b_name,
                                        )
                                        ui.plotly(cmp_fig).classes("w-full h-80")

                            ui.label("Sampled Comparison (Independent Extrema & Paired B − A Deltas)").classes(
                                "text-xs font-bold text-slate-800 mt-1 mb-1"
                            )
                            _QUAL_LABELS = {
                                "assumption_qualified": "admitted estimate",
                                "supported": "supported",
                                "incomplete": "partial",
                                "invalid": "invalid",
                                "provisional": "provisional",
                            }

                            def _fmt_signed(v: float, fmt: str = "+.4g") -> str:
                                if abs(v) < 1e-12:
                                    return "0"
                                return format(v, fmt)

                            sp_cols = [
                                {"name": "req", "label": "Requirement / Metric", "field": "req", "align": "left"},
                                {"name": "ext_a", "label": "Extremum A", "field": "ext_a", "align": "right"},
                                {"name": "ext_b", "label": "Extremum B", "field": "ext_b", "align": "right"},
                                {"name": "delta", "label": "Extrema Δ (dB)", "field": "delta", "align": "right"},
                                {"name": "paired_range", "label": "Paired Δ range (dB)", "field": "paired_range", "align": "right"},
                                {"name": "paired", "label": "Paired Pts / Extra", "field": "paired", "align": "center"},
                                {"name": "missing", "label": "Missing Pair Reasons", "field": "missing", "align": "left"},
                            ]
                            sp_rows = []
                            requirement_labels = {row.parent_requirement_id: row.scope_label for row in cmp_rec.aligned_rows}
                            for sc in cmp_rec.sampled_comparisons:
                                paired = [p for p in sc.paired_points if p.available and p.delta_b_minus_a is not None]
                                paired_range = "n/a"
                                paired_range_exact = ""
                                if paired:
                                    low = min(p.delta_b_minus_a for p in paired)
                                    high = max(p.delta_b_minus_a for p in paired)
                                    largest = max(paired, key=lambda p: abs(p.delta_b_minus_a))
                                    paired_range = f"{_fmt_signed(low)} to {_fmt_signed(high)}"
                                    paired_range_exact = paired_range
                                    if largest.delta_b_minus_a:
                                        paired_range += f" · max |Δ| at {display_frequency_mhz(largest.freq_hz)} MHz, {largest.temp_c:+g} °C"
                                        paired_range_exact += f" · max |Δ| at {frequency_mhz(largest.freq_hz)} MHz, {largest.temp_c:+g} °C"
                                qa_lbl = _QUAL_LABELS.get(sc.qual_a, sc.qual_a)
                                qb_lbl = _QUAL_LABELS.get(sc.qual_b, sc.qual_b)
                                ta_str = f", {sc.limiting_temp_a_c:+g} °C" if getattr(sc, "limiting_temp_a_c", None) is not None else ""
                                tb_str = f", {sc.limiting_temp_b_c:+g} °C" if getattr(sc, "limiting_temp_b_c", None) is not None else ""
                                n_avail = sum(1 for p in sc.paired_points if p.available)
                                n_tot = len(sc.paired_points)
                                n_unpaired = n_tot - n_avail
                                raw_reasons = list(sc.missing_pair_reasons)
                                if raw_reasons and all("Exact sample unavailable on candidate" in r for r in raw_reasons):
                                    missing_txt = (
                                        f"{n_unpaired} candidate-specific breakpoint/seam sample(s) not shared by both grids"
                                        if n_unpaired
                                        else "none"
                                    )
                                else:
                                    missing_txt = "; ".join(raw_reasons[:2]) or "none"
                                ext_a_disp = (
                                    f"{sc.extremum_a:.5g} @ {display_frequency_mhz(sc.limiting_freq_a_hz)} MHz{ta_str} ({qa_lbl})"
                                    if sc.extremum_a is not None and sc.limiting_freq_a_hz is not None
                                    else suite_status_label(sc.status_a)
                                )
                                ext_a_exact = (
                                    f"{sc.extremum_a:.5g} @ {frequency_mhz(sc.limiting_freq_a_hz)} MHz{ta_str} ({qa_lbl})"
                                    if sc.extremum_a is not None and sc.limiting_freq_a_hz is not None
                                    else suite_status_label(sc.status_a)
                                )
                                ext_b_disp = (
                                    f"{sc.extremum_b:.5g} @ {display_frequency_mhz(sc.limiting_freq_b_hz)} MHz{tb_str} ({qb_lbl})"
                                    if sc.extremum_b is not None and sc.limiting_freq_b_hz is not None
                                    else suite_status_label(sc.status_b)
                                )
                                ext_b_exact = (
                                    f"{sc.extremum_b:.5g} @ {frequency_mhz(sc.limiting_freq_b_hz)} MHz{tb_str} ({qb_lbl})"
                                    if sc.extremum_b is not None and sc.limiting_freq_b_hz is not None
                                    else suite_status_label(sc.status_b)
                                )
                                sp_rows.append({
                                    "req_id": sc.requirement_id,
                                    "req": f"{requirement_labels.get(sc.requirement_id, sc.requirement_id)} ({sc.metric}, {sc.unit})",
                                    "ext_a": ext_a_disp,
                                    "ext_a_exact": ext_a_exact,
                                    "ext_b": ext_b_disp,
                                    "ext_b_exact": ext_b_exact,
                                    "delta": _fmt_signed(sc.extremum_delta_b_minus_a, "+.3g") if sc.extremum_delta_b_minus_a is not None else "n/a",
                                    "paired_range": paired_range,
                                    "paired_range_exact": paired_range_exact,
                                    "paired": f"{n_avail}/{n_tot} (extra={len(sc.extra_cross_evaluated_coords_hz)})",
                                    "missing": missing_txt,
                                })
                            sampled_table = ui.table(columns=sp_cols, rows=sp_rows, row_key="req_id", pagination={"rowsPerPage": 0}).props(
                                "dense flat bordered hide-bottom wrap-cells"
                            ).classes("w-full mb-2")
                            sampled_table.add_slot("body-cell-req", """
                                <q-td :props="props">{{ props.value }}<q-tooltip>{{ props.row.req_id }}</q-tooltip></q-td>
                            """)
                            sampled_table.add_slot("body-cell-ext_a", """
                                <q-td :props="props">{{ props.value }}<q-tooltip v-if="props.row.ext_a_exact !== props.value">Exact: {{ props.row.ext_a_exact }}</q-tooltip></q-td>
                            """)
                            sampled_table.add_slot("body-cell-ext_b", """
                                <q-td :props="props">{{ props.value }}<q-tooltip v-if="props.row.ext_b_exact !== props.value">Exact: {{ props.row.ext_b_exact }}</q-tooltip></q-td>
                            """)
                            sampled_table.add_slot("body-cell-paired_range", """
                                <q-td :props="props">{{ props.value }}<q-tooltip v-if="props.row.paired_range_exact && props.row.paired_range_exact !== props.value">Exact: {{ props.row.paired_range_exact }}</q-tooltip></q-td>
                            """)

                        # Decision / Deferral Capture
                        with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2.5"):
                            ui.label("Trade Decision / Deferral Note").classes("text-xs font-bold text-slate-900 mb-1")
                            if cmp_rec.decision_note is not None:
                                dn = cmp_rec.decision_note
                                ui.badge(f"Recorded Decision: {dn.decision}", color="positive" if dn.decision != "defer" else "warning").props("dense")
                                ui.label(f"Rationale: {dn.rationale}").classes("text-xs text-slate-800 mt-1")
                                if dn.decisive_requirement:
                                    ui.label(f"Decisive Requirement: {dn.decisive_requirement}").classes("text-[11px] text-slate-600")
                                if dn.coverage_limitations:
                                    ui.label(f"Coverage Limitations: {', '.join(dn.coverage_limitations)}").classes("text-[11px] text-slate-600")
                                if not cmp_entry.inspection_only:
                                    ui.label("Decision recorded on this session's frozen comparison. Save the comparison file to reopen it later.").classes("text-xs text-slate-700")
                            elif not cmp_entry.inspection_only:
                                draft = decision_drafts.setdefault(cmp_entry.entry_id, {
                                    "choice": "defer", "rationale": "", "requirement": "", "limitations": "",
                                })
                                ui.label(
                                    f"A · {cmp_rec.suite_a_name} ({cmp_rec.run_id_a[:12]}) | "
                                    f"B · {cmp_rec.suite_b_name} ({cmp_rec.run_id_b[:12]})"
                                ).classes("text-xs text-slate-700")
                                with ui.row().classes("w-full gap-2 flex-wrap"):
                                    ui.select(
                                        options={"select_a": "Select Candidate A", "select_b": "Select Candidate B", "defer": "Defer Decision"},
                                        value=draft["choice"],
                                        label="Decision",
                                        on_change=lambda e: draft.__setitem__("choice", str(e.value)),
                                    ).props("outlined dense").classes("w-44")
                                    req_opts: dict[str, str] = {}
                                    if cmp_rec.frozen_brief is not None:
                                        for rq in cmp_rec.frozen_brief.requirements:
                                            req_opts[rq.requirement_id] = f"{rq.label} ({rq.requirement_id})"
                                    if draft["requirement"] and draft["requirement"] not in req_opts:
                                        req_opts[draft["requirement"]] = draft["requirement"]
                                    ui.select(
                                        options=req_opts,
                                        value=draft["requirement"] or None,
                                        label="Decisive Requirement (optional)",
                                        with_input=True,
                                        clearable=True,
                                        new_value_mode="add-unique",
                                        on_change=lambda e: draft.__setitem__("requirement", str(e.value or "")),
                                    ).props(
                                        'outlined dense popup-content-class="bg-white text-slate-900 shadow-lg border border-slate-200"'
                                    ).classes("min-w-[230px] flex-1 bg-white")
                                    ui.input(
                                        "Coverage Limitations (comma-separated)",
                                        value=draft["limitations"],
                                        on_change=lambda e: draft.__setitem__("limitations", str(e.value or "")),
                                    ).props("outlined dense").classes("flex-1 min-w-[180px]")
                                ui.textarea(
                                    "Mandatory Engineering Rationale",
                                    value=draft["rationale"],
                                    on_change=lambda e: draft.__setitem__("rationale", str(e.value or "")),
                                ).props("outlined dense rows=2").classes("w-full mt-1")

                                def _commit_decision() -> None:
                                    if session.active_suite_comparison_id != cmp_entry.entry_id:
                                        return
                                    rat = draft["rationale"].strip()
                                    if not rat:
                                        ui.notify("Rationale is required to record a decision.", type="warning")
                                        return
                                    lims = [x.strip() for x in draft["limitations"].split(",") if x.strip()]
                                    try:
                                        session.record_suite_comparison_decision(
                                            cmp_entry.entry_id,
                                            decision=draft["choice"],
                                            rationale=rat,
                                            decisive_requirement=draft["requirement"],
                                            coverage_limitations=lims,
                                        )
                                    except ValueError as exc:
                                        ui.notify(str(exc), type="warning")
                                        return
                                    decision_drafts.pop(cmp_entry.entry_id, None)
                                    _refresh_panel()
                                    ui.notify("Decision recorded for this session. Save the comparison with its decision to keep it.", type="positive")

                                ui.button("Commit Decision Note", icon="check", on_click=_commit_decision).props(
                                    "unelevated color=primary dense size=sm no-caps mt-1"
                                )
                            else:
                                ui.label("No decision note recorded in this imported comparison.").classes("text-xs text-slate-500")

            # ------------------------------------------------------------------
            # 3. Read-Only Suite Result Viewer (.suite-result.json) (UX-14)
            # ------------------------------------------------------------------
            with ui.tab_panel(t_art).classes("p-0"):
                if not session.imported_suite_results:
                    ui.label("No .suite-result.json artifacts loaded. Use Open File or Workspace Files to load one.").classes(
                        "text-sm text-slate-500 p-4"
                    )
                else:
                    res_opts = {rid: r.label for rid, r in session.imported_suite_results.items()}
                    if session.active_imported_suite_result_id not in res_opts:
                        session.active_imported_suite_result_id = next(iter(res_opts))
                    res_entry = session.imported_suite_results[session.active_imported_suite_result_id]
                    r_rec = res_entry.record
                    with ui.card().classes("w-full p-3 border border-slate-200"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                            with ui.row().classes("items-center gap-2"):
                                ui.select(
                                    options=res_opts,
                                    value=res_entry.entry_id,
                                    label="Loaded Suite Result",
                                    on_change=lambda e: (
                                        setattr(session, "active_imported_suite_result_id", str(e.value)),
                                        _refresh_panel(),
                                    ),
                                ).props("outlined dense").classes("w-72")
                                ui.badge("READ-ONLY ARTIFACT", color="blue-grey").props("dense")
                                _run_status(r_rec)
                            ui.button(
                                "Regenerate Offline HTML",
                                icon="description",
                                on_click=lambda rec_obj=r_rec: _download_html(
                                    *session.build_suite_report_html_from_record(rec_obj)
                                ),
                            ).props('unelevated dense size=sm no-caps color=deep-purple data-suite-anchor="suite-review-result"')

                        if r_rec.export_context is not None and r_rec.export_context.is_stale:
                            ui.label(f"Stale Export Banner: {r_rec.export_context.stale_reason}").classes(
                                "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2"
                            )
                        ui.label(
                            f"Run ID: {r_rec.suite_run_id} · Authoring Snapshot: {r_rec.authoring_checkpoint} · Solver: {r_rec.solver_code_revision}"
                        ).classes("text-xs font-mono text-slate-700 mb-2")

                        with ui.expansion("Captured Brief", icon="assignment").classes("w-full"):
                            ui.html(render_frozen_brief(r_rec.frozen_brief), sanitize=False).classes("w-full")

                        if r_rec.unmapped_brief_clauses:
                            with ui.card().classes("w-full p-2 bg-amber-50 border border-amber-300 mb-2"):
                                ui.label(
                                    f"Incomplete Brief Mapping: {len(r_rec.unmapped_brief_clauses)} unmapped specification clause(s) remain outside configured checks."
                                ).classes("text-xs font-bold text-amber-900")
                                for cl in r_rec.unmapped_brief_clauses:
                                    ui.label(
                                        f"• {cl.get('clause_id', '')}: {cl.get('raw_text', '')}"
                                        + (f" (src={cl.get('source_ref')})" if cl.get("source_ref") else "")
                                    ).classes("text-[11px] text-amber-900 ml-2")

                        g_cols = [
                            {"name": "id", "label": "Row", "field": "id", "align": "left"},
                            {"name": "lbl", "label": "Label", "field": "lbl", "align": "left"},
                            {"name": "st", "label": "Status", "field": "st", "align": "left"},
                            {"name": "val", "label": "Value", "field": "val", "align": "right"},
                            {"name": "mgn", "label": "Margin", "field": "mgn", "align": "right"},
                        ]
                        g_rows = [
                            {
                                "id": row.row_id,
                                "lbl": row.scope_label,
                                "st": suite_status_label(row.status),
                                "val": finding_value_label(r_rec, row),
                                "mgn": f"{row.signed_margin:+.4g}" if row.signed_margin is not None else "n/a",
                            }
                            for row in (*r_rec.governing_rows, *r_rec.diagnostic_rows)
                        ]
                        ui.table(columns=g_cols, rows=g_rows, row_key="id", pagination={"rowsPerPage": 0}).props(
                            "dense flat bordered hide-bottom wrap-cells"
                        ).classes("w-full mb-2")

                        if r_rec.sample_traces:
                            svc_ids = sorted({t.service_id for t in r_rec.sample_traces})
                            if local_state["res_service_id"] not in svc_ids:
                                local_state["res_service_id"] = svc_ids[0]
                            metrics = sorted({t.metric for t in r_rec.sample_traces if t.service_id == local_state["res_service_id"]})
                            if local_state["res_metric"] not in metrics:
                                local_state["res_metric"] = metrics[0]
                            ui.plotly(
                                plot_suite_sampled_metric(r_rec, local_state["res_service_id"], local_state["res_metric"])
                            ).classes("w-full mb-2")
                        if r_rec.power_summaries:
                            ui.plotly(plot_suite_chassis_power(r_rec)).classes("w-full mb-2")

                        if r_rec.observation_ledger:
                            ui.label("Observation Provenance Ledger").classes("text-xs font-bold text-slate-800 mb-1")
                            obs_cols = [
                                {"name": "id", "label": "ID", "field": "id", "align": "left"},
                                {"name": "kind", "label": "Kind", "field": "kind", "align": "left"},
                                {"name": "origin", "label": "Origin", "field": "origin", "align": "left"},
                                {"name": "fresh", "label": "Freshness", "field": "fresh", "align": "left"},
                                {"name": "rej", "label": "Note / Exclusion", "field": "rej", "align": "left"},
                            ]
                            obs_rows = [
                                {
                                    "id": o.get("id", ""),
                                    "kind": o.get("kind", ""),
                                    "origin": o.get("origin", ""),
                                    "fresh": o.get("freshness", ""),
                                    "rej": (
                                        (o.get("rejection_reason") or "used")
                                        + (f" | Revalidation: {o.get('revalidation_note')}" if o.get("revalidation_note") else "")
                                    ),
                                }
                                for o in r_rec.observation_ledger
                            ]
                            ui.table(columns=obs_cols, rows=obs_rows, row_key="id", pagination={"rowsPerPage": 0}).props(
                                "dense flat bordered hide-bottom wrap-cells"
                            ).classes("w-full")

            # ------------------------------------------------------------------
            # 4. Strict Replay Viewer (.suite-replay.json) (UX-14)
            # ------------------------------------------------------------------
            with ui.tab_panel(t_rep).classes("p-0"):
                def _open_replay_from_ws() -> None:
                    if ctx.workspace_io is None:
                        ui.notify("Workspace directory is not configured; use Open File.", type="info")
                        return
                    r_files = [
                        f for f in ctx.workspace_io.list_workspace_files()
                        if f.rel_path.endswith(".suite-replay.json") or f.kind == "suite_replay"
                    ]
                    if not r_files:
                        ui.notify("No .suite-replay.json bundles found in workspace.", type="info")
                        return
                    rbox = {"rel": r_files[0].rel_path}
                    with ui.dialog() as rdlg, ui.card().classes("w-full max-w-lg p-4"):
                        ui.label("Open Strict Replay Bundle from Workspace").classes("text-sm font-bold mb-2")
                        ui.select(
                            options={f.rel_path: f.rel_path for f in r_files},
                            value=rbox["rel"],
                            label="Replay Bundle (.suite-replay.json)",
                            on_change=lambda e: rbox.__setitem__("rel", str(e.value)),
                        ).props("outlined dense").classes("w-full mb-2")

                        async def _load_rep() -> None:
                            rdlg.close()
                            if ctx.on_open_workspace_file is not None:
                                await ctx.on_open_workspace_file(rbox["rel"])

                        with ui.row().classes("w-full justify-end gap-2"):
                            ui.button("Cancel", on_click=rdlg.close).props("flat dense no-caps")
                            ui.button("Open Replay", icon="replay", on_click=_load_rep).props("unelevated color=primary dense no-caps")
                    rdlg.open()

                if not session.imported_suite_replays:
                    with ui.row().classes("w-full items-center justify-between gap-2 p-4 bg-slate-50 border border-slate-200 rounded flex-wrap"):
                        ui.label("No .suite-replay.json bundles loaded yet.").classes("text-sm text-slate-600")
                        with ui.row().classes("items-center gap-2"):
                            if ctx.workspace_io is not None:
                                ui.button("Open Replay from Workspace…", icon="folder_special", on_click=_open_replay_from_ws).props(
                                    "unelevated color=primary dense size=sm no-caps"
                                )
                            ui.button("Open Local File…", icon="folder_open", on_click=ctx.on_open_file_dialog).props(
                                "outline color=primary dense size=sm no-caps"
                            )
                else:
                    if ctx.workspace_io is not None:
                        with ui.row().classes("w-full justify-end mb-1"):
                            ui.button("Open Replay from Workspace…", icon="folder_special", on_click=_open_replay_from_ws).props(
                                "flat dense size=sm no-caps color=primary"
                            )
                    rep_opts = {rid: r.label for rid, r in session.imported_suite_replays.items()}
                    if session.active_suite_replay_id not in rep_opts:
                        session.active_suite_replay_id = next(iter(rep_opts))
                    rep_entry = session.imported_suite_replays[session.active_suite_replay_id]
                    bnd = rep_entry.bundle
                    with ui.card().classes("w-full p-3 border border-slate-200"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                            with ui.row().classes("items-center gap-2"):
                                ui.select(
                                    options=rep_opts,
                                    value=rep_entry.entry_id,
                                    label="Loaded Replay Bundle",
                                    on_change=lambda e: (
                                        setattr(session, "active_suite_replay_id", str(e.value)),
                                        _refresh_panel(),
                                    ),
                                ).props("outlined dense").classes("w-72")
                                ui.badge("READ-ONLY REPLAY BUNDLE", color="indigo").props("dense")

                            async def _do_replay(rid: str = rep_entry.entry_id) -> None:
                                if local_state["replaying"]:
                                    return
                                local_state["replaying"] = True
                                local_state["replay_error"] = None
                                _refresh_panel()
                                try:
                                    await run.io_bound(session.run_strict_suite_replay, rid)
                                except Exception as exc:
                                    local_state["replay_error"] = str(exc)
                                finally:
                                    local_state["replaying"] = False
                                    _refresh_panel()

                            ui.button("Run Strict Replay", icon="play_arrow", on_click=_do_replay).props(
                                'unelevated color=primary dense size=sm no-caps data-suite-anchor="suite-review-replay"'
                            ).set_enabled(not local_state["replaying"])

                        ui.label(
                            f"Frozen Brief: {bnd.expected_comparison.frozen_brief_id[:12]} · "
                            f"Expected Solver: {bnd.solver_code_revision} · "
                            f"Run A: {bnd.expected_comparison.run_id_a[:12]} vs Run B: {bnd.expected_comparison.run_id_b[:12]}"
                        ).classes("text-xs font-mono text-slate-700 mb-2")

                        if bnd.expected_comparison.decision_note is not None:
                            dn = bnd.expected_comparison.decision_note
                            ui.label(f"Captured Decision: {dn.decision} — {dn.rationale}").classes(
                                "text-xs text-slate-800 bg-slate-50 border border-slate-200 rounded p-2 mb-2"
                            )

                        if local_state["replaying"]:
                            ui.spinner(size="sm")
                        if local_state["replay_error"]:
                            ui.label(str(local_state["replay_error"])).classes("text-xs text-red-700")

                        ver = rep_entry.last_verification
                        if ver is not None:
                            with ui.card().classes(
                                f"w-full p-2.5 border {'border-emerald-300 bg-emerald-50' if ver.reconciled else 'border-red-300 bg-red-50'}"
                            ):
                                ui.badge(
                                    "RECONCILED (ZERO DISCREPANCIES)" if ver.reconciled else f"DISCREPANCY ({len(ver.discrepancies)})",
                                    color="positive" if ver.reconciled else "negative",
                                ).props("dense")
                                ui.label(
                                    f"Solver Revision: expected={ver.expected_solver_revision}, actual={ver.actual_solver_revision} "
                                    f"(changed={ver.solver_version_changed})"
                                ).classes("text-xs font-mono text-slate-800 mt-1")
                                for d_err in ver.discrepancies:
                                    ui.label(f"• {d_err}").classes("text-xs text-red-800")

    def _refresh_panel() -> None:
        nonlocal panel_pending
        if not panel_pending:
            panel_pending = True
            _panel.refresh()

    def refresh_review() -> None:
        if panel_pending:
            return
        if rendered_workspace != _workspace_key():
            _refresh_panel()
        elif refresh_run is not None and rendered_run != _run_key():
            refresh_run()

    def open_review(tab: str) -> None:
        local_state["subtab"] = tab
        _refresh_panel()

    ctx.on_open_suite_review = open_review
    _panel()
    return refresh_review
