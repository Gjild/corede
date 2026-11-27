"""SystemSuite Review Workspace — Snapshot, Fork, Common-Brief A/B Comparison, Decision, Read-Only Intake & Strict Replay (UX-12, UX-14).

Zero RF physics math: delegates strictly to ``WorkbenchSession``, ``corede.engine``, and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from nicegui import run, ui

from corede.render import plot_empty_state, plot_suite_chassis_power, plot_suite_sampled_metric
from corede.ui.toolbar import WorkbenchUIContext


def build_suite_review_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Phase 4 Review workspace and return its refresh callable."""
    session = ctx.session
    local_state: dict[str, Any] = {
        "subtab": "current",
        "slot_a_id": None,
        "slot_b_id": None,
        "brief_from": "a",
        "comparing": False,
        "compare_error": None,
        "replaying": False,
        "replay_error": None,
        "dec_choice": "defer",
        "dec_rationale": "",
        "dec_req": "",
        "dec_lims": "",
        "res_service_id": None,
        "res_metric": None,
    }

    @ui.refreshable
    def _panel() -> None:
        # Auto-select subtab when a read-only artifact was just opened and no live suite is active
        if session.active_imported_suite_result_id and local_state["subtab"] == "current" and session.active_suite_slot is None:
            local_state["subtab"] = "artifacts"
        elif session.active_suite_replay_id and local_state["subtab"] == "current" and session.active_suite_slot is None:
            local_state["subtab"] = "replay"
        elif session.active_suite_comparison_id and local_state["subtab"] == "current" and session.active_suite_slot is None:
            local_state["subtab"] = "compare"

        with ui.tabs(value=local_state["subtab"]).props(
            "dense inline-label align=left"
        ).classes("w-full bg-slate-50 border border-slate-200 rounded mb-2") as rev_tabs:
            t_cur = ui.tab("current", label="Current Run & Fork", icon="fact_check")
            t_cmp = ui.tab("compare", label=f"A/B Trade Comparison ({len(session.suite_comparisons)})", icon="compare_arrows")
            t_art = ui.tab("artifacts", label=f"Read-Only Results ({len(session.imported_suite_results)})", icon="inventory_2")
            t_rep = ui.tab("replay", label=f"Strict Replay ({len(session.imported_suite_replays)})", icon="replay")

        rev_tabs.on_value_change(lambda e: local_state.__setitem__("subtab", str(e.value)))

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
                    rec = s_slot.last_record
                    exp_ctx = session.describe_suite_export_context(s_slot.slot_id)
                    with ui.card().classes("w-full p-4"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                            ui.label(f"Review Package — {s_slot.suite.name}").classes("text-base font-bold text-slate-900")

                            def _open_fork_dialog() -> None:
                                box = {"name": f"{s_slot.suite.name} (Fork)", "switch": True}
                                with ui.dialog() as dlg, ui.card().classes("w-96 p-4 bg-white"):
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
                                            _panel.refresh()
                                        ui.notify(f"Forked '{forked_slot.suite.name}'.", type="positive")

                                    with ui.row().classes("w-full justify-end gap-2"):
                                        ui.button("Cancel", on_click=dlg.close).props("flat dense")
                                        ui.button("Fork Suite", icon="call_split", on_click=_do_fork).props("unelevated color=primary dense")
                                dlg.open()

                            ui.button("Fork SystemSuite...", icon="call_split", on_click=_open_fork_dialog).props(
                                "outline dense no-caps color=indigo"
                            )

                        if rec is None:
                            ui.label("Evaluate the suite to capture a reviewed run record.").classes("text-xs text-slate-600")
                        else:
                            ui.label(
                                f"Verdict: {rec.overall_status.value} · Run ID: {rec.suite_run_id} · Authoring Snapshot: {rec.authoring_checkpoint}"
                            ).classes("text-xs font-mono text-slate-700 mb-2")
                            if exp_ctx.is_stale:
                                ui.label(f"Stale Notice: {exp_ctx.stale_reason}").classes(
                                    "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2"
                                )
                            with ui.row().classes("gap-2 flex-wrap"):
                                ui.button(
                                    "Export Stale Run JSON" if exp_ctx.is_stale else "Export Reviewed Run JSON (.suite-result.json)",
                                    icon="download",
                                    on_click=lambda: (
                                        lambda txt, fn: ui.download(txt.encode("utf-8"), filename=fn)
                                    )(*session.build_suite_result_json(s_slot.slot_id)),
                                ).props("outline dense no-caps color=primary")
                                ui.button(
                                    "Export Stale Run HTML" if exp_ctx.is_stale else "Export Offline Review HTML",
                                    icon="description",
                                    on_click=lambda: (
                                        lambda h, fn: ui.download(h.encode("utf-8"), filename=fn)
                                    )(*session.build_suite_report_html(s_slot.slot_id)),
                                ).props("unelevated dense no-caps color=deep-purple")

            # ------------------------------------------------------------------
            # 2. Common-Brief A/B Comparison & Decision Capture (UX-12)
            # ------------------------------------------------------------------
            with ui.tab_panel(t_cmp).classes("p-0"):
                suite_opts = {sid: f"{sl.suite.name} ({sid})" for sid, sl in session.suite_slots.items()}
                if suite_opts:
                    if local_state["slot_a_id"] not in suite_opts:
                        local_state["slot_a_id"] = session.active_suite_slot_id or next(iter(suite_opts))
                    if local_state["slot_b_id"] not in suite_opts:
                        keys = list(suite_opts.keys())
                        local_state["slot_b_id"] = keys[1] if len(keys) > 1 else keys[0]

                    with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
                        ui.label("Common-Brief A/B Suite Comparison").classes("text-sm font-bold text-slate-800 mb-1")
                        with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                            ui.select(
                                options=suite_opts,
                                value=local_state["slot_a_id"],
                                label="Candidate A",
                                on_change=lambda e: (local_state.__setitem__("slot_a_id", str(e.value)), _panel.refresh()),
                            ).props("outlined dense").classes("w-60")
                            ui.select(
                                options=suite_opts,
                                value=local_state["slot_b_id"],
                                label="Candidate B",
                                on_change=lambda e: (local_state.__setitem__("slot_b_id", str(e.value)), _panel.refresh()),
                            ).props("outlined dense").classes("w-60")
                            ui.select(
                                options={"a": "Frozen Brief from A", "b": "Frozen Brief from B"},
                                value=local_state["brief_from"],
                                label="Frozen Brief Source",
                                on_change=lambda e: local_state.__setitem__("brief_from", str(e.value)),
                            ).props("outlined dense").classes("w-44")

                            async def _run_cmp() -> None:
                                local_state["comparing"] = True
                                local_state["compare_error"] = None
                                _panel.refresh()
                                try:
                                    sa = session.suite_slots[local_state["slot_a_id"]].suite
                                    sb = session.suite_slots[local_state["slot_b_id"]].suite
                                    bf: Literal["a", "b"] = local_state["brief_from"]
                                    entry = await run.io_bound(
                                        session.run_suite_comparison,
                                        sa,
                                        sb,
                                        brief_from=bf,
                                        slot_a_id=local_state["slot_a_id"],
                                        slot_b_id=local_state["slot_b_id"],
                                    )
                                    session.active_suite_comparison_id = entry.entry_id
                                except Exception as exc:
                                    local_state["compare_error"] = str(exc)
                                finally:
                                    local_state["comparing"] = False
                                    _panel.refresh()

                            ui.button("Run Common-Brief Comparison", icon="compare_arrows", on_click=_run_cmp).props(
                                "unelevated color=primary dense no-caps"
                            )
                            if ctx.workspace_io is not None:
                                ui.button("Open Candidate from Workspace...", on_click=ctx.on_open_workspace_picker).props(
                                    "flat dense size=sm no-caps"
                                )

                        # Brief Diff Preview
                        sa_cur = session.suite_slots[local_state["slot_a_id"]].suite
                        sb_cur = session.suite_slots[local_state["slot_b_id"]].suite
                        b_diffs = session.diff_suite_briefs(sa_cur, sb_cur)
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
                    cmp_opts = {cid: c.label for cid, c in session.suite_comparisons.items()}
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
                                        _panel.refresh(),
                                    ),
                                ).props("outlined dense").classes("w-72")
                                if cmp_entry.inspection_only:
                                    ui.badge("READ-ONLY IMPORTED COMPARISON", color="blue-grey").props("dense")
                            with ui.row().classes("gap-1.5 flex-wrap"):
                                ui.button(
                                    "Export .suite-comparison.json",
                                    icon="download",
                                    on_click=lambda eid=cmp_entry.entry_id: (
                                        lambda txt, fn: ui.download(txt.encode("utf-8"), filename=fn)
                                    )(*session.build_suite_comparison_json(eid)),
                                ).props("outline dense size=sm no-caps color=primary")
                                if cmp_entry.snapshot_a is not None and cmp_entry.snapshot_b is not None:
                                    ui.button(
                                        "Export Strict Replay (.suite-replay.json)",
                                        icon="replay",
                                        on_click=lambda eid=cmp_entry.entry_id: (
                                            lambda txt, fn: ui.download(txt.encode("utf-8"), filename=fn)
                                        )(*session.build_suite_replay_bundle_json(eid)),
                                    ).props("outline dense size=sm no-caps color=indigo")
                                ui.button(
                                    "Export B Offline HTML (with Decision)",
                                    icon="description",
                                    on_click=lambda rec_b=cmp_rec.record_b, dn=cmp_rec.decision_note, cs={
                                        "frozen_brief_id": cmp_rec.frozen_brief_id,
                                        "run_id_a": cmp_rec.run_id_a,
                                        "run_id_b": cmp_rec.run_id_b,
                                    }: (lambda h, fn: ui.download(h.encode("utf-8"), filename=fn))(
                                        *session.build_suite_report_html_from_record(
                                            rec_b, decision_note=dn, comparison_summary=cs
                                        )
                                    ),
                                ).props("unelevated dense size=sm no-caps color=deep-purple")

                        ui.label(
                            f"Frozen Brief: {cmp_rec.frozen_brief_id[:12]} (from {cmp_rec.brief_from.upper()}) · "
                            f"Run A ({cmp_rec.suite_a_name}): {cmp_rec.run_id_a[:12]} [{cmp_rec.record_a.overall_status.value}] · "
                            f"Run B ({cmp_rec.suite_b_name}): {cmp_rec.run_id_b[:12]} [{cmp_rec.record_b.overall_status.value}]"
                        ).classes("text-xs font-mono text-slate-700 mb-2")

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
                            {"name": "seams", "label": "Seam Count (A/B)", "field": "seams", "align": "center"},
                        ]
                        al_rows = [
                            {
                                "req": f"{ar.scope_label} ({ar.parent_requirement_id})",
                                "method": ar.method,
                                "st_a": ar.row_a.status.value if ar.row_a else "MISSING",
                                "mgn_a": f"{ar.row_a.signed_margin:+.3g}" if (ar.row_a and ar.row_a.signed_margin is not None) else "n/a",
                                "st_b": ar.row_b.status.value if ar.row_b else "MISSING",
                                "mgn_b": f"{ar.row_b.signed_margin:+.3g}" if (ar.row_b and ar.row_b.signed_margin is not None) else "n/a",
                                "seams": f"{len(ar.seams_a)} / {len(ar.seams_b)}",
                            }
                            for ar in cmp_rec.aligned_rows
                        ]
                        ui.table(columns=al_cols, rows=al_rows, row_key="req", pagination={"rowsPerPage": 0}).props(
                            "dense flat bordered hide-bottom wrap-cells"
                        ).classes("w-full mb-2")

                        # Sampled Comparison Table
                        if cmp_rec.sampled_comparisons:
                            ui.label("Sampled Comparison (Independent Extrema & Paired B − A Deltas)").classes(
                                "text-xs font-bold text-slate-800 mt-1 mb-1"
                            )
                            sp_cols = [
                                {"name": "req", "label": "Requirement / Metric", "field": "req", "align": "left"},
                                {"name": "ext_a", "label": "Extremum A", "field": "ext_a", "align": "right"},
                                {"name": "ext_b", "label": "Extremum B", "field": "ext_b", "align": "right"},
                                {"name": "delta", "label": "Δ (B − A)", "field": "delta", "align": "right"},
                                {"name": "paired", "label": "Paired Pts / Extra", "field": "paired", "align": "center"},
                                {"name": "missing", "label": "Missing Pair Reasons", "field": "missing", "align": "left"},
                            ]
                            sp_rows = [
                                {
                                    "req": f"{sc.requirement_id} ({sc.metric}, {sc.unit})",
                                    "ext_a": (
                                        f"{sc.extremum_a:.3g} @ {sc.limiting_freq_a_hz/1e6:g} MHz ({sc.qual_a})"
                                        if sc.extremum_a is not None and sc.limiting_freq_a_hz is not None
                                        else sc.status_a.value
                                    ),
                                    "ext_b": (
                                        f"{sc.extremum_b:.3g} @ {sc.limiting_freq_b_hz/1e6:g} MHz ({sc.qual_b})"
                                        if sc.extremum_b is not None and sc.limiting_freq_b_hz is not None
                                        else sc.status_b.value
                                    ),
                                    "delta": f"{sc.extremum_delta_b_minus_a:+.3g}" if sc.extremum_delta_b_minus_a is not None else "n/a",
                                    "paired": f"{sum(1 for p in sc.paired_points if p.available)}/{len(sc.paired_points)} (extra={len(sc.extra_cross_evaluated_coords_hz)})",
                                    "missing": "; ".join(sc.missing_pair_reasons[:2]) or "none",
                                }
                                for sc in cmp_rec.sampled_comparisons
                            ]
                            ui.table(columns=sp_cols, rows=sp_rows, row_key="req", pagination={"rowsPerPage": 0}).props(
                                "dense flat bordered hide-bottom wrap-cells"
                            ).classes("w-full mb-2")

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
                            elif not cmp_entry.inspection_only:
                                with ui.row().classes("w-full gap-2 flex-wrap"):
                                    ui.select(
                                        options={"select_a": "Select Candidate A", "select_b": "Select Candidate B", "defer": "Defer Decision"},
                                        value=local_state["dec_choice"],
                                        label="Decision",
                                        on_change=lambda e: local_state.__setitem__("dec_choice", str(e.value)),
                                    ).props("outlined dense").classes("w-44")
                                    ui.input(
                                        "Decisive Requirement (optional)",
                                        value=local_state["dec_req"],
                                        on_change=lambda e: local_state.__setitem__("dec_req", str(e.value or "")),
                                    ).props("outlined dense").classes("w-56")
                                    ui.input(
                                        "Coverage Limitations (comma-separated)",
                                        value=local_state["dec_lims"],
                                        on_change=lambda e: local_state.__setitem__("dec_lims", str(e.value or "")),
                                    ).props("outlined dense").classes("flex-1 min-w-[180px]")
                                ui.textarea(
                                    "Mandatory Engineering Rationale",
                                    value=local_state["dec_rationale"],
                                    on_change=lambda e: local_state.__setitem__("dec_rationale", str(e.value or "")),
                                ).props("outlined dense rows=2").classes("w-full mt-1")

                                def _commit_decision() -> None:
                                    rat = str(local_state["dec_rationale"] or "").strip()
                                    if not rat:
                                        ui.notify("Rationale is required to record a decision.", type="warning")
                                        return
                                    lims = [x.strip() for x in str(local_state["dec_lims"] or "").split(",") if x.strip()]
                                    session.record_suite_comparison_decision(
                                        cmp_entry.entry_id,
                                        decision=local_state["dec_choice"],
                                        rationale=rat,
                                        decisive_requirement=local_state["dec_req"],
                                        coverage_limitations=lims,
                                    )
                                    _panel.refresh()
                                    ui.notify("Recorded immutable SuiteDecisionNote.", type="positive")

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
                                        _panel.refresh(),
                                    ),
                                ).props("outlined dense").classes("w-72")
                                ui.badge("READ-ONLY ARTIFACT", color="blue-grey").props("dense")
                                ui.badge(r_rec.overall_status.value, color="positive" if r_rec.overall_status.value == "PASS" else "warning").props("dense")
                            ui.button(
                                "Regenerate Offline HTML",
                                icon="description",
                                on_click=lambda rec_obj=r_rec: (
                                    lambda h, fn: ui.download(h.encode("utf-8"), filename=fn)
                                )(*session.build_suite_report_html_from_record(rec_obj)),
                            ).props("unelevated dense size=sm no-caps color=deep-purple")

                        if r_rec.export_context is not None and r_rec.export_context.is_stale:
                            ui.label(f"Stale Export Banner: {r_rec.export_context.stale_reason}").classes(
                                "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2"
                            )
                        ui.label(
                            f"Run ID: {r_rec.suite_run_id} · Authoring Snapshot: {r_rec.authoring_checkpoint} · Solver: {r_rec.solver_code_revision}"
                        ).classes("text-xs font-mono text-slate-700 mb-2")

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
                                "st": row.status.value,
                                "val": f"{row.value:.4g} {row.unit or ''}".strip() if row.value is not None else "n/a",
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
                if not session.imported_suite_replays:
                    ui.label("No .suite-replay.json bundles loaded. Use Open File or Workspace Files to load one.").classes(
                        "text-sm text-slate-500 p-4"
                    )
                else:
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
                                        _panel.refresh(),
                                    ),
                                ).props("outlined dense").classes("w-72")
                                ui.badge("READ-ONLY REPLAY BUNDLE", color="indigo").props("dense")

                            async def _do_replay(rid: str = rep_entry.entry_id) -> None:
                                local_state["replaying"] = True
                                local_state["replay_error"] = None
                                _panel.refresh()
                                try:
                                    await run.io_bound(session.run_strict_suite_replay, rid)
                                except Exception as exc:
                                    local_state["replay_error"] = str(exc)
                                finally:
                                    local_state["replaying"] = False
                                    _panel.refresh()

                            ui.button("Run Strict Replay", icon="play_arrow", on_click=_do_replay).props(
                                "unelevated color=primary dense size=sm no-caps"
                            )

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

    _panel()
    return _panel.refresh
