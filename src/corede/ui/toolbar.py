"""Top header, Open Documents strip, Undo/Redo, Presets, and Unified Operating Scenario & Corners bar.

Zero RF physics math: delegates all state mutations strictly to ``WorkbenchSession``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from nicegui import ui

from corede.designs.presets.elint_dual_superhet import get_elint_presets
from corede.designs.presets.sub6_baseline import get_presets
from corede.engine import ConservatismConfig
from corede.engine.identity import resolve_eval_temp_corners
from corede.ui.session import OpenDesignSlot, WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager


@dataclass
class WorkbenchUIContext:
    """Shared coordinator passed across modular NiceGUI workspace panels."""

    session: WorkbenchSession
    workspace_io: WorkspaceDirManager | None = None
    ui_mode: Literal["hub", "suite", "member_drill", "standalone"] = "hub"
    suite_tab: Literal["brief", "system", "receivers", "evaluate", "review"] = "evaluate"
    receiver_tab: Literal["design", "freq_plan", "optimize", "audits", "coherence", "signoff"] = "design"
    active_workspace: str = "hub"
    syncing_controls: bool = False
    refresh_hooks: list[Callable[[], None]] = field(default_factory=list)
    suite_status_refreshers: list[Callable[[], None]] = field(default_factory=list)
    workspace_refreshers: dict[str, Callable[[], None]] = field(default_factory=dict)
    in_flight_domains: set[tuple[str, str]] = field(default_factory=set)
    suite_finding_returns: dict[str, dict[str, Any]] = field(default_factory=dict)
    reviewing_suite_artifact: bool = False

    # Callbacks wired by app.py
    on_activate_slot: Callable[[str, bool], None] = lambda sid, ev: None
    on_slot_mutated: Callable[[str], None] = lambda sid: None
    on_ensure_domain_async: Callable[[str, str], str | None] = lambda sid, dom: None
    on_refresh_display: Callable[[], None] = lambda: None
    on_open_new_design: Callable[[], None] = lambda: None
    on_open_new_suite: Callable[[], None] = lambda: None
    on_open_modeled_suite: Callable[[], None] = lambda: None
    on_go_hub: Callable[[], None] = lambda: None
    on_open_file_dialog: Callable[[], None] = lambda: None
    on_open_workspace_picker: Callable[[], None] = lambda: None
    on_open_workspace_file: Callable[[str], Awaitable[None]] | None = None
    on_save_active_slot: Callable[[], None] = lambda: None
    on_save_suite_as: Callable[[], None] = lambda: None
    on_rename_suite_slot: Callable[[], None] = lambda: None
    on_export_member_copy: Callable[[], None] = lambda: None
    on_download_copy: Callable[[], None] = lambda: None
    on_fork_active_slot: Callable[[], None] = lambda: None
    on_confirm_close_slot: Callable[[str], None] = lambda sid: None
    on_confirm_close_suite_slot: Callable[[str], None] = lambda sid: None
    on_undo: Callable[[], None] = lambda: None
    on_redo: Callable[[], None] = lambda: None
    on_select_stage: Callable[[str | None, bool], None] = lambda sid, rev: None
    on_switch_workspace: Callable[[str], None] = lambda ws: None
    on_switch_suite_tab: Callable[[str], None] = lambda st: None
    on_select_suite_system_subtab: Callable[[str], None] = lambda tab: None
    on_focus_suite_object: Callable[[str, dict[str, Any]], None] = lambda target, meta: None
    on_open_suite_review: Callable[[str], None] = lambda tab: None
    on_select_suite_finding: Callable[[str], None] = lambda row_id: None
    on_download_report: Callable[[], None] = lambda: None
    on_schedule_suite_eval: Callable[[str], None] = lambda sid: None
    on_eval_member_slot: Callable[[str], None] = lambda sid: None
    on_drill_into_suite_member: Callable[..., None] = lambda sid, did, **kw: None
    on_exit_member_drill: Callable[[], None] = lambda: None
    on_open_suite_evidence: Callable[..., None] = lambda *args, **kw: None
    on_activate_suite_slot: Callable[[str], None] = lambda sid: None

    @property
    def can_edit_current(self) -> bool:
        if self.ui_mode in ("suite", "member_drill"):
            return not self.reviewing_suite_artifact and self.session.active_suite_slot is not None
        return self.ui_mode == "standalone" and self.session.active_slot is not None

    @property
    def edit_workspace(self) -> str:
        if self.ui_mode == "member_drill" or (self.ui_mode == "suite" and self.suite_tab == "receivers"):
            return "suite_receivers"
        return self.active_workspace

    def refresh_chrome(self) -> None:
        for fn in self.refresh_hooks:
            fn()


def _corner_mode_for_slot(slot: OpenDesignSlot) -> Literal["nominal", "all_corners", "custom"]:
    tc = slot.doc.scenario.temp_corners_c
    if tc is None or len(tc) <= 1:
        return "nominal"
    if tuple(float(t) for t in tc) == (-40.0, 25.0, 85.0):
        return "all_corners"
    return "custom"


def build_header_and_scenario_bar(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Render top header, open-documents strip, and unified Operating Scenario & Corners bar."""
    session = ctx.session
    expanded_scenarios: set[str] = set()
    presets = {**get_presets(), **get_elint_presets()}

    def _open_preset(name: str) -> None:
        try:
            sl = session.open_preset(name, evaluate=True)
            ctx.on_activate_slot(sl.slot_id, False)
            ui.notify(f"Opened preset '{name}'.", type="positive")
        except Exception as exc:
            ui.notify(f"Preset error: {exc}", type="negative")

    def _do_undo() -> None:
        if ctx.on_undo is not None:
            ctx.on_undo()

    def _do_redo() -> None:
        if ctx.on_redo is not None:
            ctx.on_redo()

    @ui.refreshable
    def pinned_suite_context() -> None:
        slot = session.active_suite_slot
        if ctx.ui_mode not in ("suite", "member_drill") or slot is None:
            return
        suite = slot.suite
        if ctx.reviewing_suite_artifact:
            with ui.row().classes("w-full items-center gap-2 border-t border-slate-700 pt-1 text-xs text-slate-200"):
                ui.label("Read-only review")
                ui.button(
                    f"Return to {suite.name}", icon="arrow_back", on_click=lambda: ctx.on_activate_suite_slot(slot.slot_id),
                ).props("flat dense size=sm color=white no-caps")
            return
        finding = ctx.suite_finding_returns.get(slot.slot_id, {})
        on_finding_target = (
            (ctx.ui_mode == "suite" and ctx.suite_tab == finding.get("target"))
            or (ctx.ui_mode == "member_drill" and finding.get("target") == "receivers")
        )
        if on_finding_target:
            with ui.row().props('role=region aria-label="Active SystemSuite context"').classes(
                "w-full items-center gap-x-2 gap-y-0 border-t border-slate-700 pt-1 text-xs text-slate-200"
            ):
                ui.label(f"Refining · {finding['finding_label']}").classes("font-semibold text-white")
                ui.button(
                    "Back to suite finding", icon="arrow_back",
                    on_click=lambda: ctx.on_focus_suite_object("evaluate", ctx.suite_finding_returns[slot.slot_id]),
                ).props("flat dense size=sm color=white no-caps").classes("ml-auto")

    # ------------------------------------------------------------------
    # Top Compact Header
    # ------------------------------------------------------------------
    with ui.header(elevated=False).classes(
        "bg-slate-900 text-white px-3 py-1 flex flex-col items-stretch gap-1 border-b border-slate-700"
    ):
        with ui.row().classes("w-full items-center justify-between gap-2 flex-nowrap"):
            with ui.row().classes("items-center gap-1.5 flex-nowrap shrink-0"):
                ui.button(icon="home", on_click=ctx.on_go_hub).props('flat color=sky-4 dense round size=sm aria-label="Project Hub"').tooltip(
                    "Project Hub"
                )
                ui.label("corede").classes("text-base font-bold tracking-tight cursor-pointer whitespace-nowrap").on(
                    "click", lambda _: ctx.on_go_hub()
                )
                ui.label("Coherent RF Workbench").classes("text-xs text-slate-300 hidden xl:inline whitespace-nowrap")
                if ctx.workspace_io is not None:
                    ui.badge(f"WS: {ctx.workspace_io.root.name}", color="teal-3").props("dense outline").classes("whitespace-nowrap").tooltip(
                        f"Workspace directory: {ctx.workspace_io.root}"
                    )

            with ui.row().classes("items-center gap-1.5 flex-nowrap shrink-0"):
                new_suite_btn = ui.button("New SystemSuite", icon="hub", on_click=ctx.on_open_new_suite).props(
                    "unelevated color=indigo dense size=sm no-caps"
                ).classes("corede-desktop-file-actions whitespace-nowrap shrink-0")
                setup_buttons = [new_suite_btn]
                if ctx.workspace_io is not None:
                    setup_buttons.append(
                        ui.button("Workspace Files", icon="folder_special", on_click=ctx.on_open_workspace_picker).props(
                            "outline color=teal-3 dense size=sm no-caps"
                        ).classes("corede-desktop-file-actions whitespace-nowrap shrink-0")
                    )
                with ui.button("File & Presets", icon="folder_open").props("outline color=white dense size=sm no-caps").classes(
                    "corede-desktop-file-actions whitespace-nowrap shrink-0"
                ) as file_presets_btn:
                    with ui.menu():
                        ui.menu_item("New Standalone Design", on_click=ctx.on_open_new_design)
                        ui.menu_item("Open Local File…", on_click=ctx.on_open_file_dialog)
                        ui.separator()
                        ui.label("Quick-Start Presets").classes("text-[10px] font-bold uppercase text-slate-500 px-3 py-1")
                        for p_name in presets:
                            ui.menu_item(p_name, on_click=lambda n=p_name: _open_preset(n))
                setup_buttons.append(file_presets_btn)

                undo_btn = ui.button("Undo", icon="undo", on_click=_do_undo).props(
                    "flat color=white dense size=sm no-caps"
                ).classes("whitespace-nowrap shrink-0")
                redo_btn = ui.button("Redo", icon="redo", on_click=_do_redo).props(
                    "flat color=white dense size=sm no-caps"
                ).classes("whitespace-nowrap shrink-0")
                save_lbl = "Save (Ctrl+S)" if ctx.workspace_io is not None else "Save .corede.json"
                save_btn = ui.button(save_lbl, icon="save", on_click=ctx.on_save_active_slot).props(
                    "unelevated color=positive dense size=sm no-caps"
                ).classes("corede-save-action whitespace-nowrap shrink-0")
                with ui.button(icon="more_vert").props('flat color=white dense size=sm aria-label="More file actions"').classes(
                    "shrink-0"
                ) as more_btn:
                    with ui.menu():
                        ui.menu_item("New system study", on_click=ctx.on_open_new_suite).classes("corede-mobile-file-actions")
                        ui.menu_item("New receiver design", on_click=ctx.on_open_new_design).classes("corede-mobile-file-actions")
                        ui.menu_item("Open File", on_click=ctx.on_open_file_dialog).classes("corede-mobile-file-actions")
                        suite_actions = []
                        if ctx.workspace_io is not None:
                            ui.menu_item("Browse workspace files", on_click=ctx.on_open_workspace_picker).classes("corede-mobile-file-actions")
                            suite_actions.append(ui.menu_item("Save Editable Suite As...", on_click=ctx.on_save_suite_as))
                        suite_actions.append(ui.menu_item("Rename SystemSuite", on_click=ctx.on_rename_suite_slot))
                        member_copy = ui.menu_item("Export Member Copy (.corede.json)", on_click=ctx.on_export_member_copy)
                        more_sep = ui.separator()
                        fork_design = ui.menu_item("Save as New Design (Fork)", on_click=ctx.on_fork_active_slot)
                        standalone_actions = []
                        if ctx.workspace_io is not None:
                            standalone_actions.append(ui.menu_item("Download Standalone Copy (.corede.json)", on_click=ctx.on_download_copy))
                        receiver_report = ui.menu_item("Download Receiver PDR/CDR HTML Report", on_click=ctx.on_download_report)
        pinned_suite_context()

    # ------------------------------------------------------------------
    # Open Documents Strip & Unified Operating Scenario & Corners Bar
    # ------------------------------------------------------------------
    @ui.refreshable
    def open_docs_bar() -> None:
        sl_active = session.active_slot
        on_hub = ctx.ui_mode == "hub"
        for button in setup_buttons:
            button.set_visibility(not on_hub)
        show_undo_redo = (not on_hub) and ctx.ui_mode in ("standalone", "member_drill")
        undo_btn.set_visibility(show_undo_redo)
        redo_btn.set_visibility(show_undo_redo)
        save_btn.set_visibility(not on_hub)
        editing_suite = ctx.can_edit_current and ctx.ui_mode in ("suite", "member_drill")
        editing_member = ctx.can_edit_current and ctx.ui_mode == "member_drill" and sl_active is not None
        editing_standalone = ctx.can_edit_current and ctx.ui_mode == "standalone"
        for action in suite_actions:
            action.set_visibility(editing_suite)
        for action in standalone_actions:
            action.set_visibility(editing_standalone)
        member_copy.set_visibility(editing_member)
        more_sep.set_visibility(editing_member or editing_standalone)
        more_btn.set_visibility(not on_hub)
        fork_design.set_visibility(editing_member or editing_standalone)
        receiver_report.set_visibility(editing_member or editing_standalone)
        undo_btn.set_enabled(show_undo_redo and ctx.can_edit_current and session.can_undo_context(ctx.edit_workspace))
        redo_btn.set_enabled(show_undo_redo and ctx.can_edit_current and session.can_redo_context(ctx.edit_workspace))
        auth_suite = session.authoritative_suite_for_context(ctx.edit_workspace)
        save_enabled = ctx.can_edit_current and (auth_suite is not None or sl_active is not None)
        save_btn.set_enabled(save_enabled)
        if auth_suite is not None:
            save_btn.set_text(
                "Save Suite (Ctrl+S)" if ctx.workspace_io is not None else "Save Suite"
            )
            dest = auth_suite.workspace_rel_path or auth_suite.source_filename or "unsaved draft"
            save_btn.props(f'title="Save SystemSuite \'{auth_suite.suite.name}\' -> {dest}"')
        else:
            save_btn.set_text("Save (Ctrl+S)" if ctx.workspace_io is not None else "Save .corede.json")
            dest = (sl_active.workspace_rel_path or sl_active.source_filename or "unsaved design") if sl_active else ""
            tip = f"Save standalone design -> {dest}" if dest else "Save active design"
            save_btn.props(f'title="{tip}"')

        if ctx.ui_mode == "member_drill":
            return
        standalone_slots = [(sid, sl) for sid, sl in session.slots.items() if not sl.parent_suite_slot_id]
        if not standalone_slots and not session.suite_slots:
            return
        with ui.row().classes(
            "w-full items-center gap-1.5 px-2 py-0.5 bg-white border border-slate-200 rounded shadow-xs flex-wrap"
        ):
            if session.suite_slots:
                with ui.row().classes("items-center gap-1 flex-nowrap"):
                    ui.label("Suites:").classes("text-[11px] font-semibold text-indigo-700 shrink-0")
                    for ssid, ssl in session.suite_slots.items():
                        is_s_act = ctx.ui_mode == "suite" and not ctx.reviewing_suite_artifact and ssid == session.active_suite_slot_id
                        s_lbl = f"{ssl.suite.name}{' •' if ssl.is_dirty else ''}"
                        s_cls = "bg-indigo-600 text-white" if is_s_act else "bg-indigo-50 text-indigo-900 hover:bg-indigo-100"
                        dest_tip = ssl.workspace_rel_path or ssl.source_filename or "Unsaved suite draft"
                        with ui.row().classes(f"items-center rounded px-1.5 py-0 gap-0.5 max-w-[260px] flex-nowrap {s_cls}").tooltip(f"{ssl.suite.name} ({dest_tip})"):
                            ui.button(
                                s_lbl,
                                on_click=lambda s=ssid: ctx.on_activate_suite_slot(s),
                            ).props("flat dense size=sm no-caps").classes(
                                ("text-white font-semibold truncate max-w-[210px]" if is_s_act else "text-indigo-900 truncate max-w-[210px]")
                            )
                            if ssl.is_evaluating:
                                ui.spinner(size="xs", color="white" if is_s_act else "primary")
                            elif ssl.result_stale:
                                ui.icon("schedule", size="xs").tooltip("Suite evaluation stale / pending")
                            ui.button(
                                icon="close",
                                on_click=lambda s=ssid: ctx.on_confirm_close_suite_slot(s),
                            ).props("flat dense round size=xs").classes("text-white/80 shrink-0" if is_s_act else "text-indigo-700 shrink-0").props.update({"aria-label": f"Close suite {ssl.suite.name}"})

            if standalone_slots:
                with ui.row().classes("items-center gap-1 flex-nowrap"):
                    ui.label("Designs:").classes("text-[11px] font-semibold text-slate-500 ml-1 shrink-0")
                    for sid, sl in standalone_slots:
                        is_act = ctx.ui_mode == "standalone" and sid == session.active_slot_id
                        lbl = session.slot_display_label(sl)
                        btn_cls = "bg-blue-600 text-white" if is_act else "bg-slate-100 text-slate-800 hover:bg-slate-200"
                        with ui.row().classes(f"items-center rounded px-1.5 py-0 gap-0.5 max-w-[260px] flex-nowrap {btn_cls}").tooltip(lbl):
                            ui.button(
                                lbl,
                                on_click=lambda s=sid: ctx.on_activate_slot(s, True),
                            ).props("flat dense size=sm no-caps").classes(
                                ("text-white font-semibold truncate max-w-[210px]" if is_act else "text-slate-800 truncate max-w-[210px]")
                            )
                            if sl.is_evaluating:
                                ui.spinner(size="xs", color="white" if is_act else "primary")
                            elif sl.result_stale:
                                ui.icon("schedule", size="xs").tooltip("Evaluation pending")
                            ui.button(
                                icon="close",
                                on_click=lambda s=sid: ctx.on_confirm_close_slot(s),
                            ).props("flat dense round size=xs").classes("text-white/80 shrink-0" if is_act else "text-slate-500 shrink-0")

    ctx.refresh_hooks.extend([pinned_suite_context.refresh, open_docs_bar.refresh])
    open_docs_bar()

    def _refresh() -> None:
        pinned_suite_context.refresh()
        open_docs_bar.refresh()

    return _refresh


def build_suite_context_selectors(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Render compact Case/Service selectors and Run badge inline beside the Suite navigation tabs."""
    session = ctx.session

    @ui.refreshable
    def suite_ctx_row() -> None:
        if ctx.ui_mode != "suite" or ctx.reviewing_suite_artifact:
            return
        s_slot = session.active_suite_slot
        if s_slot is None:
            return
        suite = s_slot.suite
        case_opts = {
            c.case_id: f"{c.label} ({'exploratory' if c.role != 'required' else 'required'})"
            for c in suite.brief.cases
        }
        cur_cid = s_slot.active_case_id if s_slot.active_case_id in case_opts else next(iter(case_opts), None)
        plane_labels = {p.plane_id: p.label for p in suite.brief.physical_planes}
        svc_opts = {
            s.service_id: f"{s.label} · {plane_labels.get(s.required_plane_id, s.required_plane_id)}"
            for s in suite.brief.services
            if cur_cid is None or s.case_id == cur_cid
        }
        cur_sid = s_slot.active_service_id if s_slot.active_service_id in svc_opts else next(iter(svc_opts), None)
        with ui.row().classes("items-center gap-1.5 flex-wrap"):
            if case_opts:
                ui.select(
                    options=case_opts,
                    value=cur_cid,
                    label="Case",
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls
                        else (
                            session.set_suite_active_context(s_slot.slot_id, case_id=str(e.value)),
                            ctx.refresh_chrome(),
                            ctx.on_switch_suite_tab(ctx.suite_tab),
                        )
                    ),
                ).props("outlined dense").classes("min-w-[175px] max-w-[260px]")
            if svc_opts:
                ui.select(
                    options=svc_opts,
                    value=cur_sid,
                    label="Service",
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls
                        else (
                            session.set_suite_active_context(s_slot.slot_id, service_id=str(e.value)),
                            ctx.refresh_chrome(),
                            ctx.on_switch_suite_tab(ctx.suite_tab),
                        )
                    ),
                ).props("outlined dense").classes("min-w-[210px] max-w-[320px]")
            if s_slot.is_evaluating:
                ui.spinner(size="xs", color="primary")
            if s_slot.last_record is not None:
                badge = f"Run {s_slot.last_record.suite_run_id[:12]}" + (" · stale" if s_slot.result_stale else "")
                ui.badge(badge, color="amber-8" if s_slot.result_stale else "indigo").props("dense outline")

    ctx.refresh_hooks.append(suite_ctx_row.refresh)
    suite_ctx_row()
    return suite_ctx_row.refresh


def build_receiver_context_and_scenario_bar(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Render receiver-scoped Suite Context toggle, probe slider, and saved standalone scenario controls.

    Mounted strictly inside ``receiver_workbench_panel`` so receiver-local controls never appear
    above suite-level navigation tabs.
    """
    session = ctx.session
    expanded_scenarios: set[str] = set()

    @ui.refreshable
    def receiver_bar() -> None:
        if ctx.ui_mode in ("hub", "suite") or ctx.reviewing_suite_artifact:
            return
        sl = session.active_slot
        if sl is None:
            return

        is_embedded = bool(sl.parent_suite_slot_id)
        s_slot = session.suite_slots.get(sl.parent_suite_slot_id or "") if is_embedded else None
        suite = s_slot.suite if s_slot is not None else None
        dctx = sl.suite_drill_context or {}
        _, scen_ov, _, suite_ctx_summary = session.build_suite_member_eval_inputs(sl.slot_id)
        eff_scen = scen_ov or sl.doc.scenario

        scen = sl.doc.scenario
        c_mode = _corner_mode_for_slot(sl)
        t_casc = (
            sl.last_cascade.evaluated_temp_corners_c
            if sl.last_cascade is not None and not sl.result_stale
            else resolve_eval_temp_corners(eff_scen.temp_c, eff_scen.conservatism, eff_scen.temp_corners_c or None)
        )
        t_coh = (
            sl.last_coherence.evaluated_temp_corners_c
            if sl.last_coherence is not None and not sl.result_stale
            else (eff_scen.coherence_temp_corners_c or t_casc)
        )
        freqs = (
            sl.last_record.evaluated_grid_hz
            if (not sl.result_stale and sl.last_record is not None and sl.last_record.evaluated_grid_hz)
            else (eff_scen.freqs_hz or [float(eff_scen.f_min_hz or 2.1e9), float(eff_scen.f_max_hz or 2.3e9)])
        )
        n_f = max(1, len(freqs))
        cur_idx = max(0, min(sl.freq_idx, n_f - 1))
        f_cur_mhz = float(freqs[cur_idx]) / 1e6
        summary_corners = "/".join(f"{corner:+g}" for corner in t_casc)

        if is_embedded and suite is not None and s_slot is not None:
            affected_ids = dctx.get("affected_instances") or []
            affected = [inst.label for inst in suite.instances if inst.instance_id in affected_ids]
            req_p = dctx.get("required_plane_label") or "—"
            nat_p = dctx.get("native_plane_label") or "—"
            p_ok = bool(dctx.get("plane_mapped"))
            has_alloc = bool(dctx.get("has_allocation", True))
            svcs_info = dctx.get("services") or []
            cur_sid = s_slot.active_service_id
            s0 = next((x for x in svcs_info if x.get("service_id") == cur_sid), svcs_info[0] if svcs_info else {})
            member_name = dctx.get("definition_label") or s_slot.drilled_definition_id or sl.doc.name

            # Compact 2-row contextual drill-down header (reclaims vertical space for RF Level Ladder)
            with ui.column().classes(
                "w-full gap-1 px-2.5 py-1 bg-indigo-50/80 border border-indigo-200 rounded"
            ):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-1.5 flex-wrap min-w-0"):
                        ui.button(
                            f"Back to {suite.name}",
                            icon="arrow_back",
                            on_click=ctx.on_exit_member_drill,
                        ).props("flat dense size=sm color=indigo-9 no-caps").classes("font-semibold max-w-[280px] truncate")
                        ui.label("›").classes("text-indigo-400 text-xs")
                        if len(suite.designs) > 1:
                            def_opts = {d.definition_id: d.label for d in suite.designs}
                            cur_did = s_slot.drilled_definition_id if s_slot.drilled_definition_id in def_opts else next(iter(def_opts))
                            ui.select(
                                options=def_opts,
                                value=cur_did,
                                on_change=lambda e: (
                                    None
                                    if ctx.syncing_controls or str(e.value) == s_slot.drilled_definition_id
                                    else ctx.on_drill_into_suite_member(s_slot.slot_id, str(e.value))
                                ),
                            ).props("outlined dense").classes("min-w-[220px] max-w-[320px] bg-white").tooltip(
                                f"Suite Member: {suite.name} › {member_name} · Instances: {', '.join(affected) or 'none'}"
                            )
                        else:
                            ui.label(member_name).classes("text-xs font-bold text-indigo-950").tooltip(
                                f"Suite Member: {suite.name} › {member_name} · Instances: {', '.join(affected) or 'none'}"
                            )
                        if p_ok and has_alloc:
                            ui.badge("DIRECT PLANE MATCH", color="positive").props("dense").tooltip(
                                f"Required: {req_p} · Native: {nat_p}"
                            )
                        elif p_ok:
                            ui.badge("DIRECT PLANE MATCH · NOT ALLOCATED", color="teal-7").props("dense").tooltip(
                                f"Plane matches ({req_p}), but this receiver is not yet assigned a route interval on the active service."
                            )
                        else:
                            ui.button(
                                "UNMAPPED PLANE",
                                icon="cable",
                                on_click=lambda: (
                                    ctx.on_exit_member_drill(),
                                    ctx.on_select_suite_system_subtab("planes"),
                                    ctx.on_focus_suite_object("system", {"anchor": "suite-plane-mapping"}),
                                ),
                            ).props("unelevated dense size=xs no-caps color=negative").tooltip(
                                f"Required: {req_p} · Native: {nat_p}. Click to map plane in System → Planes & Interfaces."
                            )

                    def _on_ctx_mode(val: str) -> None:
                        if ctx.syncing_controls:
                            return
                        session.set_member_context_mode(sl.slot_id, val == "suite")
                        ctx.on_eval_member_slot(sl.slot_id)
                        ctx.refresh_chrome()

                    ui.toggle(
                        {"suite": "Suite Context", "standalone": "Standalone Defaults"},
                        value="suite" if sl.use_suite_context else "standalone",
                        on_change=lambda e: _on_ctx_mode(str(e.value)),
                    ).props("dense size=sm no-caps toggle-color=indigo color=white text-color=indigo-9").classes("border border-indigo-300 rounded")

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    if sl.use_suite_context and suite_ctx_summary is not None:
                        sn_lbl = f"{suite_ctx_summary['source_mode'].replace('_', ' ')} / {suite_ctx_summary['noise_mode'].replace('_', ' ')}"
                        blk_val = suite_ctx_summary.get("blocker_dbm")
                        blk_tag = f" · Blk {blk_val:g} dBm" if blk_val is not None else ""
                        ui.label(
                            f"{suite_ctx_summary['f_min_mhz']:g}–{suite_ctx_summary['f_max_mhz']:g} MHz · "
                            f"RBW {suite_ctx_summary['rbw_khz']:g} kHz · RTBW {suite_ctx_summary['rtbw_mhz']:g} MHz · "
                            f"SNR {suite_ctx_summary['snr_db']:g} dB{blk_tag} · {summary_corners} °C · {sn_lbl}"
                        ).classes("text-[11px] text-indigo-900 bg-white/80 border border-indigo-200 rounded px-2 py-0.5")
                    else:
                        ui.label(f"Standalone defaults · {summary_corners} °C").classes("text-[11px] text-slate-600")

                    with ui.row().classes("items-center gap-2"):
                        if sl.result_stale:
                            ui.label("Updating receiver results" if sl.is_evaluating else "Receiver results are stale").classes(
                                "text-xs font-medium text-amber-800"
                            )
                        ui.label(f"Ref: {f_cur_mhz:.2f} MHz").classes("text-xs font-semibold text-slate-700")
                        if n_f > 1:
                            ui.slider(
                                min=0,
                                max=n_f - 1,
                                step=1,
                                value=cur_idx,
                                on_change=lambda e: (
                                    None
                                    if ctx.syncing_controls
                                    else (
                                        session.reslice_display_view(sl.slot_id, freq_idx=int(e.value)),
                                        ctx.on_refresh_display(),
                                    )
                                ),
                            ).props("dense").classes("w-28")

            target = dctx.get("target_freq_hz")
            if target is not None:
                temp = dctx.get("target_temp_c")
                local = dctx.get("sliced_freq_hz")
                path = " / ".join(filter(None, (dctx.get("selected_instance_label"), dctx.get("selected_interface_label"))))
                with ui.row().classes("w-full items-center gap-2 px-2 flex-wrap"):
                    ui.label(
                        f"Suite finding · {path} · {target / 1e6:.12g} MHz"
                        + (f", {temp:+g} °C" if temp is not None else "")
                        + (f" · {dctx['condition_label']}" if dctx.get("condition_label") else "")
                        + (f" · ladder grid at {local / 1e6:.12g} MHz" if local is not None else " · locating on member grid")
                    ).classes("text-xs text-indigo-900")

            if not sl.use_suite_context and s0:
                mismatches = []
                scenario = sl.doc.scenario
                for label, saved, required, scale, unit in (
                    ("RBW", scenario.rbw_hz, s0.get("rbw_hz"), 1e3, "kHz"),
                    ("RTBW", scenario.rtbw_hz, s0.get("rtbw_hz"), 1e6, "MHz"),
                    ("SNR", scenario.snr_min_db, s0.get("ref_snr_db"), 1, "dB"),
                ):
                    if required is not None and saved != required:
                        mismatches.append(f"{label} {saved/scale:g} {unit} vs {required/scale:g} {unit} required")
                local_linearity = scenario.linearity_mode or scenario.conservatism.linearity_mode
                if s0.get("linearity_mode") and s0["linearity_mode"] != local_linearity:
                    mismatches.append(f"{local_linearity} vs {s0['linearity_mode']} IIP3")
                svc_obj = next((sv for sv in suite.brief.services if sv.service_id == cur_sid), None)
                if svc_obj is not None:
                    svc_lo = min(iv.f_min_hz for iv in svc_obj.required_intervals_hz)
                    svc_hi = max(iv.f_max_hz for iv in svc_obj.required_intervals_hz)
                    loc_lo = float(scenario.freqs_hz[0]) if scenario.freqs_hz else float(scenario.f_min_hz or 0.0)
                    loc_hi = float(scenario.freqs_hz[-1]) if scenario.freqs_hz else float(scenario.f_max_hz or 0.0)
                    if loc_hi < svc_lo or loc_lo > svc_hi or abs(loc_lo - svc_lo) > 1e6 or abs(loc_hi - svc_hi) > 1e6:
                        mismatches.append(f"local span {loc_lo/1e6:g}–{loc_hi/1e6:g} MHz vs suite service {svc_lo/1e6:g}–{svc_hi/1e6:g} MHz")
                    if sl.doc.chain.antenna is not None and svc_obj.source_noise_basis.noise_mode == "nominal_290k" and sl.doc.chain.antenna.t_ant_mode != "ieee_290k":
                        mismatches.append(f"local antenna noise ({sl.doc.chain.antenna.t_ant_mode}) vs suite nominal 290 K")
                    if sl.doc.chain.antenna is not None and svc_obj.source_noise_basis.source_mode == "nominal_50ohm" and sl.doc.chain.antenna.vswr != 1.0:
                        mismatches.append(f"local antenna VSWR {sl.doc.chain.antenna.vswr:g} vs suite nominal 50 Ω")
                req_corners = tuple(float(t) for t in (dctx.get("temp_corners_c") or ()))
                if req_corners and sl.last_cascade is not None and not sl.result_stale:
                    loc_corners = tuple(float(t) for t in sl.last_cascade.evaluated_temp_corners_c)
                    if set(req_corners) != set(loc_corners):
                        mismatches.append(f"local corners {loc_corners} °C vs suite {req_corners} °C")
                if mismatches:
                    ui.label("Local standalone scenario differs · " + " · ".join(mismatches)).classes(
                        "text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded px-2 py-1 w-full"
                    )

            if sl.use_suite_context:
                return

        with ui.row().classes("w-full items-center justify-between gap-2 px-2 py-1 flex-wrap bg-white border border-slate-200 rounded"):
            ui.label(
                f"{'Standalone defaults' if is_embedded else 'Operating scenario'} · "
                f"{float(freqs[0])/1e6:g}–{float(freqs[-1])/1e6:g} MHz · "
                f"RBW {scen.rbw_hz / 1e3:g} kHz · RTBW {scen.rtbw_hz / 1e6:g} MHz · "
                f"SNR {scen.snr_min_db:g} dB · {summary_corners} °C"
            ).classes("text-xs text-slate-700")
            with ui.row().classes("items-center gap-2 flex-wrap"):
                if sl.result_stale:
                    ui.label("Updating receiver results" if sl.is_evaluating else "Receiver results are stale").classes("text-xs text-amber-800")
                ui.label(f"Ref: {f_cur_mhz:.2f} MHz").classes("text-xs font-semibold text-slate-700")
                if n_f > 1:
                    ui.slider(
                        min=0,
                        max=n_f - 1,
                        step=1,
                        value=cur_idx,
                        on_change=lambda e: (
                            None
                            if ctx.syncing_controls
                            else (
                                session.reslice_display_view(sl.slot_id, freq_idx=int(e.value)),
                                ctx.on_refresh_display(),
                            )
                        ),
                    ).props("dense").classes("w-28")

        def _on_corner_mode(new_mode: str) -> None:
            if ctx.syncing_controls:
                return
            if new_mode == "nominal":
                session.update_operating_corners(
                    sl.slot_id,
                    mode="nominal",
                    temp_c=float(scen.temp_c if scen.temp_c is not None else 25.0),
                    clear_domain_overrides=True,
                )
            elif new_mode == "all_corners":
                session.update_operating_corners(sl.slot_id, mode="all_corners", clear_domain_overrides=True)
            else:
                cur = scen.temp_corners_c or (-40.0, 25.0, 85.0)
                session.update_operating_corners(sl.slot_id, mode="custom", temp_corners_c=cur, clear_domain_overrides=True)
            ctx.on_slot_mutated(sl.slot_id)

        def _on_nom_temp(val: Any) -> None:
            if ctx.syncing_controls or val is None:
                return
            session.update_operating_corners(sl.slot_id, mode="nominal", temp_c=float(val), clear_domain_overrides=True)
            ctx.on_slot_mutated(sl.slot_id)

        def _on_custom_corners(raw_txt: str) -> None:
            if ctx.syncing_controls:
                return
            try:
                vals = tuple(float(x.strip()) for x in raw_txt.split(",") if x.strip())
                if not vals:
                    raise ValueError("Enter comma-separated temperatures in °C (e.g. -40, 25, 85).")
                session.update_operating_corners(sl.slot_id, mode="custom", temp_corners_c=vals, clear_domain_overrides=True)
                ctx.on_slot_mutated(sl.slot_id)
            except Exception as exc:
                ui.notify(str(exc), type="negative")

        def _on_bw_snr(rbw_khz: float | None = None, rtbw_mhz: float | None = None, snr_db: float | None = None) -> None:
            if ctx.syncing_controls:
                return
            session.update_scenario_bw(
                sl.slot_id,
                rbw_hz=float(rbw_khz * 1e3) if rbw_khz is not None else float(scen.rbw_hz),
                rtbw_hz=float(rtbw_mhz * 1e6) if rtbw_mhz is not None else float(scen.rtbw_hz),
                snr_min_db=float(snr_db) if snr_db is not None else float(scen.snr_min_db),
            )
            ctx.on_slot_mutated(sl.slot_id)

        def _on_blocker(val: Any) -> None:
            if ctx.syncing_controls or val is None:
                return
            blk = float(val)
            session.update_doc(
                sl.slot_id,
                lambda doc: doc.model_copy(
                    update={"scenario": doc.scenario.model_copy(update={"max_blocker_dbm": blk, "p_avail_s_dbm": blk})}
                ),
            )
            ctx.on_slot_mutated(sl.slot_id)

        def _on_linearity(mode_val: str) -> None:
            if ctx.syncing_controls:
                return
            session.update_doc(
                sl.slot_id,
                lambda doc: doc.model_copy(
                    update={
                        "scenario": doc.scenario.model_copy(
                            update={
                                "linearity_mode": mode_val,  # type: ignore[arg-type]
                                "conservatism": doc.scenario.conservatism.model_copy(update={"linearity_mode": mode_val}),  # type: ignore[arg-type]
                            }
                        )
                    }
                ),
            )
            ctx.on_slot_mutated(sl.slot_id)

        def _on_conservatism(preset_name: str) -> None:
            if ctx.syncing_controls:
                return
            eff_lin = scen.linearity_mode or scen.conservatism.linearity_mode
            new_cfg = ConservatismConfig.from_preset(preset_name).model_copy(update={"linearity_mode": eff_lin})  # type: ignore[arg-type]
            session.update_doc(
                sl.slot_id,
                lambda doc: doc.model_copy(update={"scenario": doc.scenario.model_copy(update={"conservatism": new_cfg})}),
            )
            ctx.on_slot_mutated(sl.slot_id)

        def _remember_expansion(event: Any) -> None:
            if event.value:
                expanded_scenarios.add(sl.slot_id)
            else:
                expanded_scenarios.discard(sl.slot_id)

        title = "Member Saved Standalone Scenario (Separate from Suite Verdict)" if is_embedded else "Operating Scenario & Corners:"
        with ui.expansion(title, icon="tune", value=sl.slot_id in expanded_scenarios, on_value_change=_remember_expansion).classes(
            "w-full bg-white border border-slate-200 rounded"
        ), ui.row().classes(
            "w-full items-center gap-2 px-2 py-1.5 bg-white border border-slate-200 rounded shadow-xs flex-wrap"
        ):
            grid_lo_mhz = float(scen.freqs_hz[0]) / 1e6 if scen.freqs_hz else float(scen.f_min_hz or 2100e6) / 1e6
            grid_hi_mhz = float(scen.freqs_hz[-1]) / 1e6 if scen.freqs_hz else float(scen.f_max_hz or 2300e6) / 1e6
            grid_pts = len(scen.freqs_hz) if scen.freqs_hz else int(scen.n_points or 41)
            f_lo_in = ui.number("f_min (MHz)", value=round(grid_lo_mhz, 4), min=0.001, step=50.0).props("outlined dense").classes("w-28")
            f_hi_in = ui.number("f_max (MHz)", value=round(grid_hi_mhz, 4), min=0.002, step=50.0).props("outlined dense").classes("w-28")
            n_pts_in = ui.number("Grid pts", value=grid_pts, min=2, max=501, step=5).props("outlined dense").classes("w-20")

            def _apply_grid() -> None:
                if ctx.syncing_controls or f_lo_in.value is None or f_hi_in.value is None or n_pts_in.value is None:
                    return
                try:
                    session.update_scenario_grid(
                        sl.slot_id,
                        f_min_hz=float(f_lo_in.value) * 1e6,
                        f_max_hz=float(f_hi_in.value) * 1e6,
                        n_points=int(n_pts_in.value),
                    )
                    ctx.on_slot_mutated(sl.slot_id)
                except Exception as exc:
                    ui.notify(str(exc), type="negative")

            for w_grid in (f_lo_in, f_hi_in, n_pts_in):
                w_grid.on("blur", lambda _: _apply_grid())
                w_grid.on("keydown.enter", lambda _: _apply_grid())

            ui.select(
                options={
                    "nominal": "Nominal Corner",
                    "all_corners": "All Corners (-40 / +25 / +85 °C)",
                    "custom": "Custom Corners",
                },
                value=c_mode,
                label="Corners",
                on_change=lambda e: _on_corner_mode(str(e.value)),
            ).props("outlined dense").classes("w-48")
            if c_mode == "nominal":
                ui.number(
                    "Temp (°C)",
                    value=float(scen.temp_c if scen.temp_c is not None else 25.0),
                    min=-55.0,
                    max=125.0,
                    step=5.0,
                    on_change=lambda e: _on_nom_temp(e.value),
                ).props("outlined dense").classes("w-24")
            elif c_mode == "custom":
                c_txt = ", ".join(f"{t:g}" for t in (scen.temp_corners_c or (25.0,)))
                c_in = ui.input("Corners (°C)", value=c_txt).props("outlined dense").classes("w-36")
                c_in.on("blur", lambda _, w=c_in: _on_custom_corners(str(w.value or "")))

            ui.number(
                "RBW (kHz)",
                value=float(scen.rbw_hz) / 1e3,
                min=0.001,
                step=0.5,
                on_change=lambda e: _on_bw_snr(rbw_khz=float(e.value)) if e.value is not None else None,
            ).props("outlined dense").classes("w-24")
            ui.number(
                "RTBW (MHz)",
                value=float(scen.rtbw_hz) / 1e6,
                min=0.001,
                step=1.0,
                on_change=lambda e: _on_bw_snr(rtbw_mhz=float(e.value)) if e.value is not None else None,
            ).props("outlined dense").classes("w-24")
            ui.number(
                "SNR (dB)",
                value=float(scen.snr_min_db),
                min=0.0,
                max=40.0,
                step=1.0,
                on_change=lambda e: _on_bw_snr(snr_db=float(e.value)) if e.value is not None else None,
            ).props("outlined dense").classes("w-20")
            ui.number(
                "Blk (dBm)",
                value=float(scen.max_blocker_dbm),
                min=-90.0,
                max=20.0,
                step=2.0,
                on_change=lambda e: _on_blocker(e.value),
            ).props("outlined dense").classes("w-24")
            ui.select(
                options={"incoherent": "Incoherent IIP3", "coherent": "Coherent IIP3"},
                value=scen.linearity_mode or scen.conservatism.linearity_mode,
                label="Linearity",
                on_change=lambda e: _on_linearity(str(e.value)),
            ).props("outlined dense").classes("w-36")
            ui.select(
                options=["nominal", "pdr_rss", "worst_case_revA"],
                value=scen.conservatism.preset_name,
                label="Conservatism",
                on_change=lambda e: _on_conservatism(str(e.value)),
            ).props("outlined dense").classes("w-36")
            ui.select(
                options={"same_state": "Same State", "agc_mitigated": "AGC Mitigated"},
                value=scen.blocker_eval_mode,
                label="Blocker Mode",
                on_change=lambda e: (
                    None
                    if ctx.syncing_controls
                    else (
                        session.set_blocker_eval_mode(sl.slot_id, str(e.value)),  # type: ignore[arg-type]
                        ctx.on_slot_mutated(sl.slot_id),
                    )
                ),
            ).props("outlined dense").classes("w-36")
            ui.number(
                "Min ADC HR (dB)",
                value=sl.doc.requirements.min_adc_headroom_db,
                min=-20.0,
                max=30.0,
                step=0.5,
                on_change=lambda e: (
                    None
                    if ctx.syncing_controls
                    else (
                        session.set_blocker_eval_mode(
                            sl.slot_id,
                            scen.blocker_eval_mode,
                            min_adc_headroom_db=float(e.value) if e.value is not None else None,
                            update_min_adc_headroom=True,
                        ),
                        ctx.on_slot_mutated(sl.slot_id),
                    )
                ),
            ).props("outlined dense clearable").classes("w-28")
            spec_cur = sl.doc.requirements.spec
            ui.checkbox(
                "ELINT",
                value=bool(spec_cur.is_pulsed_elint),
                on_change=lambda e: (
                    None
                    if ctx.syncing_controls
                    else (
                        session.set_pulsed_elint_params(sl.slot_id, enabled=bool(e.value)),
                        ctx.on_slot_mutated(sl.slot_id),
                    )
                ),
            ).classes("text-xs font-semibold text-slate-700")
            if spec_cur.is_pulsed_elint:
                ui.number(
                    "tau_p (ns)",
                    value=round(float(spec_cur.pulse_width_s or 100e-9) * 1e9, 6),
                    min=1.0,
                    step=10.0,
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls or e.value is None
                        else (
                            session.set_pulsed_elint_params(
                                sl.slot_id,
                                enabled=True,
                                pulse_width_s=float(e.value) * 1e-9,
                                target_elint_mds_dbm=spec_cur.target_elint_mds_dbm,
                            ),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                ).props("outlined dense").classes("w-24")
                ui.number(
                    "Pd",
                    value=float(spec_cur.pd or 0.9),
                    min=0.1,
                    max=0.999,
                    step=0.05,
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls or e.value is None
                        else (
                            session.set_pulsed_elint_params(
                                sl.slot_id,
                                enabled=True,
                                pd=float(e.value),
                                target_elint_mds_dbm=spec_cur.target_elint_mds_dbm,
                            ),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                ).props("outlined dense").classes("w-20")
                ui.number(
                    "Pfa",
                    value=float(spec_cur.pfa or 1e-6),
                    min=1e-12,
                    max=0.1,
                    step=1e-6,
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls or e.value is None
                        else (
                            session.set_pulsed_elint_params(
                                sl.slot_id,
                                enabled=True,
                                pfa=float(e.value),
                                target_elint_mds_dbm=spec_cur.target_elint_mds_dbm,
                            ),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                ).props("outlined dense").classes("w-24")
                ui.number(
                    "N_p",
                    value=int(spec_cur.n_pulses or 1),
                    min=1,
                    max=10000,
                    step=1,
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls or e.value is None
                        else (
                            session.set_pulsed_elint_params(
                                sl.slot_id,
                                enabled=True,
                                n_pulses=int(e.value),
                                target_elint_mds_dbm=spec_cur.target_elint_mds_dbm,
                            ),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                ).props("outlined dense").classes("w-20")
                ui.number(
                    "Target ELINT (dBm)",
                    value=spec_cur.target_elint_mds_dbm,
                    max=0.0,
                    step=1.0,
                    on_change=lambda e: (
                        None
                        if ctx.syncing_controls
                        else (
                            session.set_pulsed_elint_params(
                                sl.slot_id,
                                enabled=True,
                                target_elint_mds_dbm=float(e.value) if e.value is not None else None,
                            ),
                            ctx.on_slot_mutated(sl.slot_id),
                        )
                    ),
                ).props("outlined dense clearable").classes("w-32")

            with ui.row().classes("items-center gap-1.5 ml-auto"):
                t_hr = (
                    tuple(float(t) for t in sl.last_record.effective_conditions["temp_corners_headroom_c"])
                    if (
                        sl.last_record is not None
                        and sl.last_record.effective_conditions.get("temp_corners_headroom_c")
                    )
                    else t_casc
                )
                t_casc_str = "/".join(f"{t:+g}" for t in t_casc)
                t_hr_str = "/".join(f"{t:+g}" for t in t_hr)
                t_coh_str = "/".join(f"{t:+g}" for t in t_coh)
                ui.badge(
                    f"T_casc={t_casc_str}°C | T_hr={t_hr_str}°C | T_coh={t_coh_str}°C",
                    color="blue-grey",
                ).props("outline dense")

    ctx.refresh_hooks.append(receiver_bar.refresh)
    receiver_bar()
    return receiver_bar.refresh
