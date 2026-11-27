"""Top header, Open Documents strip, Undo/Redo, Presets, and Unified Operating Scenario & Corners bar.

Zero RF physics math: delegates all state mutations strictly to ``WorkbenchSession``.
"""

from __future__ import annotations

from collections.abc import Callable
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
    active_workspace: str = "design"
    syncing_controls: bool = False
    refresh_hooks: list[Callable[[], None]] = field(default_factory=list)
    suite_status_refreshers: list[Callable[[], None]] = field(default_factory=list)
    suite_result_refreshers: list[Callable[[], None]] = field(default_factory=list)
    workspace_refreshers: dict[str, Callable[[], None]] = field(default_factory=dict)
    in_flight_domains: set[tuple[str, str]] = field(default_factory=set)

    # Callbacks wired by app.py
    on_activate_slot: Callable[[str, bool], None] = lambda sid, ev: None
    on_slot_mutated: Callable[[str], None] = lambda sid: None
    on_ensure_domain_async: Callable[[str, str], str | None] = lambda sid, dom: None
    on_refresh_display: Callable[[], None] = lambda: None
    on_open_new_design: Callable[[], None] = lambda: None
    on_open_file_dialog: Callable[[], None] = lambda: None
    on_open_workspace_picker: Callable[[], None] = lambda: None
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
    on_download_report: Callable[[], None] = lambda: None
    on_schedule_suite_eval: Callable[[str], None] = lambda sid: None
    on_drill_into_suite_member: Callable[[str, str], None] = lambda sid, did: None
    on_activate_suite_slot: Callable[[str], None] = lambda sid: None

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

    # ------------------------------------------------------------------
    # Top Compact Header
    # ------------------------------------------------------------------
    with ui.header(elevated=False).classes(
        "bg-slate-900 text-white px-3 py-1.5 flex items-center justify-between gap-2 flex-wrap border-b border-slate-700"
    ):
        with ui.row().classes("items-center gap-2"):
            ui.icon("radar", size="sm").classes("text-sky-400")
            ui.label("corede").classes("text-base font-bold tracking-tight")
            ui.label("Coherent RF Workbench").classes("text-xs text-slate-300 hidden md:inline")
            if ctx.workspace_io is not None:
                ui.badge(f"WS: {ctx.workspace_io.root.name}", color="teal").props("dense outline").tooltip(
                    str(ctx.workspace_io.root)
                )

        with ui.row().classes("items-center gap-1.5 flex-wrap"):
            ui.button("New Design", icon="add_circle", on_click=ctx.on_open_new_design).props(
                "unelevated color=primary dense size=sm no-caps"
            )
            ui.button("Open File", icon="folder_open", on_click=ctx.on_open_file_dialog).props(
                "outline color=white dense size=sm no-caps"
            )
            if ctx.workspace_io is not None:
                ui.button("Workspace Files", icon="folder_special", on_click=ctx.on_open_workspace_picker).props(
                    "outline color=teal-3 dense size=sm no-caps"
                )
            with ui.button("Presets", icon="library_books").props("outline color=white dense size=sm no-caps"):
                with ui.menu():
                    for p_name in presets:
                        ui.menu_item(p_name, on_click=lambda n=p_name: _open_preset(n))

            undo_btn = ui.button("Undo", icon="undo", on_click=_do_undo).props(
                "flat color=white dense size=sm no-caps"
            )
            redo_btn = ui.button("Redo", icon="redo", on_click=_do_redo).props(
                "flat color=white dense size=sm no-caps"
            )
            save_lbl = "Save (Ctrl+S)" if ctx.workspace_io is not None else "Save .corede.json"
            save_btn = ui.button(save_lbl, icon="save", on_click=ctx.on_save_active_slot).props(
                "unelevated color=positive dense size=sm no-caps"
            )
            with ui.button(icon="more_vert").props("flat color=white dense size=sm"):
                with ui.menu():
                    if ctx.workspace_io is not None:
                        ui.menu_item("Save SystemSuite As...", on_click=ctx.on_save_suite_as)
                    ui.menu_item("Rename SystemSuite", on_click=ctx.on_rename_suite_slot)
                    ui.menu_item("Export Member Copy (.corede.json)", on_click=ctx.on_export_member_copy)
                    ui.separator()
                    ui.menu_item("Save as New Design (Fork)", on_click=ctx.on_fork_active_slot)
                    if ctx.workspace_io is not None:
                        ui.menu_item("Download Standalone Copy (.corede.json)", on_click=ctx.on_download_copy)
                    ui.menu_item("Download Standalone PDR/CDR HTML Report", on_click=ctx.on_download_report)

    # ------------------------------------------------------------------
    # Open Documents Strip & Unified Operating Scenario & Corners Bar
    # ------------------------------------------------------------------
    @ui.refreshable
    def open_docs_bar() -> None:
        sl_active = session.active_slot
        undo_btn.set_enabled(session.can_undo_context(ctx.active_workspace))
        redo_btn.set_enabled(session.can_redo_context(ctx.active_workspace))
        auth_suite = session.authoritative_suite_for_context(ctx.active_workspace)
        if auth_suite is not None:
            save_btn.set_text(
                "Save SystemSuite (Ctrl+S)" if ctx.workspace_io is not None else "Save .corede-suite.json"
            )
            dest = auth_suite.workspace_rel_path or auth_suite.source_filename or "unsaved draft"
            save_btn.tooltip(f"Save SystemSuite '{auth_suite.suite.name}' -> {dest}")
        else:
            save_btn.set_text("Save (Ctrl+S)" if ctx.workspace_io is not None else "Save .corede.json")
            dest = (sl_active.workspace_rel_path or sl_active.source_filename or "unsaved design") if sl_active else ""
            save_btn.tooltip(f"Save standalone design -> {dest}" if dest else "Save active design")

        with ui.row().classes(
            "w-full items-center gap-1.5 px-2 py-1 bg-white border border-slate-200 rounded shadow-xs flex-wrap"
        ):
            ui.label("Open Designs:").classes("text-[11px] font-semibold text-slate-500 mr-1")
            if not session.slots:
                ui.label("None — click New Design, Presets, or Open File.").classes("text-xs text-slate-500")
                return
            for sid, sl in session.slots.items():
                is_act = sid == session.active_slot_id
                lbl = session.slot_display_label(sl)
                btn_cls = "bg-blue-600 text-white" if is_act else "bg-slate-100 text-slate-800 hover:bg-slate-200"
                with ui.row().classes(f"items-center rounded px-2 py-0.5 gap-1 {btn_cls}"):
                    ui.button(
                        lbl,
                        on_click=lambda s=sid: ctx.on_activate_slot(s, True),
                    ).props("flat dense size=sm no-caps").classes(
                        "text-white font-semibold" if is_act else "text-slate-800"
                    )
                    if sl.is_evaluating:
                        ui.spinner(size="xs", color="white" if is_act else "primary")
                    elif sl.result_stale:
                        ui.icon("schedule", size="xs").tooltip("Evaluation pending")
                    ui.button(
                        icon="close",
                        on_click=lambda s=sid: ctx.on_confirm_close_slot(s),
                    ).props("flat dense round size=xs").classes("text-white/80" if is_act else "text-slate-500")

            if session.suite_slots:
                ui.label("Suites:").classes("text-[11px] font-semibold text-indigo-700 ml-2 mr-1")
                for ssid, ssl in session.suite_slots.items():
                    is_s_act = ssid == session.active_suite_slot_id
                    s_lbl = f"{ssl.suite.name}{' •' if ssl.is_dirty else ''}"
                    s_cls = "bg-indigo-600 text-white" if is_s_act else "bg-indigo-50 text-indigo-900 hover:bg-indigo-100"
                    dest_tip = ssl.workspace_rel_path or ssl.source_filename or "Unsaved suite draft"
                    with ui.row().classes(f"items-center rounded px-2 py-0.5 gap-1 {s_cls}").tooltip(dest_tip):
                        ui.button(
                            s_lbl,
                            on_click=lambda s=ssid: ctx.on_activate_suite_slot(s),
                        ).props("flat dense size=sm no-caps").classes(
                            "text-white font-semibold" if is_s_act else "text-indigo-900"
                        )
                        if ssl.is_evaluating:
                            ui.spinner(size="xs", color="white" if is_s_act else "primary")
                        elif ssl.result_stale:
                            ui.icon("schedule", size="xs").tooltip("Suite evaluation stale / pending")
                        ui.button(
                            icon="close",
                            on_click=lambda s=ssid: ctx.on_confirm_close_suite_slot(s),
                        ).props("flat dense round size=xs").classes("text-white/80" if is_s_act else "text-indigo-700")

            if sl_active is not None and sl_active.parent_suite_slot_id and sl_active.parent_definition_id:
                ps_slot = session.suite_slots.get(sl_active.parent_suite_slot_id)
                if ps_slot is not None:
                    dctx = sl_active.suite_drill_context or {}
                    aff = dctx.get("affected_instances") or [
                        i.instance_id for i in ps_slot.suite.instances if i.definition_id == sl_active.parent_definition_id
                    ]
                    case_lbl = dctx.get("case_id") or "—"
                    planes_lbl = ", ".join(dctx.get("planes") or []) or "—"
                    svcs_info = dctx.get("services") or []
                    cond_bits = []
                    if svcs_info:
                        s0 = svcs_info[0]
                        if s0.get("rbw_hz") is not None:
                            cond_bits.append(f"RBW={s0['rbw_hz']/1e3:.3g}kHz")
                        if s0.get("rtbw_hz") is not None:
                            cond_bits.append(f"RTBW={s0['rtbw_hz']/1e6:.3g}MHz")
                        if s0.get("ref_snr_db") is not None:
                            cond_bits.append(f"SNR={s0['ref_snr_db']}dB")
                        if s0.get("linearity_mode") is not None:
                            cond_bits.append(f"Lin={s0['linearity_mode']}")
                    if dctx.get("temp_corners_c"):
                        cond_bits.append(f"T={dctx['temp_corners_c']}°C")
                    cond_str = f" | {' '.join(cond_bits)}" if cond_bits else ""
                    ui.badge(
                        f"Suite Member: {ps_slot.suite.name} › {sl_active.parent_definition_id} "
                        f"(Instances: {', '.join(aff)} | Case: {case_lbl} | Plane: {planes_lbl}{cond_str})",
                        color="indigo",
                    ).props("outline dense").classes("ml-2")

    @ui.refreshable
    def scenario_bar() -> None:
        sl = session.active_slot
        if sl is None:
            return
        scen = sl.doc.scenario
        c_mode = _corner_mode_for_slot(sl)
        t_casc = (
            sl.last_cascade.evaluated_temp_corners_c
            if sl.last_cascade is not None and not sl.result_stale
            else resolve_eval_temp_corners(scen.temp_c, scen.conservatism, scen.temp_corners_c or None)
        )
        t_coh = (
            sl.last_coherence.evaluated_temp_corners_c
            if sl.last_coherence is not None and not sl.result_stale
            else (scen.coherence_temp_corners_c or t_casc)
        )
        freqs = (
            sl.last_record.evaluated_grid_hz
            if (sl.last_record is not None and sl.last_record.evaluated_grid_hz)
            else (scen.freqs_hz or [float(scen.f_min_hz or 2.1e9), float(scen.f_max_hz or 2.3e9)])
        )
        n_f = max(1, len(freqs))
        cur_idx = max(0, min(sl.freq_idx, n_f - 1))
        f_cur_mhz = float(freqs[cur_idx]) / 1e6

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

        with ui.row().classes(
            "w-full items-center gap-2 px-2 py-1.5 bg-white border border-slate-200 rounded shadow-xs flex-wrap"
        ):
            ui.label("Operating Scenario & Corners:").classes("text-[11px] font-bold text-slate-700")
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

    ctx.refresh_hooks.extend([open_docs_bar.refresh, scenario_bar.refresh])
    open_docs_bar()
    scenario_bar()

    def _refresh() -> None:
        open_docs_bar.refresh()
        scenario_bar.refresh()

    return _refresh
