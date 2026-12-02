"""Workspace 4 — Coherence & Array (4-Scope Separation, Per-Channel Table, LOTree/CalTree, Suite Scopes).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from nicegui import ui

from corede.render import (
    plot_aoa_tdoa_breakdown,
    plot_coherence_phase_mechanisms,
    plot_empty_state,
    render_multichannel_system_svg,
)
from corede.ui.coherence_trees import render_coherence_tree_editors
from corede.ui.toolbar import WorkbenchUIContext


def build_coherence_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build Workspace 4 (Coherence & Array) and return its refresh callback."""
    session = ctx.session
    mech_plot: ui.plotly | None = None
    aoa_plot: ui.plotly | None = None
    tree_expansions: dict[tuple[str, str], bool] = {}
    tree_subject: tuple[str, Any, Any] | None = None
    quick_mode_state: dict[str, bool] = {"enabled": False}

    @ui.refreshable
    def coherence_controls() -> None:
        sl = session.active_slot
        if sl is None:
            return
        coh = sl.doc.coherence
        scen = session.effective_scenario(sl.slot_id)
        t_casc = (
            sl.last_cascade.evaluated_temp_corners_c
            if sl.last_cascade is not None
            else (scen.temp_corners_c or (float(scen.temp_c or 25.0),))
        )
        t_coh_eff = (
            sl.last_coherence.evaluated_temp_corners_c
            if sl.last_coherence is not None
            else (scen.coherence_temp_corners_c or t_casc)
        )
        is_inherited = scen.coherence_temp_corners_c is None

        def _upd_coh(**kw: Any) -> None:
            if ctx.syncing_controls:
                return
            session.update_doc(
                sl.slot_id,
                lambda doc: doc.model_copy(update={"coherence": doc.coherence.model_copy(update=kw)}),
            )
            ctx.on_slot_mutated(sl.slot_id)

        def _upd_scalar_spread_preserving(field_name: str, val: float) -> None:
            if ctx.syncing_controls:
                return

            def _apply(doc: Any) -> Any:
                cur_vec = list(getattr(doc.coherence, field_name) or [])
                n_ch = doc.coherence.n_channels
                if len(cur_vec) == n_ch and n_ch >= 2:
                    new_vec = cur_vec[:-1] + [val]
                elif len(cur_vec) == n_ch and n_ch == 1:
                    new_vec = [val]
                else:
                    new_vec = ([0.0] * (n_ch - 1) + [val]) if n_ch >= 2 else [val]
                return doc.model_copy(
                    update={"coherence": doc.coherence.model_copy(update={field_name: new_vec})}
                )

            session.update_doc(sl.slot_id, _apply)
            ctx.on_slot_mutated(sl.slot_id)

        def _open_remove_channel_modal() -> None:
            if coh.n_channels <= 1:
                ui.notify("At least 1 channel is required.", type="warning")
                return
            ch_opts = {i: f"CH{i + 1}" + (" (Reference)" if i == 0 else "") for i in range(coh.n_channels)}
            sel_box: dict[str, int] = {"idx": coh.n_channels - 1}
            with ui.dialog() as dlg, ui.card().classes("w-full max-w-md p-4 bg-white"):
                ui.label("Remove Coherence Channel (Preview)").classes("text-base font-bold text-slate-900 mb-2")

                @ui.refreshable
                def _rm_preview() -> None:
                    prev = session.preview_coherence_channel_removal(sl.slot_id, [sel_box["idx"]])
                    ui.label(
                        f"Channels: {prev['current_n_channels']} → {prev['new_n_channels']} "
                        f"(dropping {', '.join(prev['removed_channel_labels'])})"
                    ).classes("text-xs text-slate-800")
                    for tname, dropped in prev["dropped_tree_branches"].items():
                        ui.label(f"{tname} dropped branches: {', '.join(dropped)}").classes("text-xs text-amber-800")

                ui.select(
                    options=ch_opts,
                    value=sel_box["idx"],
                    label="Channel to Remove",
                    on_change=lambda e: (sel_box.__setitem__("idx", int(e.value)), _rm_preview.refresh()),
                ).props("outlined dense").classes("w-full mb-2")
                _rm_preview()

                def _confirm_remove() -> None:
                    session.resize_coherence_channels(
                        sl.slot_id,
                        coh.n_channels - 1,
                        remove_indices=[sel_box["idx"]],
                    )
                    dlg.close()
                    ctx.on_slot_mutated(sl.slot_id)

                with ui.row().classes("w-full justify-end gap-2 mt-3"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense")
                    ui.button("Remove Channel", icon="delete", color="negative", on_click=_confirm_remove).props("unelevated dense")
            dlg.open()

        # Corner badge header
        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap mb-2"):
            with ui.row().classes("items-center gap-2"):
                t_str = "/".join(f"{t:+g}" for t in t_coh_eff)
                if is_inherited:
                    ui.badge(f"Coherence Corners: Inherited from Scenario ({t_str} °C)", color="positive").props("outline dense")
                else:
                    ui.badge(f"Coherence Corners: Explicit Override ({t_str} °C)", color="warning").props("outline dense")
                    ui.button(
                        "Reset to Inherited",
                        on_click=lambda: (
                            session.update_doc(
                                sl.slot_id,
                                lambda doc: doc.model_copy(
                                    update={"scenario": doc.scenario.model_copy(update={"coherence_temp_corners_c": None})}
                                ),
                            ),
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    ).props("flat dense size=sm no-caps")
            n_active_mixers = sum(
                1 for st in sl.doc.chain.stages if getattr(st, "kind", None) == "mixer" and not getattr(st, "bypassed", False)
            )
            disp_lbl = (
                "Dispersion: f_RF (ADC clock skew) vs RTBW/2 (RF group delay)"
                if n_active_mixers == 0
                else "Dispersion: f_ADC_in (clock skew) vs RTBW/2 (IF group delay)"
            )
            ui.badge(disp_lbl, color="indigo").props("outline dense")

        if coh.n_channels != 2 or coh.n_antennas != 2:
            arr_mode_lbl = "time-multiplexed" if coh.n_channels < coh.n_antennas else "simultaneous"
            ui.label(
                f"Extended Array Scope: {coh.n_antennas}-element / {coh.n_channels}-channel ({arr_mode_lbl}) is outside "
                "the guided 2-element / 2-channel simultaneous reference scope; results reflect common-path relative mismatch modeling."
            ).classes("text-xs text-indigo-950 bg-indigo-50 border border-indigo-200 rounded px-2.5 py-1.5 mb-2 w-full")

        rf_vals = list(coh.per_channel_rf_delay_s or ())
        if1_vals = list(coh.per_channel_if1_delay_s or ())
        if2_vals = list(coh.per_channel_if2_delay_s or ())
        clk_vals = list(coh.per_channel_clock_skew_ps or ())
        all_zero_mismatch = (
            all(abs(float(x)) == 0.0 for x in rf_vals)
            and all(abs(float(x)) == 0.0 for x in if1_vals)
            and all(abs(float(x)) == 0.0 for x in if2_vals)
            and all(abs(float(x)) == 0.0 for x in clk_vals)
            and abs(float(coh.clock_skew_tempco_ps_per_c)) == 0.0
        )
        if all_zero_mismatch and coh.n_channels >= 2:
            ui.label(
                "Idealized zero-mismatch defaults active (0 ns RF/IF delay, 0 ps clock skew, 0 ps/°C tempco). "
                "Enter realistic cable and clock spreads below to model phase dispersion and calibrated RX floor."
            ).classes("text-xs text-amber-950 bg-amber-50 border border-amber-300 rounded px-2.5 py-1.5 mb-2 w-full")

        # Scope 1: Common-Path Channel Coherence (within this assembly)
        with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-2"):
                ui.label("Scope 1 — Common-Path Channel Coherence (Within This Receiver Assembly)").classes(
                    "text-sm font-bold text-slate-800"
                )
                with ui.row().classes("items-center gap-2"):
                    ui.checkbox(
                        "2-Channel Quick Mode",
                        value=quick_mode_state["enabled"] and coh.n_channels == 2,
                        on_change=lambda e: (
                            quick_mode_state.__setitem__("enabled", bool(e.value)),
                            coherence_controls.refresh(),
                        ),
                    ).classes("text-xs")
                    add_channel = ui.button(
                        "+ Add Channel",
                        icon="add",
                        on_click=lambda: (
                            session.resize_coherence_channels(sl.slot_id, coh.n_channels + 1),
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    ).props("outline dense size=sm no-caps color=primary")
                    if coh.n_channels >= coh.n_antennas:
                        add_channel.disable()
                        ui.label("Increase Antennas to add another channel.").classes("text-xs text-slate-600")
                    ui.button(
                        "Remove Channel",
                        icon="remove",
                        on_click=_open_remove_channel_modal,
                    ).props("outline dense size=sm no-caps color=amber-9").classes("whitespace-nowrap shrink-0")

            with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                ui.number("Antennas", value=coh.n_antennas, min=2, max=max(64, int(coh.n_antennas)), step=1, on_change=lambda e: _upd_coh(n_antennas=max(coh.n_channels, int(e.value or 2))) if e.value is not None else None).props("outlined dense").classes("w-24")
                ui.label(f"Channels: {coh.n_channels}").classes("text-xs font-semibold text-slate-700 px-2 pb-2")
                ui.number("Baseline (m)", value=float(coh.baseline_m), min=0.05, step=0.05, on_change=lambda e: _upd_coh(baseline_m=float(e.value or 0.5)) if e.value is not None else None).props("outlined dense").classes("w-24")
                ui.select({"ula": "ULA", "uca": "UCA"}, value=coh.array_geometry, label="Geometry", on_change=lambda e: _upd_coh(array_geometry=str(e.value))).props("outlined dense").classes("w-32")
                ui.select({"ganged": "Ganged AGC", "independent": "Independent AGC"}, value=coh.agc_mode, label="AGC Mode", on_change=lambda e: _upd_coh(agc_mode=str(e.value))).props("outlined dense").classes("w-36")
                ui.number("Skew Tempco (ps/°C)", value=float(coh.clock_skew_tempco_ps_per_c), min=-20.0, max=20.0, step=0.1, on_change=lambda e: _upd_coh(clock_skew_tempco_ps_per_c=float(e.value or 0.0)) if e.value is not None else None).props("outlined dense").classes("w-32")
                ui.number("TDOA Sync (ns)", value=float(coh.tdoa_clock_sync_ns), min=0.0, step=1.0, on_change=lambda e: _upd_coh(tdoa_clock_sync_ns=float(e.value or 0.0)) if e.value is not None else None).props("outlined dense").classes("w-28")
                ui.number("DF Sig (dBm)", value=float(coh.signal_power_dbm), min=-140.0, max=0.0, step=2.0, on_change=lambda e: _upd_coh(signal_power_dbm=float(e.value or -100.0)) if e.value is not None else None).props("outlined dense").classes("w-28")

            if quick_mode_state["enabled"] and coh.n_channels == 2:
                skew_ps = float(max(coh.per_channel_clock_skew_ps) if coh.per_channel_clock_skew_ps else 0.0)
                rf_del_ns = float(max(coh.per_channel_rf_delay_s) * 1e9 if coh.per_channel_rf_delay_s else 0.0)
                with ui.row().classes("w-full items-end gap-2 flex-wrap bg-slate-50 p-2 rounded"):
                    ui.number(
                        "CH2 Clock Skew (ps)",
                        value=skew_ps,
                        min=0.0,
                        max=500.0,
                        step=1.0,
                        on_change=lambda e: _upd_scalar_spread_preserving(
                            "per_channel_clock_skew_ps", float(e.value or 0.0)
                        ) if e.value is not None else None,
                    ).props("outlined dense").classes("w-36")
                    ui.number(
                        "CH2 RF Delay (ns)",
                        value=rf_del_ns,
                        min=0.0,
                        max=100.0,
                        step=0.25,
                        on_change=lambda e: _upd_scalar_spread_preserving(
                            "per_channel_rf_delay_s", float(e.value or 0.0) * 1e-9
                        ) if e.value is not None else None,
                    ).props("outlined dense").classes("w-36")
            else:
                n_ch = coh.n_channels
                rf_v = list(coh.per_channel_rf_delay_s or [0.0] * n_ch)
                if1_v = list(coh.per_channel_if1_delay_s or [0.0] * n_ch)
                if2_v = list(coh.per_channel_if2_delay_s or [0.0] * n_ch)
                clk_v = list(coh.per_channel_clock_skew_ps or [0.0] * n_ch)
                dsa_v = list(coh.per_channel_dsa_step_delta_db or [0.0] * n_ch)

                table_draft = {
                    "rf_ns": [float(rf_v[i]) * 1e9 for i in range(n_ch)],
                    "if1_ns": [float(if1_v[i]) * 1e9 for i in range(n_ch)],
                    "if2_ns": [float(if2_v[i]) * 1e9 for i in range(n_ch)],
                    "clk_ps": [float(clk_v[i]) for i in range(n_ch)],
                    "dsa_db": [float(dsa_v[i]) for i in range(n_ch)],
                }

                with ui.column().classes("w-full gap-1 bg-slate-50 border border-slate-200 rounded p-2"):
                    ui.label(
                        "Per-Channel Delays, Clock Skew & DSA Step Delta (signed values supported; existing rows preserved on channel add/remove)"
                    ).classes("text-[11px] font-semibold text-slate-700")
                    channel_cols = [
                        ("rf_ns", "RF Delay (ns)", 0.1),
                        *([("if1_ns", "IF1 Delay (ns)", 0.1)] if n_active_mixers >= 1 else []),
                        *([("if2_ns", "IF2 Delay (ns)", 0.1)] if n_active_mixers >= 2 else []),
                        ("clk_ps", "Clock Skew (ps)", 1.0),
                        ("dsa_db", "DSA Delta (dB)", 0.05),
                    ]
                    for idx in range(n_ch):
                        with ui.row().classes("w-full items-center gap-1.5 flex-wrap border-b border-slate-200 pb-1"):
                            ui.label(f"CH{idx + 1}" + (" (Ref)" if idx == 0 else "")).classes("text-xs font-bold w-20 text-slate-800")
                            for key, lbl, step in channel_cols:
                                ui.number(
                                    lbl,
                                    value=float(f"{table_draft[key][idx]:.15g}"),
                                    step=step,
                                    on_change=lambda e, k=key, i=idx: table_draft[k].__setitem__(i, float(e.value or 0.0)),
                                ).props("outlined dense").classes("w-28")

                    def _apply_channel_table() -> None:
                        session.update_coherence_vectors(
                            sl.slot_id,
                            rf_delay_s=[v * 1e-9 for v in table_draft["rf_ns"]],
                            if1_delay_s=[v * 1e-9 for v in table_draft["if1_ns"]],
                            if2_delay_s=[v * 1e-9 for v in table_draft["if2_ns"]],
                            clock_skew_ps=table_draft["clk_ps"],
                            dsa_step_delta_db=table_draft["dsa_db"],
                        )
                        ctx.on_slot_mutated(sl.slot_id)

                    with ui.row().classes("w-full justify-end mt-1"):
                        ui.button("Apply Channel Table", icon="check", on_click=_apply_channel_table).props(
                            "unelevated color=primary dense size=sm no-caps"
                        )

    @ui.refreshable
    def distribution_controls() -> None:
        nonlocal tree_subject
        sl = session.active_slot
        if sl is None:
            tree_subject = None
            return
        tree_subject = (sl.slot_id, sl.doc.chain, sl.doc.coherence)
        render_coherence_tree_editors(
            ctx, sl.slot_id, on_changed=lambda: ctx.on_slot_mutated(sl.slot_id), expanded=tree_expansions,
        )

    @ui.refreshable
    def suite_coherence_context() -> None:
        sl = session.active_slot
        if sl is None:
            return
        coh = sl.doc.coherence
        # Scope 3 & Scope 4: Suite-Scoped Coherence Context
        if sl.parent_suite_slot_id and sl.parent_suite_slot_id in session.suite_slots:
            ssl = session.suite_slots[sl.parent_suite_slot_id]
            suite = ssl.suite
            instances = {instance.instance_id: instance for instance in suite.instances if instance.definition_id == sl.parent_definition_id}
            shared = {resource.resource_id: resource.label for resource in suite.resources}
            connections = [
                interface for interface in suite.interfaces
                if interface.role in ("lo_dist", "clk_dist") and interface.connected_instances & instances.keys()
            ]
            if connections:
                with ui.card().classes("w-full p-3 mb-2"):
                    ui.label("Installed distribution connections").classes("text-sm font-bold")
                    for interface in connections:
                        attachment = interface.internal_attachment
                        port = f" · {attachment.stage_id}:{attachment.port}" if attachment else ""
                        driver = shared.get(interface.driver_resource_id, interface.source_endpoint or "Driver unresolved")
                        targets = ", ".join(instances[iid].label for iid in sorted(interface.connected_instances & instances.keys()))
                        ui.label(f"{driver} → {targets}{port} · {interface.label}").classes("text-xs")
                    ui.label("Declared suite connections. This member's model uses its authored distribution trees.").classes("text-xs text-slate-600")
                    ui.button("View system connections", on_click=lambda: ctx.on_switch_suite_tab("system")).props("flat dense size=sm no-caps")
            next_scope = 3
            sim_cases = [c for c in suite.brief.cases if c.acquisition_mode == "simultaneous_independent"]
            if sim_cases:
                with ui.card().classes("w-full p-3 mb-2 border border-indigo-200 bg-indigo-50/40"):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        ui.label(f"Scope {next_scope} — Simultaneous Independent Acquisition (Suite-Scoped)").classes(
                            "text-sm font-bold text-indigo-900"
                        )
                        with ui.row().classes("gap-1"):
                            ui.button("Open System", on_click=lambda: ctx.on_switch_suite_tab("system")).props("flat dense size=sm no-caps color=primary")
                            ui.button("Open Evaluate", on_click=lambda: ctx.on_switch_suite_tab("evaluate")).props("flat dense size=sm no-caps color=primary")
                    ui.label(
                        f"CoherenceSetup.n_channels={coh.n_channels} models coherent channels inside this assembly. "
                        f"Suite defines {len(sim_cases)} simultaneous-independent case(s) and {len(suite.verification_inputs.joint_acquisition_declarations)} joint acquisition declaration(s)."
                    ).classes("text-xs text-slate-700")
                next_scope += 1

            ext_reqs = [
                r
                for r in suite.brief.requirements
                if r.method in ("external_obligation", "static_handoff")
            ]
            if ext_reqs:
                with ui.card().classes("w-full p-3 mb-2 border border-amber-200 bg-amber-50/40"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(f"Scope {next_scope} — Cross-Receiver / Handoff & External Obligations (Suite-Scoped)").classes(
                            "text-sm font-bold text-amber-900"
                        )
                        ui.button("Inspect in Evaluate", on_click=lambda: ctx.on_switch_suite_tab("evaluate")).props(
                            "flat dense size=sm no-caps color=primary"
                        )
                    for req in ext_reqs:
                        ui.label(f"• {req.label} ({req.method.replace('_', ' ')}, {req.role})").tooltip(req.requirement_id).classes("text-xs text-slate-800")

    @ui.refreshable
    def coherence_kpis_and_svg() -> None:
        sl = session.active_slot
        if sl is None or sl.last_coherence is None:
            return
        cr = sl.last_coherence
        extras_ready = session.is_domain_fresh(sl.slot_id, "coherence_extras")
        caches = sl.domain_caches if extras_ready else None
        max_aoa = float(np.nanmax(cr.aoa_total_rms_deg)) if cr.aoa_total_rms_deg.size else float("nan")
        max_cal = float(np.nanmax(cr.aoa_rx_calibrated_deg)) if cr.aoa_rx_calibrated_deg.size else float("nan")
        finite_amb = cr.ambiguity_margin_deg[np.isfinite(cr.ambiguity_margin_deg)] if cr.ambiguity_margin_deg.size else np.array([], dtype=float)
        min_amb = float(np.min(finite_amb)) if finite_amb.size else float("nan")
        two_el_ambig = any(w.code == "DF_TWO_ELEMENT_SPATIAL_AMBIGUITY" for w in cr.warnings)
        with ui.row().classes("gap-2 flex-wrap mb-2"):
            ui.badge(f"Max Total RMS AOA: {max_aoa:.3f}°", color="primary").props("outline dense")
            ui.badge(f"Calibrated RX Floor: {max_cal:.3f}°", color="teal").props("outline dense")
            if two_el_ambig and not np.isfinite(min_amb):
                ui.badge("Spatial Ambiguity: Unresolvable (2-el, d > λ/2)", color="amber-3", text_color="dark").props("dense").tooltip(
                    "A 2-element baseline with d/λ > 0.5 cannot resolve 2π phase ambiguity without a shorter baseline or >=3 antennas."
                )
            elif two_el_ambig:
                ui.badge(f"Partial Ambiguity (2-el, d > λ/2) · Min: {min_amb:+.2f}°", color="amber-3", text_color="dark").props("dense").tooltip(
                    "Frequencies where d/λ > 0.5 are spatially ambiguous on a 2-element baseline."
                )
            elif np.isfinite(min_amb):
                ui.badge(f"Min Ambiguity Margin: {min_amb:+.2f}°", color="positive" if min_amb >= 0 else "negative").props("outline dense").tooltip(
                    "Correlative multi-baseline phase-jump margin (threshold minus 3σ total phase error)."
                )
            else:
                ui.badge("Ambiguity Margin: n/a", color="blue-grey").props("outline dense")
            if caches is not None and caches.tdoa_budget is not None:
                ui.badge(f"TDOA RMS: {float(np.nanmax(caches.tdoa_budget.total_tdoa_rms_ns)):.2f} ns", color="deep-purple").props("outline dense")
            elif not extras_ready:
                error = ctx.on_ensure_domain_async(sl.slot_id, "coherence_extras")
                if error is None:
                    ui.spinner(size="xs")
                    ui.label("Computing TDOA/Scan extras...").classes("text-xs text-slate-500")
                else:
                    ui.label(error).classes("text-xs text-red-700")
        if caches is not None and caches.channel_array is not None and sl.last_cascade is not None:
            svg_html = render_multichannel_system_svg(caches.channel_array, result=sl.last_cascade, freq_idx=sl.freq_idx)
            with ui.expansion("Multi-Channel Array & LO/Cal Tree Diagram (SVG)", value=False).classes("w-full mt-2"):
                ui.html(svg_html, sanitize=False).classes("w-full overflow-x-auto")

    coherence_controls()
    distribution_controls()
    suite_coherence_context()
    coherence_kpis_and_svg()
    mech_plot = ui.plotly(plot_empty_state("Coherence Phase Mechanisms", "Open Coherence & Array tab to view.")).classes("w-full")
    aoa_plot = ui.plotly(plot_empty_state("AOA / TDOA Coherence Breakdown", "Open Coherence & Array tab to view.")).classes("w-full mt-2")

    def refresh() -> None:
        sl = session.active_slot
        if sl is None or ctx.active_workspace != "coherence":
            return
        coherence_controls.refresh()
        if (tree_subject is None or tree_subject[0] != sl.slot_id
                or tree_subject[1] is not sl.doc.chain or tree_subject[2] is not sl.doc.coherence):
            distribution_controls.refresh()
        suite_coherence_context.refresh()
        coherence_kpis_and_svg.refresh()
        if sl.last_coherence is None or sl.result_stale:
            wait_msg = f"Evaluating {sl.doc.name}..." if sl.is_evaluating else "Run evaluation to inspect coherence."
            if mech_plot is not None:
                mech_plot.update_figure(plot_empty_state(f"Phase Mechanisms — {sl.doc.name}", wait_msg))
            if aoa_plot is not None:
                aoa_plot.update_figure(plot_empty_state(f"AOA / TDOA Breakdown — {sl.doc.name}", wait_msg))
            return
        if mech_plot is not None:
            eff_scen = session.effective_scenario(sl.slot_id)
            mech_plot.update_figure(
                plot_coherence_phase_mechanisms(sl.last_coherence, rtbw_hz=float(eff_scen.rtbw_hz))
            )
        extras_ready = session.is_domain_fresh(sl.slot_id, "coherence_extras")
        caches = sl.domain_caches if extras_ready else None
        if aoa_plot is not None:
            aoa_plot.update_figure(
                plot_aoa_tdoa_breakdown(
                    sl.last_coherence,
                    snr_sweep=caches.aoa_snr if caches is not None else None,
                    tdoa_budget=caches.tdoa_budget if caches is not None else None,
                    title_label=sl.doc.name,
                )
            )

    return refresh
