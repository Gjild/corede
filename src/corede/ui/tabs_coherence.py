"""Workspace 4 — Coherence & Array (Guided + extended CoherenceSetup, Phase Mechanisms, AOA/TDOA, Multi-Channel SVG).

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
from corede.ui.toolbar import WorkbenchUIContext


def build_coherence_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build Workspace 4 (Coherence & Array) and return its refresh callback."""
    session = ctx.session
    mech_plot: ui.plotly | None = None
    aoa_plot: ui.plotly | None = None

    @ui.refreshable
    def coherence_controls() -> None:
        sl = session.active_slot
        if sl is None:
            return
        coh = sl.doc.coherence
        scen = sl.doc.scenario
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

        skew_ps = float(max(coh.per_channel_clock_skew_ps) if coh.per_channel_clock_skew_ps else 0.0)
        rf_del_ns = float(max(coh.per_channel_rf_delay_s) * 1e9 if coh.per_channel_rf_delay_s else 0.0)

        def _upd_coh(**kw: Any) -> None:
            if ctx.syncing_controls:
                return
            session.update_doc(
                sl.slot_id,
                lambda doc: doc.model_copy(update={"coherence": doc.coherence.model_copy(update=kw)}),
            )
            ctx.on_slot_mutated(sl.slot_id)

        def _upd_n_channels(n_ch_val: int) -> None:
            if ctx.syncing_controls:
                return
            session.resize_coherence_channels(sl.slot_id, int(n_ch_val))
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

        with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap mb-1"):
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

        with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
            ui.number("Antennas", value=coh.n_antennas, min=2, max=max(64, int(coh.n_antennas)), step=1, on_change=lambda e: _upd_coh(n_antennas=max(coh.n_channels, int(e.value or 2))) if e.value is not None else None).props("outlined dense").classes("w-24")
            ui.number("Channels", value=coh.n_channels, min=1, max=coh.n_antennas, step=1, on_change=lambda e: _upd_n_channels(int(e.value or 2)) if e.value is not None else None).props("outlined dense").classes("w-24")
            ui.number("Baseline (m)", value=float(coh.baseline_m), min=0.05, step=0.05, on_change=lambda e: _upd_coh(baseline_m=float(e.value or 0.5)) if e.value is not None else None).props("outlined dense").classes("w-24")
            ui.select({"ganged": "Ganged AGC", "independent": "Independent AGC"}, value=coh.agc_mode, label="AGC Mode", on_change=lambda e: _upd_coh(agc_mode=str(e.value))).props("outlined dense").classes("w-36")
            ui.number(
                "Clock Skew (ps)",
                value=skew_ps,
                min=0.0,
                max=500.0,
                step=1.0,
                on_change=lambda e: _upd_scalar_spread_preserving(
                    "per_channel_clock_skew_ps", float(e.value or 0.0)
                ) if e.value is not None else None,
            ).props("outlined dense").classes("w-28")
            ui.number("Skew Tempco (ps/°C)", value=float(coh.clock_skew_tempco_ps_per_c), min=-20.0, max=20.0, step=0.1, on_change=lambda e: _upd_coh(clock_skew_tempco_ps_per_c=float(e.value or 0.0)) if e.value is not None else None).props("outlined dense").classes("w-32")
            ui.number(
                "RF Delay (ns)",
                value=rf_del_ns,
                min=0.0,
                max=100.0,
                step=0.25,
                on_change=lambda e: _upd_scalar_spread_preserving(
                    "per_channel_rf_delay_s", float(e.value or 0.0) * 1e-9
                ) if e.value is not None else None,
            ).props("outlined dense").classes("w-28")
            ui.number("TDOA Sync (ns)", value=float(coh.tdoa_clock_sync_ns), min=0.0, step=1.0, on_change=lambda e: _upd_coh(tdoa_clock_sync_ns=float(e.value or 0.0)) if e.value is not None else None).props("outlined dense").classes("w-28")
            ui.number("DF Sig (dBm)", value=float(coh.signal_power_dbm), min=-140.0, max=0.0, step=2.0, on_change=lambda e: _upd_coh(signal_power_dbm=float(e.value or -100.0)) if e.value is not None else None).props("outlined dense").classes("w-28")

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
        min_amb = float(np.nanmin(cr.ambiguity_margin_deg)) if cr.ambiguity_margin_deg.size else float("nan")
        with ui.row().classes("gap-2 flex-wrap mb-2"):
            ui.badge(f"Max Total RMS AOA: {max_aoa:.3f}°", color="primary").props("outline dense")
            ui.badge(f"Calibrated RX Floor: {max_cal:.3f}°", color="teal").props("outline dense")
            ui.badge(f"Min Ambiguity Margin: {min_amb:+.2f}°", color="positive" if min_amb >= 0 else "negative").props("outline dense")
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
    coherence_kpis_and_svg()
    mech_plot = ui.plotly(plot_empty_state("Coherence Phase Mechanisms", "Open Coherence & Array tab to view.")).classes("w-full")
    aoa_plot = ui.plotly(plot_empty_state("AOA / TDOA Coherence Breakdown", "Open Coherence & Array tab to view.")).classes("w-full mt-2")

    def refresh() -> None:
        sl = session.active_slot
        if sl is None or ctx.active_workspace != "coherence":
            return
        coherence_controls.refresh()
        coherence_kpis_and_svg.refresh()
        if sl.last_coherence is not None and mech_plot is not None:
            mech_plot.update_figure(
                plot_coherence_phase_mechanisms(sl.last_coherence, rtbw_hz=float(sl.doc.scenario.rtbw_hz))
            )
        extras_ready = session.is_domain_fresh(sl.slot_id, "coherence_extras")
        caches = sl.domain_caches if extras_ready else None
        if aoa_plot is not None and sl.last_coherence is not None:
            aoa_plot.update_figure(
                plot_aoa_tdoa_breakdown(
                    sl.last_coherence,
                    snr_sweep=caches.aoa_snr if caches is not None else None,
                    tdoa_budget=caches.tdoa_budget if caches is not None else None,
                )
            )

    return refresh
