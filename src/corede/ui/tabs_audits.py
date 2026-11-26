"""Workspace 3 — RF Integrity Audits (Spurs, AGC, LPI/EMSEC, Co-Site EW & PLL).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from nicegui import ui

from corede.designs.presets.cosite_coherence import get_cosite_profiles
from corede.render import (
    plot_agc_sweep,
    plot_cosite_desense_breakdown,
    plot_empty_state,
    plot_lpi_spectrum,
    plot_pll_phase_noise_mask,
    plot_spur_map,
)
from corede.ui.toolbar import WorkbenchUIContext


def build_audits_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build Workspace 3 (RF Integrity Audits) and return its refresh callback."""
    session = ctx.session
    subtab_state = {"value": "spurs"}
    cosite_profiles = get_cosite_profiles()

    spur_plot: ui.plotly | None = None
    agc_plot: ui.plotly | None = None
    lpi_plot: ui.plotly | None = None
    cosite_plot: ui.plotly | None = None
    pll_plot: ui.plotly | None = None

    with ui.tabs(value="spurs", on_change=lambda e: (subtab_state.__setitem__("value", str(e.value)), refresh())).props(
        "dense inline-label align=left"
    ).classes("w-full bg-slate-50 border border-slate-200 rounded mb-2") as audit_tabs:
        t_spurs = ui.tab("spurs", label="Spurs & Image", icon="blur_on")
        t_agc = ui.tab("agc", label="AGC Sweep", icon="compress")
        t_lpi = ui.tab("lpi", label="LPI / EMSEC", icon="visibility_off")
        t_cosite = ui.tab("cosite", label="Co-Site EW & PLL", icon="shield")

    with ui.tab_panels(audit_tabs, value=t_spurs).classes("w-full p-0"):
        with ui.tab_panel(t_spurs).classes("p-0"):
            @ui.refreshable
            def spurs_summary() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                caches = session.ensure_domain(sl.slot_id, "spurs")
                sr = caches.spurs
                if sr is None:
                    ui.label(caches.errors.get("spurs") or "Spur analysis unavailable.").classes("text-xs text-red-700")
                    return
                min_fix = float(np.nanmin(sr.fixed_spur_sfdr_db)) if sr.fixed_spur_sfdr_db.size else float("nan")
                min_eff = float(np.nanmin(sr.effective_sfdr_db)) if sr.effective_sfdr_db.size else float("nan")
                with ui.row().classes("gap-2 flex-wrap mb-1"):
                    ui.badge(f"In-RTBW Spurs: {len(sr.in_band_spurs)} / {len(sr.spurs)}", color="blue-grey").props("outline dense")
                    ui.badge(f"Worst Fixed-Spur SFDR: {min_fix:.1f} dB", color="primary").props("outline dense")
                    ui.badge(f"Worst Effective SFDR: {min_eff:.1f} dB", color="deep-purple").props("outline dense")

            spurs_summary()
            spur_plot = ui.plotly(plot_empty_state("Spur & Image Plan", "Open Spurs sub-tab to evaluate.")).classes("w-full")

        with ui.tab_panel(t_agc).classes("p-0"):
            @ui.refreshable
            def agc_summary() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                ui.label(
                    f"Evaluating tracking vs. dwell-frozen AGC sweep at f_ref = "
                    f"{(sl.last_record.evaluated_grid_hz[sl.freq_idx] / 1e6) if (sl.last_record and sl.last_record.evaluated_grid_hz) else 0.0:.2f} MHz."
                ).classes("text-xs text-slate-600 mb-1")

            agc_summary()
            agc_plot = ui.plotly(plot_empty_state("AGC Dynamic Range Sweep", "Open AGC sub-tab to evaluate.")).classes("w-full")

        with ui.tab_panel(t_lpi).classes("p-0"):
            @ui.refreshable
            def lpi_summary() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                caches = session.ensure_domain(sl.slot_id, "lpi")
                lr = caches.lpi
                if lr is None:
                    ui.label(caches.errors.get("lpi") or "LPI audit unavailable.").classes("text-xs text-red-700")
                    return
                with ui.row().classes("gap-2 flex-wrap mb-1"):
                    ui.badge(f"LPI Status: {lr.audit_status}", color="info").props("outline dense")
                    if lr.audit_status == "evaluated":
                        ui.badge(f"Worst Emission: {lr.worst_case_emission_dbm:+.1f} dBm (Limit {lr.max_lpi_dbm:+.1f} dBm)", color="primary").props("outline dense")

            lpi_summary()
            lpi_plot = ui.plotly(plot_empty_state("LPI / EMSEC Reverse-Isolation", "Open LPI sub-tab to evaluate.")).classes("w-full")

        with ui.tab_panel(t_cosite).classes("p-0"):
            @ui.refreshable
            def cosite_controls() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                audit = sl.doc.effective_audit_settings
                with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                    ui.select(
                        options=list(cosite_profiles.keys()),
                        value=audit.cosite_profile_name if audit.cosite_profile_name in cosite_profiles else next(iter(cosite_profiles)),
                        label="Co-Site Profile",
                        on_change=lambda e: (
                            session.apply_cosite_profile_defaults(sl.slot_id, str(e.value)),
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    ).props("outlined dense").classes("w-72")
                    ui.number(
                        "Coupling (dB)",
                        value=float(audit.cosite_coupling_db),
                        min=-100.0,
                        max=0.0,
                        step=1.0,
                        on_change=lambda e: (
                            session.update_audit_settings(sl.slot_id, cosite_coupling_db=float(e.value))
                            if e.value is not None
                            else None,
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    ).props("outlined dense").classes("w-28")
                    ui.switch(
                        "Notch",
                        value=bool(audit.cosite_notch_enabled),
                        on_change=lambda e: (
                            session.update_audit_settings(sl.slot_id, cosite_notch_enabled=bool(e.value)),
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    )
                    ui.switch(
                        "Blanking",
                        value=bool(audit.cosite_blanking_enabled),
                        on_change=lambda e: (
                            session.update_audit_settings(sl.slot_id, cosite_blanking_enabled=bool(e.value)),
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    )
                    ui.number(
                        "PLL f_loop (kHz)",
                        value=float(audit.pll_f_loop_khz),
                        min=1.0,
                        max=5000.0,
                        step=10.0,
                        on_change=lambda e: (
                            session.update_audit_settings(sl.slot_id, pll_f_loop_khz=float(e.value))
                            if e.value is not None and float(e.value) > 0
                            else None,
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    ).props("outlined dense").classes("w-32")
                    ui.switch(
                        "Ping-Pong LO",
                        value=bool(audit.ping_pong_lo),
                        on_change=lambda e: (
                            session.update_audit_settings(sl.slot_id, ping_pong_lo=bool(e.value)),
                            ctx.on_slot_mutated(sl.slot_id),
                        ),
                    )

                caches = session.ensure_domain(sl.slot_id, "cosite")
                cs = caches.cosite
                if cs is not None:
                    with ui.row().classes("gap-2 flex-wrap mb-1"):
                        ui.badge(
                            f"Survivable: {'YES' if cs.survivable else 'NO'}",
                            color="positive" if cs.survivable else "negative",
                        ).props("dense")
                        ui.badge(f"POI Loss: {cs.poi_loss_frac * 100:.2f}%", color="blue-grey").props("outline dense")
                        ui.badge(f"Blind Duty: {cs.blind_duty_cycle * 100:.2f}%", color="blue-grey").props("outline dense")

            cosite_controls()
            cosite_plot = ui.plotly(plot_empty_state("Co-Site EW Desense", "Open Co-Site sub-tab to evaluate.")).classes("w-full")
            pll_plot = ui.plotly(plot_empty_state("PLL Phase Noise & Scan Trade", "Open Co-Site sub-tab to evaluate.")).classes("w-full mt-2")

    def refresh() -> None:
        sl = session.active_slot
        if sl is None or ctx.active_workspace != "audits":
            return
        sub = subtab_state["value"]
        if sub == "spurs":
            spurs_summary.refresh()
            caches = session.ensure_domain(sl.slot_id, "spurs")
            if spur_plot is not None and caches.spurs is not None:
                spur_plot.update_figure(plot_spur_map(caches.spurs))
        elif sub == "agc":
            agc_summary.refresh()
            caches = session.ensure_domain(sl.slot_id, "agc")
            if agc_plot is not None and caches.agc_tracking is not None and caches.agc_frozen is not None:
                agc_plot.update_figure(plot_agc_sweep(caches.agc_tracking, caches.agc_frozen))
        elif sub == "lpi":
            lpi_summary.refresh()
            caches = session.ensure_domain(sl.slot_id, "lpi")
            if lpi_plot is not None and caches.lpi is not None:
                lpi_plot.update_figure(plot_lpi_spectrum(caches.lpi))
        elif sub == "cosite":
            cosite_controls.refresh()
            caches = session.ensure_domain(sl.slot_id, "cosite")
            if cosite_plot is not None and caches.cosite is not None:
                cosite_plot.update_figure(plot_cosite_desense_breakdown(caches.cosite))
            if pll_plot is not None and caches.active_lo is not None:
                pll_plot.update_figure(
                    plot_pll_phase_noise_mask(
                        caches.active_lo,
                        f_loop_sweep=[20e3, 50e3, 100e3, 250e3, 500e3, 1e6],
                        scan_trade=caches.pll_trade,
                    )
                )

    return refresh
