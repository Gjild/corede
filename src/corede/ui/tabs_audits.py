"""Workspace 3 — RF Integrity Audits (Spurs, AGC, LPI/EMSEC, Co-Site EW & PLL).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from nicegui import ui

from corede.designs.presets.cosite_coherence import get_cosite_profiles
from corede.engine import AGCState, DSA, Mixer
from corede.render import (
    plot_agc_sweep,
    plot_cosite_desense_breakdown,
    plot_empty_state,
    plot_image_rejection,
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
    image_rej_plot: ui.plotly | None = None
    agc_plot: ui.plotly | None = None
    lpi_plot: ui.plotly | None = None
    cosite_plot: ui.plotly | None = None
    pll_plot: ui.plotly | None = None

    def _render_audit_wait(slot_id: str, domain: str, loading: str) -> None:
        error = ctx.on_ensure_domain_async(slot_id, domain)
        with ui.row().classes("items-center gap-2 py-2"):
            if error is None:
                ui.spinner(size="sm")
                ui.label(loading).classes("text-xs text-slate-600")
            else:
                ui.label(error).classes("text-xs text-red-700")

    with ui.tabs(value="spurs").props(
        "dense inline-label align=left"
    ).classes("w-full bg-slate-50 border border-slate-200 rounded mb-2") as audit_tabs:
        t_spurs = ui.tab("spurs", label="Spurs & Image", icon="blur_on")
        t_agc = ui.tab("agc", label="AGC Sweep", icon="compress")
        t_lpi = ui.tab("lpi", label="LPI / EMSEC", icon="visibility_off")
        t_cosite = ui.tab("cosite", label="Co-Site EW & PLL", icon="shield")

    with ui.tab_panels(audit_tabs, value=t_spurs).props("animated=false").classes("w-full p-0"):
        with ui.tab_panel(t_spurs).classes("p-0"):
            @ui.refreshable
            def spurs_summary() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                if not session.is_domain_fresh(sl.slot_id, "spurs"):
                    _render_audit_wait(sl.slot_id, "spurs", "Computing Spurs & Image plan...")
                    return
                caches = sl.domain_caches
                sr = caches.spurs
                if sr is None:
                    ui.label(caches.errors.get("spurs") or "Spur analysis unavailable.").classes("text-xs text-red-700")
                    return
                min_fix = float(np.nanmin(sr.fixed_spur_sfdr_db)) if sr.fixed_spur_sfdr_db.size else float("nan")
                min_eff = float(np.nanmin(sr.effective_sfdr_db)) if sr.effective_sfdr_db.size else float("nan")
                finite_im = sr.image_rejection_db[np.isfinite(sr.image_rejection_db)] if sr.image_rejection_db.size else np.array([], dtype=float)
                min_im_db = float(np.min(finite_im)) if finite_im.size else None
                in_band_mix = [s for s in sr.in_band_spurs if s.category in ("mixer_mn", "mixer_re_mix")]
                worst_mix_dbc = min((s.rejection_dbc for s in in_band_mix), default=None)
                with ui.row().classes("w-full gap-2 flex-wrap mb-1.5 items-center bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5"):
                    ui.label("Spur & Image Summary").classes("text-[11px] font-bold uppercase tracking-wide text-slate-500 mr-1")
                    ui.badge(f"In-RTBW Spurs: {len(sr.in_band_spurs)} / {len(sr.spurs)}", color="blue-grey-2", text_color="dark").props("dense")
                    ui.badge(f"ADC Fixed-Spur SFDR: {min_fix:.1f} dB", color="blue-1", text_color="blue-10").props("dense").tooltip(
                        "ADC interleaving / fixed-spur floor (independent of mixer intermodulation rows below)."
                    )
                    if worst_mix_dbc is not None:
                        ui.badge(
                            f"Worst In-Channel Mixer Spur: {worst_mix_dbc:.1f} dBc",
                            color="amber-3" if worst_mix_dbc < 60.0 else "teal-1",
                            text_color="dark",
                        ).props("dense")
                    ui.badge(f"Thermal / ADC SFDR: {min_eff:.1f} dB", color="purple-1", text_color="purple-10").props("dense")
                    if min_im_db is not None:
                        im_col = "negative" if min_im_db < 40.0 else ("amber-3" if min_im_db < 70.0 else "positive")
                        im_txt = "white" if (min_im_db < 40.0 or min_im_db >= 70.0) else "dark"
                        ui.badge(
                            f"Worst Image Rejection: {min_im_db:.1f} dB",
                            color=im_col,
                            text_color=im_txt,
                        ).props("dense").tooltip("Minimum modeled preselector + mixer image rejection across evaluated RF band.")
                if min_im_db is not None and min_im_db < 40.0:
                    im_idx = int(np.nanargmin(sr.image_rejection_db))
                    im_f_mhz = float(sr.freqs_rf_hz[im_idx]) / 1e6 if sr.freqs_rf_hz.size > im_idx else 0.0
                    ui.label(
                        f"Low Image Rejection Alert: {min_im_db:.1f} dB at {im_f_mhz:.1f} MHz (< 40 dB) — "
                        "image falls inside the active preselector passband or exceeds mixer IRM. "
                        "Narrow the preselector sub-bands (< 1.5×IF), raise IF1, or evaluate a Dual-Superheterodyne topology."
                    ).classes("w-full text-xs text-red-900 bg-red-50 border border-red-300 rounded px-2.5 py-1.5 mb-1.5")
                from corede.ui.evidence_dialog import open_mixer_spur_dialog

                blocker = sl.doc.effective_audit_settings.mixer_spur_blocker

                def edit_blocker() -> None:
                    with ui.dialog() as dialog, ui.card().classes("w-96"):
                        ui.label("Mixer spur blocker").classes("font-semibold")
                        freq = ui.number("Blocker input frequency (MHz)", value=blocker[0] / 1e6 if blocker else None)
                        power = ui.number("Available blocker power (dBm)", value=blocker[1] if blocker else None)

                        def commit(value: tuple[float, float] | None) -> None:
                            session.update_audit_settings(sl.slot_id, mixer_spur_blocker=value)
                            dialog.close()
                            ctx.on_slot_mutated(sl.slot_id)

                        def apply() -> None:
                            if freq.value is None or freq.value <= 0 or power.value is None:
                                ui.notify("Enter a positive frequency and available input power.", type="warning")
                                return
                            commit((float(freq.value) * 1e6, float(power.value)))

                        with ui.row().classes("gap-2"):
                            if blocker is not None:
                                ui.button("Clear blocker", on_click=lambda: commit(None)).props("flat dense")
                            ui.button("Cancel", on_click=dialog.close).props("flat dense")
                            ui.button("Apply", on_click=apply).props("unelevated dense")
                    dialog.open()

                with ui.row().classes("w-full gap-2"):
                    if any(isinstance(stage, Mixer) and not stage.bypassed for stage in sl.doc.chain.stages):
                        ui.button("Mixer spur blocker", on_click=edit_blocker).props("outline dense no-caps")
                    for mixer in (stage for stage in sl.doc.chain.stages if isinstance(stage, Mixer) and not stage.bypassed):
                        ui.button(
                            f"Add spur data · {mixer.name or mixer.id}",
                            on_click=lambda stage=mixer: open_mixer_spur_dialog(
                                session, sl.slot_id, stage, on_applied=lambda: ctx.on_slot_mutated(sl.slot_id),
                            ),
                        ).props("outline dense no-caps")
                products = sorted(
                    (spur for spur in sr.in_band_spurs if spur.product_sign is not None),
                    key=lambda spur: spur.rejection_dbc,
                )
                if products:
                    ui.label(f"In-channel mixer products at {sr.p_rf_dbm:g} dBm available RF").classes("text-sm font-semibold")
                    if sr.blocker_tone is not None:
                        blocker_hz, blocker_dbm = sr.blocker_tone
                        ui.label(f"Blocker {blocker_hz / 1e6:g} MHz at {blocker_dbm:g} dBm").classes("text-sm")
                    columns = {
                        "mixer": "Mixer", "order": "Order", "input": "Local input / LO (MHz)",
                        "output": "Analog / folded (MHz)", "level": "Suppression (dB)", "basis": "Evidence",
                    }
                    ui.table(
                        columns=[{"name": key, "label": label, "field": key, "align": "left"} for key, label in columns.items()],
                        rows=[
                            {"row": i, "mixer": spur.source_id,
                             "order": f"{spur.m_order}RF {'−' if spur.product_sign == 'difference' else '+'} {spur.n_order}LO",
                             "input": f"{spur.local_input_hz / 1e6:.6g} / {spur.lo_hz / 1e6:.6g}",
                             "output": f"{spur.spur_if_freq_hz / 1e6:.6g} / {spur.spur_folded_hz / 1e6:.6g}",
                             "level": f"{spur.rejection_dbc:.2f}",
                             "basis": " · ".join(filter(None, (
                                 spur.evidence_source, spur.evidence_basis, spur.evidence_reason,
                             )))}
                            for i, spur in enumerate(products)
                        ], row_key="row", pagination={"rowsPerPage": 10},
                    ).props("dense flat wrap-cells").classes("w-full")

            spurs_summary()
            image_rej_plot = ui.plotly(plot_empty_state("Image Rejection vs. RF Frequency", "Open Spurs & Image sub-tab to evaluate.")).classes("w-full mb-2")
            spur_plot = ui.plotly(plot_empty_state("Spur & Image Plan", "Open Spurs sub-tab to evaluate.")).classes("w-full")

        with ui.tab_panel(t_agc).classes("p-0"):
            @ui.refreshable
            def agc_summary() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                if ctx.active_workspace == "audits" and subtab_state["value"] == "agc":
                    if not session.is_domain_fresh(sl.slot_id, "agc"):
                        _render_audit_wait(sl.slot_id, "agc", "Computing AGC sweep...")
                doc = sl.doc
                dsa_ids = [s.id for s in doc.chain.stages if isinstance(s, DSA) and not s.bypassed]
                with ui.row().classes("w-full items-center gap-2 flex-wrap mb-1"):
                    ui.label(
                        f"Evaluating tracking vs. dwell-frozen AGC sweep at f_ref = "
                        f"{(sl.last_record.evaluated_grid_hz[sl.freq_idx] / 1e6) if (sl.last_record and sl.last_record.evaluated_grid_hz) else 0.0:.2f} MHz."
                    ).classes("text-xs text-slate-600")
                    if doc.agc_states:
                        ui.badge(f"Persisted AGC States ({len(doc.agc_states)})", color="positive").props("outline dense")
                    else:
                        ui.badge("Synthetic Fallback [0, 12, 24 dB]", color="warning").props("outline dense")

                with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2 mb-2 gap-1"):
                    ui.label("Persisted AGC States (Consumed by AGC Sweep, LPI & agc_mitigated Blocker Eval)").classes(
                        "text-xs font-bold text-slate-800"
                    )
                    state_names = [s.name for s in doc.agc_states]
                    if state_names:
                        with ui.row().classes("w-full items-center gap-2 flex-wrap mb-1"):
                            ui.select(
                                options=state_names,
                                value=doc.sensitivity_state_name if doc.sensitivity_state_name in state_names else state_names[0],
                                label="Sensitivity State",
                                on_change=lambda e: (
                                    session.set_agc_states(
                                        sl.slot_id,
                                        doc.agc_states,
                                        sensitivity_state_name=str(e.value),
                                        blocker_state_name=doc.blocker_state_name,
                                    ),
                                    ctx.on_slot_mutated(sl.slot_id),
                                ),
                            ).props("outlined dense").classes("w-44")
                            ui.select(
                                options=state_names,
                                value=doc.blocker_state_name if doc.blocker_state_name in state_names else state_names[-1],
                                label="Blocker State",
                                on_change=lambda e: (
                                    session.set_agc_states(
                                        sl.slot_id,
                                        doc.agc_states,
                                        sensitivity_state_name=doc.sensitivity_state_name,
                                        blocker_state_name=str(e.value),
                                    ),
                                    ctx.on_slot_mutated(sl.slot_id),
                                ),
                            ).props("outlined dense").classes("w-44")
                    for idx_s, st_agc in enumerate(doc.agc_states):
                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                            ui.badge(st_agc.name, color="blue-grey").props("dense")
                            for d_id in dsa_ids:
                                d_val = float(st_agc.dsa_attenuations_db.get(d_id, 0.0))
                                num_d = ui.number(f"{d_id} (dB)", value=d_val, min=0.0, max=63.0, step=0.5).props("outlined dense").classes("w-24")

                                def _upd_dsa(val: Any, s_idx: int = idx_s, d_key: str = d_id) -> None:
                                    if val is None:
                                        return
                                    new_states = [s.model_copy(deep=True) for s in doc.agc_states]
                                    new_d = dict(new_states[s_idx].dsa_attenuations_db)
                                    new_d[d_key] = float(val)
                                    new_states[s_idx] = new_states[s_idx].model_copy(update={"dsa_attenuations_db": new_d})
                                    session.set_agc_states(
                                        sl.slot_id,
                                        new_states,
                                        sensitivity_state_name=doc.sensitivity_state_name,
                                        blocker_state_name=doc.blocker_state_name,
                                    )
                                    ctx.on_slot_mutated(sl.slot_id)

                                num_d.on("blur", lambda _, w=num_d, fn=_upd_dsa: fn(w.value))
                            all_sids = [s.id for s in doc.chain.stages]
                            ui.select(
                                options=all_sids,
                                value=list(st_agc.bypassed_stage_ids),
                                label="Bypassed Stages",
                                multiple=True,
                                on_change=lambda e, s_idx=idx_s: (
                                    session.set_agc_states(
                                        sl.slot_id,
                                        [
                                            (
                                                s.model_copy(update={"bypassed_stage_ids": list(e.value or [])})
                                                if i == s_idx
                                                else s
                                            )
                                            for i, s in enumerate(doc.agc_states)
                                        ],
                                        sensitivity_state_name=doc.sensitivity_state_name,
                                        blocker_state_name=doc.blocker_state_name,
                                    ),
                                    ctx.on_slot_mutated(sl.slot_id),
                                ),
                            ).props("outlined dense use-chips").classes("min-w-[180px]")
                            ui.button(
                                icon="delete",
                                color="negative",
                                on_click=lambda _, s_idx=idx_s: (
                                    session.set_agc_states(
                                        sl.slot_id,
                                        [s for i, s in enumerate(doc.agc_states) if i != s_idx],
                                    ),
                                    ctx.on_slot_mutated(sl.slot_id),
                                ),
                            ).props("flat dense round size=sm")

                    def _add_agc_state() -> None:
                        existing = {s.name for s in doc.agc_states}
                        idx_n = len(doc.agc_states) + 1
                        name = f"state_{idx_n}"
                        while name in existing:
                            idx_n += 1
                            name = f"state_{idx_n}"
                        atten = 0.0 if not doc.agc_states else 12.0 * len(doc.agc_states)
                        new_states = list(doc.agc_states) + [
                            AGCState(name=name, dsa_attenuations_db={sid: atten for sid in dsa_ids})
                        ]
                        session.set_agc_states(sl.slot_id, new_states)
                        ctx.on_slot_mutated(sl.slot_id)

                    with ui.row().classes("w-full gap-2 mt-1"):
                        ui.button("Add AGC State", icon="add", on_click=_add_agc_state).props("outline dense size=sm no-caps")

            agc_summary()
            agc_plot = ui.plotly(plot_empty_state("AGC Dynamic Range Sweep", "Open AGC sub-tab to evaluate.")).classes("w-full")

        with ui.tab_panel(t_lpi).classes("p-0"):
            @ui.refreshable
            def lpi_summary() -> None:
                sl = session.active_slot
                if sl is None:
                    return
                if not session.is_domain_fresh(sl.slot_id, "lpi"):
                    _render_audit_wait(sl.slot_id, "lpi", "Computing LPI / EMSEC audit...")
                    return
                caches = sl.domain_caches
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
                            None
                            if ctx.syncing_controls
                            else (
                                session.apply_cosite_profile_defaults(sl.slot_id, str(e.value)),
                                ctx.on_slot_mutated(sl.slot_id),
                            )
                        ),
                    ).props("outlined dense").classes("w-72")
                    cpl_in = ui.number(
                        "Coupling (dB)",
                        value=float(audit.cosite_coupling_db),
                        min=-100.0,
                        max=0.0,
                        step=1.0,
                    ).props("outlined dense").classes("w-28")

                    def _apply_cpl(val: Any) -> None:
                        if ctx.syncing_controls or val is None:
                            return
                        session.update_audit_settings(sl.slot_id, cosite_coupling_db=float(val))
                        ctx.on_slot_mutated(sl.slot_id)

                    cpl_in.on("blur", lambda _, w=cpl_in: _apply_cpl(w.value))
                    cpl_in.on("keydown.enter", lambda _, w=cpl_in: _apply_cpl(w.value))

                    ui.switch(
                        "Notch",
                        value=bool(audit.cosite_notch_enabled),
                        on_change=lambda e: (
                            None
                            if ctx.syncing_controls
                            else (
                                session.update_audit_settings(sl.slot_id, cosite_notch_enabled=bool(e.value)),
                                ctx.on_slot_mutated(sl.slot_id),
                            )
                        ),
                    )
                    ui.switch(
                        "Blanking",
                        value=bool(audit.cosite_blanking_enabled),
                        on_change=lambda e: (
                            None
                            if ctx.syncing_controls
                            else (
                                session.update_audit_settings(sl.slot_id, cosite_blanking_enabled=bool(e.value)),
                                ctx.on_slot_mutated(sl.slot_id),
                            )
                        ),
                    )
                    floop_in = ui.number(
                        "PLL f_loop (kHz)",
                        value=float(audit.pll_f_loop_khz),
                        min=1.0,
                        max=5000.0,
                        step=10.0,
                    ).props("outlined dense").classes("w-32")

                    def _apply_floop(val: Any) -> None:
                        if ctx.syncing_controls or val is None or float(val) <= 0:
                            return
                        session.update_audit_settings(sl.slot_id, pll_f_loop_khz=float(val))
                        ctx.on_slot_mutated(sl.slot_id)

                    floop_in.on("blur", lambda _, w=floop_in: _apply_floop(w.value))
                    floop_in.on("keydown.enter", lambda _, w=floop_in: _apply_floop(w.value))

                    ui.switch(
                        "Ping-Pong LO",
                        value=bool(audit.ping_pong_lo),
                        on_change=lambda e: (
                            None
                            if ctx.syncing_controls
                            else (
                                session.update_audit_settings(sl.slot_id, ping_pong_lo=bool(e.value)),
                                ctx.on_slot_mutated(sl.slot_id),
                            )
                        ),
                    )

                if not session.is_domain_fresh(sl.slot_id, "cosite"):
                    _render_audit_wait(sl.slot_id, "cosite", "Computing Co-Site EW & PLL trade...")
                    return
                caches = sl.domain_caches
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
        disp_name = session.display_name_for_slot(sl.slot_id)
        wait_msg = f"Evaluating {disp_name}..." if (sl.is_evaluating or sl.result_stale) else f"Computing audit for {disp_name}..."
        if sub == "spurs":
            spurs_summary.refresh()
            if not session.is_domain_fresh(sl.slot_id, "spurs"):
                if image_rej_plot is not None:
                    image_rej_plot.update_figure(plot_empty_state(f"Image Rejection — {disp_name}", wait_msg))
                if spur_plot is not None:
                    spur_plot.update_figure(plot_empty_state(f"Amplitude-Aware Spur Map — {disp_name}", wait_msg))
                return
            caches = sl.domain_caches
            if caches.spurs is not None:
                if image_rej_plot is not None:
                    has_mix = any(isinstance(st, Mixer) and not st.bypassed for st in sl.doc.chain.stages)
                    image_rej_plot.set_visibility(has_mix)
                    if has_mix:
                        im_lim = float(getattr(sl.doc.requirements.spec, "image_rejection_db", 70.0) or 70.0)
                        image_rej_plot.update_figure(plot_image_rejection(caches.spurs, target_db=im_lim))
                if spur_plot is not None:
                    spur_plot.update_figure(plot_spur_map(caches.spurs))
        elif sub == "agc":
            agc_summary.refresh()
            if not session.is_domain_fresh(sl.slot_id, "agc"):
                if agc_plot is not None:
                    agc_plot.update_figure(plot_empty_state(f"AGC Gain-State Sweep — {disp_name}", wait_msg))
                return
            caches = sl.domain_caches
            if agc_plot is not None and caches.agc_tracking is not None and caches.agc_frozen is not None:
                agc_plot.update_figure(plot_agc_sweep(caches.agc_tracking, caches.agc_frozen))
        elif sub == "lpi":
            lpi_summary.refresh()
            if not session.is_domain_fresh(sl.slot_id, "lpi"):
                if lpi_plot is not None:
                    lpi_plot.update_figure(plot_empty_state(f"LPI / EMSEC Leakage — {disp_name}", wait_msg))
                return
            caches = sl.domain_caches
            if lpi_plot is not None and caches.lpi is not None:
                lpi_plot.update_figure(plot_lpi_spectrum(caches.lpi))
        elif sub == "cosite":
            cosite_controls.refresh()
            if not session.is_domain_fresh(sl.slot_id, "cosite"):
                if cosite_plot is not None:
                    cosite_plot.update_figure(plot_empty_state(f"Co-Site Interference Desense — {disp_name}", wait_msg))
                if pll_plot is not None:
                    pll_plot.update_figure(plot_empty_state(f"PLL Phase Noise & Scan Trade — {disp_name}", wait_msg))
                return
            caches = sl.domain_caches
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

    audit_tabs.on_value_change(lambda e: (subtab_state.__setitem__("value", str(e.value)), ui.timer(0.05, refresh, once=True)))

    return refresh
