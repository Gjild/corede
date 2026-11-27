"""Coordinated Frequency Plan & IF-Plan Trade View for Direct-RF and Translating Receivers.

Zero RF physics math: delegates all frequency-plan calculations and spur sweeps
to ``corede.engine`` (``compute_frequency_plan_summary``, ``sweep_if_plan``) and ``WorkbenchSession``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from nicegui import run, ui

from corede.engine import (
    Mixer,
    SwitchedBank,
    compute_frequency_plan_summary,
    map_single_mixer_freqs,
    resolve_evaluation_grid,
    resolve_mixer_lo_freqs_hz,
    split_domain_segments,
    sweep_if_plan,
)
from corede.ui.toolbar import WorkbenchUIContext


def build_freq_plan_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Frequency Plan sub-view and return its refresh callback."""
    session = ctx.session
    local_state: dict[str, Any] = {
        "probe_rf_mhz": None,
        "if1_min_mhz": 500.0,
        "if1_max_mhz": 2500.0,
        "if1_step_mhz": 250.0,
        "lo_side": "both",
        "p_rf_dbm": -30.0,
        "sweep_candidates": [],
        "sweep_error": None,
        "sweep_running": False,
    }

    @ui.refreshable
    def _panel() -> None:
        sl = session.active_slot
        if sl is None:
            ui.label("Open or select a receiver to inspect its Frequency Plan.").classes("text-sm text-slate-500 p-4")
            return
        chain = sl.last_resolved_chain or sl.doc.chain
        _, ev_grid = resolve_evaluation_grid(chain, sl.doc.scenario)
        rf_freqs = np.asarray(ev_grid, dtype=float)
        rf_min_mhz = float(np.min(rf_freqs)) / 1e6
        rf_max_mhz = float(np.max(rf_freqs)) / 1e6
        if local_state["probe_rf_mhz"] is None or not (rf_min_mhz <= float(local_state["probe_rf_mhz"]) <= rf_max_mhz):
            local_state["probe_rf_mhz"] = 0.5 * (rf_min_mhz + rf_max_mhz)

        # Suite context summary when drilled
        occ_win_hz: float | None = None
        if sl.parent_suite_slot_id and sl.parent_suite_slot_id in session.suite_slots:
            ssl = session.suite_slots[sl.parent_suite_slot_id]
            svc = next((s for s in ssl.suite.brief.services if s.service_id == ssl.active_service_id), None)
            if svc is not None:
                occ_win_hz = float(svc.window.occupied_bw_hz)
                ui.label(
                    f"Suite Service Context: {svc.label} ({svc.service_id}) · Occupied Window = {occ_win_hz/1e6:g} MHz · RTBW = {float(svc.rtbw_hz or sl.doc.scenario.rtbw_hz)/1e6:g} MHz"
                ).classes("text-xs font-semibold text-indigo-900 bg-indigo-50 border border-indigo-200 rounded px-2.5 py-1.5 mb-2")

        summary = compute_frequency_plan_summary(
            chain,
            rf_freqs,
            rtbw_hz=float(sl.doc.scenario.rtbw_hz),
            occupied_window_hz=occ_win_hz,
        )

        # 1. Display Probe Slider (strictly separated from saved plan inputs)
        with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-1"):
                ui.label("Local RF / LO / IF / Image Probe").classes("text-sm font-bold text-slate-800")
                ui.badge("Display probe only — does not modify saved LO/IF plan inputs", color="blue-grey").props("outline dense")

            probe_mhz = float(local_state["probe_rf_mhz"])
            if rf_max_mhz > rf_min_mhz:
                ui.slider(
                    min=rf_min_mhz,
                    max=rf_max_mhz,
                    step=max(1.0, (rf_max_mhz - rf_min_mhz) / 40.0),
                    value=probe_mhz,
                    on_change=lambda e: (local_state.__setitem__("probe_rf_mhz", float(e.value)), probe_readout.refresh()),
                ).classes("w-full")

            @ui.refreshable
            def probe_readout() -> None:
                f_probe = np.array([float(local_state["probe_rf_mhz"]) * 1e6], dtype=float)
                _, mixers, _ = split_domain_segments(chain)
                parts: list[str] = [f"RF = {f_probe[0]/1e6:.2f} MHz"]
                cur = f_probe
                for idx, mx in enumerate(mixers, start=1):
                    lo_val = float(resolve_mixer_lo_freqs_hz(cur, mx)[0])
                    f_if, f_im = map_single_mixer_freqs(cur, mx, allow_nonpositive_image=True)
                    parts.append(f"LO{idx} = {lo_val/1e6:.2f} MHz ({mx.lo_side}, {mx.lo_mode})")
                    parts.append(f"IF{idx} = {float(f_if[0])/1e6:.2f} MHz")
                    parts.append(f"Image{idx} = {float(f_im[0])/1e6:.2f} MHz")
                    cur = f_if
                if chain.adc is not None:
                    nyq = 0.5 * float(chain.adc.fs_hz)
                    nz = int(float(cur[0]) // nyq) + 1 if cur[0] > 0 else 0
                    parts.append(f"ADC Input = {float(cur[0])/1e6:.2f} MHz (Nyquist Zone {nz}, fs={chain.adc.fs_hz/1e6:g} MHz)")
                ui.label("  |  ".join(parts)).classes("text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded p-2")
                # Active SwitchedBank branches at probe
                for st in chain.stages:
                    if isinstance(st, SwitchedBank):
                        br = st.select_branch_for_freq(float(f_probe[0]))
                        ui.label(
                            f"SwitchedBank '{st.id}' active branch @ {float(f_probe[0])/1e6:.1f} MHz: {br.branch_id} ({br.f_low_hz/1e6:g}–{br.f_high_hz/1e6:g} MHz)"
                        ).classes("text-[11px] text-slate-600 mt-1")

            probe_readout()

        # 2. Frequency Plan Issues & Click-Through
        issues = summary.get("issues") or []
        with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
            ui.label(f"Frequency Plan & Nyquist Checks ({len(issues)} issue(s))").classes("text-sm font-bold text-slate-800 mb-1")
            if not issues:
                ui.label("No IF, Nyquist boundary, ADC bandwidth, or SwitchedBank coverage issues detected across the evaluated span.").classes("text-xs text-emerald-700")
            else:
                for iss in issues:
                    col = "red" if iss["severity"] == "error" else "amber"
                    with ui.row().classes(f"w-full items-center justify-between border border-{col}-200 bg-{col}-50 rounded p-1.5 mb-1"):
                        ui.label(f"[{iss['code']}] {iss['message']}").classes(f"text-xs text-{col}-900")
                        target_sid = "__adc__" if (chain.adc is not None and iss["stage_id"] == chain.adc.id) else iss["stage_id"]
                        ui.button(
                            f"Inspect {iss['stage_id']}",
                            on_click=lambda s_id=target_sid: (
                                ctx.on_switch_workspace("design"),
                                ctx.on_select_stage(s_id, True),
                            ),
                        ).props("flat dense size=xs no-caps color=primary")

        # 3. Mixers & ADC Table
        mixers_list = summary.get("mixers") or []
        if mixers_list:
            with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
                ui.label("Mixer Translation Stages").classes("text-sm font-bold text-slate-800 mb-1")
                m_rows = [
                    {
                        "id": m["stage_id"],
                        "mode": f"{m['lo_mode']} ({m['lo_side']}-side, {m['mixing_mode']})",
                        "in_span": f"{m['input_span_hz'][0]/1e6:.1f}–{m['input_span_hz'][1]/1e6:.1f} MHz",
                        "lo_span": f"{m['lo_span_hz'][0]/1e6:.1f}–{m['lo_span_hz'][1]/1e6:.1f} MHz",
                        "if_span": f"{m['if_span_hz'][0]/1e6:.1f}–{m['if_span_hz'][1]/1e6:.1f} MHz",
                        "im_span": f"{m['image_span_hz'][0]/1e6:.1f}–{m['image_span_hz'][1]/1e6:.1f} MHz" if m["image_span_hz"] else "-",
                    }
                    for m in mixers_list
                ]
                m_cols = [
                    {"name": "id", "label": "Mixer", "field": "id", "align": "left"},
                    {"name": "mode", "label": "Mode", "field": "mode", "align": "left"},
                    {"name": "in_span", "label": "Input Span", "field": "in_span", "align": "right"},
                    {"name": "lo_span", "label": "LO Span", "field": "lo_span", "align": "right"},
                    {"name": "if_span", "label": "IF Span", "field": "if_span", "align": "right"},
                    {"name": "im_span", "label": "Image Span", "field": "im_span", "align": "right"},
                ]
                ui.table(columns=m_cols, rows=m_rows, row_key="id", pagination={"rowsPerPage": 0}).props("flat bordered dense hide-bottom").classes("w-full")

        # 4. Interactive IF-Plan Trade (sweep_if_plan)
        mixers_in_chain = [s for s in chain.stages if isinstance(s, Mixer)]
        if mixers_in_chain:
            m1 = mixers_in_chain[0]
            with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
                ui.label(f"IF-Plan Spur & Image Trade (Mixer '{m1.id}')").classes("text-sm font-bold text-slate-800 mb-1")
                with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                    ui.number("IF1 Min (MHz)", value=local_state["if1_min_mhz"], min=10.0, step=50.0, on_change=lambda e: local_state.__setitem__("if1_min_mhz", float(e.value or 500.0))).props("outlined dense").classes("w-32")
                    ui.number("IF1 Max (MHz)", value=local_state["if1_max_mhz"], min=20.0, step=50.0, on_change=lambda e: local_state.__setitem__("if1_max_mhz", float(e.value or 2500.0))).props("outlined dense").classes("w-32")
                    ui.number("Step (MHz)", value=local_state["if1_step_mhz"], min=10.0, step=50.0, on_change=lambda e: local_state.__setitem__("if1_step_mhz", float(e.value or 250.0))).props("outlined dense").classes("w-28")
                    ui.select(options={"both": "High & Low", "high": "High-Side Only", "low": "Low-Side Only"}, value=local_state["lo_side"], label="LO Side", on_change=lambda e: local_state.__setitem__("lo_side", str(e.value))).props("outlined dense").classes("w-36")
                    ui.number("Blocker (dBm)", value=local_state["p_rf_dbm"], step=5.0, on_change=lambda e: local_state.__setitem__("p_rf_dbm", float(e.value or -30.0))).props("outlined dense").classes("w-28")

                    async def _run_sweep() -> None:
                        local_state["sweep_running"] = True
                        local_state["sweep_error"] = None
                        _panel.refresh()
                        try:
                            lo_hz = float(local_state["if1_min_mhz"]) * 1e6
                            hi_hz = float(local_state["if1_max_mhz"]) * 1e6
                            step_hz = max(1e6, float(local_state["if1_step_mhz"]) * 1e6)
                            if hi_hz < lo_hz:
                                raise ValueError("IF1 Max must be >= IF1 Min.")
                            cands_hz = np.arange(lo_hz, hi_hz + 0.5 * step_hz, step_hz)
                            sides: tuple[Literal["high", "low"], ...] = (
                                ("high", "low")
                                if local_state["lo_side"] == "both"
                                else ((str(local_state["lo_side"]),),)  # type: ignore[assignment]
                            )
                            if local_state["lo_side"] in ("high", "low"):
                                sides = (local_state["lo_side"],)  # type: ignore[assignment]
                            res = await run.io_bound(
                                sweep_if_plan,
                                chain,
                                rf_freqs,
                                cands_hz,
                                lo_sides=sides,
                                p_rf_dbm=float(local_state["p_rf_dbm"]),
                            )
                            local_state["sweep_candidates"] = res
                        except Exception as exc:
                            local_state["sweep_error"] = str(exc)
                            local_state["sweep_candidates"] = []
                        finally:
                            local_state["sweep_running"] = False
                            _panel.refresh()

                    ui.button(
                        "Run IF-Plan Sweep",
                        icon="play_arrow",
                        on_click=_run_sweep,
                    ).props("unelevated color=primary dense no-caps")

                if local_state["sweep_running"]:
                    ui.spinner(size="sm")
                if local_state["sweep_error"]:
                    ui.label(str(local_state["sweep_error"])).classes("text-xs text-red-700")
                cands = local_state["sweep_candidates"] or []
                if cands:
                    for idx, cand in enumerate(cands[:8]):
                        with ui.row().classes("w-full items-center justify-between border border-slate-200 rounded p-1.5 mb-1 bg-slate-50 flex-wrap gap-2"):
                            ui.label(
                                f"#{idx+1}: IF1={cand.if1_center_hz/1e6:.1f} MHz | {cand.lo_side}-side LO1={cand.lo1_freq_hz/1e6:.1f} MHz | "
                                f"Worst Spur={cand.worst_inband_spur_dbc:.1f} dBc | Img Rej={cand.min_image_rejection_db:.1f} dB | "
                                f"Half-IF={cand.min_half_if_rejection_db:.1f} dB | Spurs={cand.n_inband_spurs}"
                            ).classes("text-xs text-slate-800")

                            def _adopt(c_lo: float = cand.lo1_freq_hz, c_side: Literal["high", "low"] = cand.lo_side) -> None:
                                session.adopt_if_plan_candidate(sl.slot_id, m1.id, lo_freq_hz=c_lo, lo_side=c_side)
                                ctx.on_slot_mutated(sl.slot_id)
                                ui.notify(f"Adopted LO1={c_lo/1e6:.1f} MHz ({c_side}-side) onto {m1.id}.", type="positive")

                            ui.button("Adopt Plan", icon="check", on_click=_adopt).props("outline dense size=xs no-caps color=primary")

        # 5. AGCState Effects Summary
        if sl.doc.agc_states:
            with ui.card().classes("w-full p-3 border border-slate-200"):
                ui.label("Configured AGC States").classes("text-sm font-bold text-slate-800 mb-1")
                for st_obj in sl.doc.agc_states:
                    att_s = ", ".join(f"{k}={v:g} dB" for k, v in st_obj.dsa_attenuations_db.items()) or "none"
                    byp_s = ", ".join(st_obj.bypassed_stage_ids) or "none"
                    ui.label(f"{st_obj.label or st_obj.state_id} ({st_obj.state_id}): DSAs=[{att_s}] · Bypassed=[{byp_s}]").classes("text-xs text-slate-700")

    _panel()

    def refresh() -> None:
        if ctx.active_workspace != "freq_plan":
            return
        _panel.refresh()

    return refresh
