"""Coordinated Frequency Plan & IF-Plan Trade View for Direct-RF and Translating Receivers.

Zero RF physics math: delegates all frequency-plan calculations and spur sweeps
to ``corede.engine`` (``compute_frequency_plan_summary``, ``sweep_if_plan``) and ``WorkbenchSession``.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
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

_LOG = logging.getLogger(__name__)


def build_freq_plan_workspace(ctx: WorkbenchUIContext) -> Callable[[], None]:
    """Build the Frequency Plan sub-view and return its refresh callback."""
    session = ctx.session
    local_state: dict[str, Any] = {
        "probe_rf_mhz": None,
        "probe_context": None,
        "if1_min_mhz": 500.0,
        "if1_max_mhz": 2500.0,
        "if1_step_mhz": 250.0,
        "if1_defaults_for": None,
        "lo_side": "both",
        "p_rf_dbm": -30.0,
        "sweep_candidates": [],
        "sweep_error": None,
        "sweep_running": False,
    }

    @ui.refreshable
    def _panel() -> None:
        with ui.column().classes("w-full gap-0") as content:
            try:
                _render_panel()
            except Exception as exc:
                _LOG.exception("Could not render Frequency Plan")
                content.clear()
                ui.label(f"Frequency Plan could not be displayed. {exc}").props("role=alert").classes("text-sm text-red-800 p-3")
                ui.button("Retry Frequency Plan", on_click=_panel.refresh).props("outline dense no-caps")

    def _render_panel() -> None:
        sl = session.active_slot
        if sl is None:
            ui.label("Open or select a receiver to inspect its Frequency Plan.").classes("text-sm text-slate-500 p-4")
            return
        # A reused member slot can still hold the previous receiver's resolved chain.
        eval_doc, scen_ov, forced_grid, _ = session.build_suite_member_eval_inputs(sl.slot_id)
        eff_scen = scen_ov or sl.doc.scenario
        chain = eval_doc.chain if sl.result_stale else (sl.last_resolved_chain or eval_doc.chain)
        if forced_grid is not None and forced_grid.size >= 2:
            ev_grid = forced_grid
        else:
            _, ev_grid = resolve_evaluation_grid(chain, eff_scen)
        rf_freqs = np.asarray(ev_grid, dtype=float)
        rf_min_mhz = float(np.min(rf_freqs)) / 1e6
        rf_max_mhz = float(np.max(rf_freqs)) / 1e6
        drill = sl.suite_drill_context or {}
        suite_slot = session.suite_slots.get(sl.parent_suite_slot_id or "")
        svc = next(
            (item for item in suite_slot.suite.brief.services if item.service_id == drill.get("service_id")),
            None,
        ) if suite_slot is not None else None
        target_hz = drill.get("target_freq_hz")
        probe_context = (sl.slot_id, sl.parent_definition_id, drill.get("service_id"), drill.get("selected_interface_id"), target_hz)
        if local_state["probe_context"] != probe_context:
            local_state["probe_context"] = probe_context
            local_state["probe_rf_mhz"] = target_hz / 1e6 if target_hz is not None else (rf_min_mhz + rf_max_mhz) / 2
            local_state["sweep_candidates"] = []
            local_state["sweep_error"] = None
        if target_hz is None and not (rf_min_mhz <= float(local_state["probe_rf_mhz"]) <= rf_max_mhz):
            local_state["probe_rf_mhz"] = (rf_min_mhz + rf_max_mhz) / 2

        window = svc.window_spec if svc is not None else None
        local_rtbw = float(eff_scen.rtbw_hz)
        plan_rtbw = svc.rtbw_hz if svc is not None and svc.rtbw_hz is not None else local_rtbw
        if svc is not None:
            window_label = (
                f"{window.occupied_width_hz/1e6:g} MHz occupied ({window.required_window_hz/1e6:g} MHz w/ guards)"
                if window is not None
                else "No centered window"
            )
            scope = (
                f"Exact suite spot {target_hz/1e6:.12g} MHz"
                if target_hz is not None else f"Saved member grid {rf_min_mhz:g}–{rf_max_mhz:g} MHz"
            )
            ui.label(
                f"Frequency Plan ({svc.label}) · {window_label} · {scope} · Check RTBW {plan_rtbw/1e6:g} MHz — "
                "diagnostic on saved hardware; full-path acquisition requires applicable evidence."
            ).tooltip(svc.service_id).classes("text-xs text-slate-600 mb-2")
        summary = compute_frequency_plan_summary(
            chain,
            rf_freqs,
            rtbw_hz=plan_rtbw,
            occupied_window_hz=window.required_window_hz if window is not None else None,
        )

        # 1. Display Probe Slider (strictly separated from saved plan inputs)
        with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-1"):
                ui.label("Local RF / LO / IF / Image Probe").classes("text-sm font-bold text-slate-800")
                ui.badge("Display probe only — does not modify saved LO/IF plan inputs", color="blue-grey").props("outline dense")

            probe_mhz = float(local_state["probe_rf_mhz"])
            if target_hz is None and rf_max_mhz > rf_min_mhz:
                ui.slider(
                    min=rf_min_mhz,
                    max=rf_max_mhz,
                    step=max(1.0, (rf_max_mhz - rf_min_mhz) / 40.0),
                    value=probe_mhz,
                    on_change=lambda e: (local_state.__setitem__("probe_rf_mhz", float(e.value)), probe_readout.refresh()),
                ).classes("w-full")

            @ui.refreshable
            def probe_readout() -> None:
                try:
                    _render_probe()
                except ValueError as exc:
                    ui.label(f"RF probe unavailable at {local_state['probe_rf_mhz']:g} MHz. {exc}").props("role=alert").classes("text-xs text-red-800")

            def _render_probe() -> None:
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

        # 2. Frequency Plan Issues & Click-Through (merge active mixer/image warnings from cascade & spurs)
        issues = list(summary.get("issues") or [])
        seen_fp_keys = {(str(iss.get("code") or ""), str(iss.get("stage_id") or "")) for iss in issues}
        _FP_CASCADE_CODES = frozenset(
            {
                "IMAGE_OVERLAPS_RF",
                "REACTIVE_MIXER_IMAGE_TERMINATION",
                "REACTIVE_MIXER_TERMINATION",
                "MIXER_NF_SPEC_INCONSISTENT",
                "ADC_BW_EXCEEDED",
                "NYQUIST_DEAD_ZONE_COLLISION",
            }
        )
        if sl.last_cascade is not None and not sl.result_stale:
            for cw in sl.last_cascade.warnings:
                if cw.code in _FP_CASCADE_CODES:
                    dk = (cw.code, str(cw.stage_id or ""))
                    if dk not in seen_fp_keys:
                        seen_fp_keys.add(dk)
                        issues.append(
                            {
                                "code": cw.code,
                                "severity": "error" if cw.severity.value == "critical" else "warning",
                                "stage_id": cw.stage_id or (chain.stages[0].id if chain.stages else ""),
                                "message": cw.message,
                                "audit_link": cw.code in ("IMAGE_OVERLAPS_RF", "REACTIVE_MIXER_IMAGE_TERMINATION"),
                            }
                        )
        if session.is_domain_fresh(sl.slot_id, "spurs") and sl.domain_caches.spurs is not None:
            sp_res = sl.domain_caches.spurs
            worst_im = getattr(sp_res, "worst_image_rejection_db", None)
            if worst_im is not None and float(worst_im) < 40.0:
                dk = ("LOW_IMAGE_REJECTION", "")
                if dk not in seen_fp_keys:
                    seen_fp_keys.add(dk)
                    issues.append(
                        {
                            "code": "LOW_IMAGE_REJECTION",
                            "severity": "error",
                            "stage_id": next((s.id for s in chain.stages if isinstance(s, Mixer) and not s.bypassed), ""),
                            "message": f"Worst modeled image rejection is {float(worst_im):.1f} dB (< 40 dB).",
                            "audit_link": True,
                        }
                    )
        with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
            ui.label(f"Frequency Plan & Nyquist Checks ({len(issues)} issue(s))").classes("text-sm font-bold text-slate-800 mb-1")
            if not issues:
                ui.label("No IF, Nyquist boundary, ADC bandwidth, or SwitchedBank coverage issues detected across the evaluated span.").classes("text-xs text-emerald-700")
            else:
                for iss in issues:
                    col = "red" if iss["severity"] == "error" else "amber"
                    with ui.row().classes(f"w-full items-center justify-between gap-2 border border-{col}-200 bg-{col}-50 rounded p-1.5 mb-1 flex-wrap"):
                        ui.label(f"[{iss['code']}] {iss['message']}").classes(f"text-xs text-{col}-900 flex-1 min-w-0")
                        with ui.row().classes("items-center gap-1"):
                            if iss.get("audit_link") or iss["code"] == "IMAGE_OVERLAPS_RF":
                                ui.button(
                                    "Open Spurs & Image Audit",
                                    on_click=lambda: ctx.on_switch_workspace("audits"),
                                ).props("flat dense size=sm no-caps color=deep-purple")
                            if iss.get("stage_id"):
                                target_sid = "__adc__" if (chain.adc is not None and iss["stage_id"] == chain.adc.id) else iss["stage_id"]
                                ui.button(
                                    f"Inspect {iss['stage_id']}",
                                    on_click=lambda s_id=target_sid: (
                                        ctx.on_switch_workspace("design"),
                                        ctx.on_select_stage(s_id, True),
                                    ),
                                ).props("flat dense size=sm no-caps color=primary")

        # 2b. Visual RF / LO / IF / Image & ADC Nyquist Map
        mixers_list = summary.get("mixers") or []
        adc_info = summary.get("adc")
        if mixers_list or adc_info is not None:
            with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
                ui.label("Spectrum & Nyquist Zone Map").classes("text-sm font-bold text-slate-800 mb-1")
                fp_fig = go.Figure()
                bars: list[tuple[str, float, float, str]] = [
                    ("RF Band", rf_min_mhz, rf_max_mhz, "#2563eb"),
                ]
                for idx_m, m in enumerate(mixers_list, start=1):
                    bars.append((f"LO{idx_m} ({m['stage_id']})", m["lo_span_hz"][0] / 1e6, m["lo_span_hz"][1] / 1e6, "#7c3aed"))
                    bars.append((f"IF{idx_m} ({m['stage_id']})", m["if_span_hz"][0] / 1e6, m["if_span_hz"][1] / 1e6, "#059669"))
                    if m.get("image_span_hz"):
                        bars.append((f"Image{idx_m} ({m['stage_id']})", m["image_span_hz"][0] / 1e6, m["image_span_hz"][1] / 1e6, "#d97706"))
                max_f_plot = max([b[2] for b in bars] + [100.0])
                for b_lbl, b_lo, b_hi, b_col in reversed(bars):
                    width = max(b_hi - b_lo, max(10.0, 0.015 * max_f_plot))
                    fp_fig.add_trace(
                        go.Bar(
                            y=[b_lbl],
                            x=[width],
                            base=[b_lo],
                            orientation="h",
                            marker_color=b_col,
                            opacity=0.82,
                            name=b_lbl,
                            showlegend=False,
                            hovertemplate=f"{b_lbl}: {b_lo:.1f}–{b_hi:.1f} MHz<extra></extra>",
                        )
                    )
                if chain.adc is not None and chain.adc.fs_hz > 0:
                    nyq_mhz = 0.5 * float(chain.adc.fs_hz) / 1e6
                    k_nyq = 1
                    while k_nyq * nyq_mhz <= max_f_plot * 1.05 and k_nyq <= 8:
                        f_k = k_nyq * nyq_mhz
                        f_k_lbl = f"{f_k / 1e3:.3g} GHz" if f_k >= 1000.0 else f"{f_k:g} MHz"
                        fp_fig.add_vline(
                            x=f_k,
                            line_dash="dot",
                            line_color="#dc2626",
                            opacity=0.65,
                            annotation_text=f"k={k_nyq} ({f_k_lbl})",
                            annotation_position="top",
                            annotation_yshift=12 if (k_nyq % 2 == 1) else 0,
                            annotation_font={"size": 9, "color": "#b91c1c"},
                        )
                        k_nyq += 1
                if target_hz is not None:
                    fp_fig.add_vline(
                        x=float(target_hz) / 1e6,
                        line_dash="dash",
                        line_color="#1d4ed8",
                        opacity=0.8,
                        annotation_text=f"Pinned RF: {float(target_hz) / 1e6:g} MHz",
                        annotation_position="bottom right",
                        annotation_font={"size": 9, "color": "#1d4ed8"},
                    )
                fp_fig.update_layout(
                    height=max(170, 34 * len(bars) + 65),
                    margin={"l": 120, "r": 20, "t": 28, "b": 38},
                    xaxis_title="Frequency (MHz)",
                    template="plotly_white",
                    uirevision="constant",
                )
                ui.plotly(fp_fig).classes("w-full")

        # 3. Mixers & ADC Table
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
        if mixers_in_chain and target_hz is None:
            m1 = mixers_in_chain[0]
            is_tuned_if = m1.lo_mode == "tuned_if"
            adc_bw_mhz = (float(chain.adc.f_adc_bw_hz) / 1e6) if (chain.adc is not None and chain.adc.f_adc_bw_hz) else None
            adc_fs_mhz = (float(chain.adc.fs_hz) / 1e6) if (chain.adc is not None and chain.adc.fs_hz) else None
            default_key = (
                sl.slot_id,
                m1.id,
                m1.lo_mode,
                adc_bw_mhz,
                adc_fs_mhz,
                round(rf_min_mhz, 2),
                round(rf_max_mhz, 2),
                float(eff_scen.max_blocker_dbm),
            )
            half_span_mhz = max(0.0, 0.5 * (rf_max_mhz - rf_min_mhz))
            min_valid_fixed_if_mhz = max(20.0, round(half_span_mhz + 50.0, 1))
            if local_state["if1_defaults_for"] != default_key:
                local_state["if1_defaults_for"] = default_key
                local_state["p_rf_dbm"] = float(eff_scen.max_blocker_dbm)
                if is_tuned_if:
                    nyq1_mhz = (0.5 * adc_fs_mhz) if adc_fs_mhz else 750.0
                    local_state["if1_min_mhz"] = round(max(100.0, 0.2 * nyq1_mhz), 1)
                    local_state["if1_max_mhz"] = round(min(max(local_state["if1_min_mhz"] + 100.0, 0.85 * nyq1_mhz), adc_bw_mhz or 2000.0), 1)
                    local_state["if1_step_mhz"] = max(25.0, round((local_state["if1_max_mhz"] - local_state["if1_min_mhz"]) / 8.0, 1))
                elif adc_bw_mhz is not None and adc_bw_mhz > min_valid_fixed_if_mhz + 20.0:
                    local_state["if1_min_mhz"] = max(min_valid_fixed_if_mhz, round(min(100.0, 0.15 * adc_bw_mhz), 1))
                    local_state["if1_max_mhz"] = max(local_state["if1_min_mhz"] + 20.0, round(0.9 * adc_bw_mhz, 1))
                    local_state["if1_step_mhz"] = max(10.0, round((local_state["if1_max_mhz"] - local_state["if1_min_mhz"]) / 8.0, 1))
                else:
                    local_state["if1_min_mhz"] = max(500.0, min_valid_fixed_if_mhz)
                    local_state["if1_max_mhz"] = max(2500.0, local_state["if1_min_mhz"] + 1000.0)
                    local_state["if1_step_mhz"] = 250.0
            with ui.card().classes("w-full p-3 mb-2 border border-slate-200"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 mb-1"):
                    ui.label(f"IF-Plan Spur & Image Trade (Mixer '{m1.id}')").classes("text-sm font-bold text-slate-800")
                    if adc_bw_mhz is not None:
                        nyq_txt = f" · 1st Nyquist <= {adc_fs_mhz / 2.0:g} MHz" if adc_fs_mhz else ""
                        ui.badge(
                            f"ADC Analog BW <= {adc_bw_mhz:g} MHz{nyq_txt}",
                            color="indigo",
                        ).props("outline dense")
                with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
                    ui.number("IF1 Min (MHz)", value=local_state["if1_min_mhz"], min=10.0, step=50.0, on_change=lambda e: local_state.__setitem__("if1_min_mhz", float(e.value or 500.0))).props("outlined dense").classes("w-32")
                    ui.number("IF1 Max (MHz)", value=local_state["if1_max_mhz"], min=20.0, step=50.0, on_change=lambda e: local_state.__setitem__("if1_max_mhz", float(e.value or 2500.0))).props("outlined dense").classes("w-32")
                    ui.number("Step (MHz)", value=local_state["if1_step_mhz"], min=10.0, step=50.0, on_change=lambda e: local_state.__setitem__("if1_step_mhz", float(e.value or 250.0))).props("outlined dense").classes("w-28")
                    ui.select(options={"both": "High & Low", "high": "High-Side Only", "low": "Low-Side Only"}, value=local_state["lo_side"], label="LO Side", on_change=lambda e: local_state.__setitem__("lo_side", str(e.value))).props("outlined dense").classes("w-36")
                    ui.number("Blocker (dBm)", value=local_state["p_rf_dbm"], step=5.0, on_change=lambda e: local_state.__setitem__("p_rf_dbm", float(e.value or -30.0))).props("outlined dense").classes("w-28")

                    async def _run_sweep() -> None:
                        if local_state["sweep_running"]:
                            return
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
                            if local_state["probe_context"] == probe_context:
                                local_state["sweep_candidates"] = res
                        except Exception as exc:
                            if local_state["probe_context"] == probe_context:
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
                cands = local_state["sweep_candidates"]
                if cands is not None and len(cands) == 0 and not local_state["sweep_running"] and not local_state["sweep_error"]:
                    if is_tuned_if:
                        empty_msg = (
                            f"Click 'Run IF-Plan Sweep' to evaluate tuned-IF candidates in "
                            f"{local_state['if1_min_mhz']:g}–{local_state['if1_max_mhz']:g} MHz "
                            f"for {rf_min_mhz:g}–{rf_max_mhz:g} MHz RF (LO tracks RF ± IF1)."
                        )
                    else:
                        empty_msg = (
                            f"No valid fixed-LO IF1 plans in {local_state['if1_min_mhz']:g}–{local_state['if1_max_mhz']:g} MHz "
                            f"for the {rf_min_mhz:g}–{rf_max_mhz:g} MHz RF span (fixed-LO requires IF1 center > {half_span_mhz:g} MHz "
                            "to keep IF positive across the full span; raise IF1 Min/Max or use a tuned-IF mixer)."
                        )
                    ui.label(empty_msg).classes("text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded p-2")
                if cands:
                    ordered_cands = sorted(
                        cands,
                        key=lambda c: (
                            1 if (adc_bw_mhz is not None and (c.if1_center_hz / 1e6) > adc_bw_mhz) else 0,
                        ),
                    )
                    for idx, cand in enumerate(ordered_cands[:8]):
                        if1_mhz = cand.if1_center_hz / 1e6
                        exceeds_bw = adc_bw_mhz is not None and if1_mhz > adc_bw_mhz
                        nyq_zone = (
                            int(if1_mhz // (adc_fs_mhz / 2.0)) + 1
                            if (adc_fs_mhz is not None and adc_fs_mhz > 0.0)
                            else None
                        )
                        row_cls = (
                            "border-red-300 bg-red-50/70"
                            if exceeds_bw
                            else "border-slate-200 bg-slate-50"
                        )
                        with ui.row().classes(f"w-full items-center justify-between border {row_cls} rounded p-1.5 mb-1 flex-wrap gap-2"):
                            with ui.row().classes("items-center gap-1.5 flex-wrap"):
                                ui.label(
                                    f"#{idx+1}: IF1={if1_mhz:.1f} MHz | {cand.lo_side}-side LO1={cand.lo1_freq_hz/1e6:.1f} MHz | "
                                    f"Worst Spur={cand.worst_inband_spur_dbc:.1f} dBc | Img Rej={cand.min_image_rejection_db:.1f} dB | "
                                    f"Half-IF={cand.min_half_if_rejection_db:.1f} dB | Spurs={cand.n_inband_spurs}"
                                ).classes("text-xs text-slate-800")
                                if nyq_zone is not None:
                                    ui.badge(
                                        f"NZ{nyq_zone}",
                                        color="positive" if nyq_zone == 1 else "amber-8",
                                    ).props("outline dense")
                                if exceeds_bw and adc_bw_mhz is not None:
                                    ui.badge(
                                        f"EXCEEDS ADC BW ({adc_bw_mhz:g} MHz)",
                                        color="negative",
                                    ).props("dense")

                            def _adopt(c_lo: float = cand.lo1_freq_hz, c_side: Literal["high", "low"] = cand.lo_side) -> None:
                                session.adopt_if_plan_candidate(sl.slot_id, m1.id, lo_freq_hz=c_lo, lo_side=c_side)
                                ctx.on_slot_mutated(sl.slot_id)
                                ui.notify(f"Adopted LO1={c_lo/1e6:.1f} MHz ({c_side}-side) onto {m1.id}.", type="positive")

                            ui.button("Adopt Plan", icon="check", on_click=_adopt).props(
                                f"outline dense size=xs no-caps color={'negative' if exceeds_bw else 'primary'}"
                            )

        # 5. AGCState Effects Summary
        if sl.doc.agc_states:
            with ui.card().classes("w-full p-3 border border-slate-200"):
                ui.label("Configured AGC States").classes("text-sm font-bold text-slate-800 mb-1")
                for st_obj in sl.doc.agc_states:
                    att_s = ", ".join(f"{k}={v:g} dB" for k, v in st_obj.dsa_attenuations_db.items()) or "none"
                    byp_s = ", ".join(st_obj.bypassed_stage_ids) or "none"
                    ui.label(f"{st_obj.name} · Attenuation {att_s} · Bypassed {byp_s}").classes("text-xs text-slate-700")

    _panel()

    def refresh() -> None:
        if ctx.active_workspace != "freq_plan":
            return
        _panel.refresh()

    return refresh
