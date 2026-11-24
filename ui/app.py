"""Unified thin NiceGUI 4.x RF-as-Code Workbench (Phase 1 Part B).

Rules enforced (.agents/rules/ui-nicegui.md & SPEC_v10 §3.8):
- Zero RF physics math inside ui/: delegates strictly to engine/ and render/.
- Native NiceGUI Quasar cards for the horizontal clickable stage strip.
- Preserves Plotly camera zoom via layout.uirevision = "constant" and
  in-place plot.update_figure(fig).
- One-click "Copy Python .model_copy Override" and JSON sidecar export.
- Per-user page state created inside @ui.page('/'); ui.run() guarded in main().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from nicegui import ui

from designs.presets.elint_dual_superhet import elint_default_bands, get_elint_presets
from designs.presets.sub6_baseline import get_presets, sub6_default_bands
from engine import (
    DSA,
    LNA,
    AGCState,
    AGCSweepResult,
    AuditWarning,
    BandSpec,
    CascadeResult,
    Chain,
    ChainDiffResult,
    GenericDSA,
    LPIAuditResult,
    Mixer,
    RequirementSpec,
    RFNode,
    SpurPlanResult,
    Sweep1DResult,
    Sweep2DResult,
    SystemBudget,
    analyze_spurs,
    bypass_stage,
    compute_budget,
    diff_chains,
    evaluate_agc_sweep,
    evaluate_cascade,
    evaluate_lpi_audit,
    export_chain_sidecar_json,
    generate_override_snippet,
    insert_stage,
    level_chain_gain,
    replace_stage,
    suggest_architectures,
    sweep,
    sweep_2d,
    synthesize_gain_distribution,
)
from render import (
    StageTableData,
    build_stage_table,
    plot_agc_sweep,
    plot_bottleneck_breakdown,
    plot_frequency_response,
    plot_level_ladder,
    plot_lpi_spectrum,
    plot_sfdr_waterfall,
    plot_spur_map,
    plot_sweep_1d,
    plot_sweep_2d,
    render_chain_svg,
    render_system_svg,
)

# Fields surfaced in the live stage edit drawer (core COTS parameters)
_EDITABLE_STAGE_FIELDS: list[tuple[str, str, float, float, float]] = [
    ("gain_db", "Gain (dB)", -20.0, 50.0, 0.5),
    ("gain_delta_db", "S2P Gain Delta (dB)", -30.0, 30.0, 0.5),
    ("nf_db", "Noise Figure (dB)", 0.0, 30.0, 0.1),
    ("insertion_loss_db", "Insertion Loss (dB)", 0.0, 30.0, 0.1),
    ("attenuation_db", "DSA Attenuation (dB)", 0.0, 31.5, 0.5),
    ("conversion_gain_db", "Conversion Gain (dB)", -25.0, 25.0, 0.5),
    ("iip3_dbm", "IIP3 (dBm)", -30.0, 65.0, 0.5),
    ("iip2_dbm", "IIP2 (dBm)", -10.0, 100.0, 1.0),
    ("p1db_dbm", "IP1dB (dBm)", -30.0, 50.0, 0.5),
    ("p_max_cw_dbm", "P_max,CW (dBm)", -10.0, 60.0, 1.0),
    ("vswr", "VSWR", 1.0, 5.0, 0.05),
    ("vswr_in", "VSWR In", 1.0, 5.0, 0.05),
    ("vswr_out", "VSWR Out", 1.0, 5.0, 0.05),
    ("length_m", "Cable Length (m)", 0.0, 100.0, 0.5),
    ("lo_freq_hz", "LO Frequency (Hz)", 1e6, 40e9, 1e6),
    ("r_irm_db", "Mixer IRM (dB)", 0.0, 60.0, 1.0),
    ("dc_power_w", "DC Power (W)", 0.0, 20.0, 0.05),
]


@dataclass
class WorkbenchState:
    """Per-session reactive state for the RF-as-Code workbench."""

    presets: dict[str, tuple[Chain, RequirementSpec, np.ndarray]]
    preset_name: str
    chain: Chain
    baseline_chain: Chain
    spec: RequirementSpec
    freqs_hz: np.ndarray
    freq_idx: int = 0
    max_blocker_dbm: float = -30.0
    temp_c: float = 25.0
    linearity_mode: Literal["coherent", "incoherent"] = "coherent"
    selected_stage_id: str | None = None
    level_target_stage_id: str = "dsa1"
    target_adc_loading_db: float = 8.0
    sweep_stage_id: str = "lna1"
    sweep_field: str = "gain_db"
    sweep_min: float = 10.0
    sweep_max: float = 30.0
    sweep_steps: int = 11
    sweep_2d_enabled: bool = False
    sweep_stage_id_2: str = "dsa1"
    sweep_field_2: str = "attenuation_db"
    sweep_min_2: float = 0.0
    sweep_max_2: float = 20.0
    sweep_steps_2: int = 7
    sweep_result: Sweep1DResult | Sweep2DResult | None = None
    # Computed caches
    result: CascadeResult | None = None
    diff_result: ChainDiffResult | None = None
    table_data: StageTableData | None = None
    budget: SystemBudget | None = None
    spur_result: SpurPlanResult | None = None
    agc_tracking: AGCSweepResult | None = None
    agc_frozen: AGCSweepResult | None = None
    lpi_result: LPIAuditResult | None = None
    warnings: list[AuditWarning] = field(default_factory=list)

    def recompute(self) -> None:
        """Re-run engine cascade, ID-aligned A/B diff, stage table, budget, spurs, AGC, and LPI."""
        self.freq_idx = max(0, min(self.freq_idx, self.freqs_hz.size - 1))
        self.diff_result = diff_chains(
            self.baseline_chain,
            self.chain,
            self.freqs_hz,
            ref_freq_idx=self.freq_idx,
            max_blocker_dbm=self.max_blocker_dbm,
            linearity_mode=self.linearity_mode,
            temp_c=self.temp_c,
        )
        self.result = self.diff_result.result_b
        self.table_data = build_stage_table(
            self.chain,
            self.result,
            freq_idx=self.freq_idx,
            max_blocker_dbm=self.max_blocker_dbm,
            diff_result=self.diff_result,
        )
        band = BandSpec(
            band_id="active",
            f_low_hz=float(self.freqs_hz[0]),
            f_high_hz=float(self.freqs_hz[-1]),
            max_blocker_dbm=self.max_blocker_dbm,
            n_points=int(self.freqs_hz.size),
        )
        extra_bands = elint_default_bands() if self.spec.is_pulsed_elint else sub6_default_bands()
        self.budget = compute_budget(
            self.spec,
            bands=[band, *extra_bands],
            antenna=self.chain.antenna,
            adc=self.chain.adc,
            max_blocker_dbm=self.max_blocker_dbm,
        )
        self.spur_result = analyze_spurs(
            self.chain,
            self.freqs_hz,
            p_rf_dbm=self.max_blocker_dbm,
            temp_c=self.temp_c,
        )
        dsa_ids = [s.id for s in self.chain.stages if isinstance(s, DSA) and not s.bypassed]
        agc_states = [
            AGCState(name="high_gain", dsa_attenuations_db={sid: 0.0 for sid in dsa_ids}),
            AGCState(name="mid_atten", dsa_attenuations_db={sid: 12.0 for sid in dsa_ids}),
            AGCState(name="high_atten", dsa_attenuations_db={sid: 24.0 for sid in dsa_ids}),
        ]
        p_grid = np.linspace(-100.0, 10.0, 23)
        f_ref = float(self.freqs_hz[self.freq_idx])
        self.agc_tracking = evaluate_agc_sweep(
            self.chain, f_ref, p_grid, agc_states, agc_dynamics="tracking", temp_c=self.temp_c
        )
        self.agc_frozen = evaluate_agc_sweep(
            self.chain, f_ref, p_grid, agc_states, agc_dynamics="dwell_frozen", temp_c=self.temp_c
        )
        self.lpi_result = evaluate_lpi_audit(
            self.chain,
            agc_states=agc_states,
            pcb_isolation_floor_db=self.spec.lpi_pcb_isolation_floor_db,
            max_lpi_dbm=self.spec.max_lpi_dbm,
            temp_c=self.temp_c,
        )
        self.warnings = list(self.result.warnings)


def _stage_border_classes(stage: RFNode, table: StageTableData) -> str:
    """Return Tailwind border/background classes reflecting stage PASS/MARGIN/FAIL state."""
    if stage.bypassed:
        return "border-2 border-dashed border-slate-400 bg-slate-100 opacity-75"
    row = next((r for r in table.rows if r.stage_id == stage.id), None)
    if row is None:
        return "border border-slate-300 bg-white"
    if (row.p1db_margin_db is not None and row.p1db_margin_db < 0.0) or (
        row.p_max_cw_margin_db is not None and row.p_max_cw_margin_db < 0.0
    ):
        return "border-2 border-red-600 bg-red-50"
    if row.p1db_margin_db is not None and row.p1db_margin_db < 3.0:
        return "border-2 border-amber-500 bg-amber-50"
    return "border-2 border-emerald-600 bg-white"


@ui.page("/")
def index() -> None:
    """Render the unified NiceGUI RF-as-Code Workbench page."""
    ui.page_title("corede — Coherent RF Receiver Chain Designer")
    ui.query("body").classes("bg-slate-50")

    presets = {**get_presets(), **get_elint_presets()}
    default_preset = next(iter(presets.keys()))
    init_chain, init_spec, init_freqs = presets[default_preset]
    # Use Shelter LNA as Baseline A when starting on Mast-Head LNA so A/B deltas appear immediately
    baseline_chain = presets.get("Direct-RF Shelter LNA (L/S-Band)", (init_chain,))[0]

    state = WorkbenchState(
        presets=presets,
        preset_name=default_preset,
        chain=init_chain,
        baseline_chain=baseline_chain,
        spec=init_spec,
        freqs_hz=init_freqs,
        freq_idx=init_freqs.size // 2,
    )
    state.recompute()

    # Persistent Plotly containers (updated in-place via update_figure to preserve zoom)
    ladder_plot: ui.plotly | None = None
    freq_plot: ui.plotly | None = None
    sfdr_plot: ui.plotly | None = None
    ab_ladder_plot: ui.plotly | None = None
    bottleneck_plot: ui.plotly | None = None
    sweep_plot: ui.plotly | None = None
    agc_plot: ui.plotly | None = None
    spur_plot: ui.plotly | None = None
    lpi_plot: ui.plotly | None = None
    stage_table_el: ui.table | None = None
    ab_table_el: ui.table | None = None
    spur_table_el: ui.table | None = None

    # -----------------------------------------------------------------------
    # Right Parameter Edit Drawer
    # -----------------------------------------------------------------------
    drawer = ui.right_drawer(value=False, bordered=True).classes("bg-white w-96 p-4")

    @ui.refreshable
    def drawer_content() -> None:
        if state.selected_stage_id is None:
            ui.label("Click any stage card to edit parameters.").classes("text-slate-500")
            return
        stage = next((s for s in state.chain.stages if s.id == state.selected_stage_id), None)
        if stage is None:
            ui.label(f"Stage '{state.selected_stage_id}' removed.").classes("text-slate-500")
            return

        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"{stage.id} ({stage.kind})").classes("text-lg font-bold text-slate-800")
            ui.button(icon="close", on_click=lambda: setattr(drawer, "value", False)).props("flat dense")

        ui.badge(stage.fidelity.value, color="primary").classes("mb-2")
        if stage.is_sparam_backed:
            ui.label(
                "S-parameter backed: scalar gain_db is locked. Use gain_delta_db or detach to parametric."
            ).classes("text-xs text-amber-800 bg-amber-50 p-2 rounded mb-2")
            ui.button(
                "Detach .s2p -> Parametric",
                on_click=lambda s=stage: _apply_stage_replace(s.to_parametric()),
            ).props("outline dense color=warning").classes("mb-2")

        # Structural actions
        with ui.row().classes("w-full gap-1 mb-3 flex-wrap"):
            ui.button(
                "Un-bypass" if stage.bypassed else "Bypass",
                on_click=lambda sid=stage.id, b=not stage.bypassed: _do_bypass(sid, b),
            ).props("dense outline")
            ui.button("Left", icon="arrow_back", on_click=lambda sid=stage.id: _move_stage(sid, -1)).props(
                "dense outline"
            )
            ui.button("Right", icon="arrow_forward", on_click=lambda sid=stage.id: _move_stage(sid, +1)).props(
                "dense outline"
            )
            ui.button("Insert Pad", icon="add", on_click=lambda sid=stage.id: _insert_pad_before(sid)).props(
                "dense outline"
            )
            ui.button("Delete", icon="delete", color="negative", on_click=lambda sid=stage.id: _delete_stage(sid)).props(
                "dense outline"
            )

        ui.separator().classes("mb-2")

        # Dynamic numeric editors
        for field_name, label, lo, hi, step in _EDITABLE_STAGE_FIELDS:
            if not hasattr(stage, field_name):
                continue
            if stage.is_sparam_backed and field_name in ("gain_db", "insertion_loss_db", "conversion_gain_db"):
                continue
            if not stage.is_sparam_backed and field_name == "gain_delta_db":
                continue
            val = getattr(stage, field_name)
            if val is None and field_name not in ("gain_delta_db",):
                continue
            num_val = 0.0 if val is None else float(val)
            ui.number(
                label=label,
                value=num_val,
                min=lo,
                max=hi,
                step=step,
                on_change=lambda e, fn=field_name, st=stage: _update_stage_field(st, fn, e.value),
            ).props("outlined dense").classes("w-full mb-1")

    with drawer:
        drawer_content()

    # -----------------------------------------------------------------------
    # Refreshable Sections
    # -----------------------------------------------------------------------
    @ui.refreshable
    def kpi_strip() -> None:
        assert state.result is not None and state.diff_result is not None
        res = state.result
        f = state.freq_idx
        deltas = state.diff_result.summary_deltas
        cards = [
            ("G_T", f"{float(res.g_t_tot_db[f]):+.2f} dB", deltas["g_t_tot_db"]),
            ("NF_IEEE", f"{float(res.nf_ieee_db[f]):.2f} dB", deltas["nf_ieee_db"]),
            ("T_sys", f"{float(res.t_sys_k[f]):.0f} K", deltas["t_sys_k"]),
            ("MDS (RBW)", f"{float(res.mds_rbw_dbm[f]):.1f} dBm", deltas["mds_rbw_dbm"]),
            ("IIP3", f"{float(res.iip3_dbm[f]):+.1f} dBm", deltas["iip3_dbm"]),
            ("SFDR3", f"{float(res.sfdr3_thermal_db[f]):.1f} dB", deltas["sfdr3_thermal_db"]),
            ("DC Power", f"{deltas['dc_power_w'].value_b:.2f} W", deltas["dc_power_w"]),
        ]
        with ui.row().classes("w-full gap-2 flex-wrap"):
            for title_lbl, val_str, md in cards:
                d_color = (
                    "text-emerald-700"
                    if md.improved is True
                    else ("text-red-700" if md.improved is False else "text-slate-500")
                )
                with ui.card().classes("px-3 py-2 shadow-sm border border-slate-200 min-w-[130px]"):
                    ui.label(title_lbl).classes("text-xs text-slate-500 font-medium")
                    ui.label(val_str).classes("text-base font-bold text-slate-900")
                    ui.label(f"Δ {md.delta:+.2f} {md.unit}".strip()).classes(f"text-xs font-semibold {d_color}")

    @ui.refreshable
    def stage_strip() -> None:
        assert state.result is not None and state.table_data is not None and state.diff_result is not None
        diff_map = {sd.stage_id: sd for sd in state.diff_result.stage_diffs}
        with ui.scroll_area().classes("w-full h-44"):
            with ui.row().classes("flex-nowrap gap-2 items-stretch p-1"):
                if state.chain.antenna is not None:
                    ant = state.chain.antenna
                    with ui.card().classes("w-40 shrink-0 p-2 border-2 border-cyan-600 bg-cyan-50"):
                        ui.label(ant.id).classes("text-xs font-bold text-cyan-900")
                        ui.label(f"antenna ({ant.gain_type})").classes("text-[11px] text-cyan-800")
                        ui.label(f"G={ant.gain_db:+.1f} dBi").classes("text-xs font-semibold")
                        ui.label(f"T_ant={float(state.result.t_ant_sig_k[state.freq_idx]):.0f} K").classes("text-xs")
                        ui.label(f"VSWR={ant.vswr:.2f}").classes("text-[11px] text-slate-600")

                for k, st in enumerate(state.chain.stages):
                    row = next((r for r in state.table_data.rows if r.stage_id == st.id), None)
                    sd = diff_map.get(st.id)
                    cls = _stage_border_classes(st, state.table_data)
                    sel_ring = " ring-2 ring-blue-500" if state.selected_stage_id == st.id else ""
                    with ui.card().classes(f"w-44 shrink-0 p-2 cursor-pointer hover:shadow-md {cls}{sel_ring}").on(
                        "click", lambda sid=st.id: _select_stage(sid)
                    ):
                        with ui.row().classes("w-full justify-between items-center no-wrap"):
                            ui.label(st.id).classes("text-xs font-bold text-slate-900 truncate")
                            ui.badge(st.fidelity.value[:4], color="grey-7").props("dense")
                        ui.label(st.kind).classes("text-[11px] text-slate-500")
                        ga_val = float(10.0 * np.log10(max(state.result.g_a_stage[k, state.freq_idx], 1e-30)))
                        ui.label(f"G_A: {ga_val:+.2f} dB").classes("text-xs font-semibold text-slate-800")
                        if row is not None:
                            nf_s = f"{row.nf_contrib_pct:.1f}%" if row.nf_contrib_pct is not None else "-"
                            ts_s = f"{row.t_sys_contrib_pct:.1f}%" if row.t_sys_contrib_pct is not None else "-"
                            i3_s = f"{row.iip3_contrib_pct:.1f}%" if row.iip3_contrib_pct is not None else "-"
                            ui.label(f"NF:{nf_s} Tsys:{ts_s}").classes("text-[11px] text-slate-700")
                            ui.label(f"IIP3:{i3_s} | {row.dc_power_w or 0.0:.2f}W").classes(
                                "text-[11px] text-slate-700"
                            )
                            if row.p1db_margin_db is not None:
                                ui.label(f"P1dB mgn: {row.p1db_margin_db:+.1f} dB").classes(
                                    "text-[11px] font-semibold"
                                )
                        if sd is not None and sd.status != "unchanged":
                            ui.badge(sd.status.upper(), color="blue").props("dense")

                if state.chain.adc is not None:
                    adc = state.chain.adc
                    with ui.card().classes("w-40 shrink-0 p-2 border-2 border-violet-600 bg-violet-50"):
                        ui.label(adc.id).classes("text-xs font-bold text-violet-900")
                        ui.label(f"adc fs={adc.fs_hz / 1e9:.2f} GHz").classes("text-[11px] text-violet-800")
                        ui.label(f"NSD={adc.nsd_dbfs_hz:.1f} dBFS/Hz").classes("text-xs font-semibold")
                        ui.label(f"SFDR={adc.sfdr_db:.1f} dB").classes("text-xs")
                        ui.label(f"DC={adc.dc_power_w:.2f} W").classes("text-[11px] text-slate-600")

    @ui.refreshable
    def warnings_panel() -> None:
        if not state.warnings:
            ui.label("No active AuditWarnings.").classes("text-xs text-emerald-700")
            return
        for w in state.warnings:
            color = "red" if w.severity.value == "critical" else ("amber" if w.severity.value == "warning" else "blue")
            with ui.row().classes("w-full items-center gap-2 py-0.5"):
                ui.badge(w.code, color=color).props("dense")
                ui.label(w.message).classes("text-xs text-slate-700")

    @ui.refreshable
    def budget_summary_panel() -> None:
        assert state.budget is not None
        rows = []
        for bid, b in state.budget.bands.items():
            rows.append(
                {
                    "band": bid,
                    "span_mhz": f"{b.freqs_hz[0] / 1e6:.1f} - {b.freqs_hz[-1] / 1e6:.1f}",
                    "ext_limited": "YES" if b.external_noise_limited else "NO",
                    "max_nf": f"{float(np.nanmin(b.max_nf_db)):.2f} dB" if np.any(np.isfinite(b.max_nf_db)) else "N/A",
                    "min_iip3": f"{float(np.max(b.min_iip3_dbm)):+.1f} dBm",
                    "min_iip2": f"{float(np.max(b.min_iip2_dbm)):+.1f} dBm",
                    "min_p1db": f"{b.min_p1db_dbm:+.1f} dBm",
                    "g_window": (
                        f"[{float(np.max(b.g_min_db)):.1f}, {float(np.min(b.g_max_db)):.1f}] dB"
                        if b.g_min_db is not None and b.g_max_db is not None
                        else "-"
                    ),
                    "agc_dr": f"{b.required_agc_dr_db:.1f} dB" if b.required_agc_dr_db is not None else "-",
                    "nyquist_hits": str(len(b.nyquist_collisions_hz)),
                }
            )
        cols = [
            {"name": "band", "label": "Band", "field": "band", "align": "left"},
            {"name": "span_mhz", "label": "Span (MHz)", "field": "span_mhz", "align": "right"},
            {"name": "ext_limited", "label": "Ext-Noise Ltd", "field": "ext_limited", "align": "center"},
            {"name": "max_nf", "label": "Max NF", "field": "max_nf", "align": "right"},
            {"name": "min_iip3", "label": "Min IIP3", "field": "min_iip3", "align": "right"},
            {"name": "min_iip2", "label": "Min IIP2", "field": "min_iip2", "align": "right"},
            {"name": "min_p1db", "label": "Min P1dB", "field": "min_p1db", "align": "right"},
            {"name": "g_window", "label": "Gain Window", "field": "g_window", "align": "right"},
            {"name": "agc_dr", "label": "AGC DR", "field": "agc_dr", "align": "right"},
            {"name": "nyquist_hits", "label": "Nyq Hits", "field": "nyquist_hits", "align": "center"},
        ]
        ui.table(columns=cols, rows=rows, row_key="band").props("flat bordered dense").classes("w-full")

    @ui.refreshable
    def svg_export_panel() -> None:
        assert state.result is not None
        svg_str = render_chain_svg(
            state.chain,
            state.result,
            freq_idx=state.freq_idx,
            max_blocker_dbm=state.max_blocker_dbm,
            diff_result=state.diff_result,
        )
        sys_svg_str = render_system_svg(
            state.chain,
            state.result,
            freq_idx=state.freq_idx,
        )
        snippet = generate_override_snippet(state.baseline_chain, state.chain)
        with ui.row().classes("gap-2 mb-2"):
            ui.button(
                "Download Active-Path SVG",
                icon="download",
                on_click=lambda s=svg_str: ui.download(s.encode("utf-8"), filename="active_chain.svg"),
            ).props("outline dense")
            ui.button(
                "Download System SVG",
                icon="download",
                on_click=lambda s=sys_svg_str: ui.download(s.encode("utf-8"), filename="system_diagram.svg"),
            ).props("outline dense")
            ui.button(
                "Copy Python Override",
                icon="content_copy",
                on_click=lambda txt=snippet: _copy_to_clipboard(txt),
            ).props("unelevated color=primary dense")
        ui.label("Multi-Branch System Topology (Pure-Python SVG):").classes("text-sm font-semibold mt-1")
        with ui.scroll_area().classes("w-full border border-slate-200 rounded bg-white p-2 mb-3"):
            ui.html(sys_svg_str, sanitize=False)
        ui.label("Active Signal Path Strip (Pure-Python SVG):").classes("text-sm font-semibold mt-1")
        with ui.scroll_area().classes("w-full border border-slate-200 rounded bg-white p-2"):
            ui.html(svg_str, sanitize=False)
        ui.label("Generated Python .model_copy Override:").classes("text-sm font-semibold mt-3")
        ui.code(snippet, language="python").classes("w-full")

    # -----------------------------------------------------------------------
    # Action Callbacks
    # -----------------------------------------------------------------------
    def refresh_all() -> None:
        state.recompute()
        assert state.result is not None and state.table_data is not None and state.diff_result is not None
        kpi_strip.refresh()
        stage_strip.refresh()
        drawer_content.refresh()
        warnings_panel.refresh()
        budget_summary_panel.refresh()
        svg_export_panel.refresh()

        if ladder_plot is not None:
            ladder_plot.update_figure(
                plot_level_ladder(
                    state.chain,
                    state.result,
                    freq_idx=state.freq_idx,
                    max_blocker_dbm=state.max_blocker_dbm,
                    diff_result=state.diff_result,
                )
            )
        if stage_table_el is not None:
            stage_table_el.rows = state.table_data.to_dict_rows()
            stage_table_el.update()
        if freq_plot is not None and state.budget is not None:
            freq_plot.update_figure(
                plot_frequency_response(
                    state.result,
                    budget_band=state.budget.bands["active"],
                    baseline_result=state.diff_result.result_a,
                )
            )
        if sfdr_plot is not None:
            sfdr_plot.update_figure(
                plot_sfdr_waterfall(
                    state.result,
                    spec=state.spec,
                    baseline_result=state.diff_result.result_a,
                    spur_result=state.spur_result,
                )
            )
        if agc_plot is not None and state.agc_tracking is not None:
            agc_plot.update_figure(plot_agc_sweep(state.agc_tracking, state.agc_frozen))
        if spur_plot is not None and state.spur_result is not None:
            spur_plot.update_figure(plot_spur_map(state.spur_result))
        if spur_table_el is not None and state.spur_result is not None:
            spur_table_el.rows = [
                {
                    "source": sp.source_id,
                    "cat": sp.category,
                    "order": f"{sp.m_order}x{sp.n_order}",
                    "rf_mhz": f"{sp.rf_freq_hz / 1e6:.2f}",
                    "if_mhz": f"{sp.spur_folded_hz / 1e6:.2f}",
                    "rej_dbc": f"{sp.rejection_dbc:.1f}",
                    "fixed": "YES" if sp.is_fixed_spur else "NO",
                }
                for sp in state.spur_result.in_band_spurs[:40]
            ]
            spur_table_el.update()
        if lpi_plot is not None and state.lpi_result is not None:
            lpi_plot.update_figure(plot_lpi_spectrum(state.lpi_result))
        if ab_ladder_plot is not None:
            ab_ladder_plot.update_figure(
                plot_level_ladder(
                    state.chain,
                    state.result,
                    freq_idx=state.freq_idx,
                    max_blocker_dbm=state.max_blocker_dbm,
                    diff_result=state.diff_result,
                )
            )
        if bottleneck_plot is not None:
            bottleneck_plot.update_figure(plot_bottleneck_breakdown(state.table_data))
        if ab_table_el is not None:
            ab_table_el.rows = [
                {
                    "stage_id": sd.stage_id,
                    "kind": sd.kind,
                    "status": "+".join(sd.flags).upper(),
                    "ga_delta": f"{sd.g_a_db_delta:+.2f}" if sd.g_a_db_delta is not None else "-",
                    "cum_nf_delta": f"{sd.cum_nf_db_delta:+.2f}" if sd.cum_nf_db_delta is not None else "-",
                    "cum_iip3_delta": f"{sd.cum_iip3_dbm_delta:+.2f}" if sd.cum_iip3_dbm_delta is not None else "-",
                    "p1db_delta": f"{sd.p1db_margin_db_delta:+.2f}" if sd.p1db_margin_db_delta is not None else "-",
                    "changes": ", ".join(f"{k}: {v[0]}->{v[1]}" for k, v in sd.changed_params.items()) or "-",
                }
                for sd in state.diff_result.stage_diffs
            ]
            ab_table_el.update()

    def _select_stage(stage_id: str) -> None:
        state.selected_stage_id = stage_id
        drawer.value = True
        stage_strip.refresh()
        drawer_content.refresh()

    def _apply_stage_replace(new_stage: RFNode) -> None:
        state.chain = replace_stage(state.chain, new_stage.id, new_stage)
        refresh_all()

    def _update_stage_field(stage: RFNode, field_name: str, raw_val: Any) -> None:
        if raw_val is None:
            return
        try:
            updated = stage.model_copy(update={field_name: float(raw_val)})
            state.chain = replace_stage(state.chain, stage.id, updated)
            refresh_all()
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _do_bypass(stage_id: str, bypassed: bool) -> None:
        state.chain = bypass_stage(state.chain, stage_id, bypassed=bypassed)
        refresh_all()

    def _move_stage(stage_id: str, delta: int) -> None:
        stages = list(state.chain.stages)
        idx = next((i for i, s in enumerate(stages) if s.id == stage_id), None)
        if idx is None:
            return
        new_idx = idx + delta
        if not (0 <= new_idx < len(stages)):
            return
        stages[idx], stages[new_idx] = stages[new_idx], stages[idx]
        state.chain = state.chain.model_copy(update={"stages": stages})
        refresh_all()

    def _insert_pad_before(stage_id: str) -> None:
        existing = {s.id for s in state.chain.stages}
        idx = 1
        while f"pad_{idx}" in existing:
            idx += 1
        pad = GenericDSA(f"pad_{idx}", attenuation_db=3.0, min_loss_db=0.0, step_db=0.5)
        state.chain = insert_stage(state.chain, stage_id, pad)
        refresh_all()

    def _delete_stage(stage_id: str) -> None:
        new_stages = [s for s in state.chain.stages if s.id != stage_id]
        state.chain = state.chain.model_copy(update={"stages": new_stages})
        if state.selected_stage_id == stage_id:
            state.selected_stage_id = None
            drawer.value = False
        refresh_all()

    def _switch_preset(name: str) -> None:
        ch, sp, freqs = state.presets[name]
        state.preset_name = name
        state.chain = ch
        state.spec = sp
        state.freqs_hz = freqs
        state.freq_idx = freqs.size // 2
        state.selected_stage_id = None
        first_dsa = next((s.id for s in ch.stages if isinstance(s, DSA)), None)
        if first_dsa:
            state.level_target_stage_id = first_dsa
        first_lna = next((s.id for s in ch.stages if isinstance(s, LNA)), None)
        if first_lna:
            state.sweep_stage_id = first_lna
        refresh_all()

    def _synthesize_multiband() -> None:
        try:
            tunable = [s.id for s in state.chain.stages if isinstance(s, (DSA, LNA)) and not s.bypassed][:3]
            if not tunable:
                ui.notify("No tunable DSA/LNA stages found.", type="warning")
                return
            bands = list(state.budget.bands.values()) if state.budget else []
            band_specs = [
                BandSpec(
                    band_id=b.band_id,
                    f_low_hz=float(b.freqs_hz[0]),
                    f_high_hz=float(b.freqs_hz[-1]),
                    max_blocker_dbm=b.max_blocker_dbm,
                    n_points=5,
                )
                for b in bands[:2]
            ]
            synth = synthesize_gain_distribution(state.chain, tunable, band_specs)
            state.chain = synth.synthesized_chain
            refresh_all()
            ui.notify(f"Synthesized multi-band gain: {synth.parameter_values}", type="positive")
        except Exception as exc:
            ui.notify(f"Synthesis error: {exc}", type="negative")

    def _apply_suggested(arch_kind: str) -> None:
        for sug in suggest_architectures(state.spec, antenna=state.chain.antenna, adc=state.chain.adc):
            if sug.architecture_kind == arch_kind:
                state.chain = sug.chain
                refresh_all()
                ui.notify(f"Loaded suggested {sug.title}", type="info")
                return

    def _auto_level() -> None:
        try:
            lvl = level_chain_gain(
                state.chain,
                state.level_target_stage_id,
                state.freqs_hz,
                target_adc_loading_db=state.target_adc_loading_db,
                max_blocker_dbm=state.max_blocker_dbm,
                temp_c=state.temp_c,
                linearity_mode=state.linearity_mode,
            )
            state.chain = lvl.leveled_chain
            refresh_all()
            ui.notify(
                f"Leveled {lvl.stage_id}.{lvl.parameter_name}: {lvl.old_value:.2f} -> {lvl.new_value:.2f} "
                f"(min ADC load {lvl.min_achieved_loading_db:+.2f} dB)",
                type="positive" if lvl.converged else "warning",
            )
        except Exception as exc:
            ui.notify(f"Leveler error: {exc}", type="negative")

    async def _copy_to_clipboard(text: str) -> None:
        await ui.clipboard.write(text)
        ui.notify("Copied Python .model_copy override to clipboard!", type="positive")

    def _run_sweep() -> None:
        if sweep_plot is None:
            return
        try:
            vals = np.linspace(float(state.sweep_min), float(state.sweep_max), int(state.sweep_steps))
            if state.sweep_2d_enabled:
                vals2 = np.linspace(float(state.sweep_min_2), float(state.sweep_max_2), int(state.sweep_steps_2))
                sw2 = sweep_2d(
                    state.chain,
                    (state.sweep_stage_id, state.sweep_field),
                    vals,
                    (state.sweep_stage_id_2, state.sweep_field_2),
                    vals2,
                    state.freqs_hz,
                    max_blocker_dbm=state.max_blocker_dbm,
                    linearity_mode=state.linearity_mode,
                    temp_c=state.temp_c,
                    spec=state.spec,
                    budget=state.budget,
                )
                state.sweep_result = sw2
                sweep_plot.update_figure(plot_sweep_2d(sw2, ref_freq_idx=state.freq_idx))
            else:
                sw = sweep(
                    state.chain,
                    (state.sweep_stage_id, state.sweep_field),
                    vals,
                    state.freqs_hz,
                    max_blocker_dbm=state.max_blocker_dbm,
                    linearity_mode=state.linearity_mode,
                    temp_c=state.temp_c,
                    spec=state.spec,
                    budget=state.budget,
                )
                state.sweep_result = sw
                assert isinstance(sw, Sweep1DResult)
                sweep_plot.update_figure(plot_sweep_1d(sw, ref_freq_idx=state.freq_idx))
        except Exception as exc:
            ui.notify(f"Sweep error: {exc}", type="negative")

    # -----------------------------------------------------------------------
    # Header Toolbar
    # -----------------------------------------------------------------------
    with ui.header().classes("bg-slate-900 text-white px-4 py-2 items-center justify-between"):
        with ui.row().classes("items-center gap-3"):
            ui.label("corede").classes("text-xl font-bold tracking-tight")
            ui.select(
                options=list(presets.keys()),
                value=state.preset_name,
                label="Preset",
                on_change=lambda e: _switch_preset(e.value),
            ).props("dark outlined dense").classes("w-72")
            ui.select(
                options={i: f"{f / 1e6:.1f} MHz" for i, f in enumerate(state.freqs_hz)},
                value=state.freq_idx,
                label="Freq",
                on_change=lambda e: (setattr(state, "freq_idx", int(e.value)), refresh_all()),
            ).props("dark outlined dense").classes("w-32")
            ui.select(
                options={-40.0: "-40°C", 25.0: "+25°C", 85.0: "+85°C"},
                value=state.temp_c,
                label="Temp",
                on_change=lambda e: (setattr(state, "temp_c", float(e.value)), refresh_all()),
            ).props("dark outlined dense").classes("w-28")
            ui.number(
                label="Blocker (dBm)",
                value=state.max_blocker_dbm,
                min=-90.0,
                max=20.0,
                step=2.0,
                on_change=lambda e: (
                    setattr(state, "max_blocker_dbm", float(e.value)) if e.value is not None else None,
                    refresh_all(),
                ),
            ).props("dark outlined dense").classes("w-32")
            ui.select(
                options={"coherent": "Coherent IIP3", "incoherent": "Incoherent IIP3"},
                value=state.linearity_mode,
                label="Linearity",
                on_change=lambda e: (setattr(state, "linearity_mode", e.value), refresh_all()),
            ).props("dark outlined dense").classes("w-36")

        with ui.row().classes("items-center gap-2"):
            ui.button("Auto-Level", icon="tune", on_click=_auto_level).props("unelevated color=teal dense")
            ui.button(
                "Set Baseline A",
                icon="flag",
                on_click=lambda: (
                    setattr(state, "baseline_chain", state.chain.model_copy(deep=True)),
                    refresh_all(),
                    ui.notify("Baseline A updated to current chain.", type="info"),
                ),
            ).props("outline color=white dense")
            ui.button(
                "Copy Python Override",
                icon="content_copy",
                on_click=lambda: _copy_to_clipboard(generate_override_snippet(state.baseline_chain, state.chain)),
            ).props("unelevated color=primary dense")
            ui.button(
                "Export JSON",
                icon="download",
                on_click=lambda: ui.download(
                    export_chain_sidecar_json(state.chain, diff=state.diff_result).encode("utf-8"),
                    filename="chain_sidecar.json",
                ),
            ).props("outline color=white dense")

    # -----------------------------------------------------------------------
    # Main Workspace
    # -----------------------------------------------------------------------
    with ui.column().classes("w-full max-w-[1600px] mx-auto p-3 gap-3"):
        kpi_strip()
        stage_strip()

        with ui.tabs().classes("w-full bg-white rounded shadow-sm") as tabs:
            tab_ladder = ui.tab("Level Ladder & Table", icon="stacked_line_chart")
            tab_budget = ui.tab("Budget & Synthesis", icon="analytics")
            tab_ab = ui.tab("A/B Comparison", icon="compare_arrows")
            tab_sweep = ui.tab("1D/2D Trade Sweep", icon="tune")
            tab_agc = ui.tab("AGC & Compression", icon="compress")
            tab_spurs = ui.tab("Spurs & Freq Plan", icon="blur_on")
            tab_lpi = ui.tab("LPI / EMSEC", icon="visibility_off")
            tab_svg = ui.tab("SVG & Code Export", icon="schema")

        assert state.result is not None and state.table_data is not None and state.diff_result is not None

        with ui.tab_panels(tabs, value=tab_ladder).classes("w-full bg-white rounded shadow-sm p-3"):
            with ui.tab_panel(tab_ladder):
                ladder_plot = ui.plotly(
                    plot_level_ladder(
                        state.chain,
                        state.result,
                        freq_idx=state.freq_idx,
                        max_blocker_dbm=state.max_blocker_dbm,
                        diff_result=state.diff_result,
                    )
                ).classes("w-full")
                ui.label("Stage-by-Stage Power & Closed-Sum Bottleneck Table").classes(
                    "text-sm font-bold text-slate-800 mt-2"
                )
                stage_table_el = (
                    ui.table(
                        columns=state.table_data.columns,
                        rows=state.table_data.to_dict_rows(),
                        row_key="stage_id",
                    )
                    .props("flat bordered dense")
                    .classes("w-full")
                )
                with ui.expansion("Solver AuditWarnings", icon="warning").classes("w-full mt-2"):
                    warnings_panel()

            with ui.tab_panel(tab_budget):
                with ui.row().classes("items-center gap-2 mb-3 flex-wrap"):
                    ui.button("Synthesize Multi-Band Gain", icon="auto_fix_high", on_click=_synthesize_multiband).props(
                        "unelevated color=teal dense"
                    )
                    ui.button("Suggest Direct-RF", on_click=lambda: _apply_suggested("direct_rf")).props("outline dense")
                    ui.button("Suggest Single-Superhet", on_click=lambda: _apply_suggested("single_superhet")).props("outline dense")
                    ui.button("Suggest Dual-Superhet", on_click=lambda: _apply_suggested("dual_superhet")).props("outline dense")
                budget_summary_panel()
                assert state.budget is not None
                freq_plot = ui.plotly(
                    plot_frequency_response(
                        state.result,
                        budget_band=state.budget.bands["active"],
                        baseline_result=state.diff_result.result_a,
                    )
                ).classes("w-full mt-3")
                sfdr_plot = ui.plotly(
                    plot_sfdr_waterfall(
                        state.result,
                        spec=state.spec,
                        baseline_result=state.diff_result.result_a,
                        spur_result=state.spur_result,
                    )
                ).classes("w-full mt-3")

            with ui.tab_panel(tab_ab):
                with ui.row().classes("items-center gap-3 mb-2"):
                    ui.select(
                        options=list(presets.keys()),
                        value="Direct-RF Shelter LNA (L/S-Band)",
                        label="Load Baseline A Preset",
                        on_change=lambda e: (
                            setattr(state, "baseline_chain", state.presets[e.value][0]),
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-80")
                ab_ladder_plot = ui.plotly(
                    plot_level_ladder(
                        state.chain,
                        state.result,
                        freq_idx=state.freq_idx,
                        max_blocker_dbm=state.max_blocker_dbm,
                        diff_result=state.diff_result,
                    )
                ).classes("w-full")
                bottleneck_plot = ui.plotly(plot_bottleneck_breakdown(state.table_data)).classes("w-full mt-2")
                ab_cols = [
                    {"name": "stage_id", "label": "Node ID", "field": "stage_id", "align": "left"},
                    {"name": "kind", "label": "Kind", "field": "kind", "align": "left"},
                    {"name": "status", "label": "Status", "field": "status", "align": "center"},
                    {"name": "ga_delta", "label": "Δ G_A (dB)", "field": "ga_delta", "align": "right"},
                    {"name": "cum_nf_delta", "label": "Δ Cum NF", "field": "cum_nf_delta", "align": "right"},
                    {"name": "cum_iip3_delta", "label": "Δ Cum IIP3", "field": "cum_iip3_delta", "align": "right"},
                    {"name": "p1db_delta", "label": "Δ P1dB Mgn", "field": "p1db_delta", "align": "right"},
                    {"name": "changes", "label": "Param Diffs", "field": "changes", "align": "left"},
                ]
                ab_rows = [
                    {
                        "stage_id": sd.stage_id,
                        "kind": sd.kind,
                        "status": "+".join(sd.flags).upper(),
                        "ga_delta": f"{sd.g_a_db_delta:+.2f}" if sd.g_a_db_delta is not None else "-",
                        "cum_nf_delta": f"{sd.cum_nf_db_delta:+.2f}" if sd.cum_nf_db_delta is not None else "-",
                        "cum_iip3_delta": f"{sd.cum_iip3_dbm_delta:+.2f}" if sd.cum_iip3_dbm_delta is not None else "-",
                        "p1db_delta": f"{sd.p1db_margin_db_delta:+.2f}" if sd.p1db_margin_db_delta is not None else "-",
                        "changes": ", ".join(f"{k}: {v[0]}->{v[1]}" for k, v in sd.changed_params.items()) or "-",
                    }
                    for sd in state.diff_result.stage_diffs
                ]
                ab_table_el = ui.table(columns=ab_cols, rows=ab_rows, row_key="stage_id").props(
                    "flat bordered dense"
                ).classes("w-full mt-2")

            with ui.tab_panel(tab_sweep):
                with ui.row().classes("items-end gap-2 mb-3 flex-wrap"):
                    ui.select(
                        options=[s.id for s in state.chain.stages],
                        value=state.sweep_stage_id,
                        label="Stage ID",
                        on_change=lambda e: setattr(state, "sweep_stage_id", e.value),
                    ).props("outlined dense").classes("w-40")
                    ui.select(
                        options=["gain_db", "gain_delta_db", "attenuation_db", "nf_db", "iip3_dbm", "insertion_loss_db"],
                        value=state.sweep_field,
                        label="Parameter",
                        on_change=lambda e: setattr(state, "sweep_field", e.value),
                    ).props("outlined dense").classes("w-44")
                    ui.number(
                        label="Min",
                        value=state.sweep_min,
                        on_change=lambda e: setattr(state, "sweep_min", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-28")
                    ui.number(
                        label="Max",
                        value=state.sweep_max,
                        on_change=lambda e: setattr(state, "sweep_max", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-28")
                    ui.number(
                        label="Points",
                        value=state.sweep_steps,
                        min=2,
                        max=101,
                        step=1,
                        on_change=lambda e: setattr(state, "sweep_steps", int(e.value or 11)),
                    ).props("outlined dense").classes("w-24")
                    ui.switch(
                        "2D Pareto Mode",
                        value=state.sweep_2d_enabled,
                        on_change=lambda e: setattr(state, "sweep_2d_enabled", bool(e.value)),
                    )
                    ui.button("Run Sweep", icon="play_arrow", on_click=_run_sweep).props(
                        "unelevated color=primary"
                    )

                with ui.row().classes("items-end gap-2 mb-2 flex-wrap"):
                    ui.select(
                        options=[s.id for s in state.chain.stages],
                        value=state.sweep_stage_id_2,
                        label="Y Stage ID (2D)",
                        on_change=lambda e: setattr(state, "sweep_stage_id_2", e.value),
                    ).props("outlined dense").classes("w-40")
                    ui.select(
                        options=["attenuation_db", "gain_db", "gain_delta_db", "nf_db", "iip3_dbm"],
                        value=state.sweep_field_2,
                        label="Y Parameter",
                        on_change=lambda e: setattr(state, "sweep_field_2", e.value),
                    ).props("outlined dense").classes("w-44")
                    ui.number(
                        label="Y Min",
                        value=state.sweep_min_2,
                        on_change=lambda e: setattr(state, "sweep_min_2", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-28")
                    ui.number(
                        label="Y Max",
                        value=state.sweep_max_2,
                        on_change=lambda e: setattr(state, "sweep_max_2", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-28")
                    ui.number(
                        label="Y Pts",
                        value=state.sweep_steps_2,
                        min=2,
                        max=31,
                        step=1,
                        on_change=lambda e: setattr(state, "sweep_steps_2", int(e.value or 7)),
                    ).props("outlined dense").classes("w-24")

                init_sw = sweep(
                    state.chain,
                    (state.sweep_stage_id, state.sweep_field),
                    np.linspace(state.sweep_min, state.sweep_max, state.sweep_steps),
                    state.freqs_hz,
                    max_blocker_dbm=state.max_blocker_dbm,
                    linearity_mode=state.linearity_mode,
                    temp_c=state.temp_c,
                    spec=state.spec,
                    budget=state.budget,
                )
                assert isinstance(init_sw, Sweep1DResult)
                sweep_plot = ui.plotly(plot_sweep_1d(init_sw, ref_freq_idx=state.freq_idx)).classes("w-full")

            with ui.tab_panel(tab_agc):
                assert state.agc_tracking is not None
                agc_plot = ui.plotly(plot_agc_sweep(state.agc_tracking, state.agc_frozen)).classes("w-full")

            with ui.tab_panel(tab_spurs):
                assert state.spur_result is not None
                spur_plot = ui.plotly(plot_spur_map(state.spur_result)).classes("w-full")
                spur_cols = [
                    {"name": "source", "label": "Source", "field": "source", "align": "left"},
                    {"name": "cat", "label": "Category", "field": "cat", "align": "left"},
                    {"name": "order", "label": "Order", "field": "order", "align": "center"},
                    {"name": "rf_mhz", "label": "RF (MHz)", "field": "rf_mhz", "align": "right"},
                    {"name": "if_mhz", "label": "Folded IF (MHz)", "field": "if_mhz", "align": "right"},
                    {"name": "rej_dbc", "label": "Rej (dBc)", "field": "rej_dbc", "align": "right"},
                    {"name": "fixed", "label": "Fixed", "field": "fixed", "align": "center"},
                ]
                spur_rows = [
                    {
                        "source": sp.source_id,
                        "cat": sp.category,
                        "order": f"{sp.m_order}x{sp.n_order}",
                        "rf_mhz": f"{sp.rf_freq_hz / 1e6:.2f}",
                        "if_mhz": f"{sp.spur_folded_hz / 1e6:.2f}",
                        "rej_dbc": f"{sp.rejection_dbc:.1f}",
                        "fixed": "YES" if sp.is_fixed_spur else "NO",
                    }
                    for sp in state.spur_result.in_band_spurs[:40]
                ]
                spur_table_el = ui.table(columns=spur_cols, rows=spur_rows).props("flat bordered dense").classes("w-full mt-2")

            with ui.tab_panel(tab_lpi):
                assert state.lpi_result is not None
                lpi_plot = ui.plotly(plot_lpi_spectrum(state.lpi_result)).classes("w-full")

            with ui.tab_panel(tab_svg):
                svg_export_panel()


def main(*, host: str = "127.0.0.1", port: int = 8080, show: bool = False) -> None:
    """Launch the NiceGUI RF-as-Code workbench server."""
    ui.run(host=host, port=port, title="corede RF Workbench", show=show, reload=False)


if __name__ == "__main__":
    main(show=True)
