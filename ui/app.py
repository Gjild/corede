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
from pathlib import Path
from typing import Any, Literal

import numpy as np
from nicegui import ui

from designs.presets.cosite_coherence import (
    elint_dual_superhet_array,
    get_cosite_profiles,
    sub6_df_channel_array,
)
from designs.presets.elint_dual_superhet import elint_default_bands, get_elint_presets
from designs.presets.sub6_baseline import get_presets, sub6_default_bands
from engine import (
    DSA,
    LNA,
    LO,
    AGCState,
    AGCSweepResult,
    AOASNRSweepResult,
    AuditWarning,
    BandSpec,
    BlockerProfile,
    CalTree,
    CascadeResult,
    Chain,
    ChainDiffResult,
    ChannelArray,
    CoherenceResult,
    ComplianceResult,
    ComplianceStatus,
    ConservatismConfig,
    CoSiteResult,
    EVBDiffResult,
    GainSynthesisResult,
    GenericCoupler,
    GenericDSA,
    GenericLO,
    LPIAuditResult,
    Mixer,
    MonteCarloResult,
    PLLLoopBWSweepResult,
    RequirementSpec,
    RFNode,
    ScanBudgetResult,
    SpurPlanResult,
    SupplyRailRollup,
    Sweep1DResult,
    Sweep2DResult,
    SystemBudget,
    TDOABudgetResult,
    TornadoResult,
    analyze_spurs,
    apply_evb_overlays,
    build_evaluation_identity,
    bypass_stage,
    compute_budget,
    compute_supply_rail_rollup,
    diff_before_after_evb,
    diff_chains,
    evaluate_agc_sweep,
    evaluate_cascade,
    evaluate_coherence,
    evaluate_compliance,
    evaluate_cosite,
    evaluate_lpi_audit,
    evaluate_scan_budget,
    evaluate_tdoa_budget,
    export_chain_sidecar_json,
    export_tuning_snapshot_yaml,
    generate_override_snippet,
    insert_stage,
    level_chain_gain,
    replace_stage,
    resolve_eval_temp_corners,
    run_monte_carlo,
    run_oat_tornado,
    suggest_architectures,
    sweep,
    sweep_2d,
    sweep_aoa_vs_snr,
    sweep_pll_loop_bw,
    synthesize_gain_distribution,
)
from render import (
    StageTableData,
    build_stage_table,
    format_supply_rail_table_html,
    generate_pdr_cdr_report,
    plot_agc_sweep,
    plot_aoa_tdoa_breakdown,
    plot_bottleneck_breakdown,
    plot_cosite_desense_breakdown,
    plot_frequency_response,
    plot_level_ladder,
    plot_lpi_spectrum,
    plot_monte_carlo_distributions,
    plot_pll_phase_noise_mask,
    plot_sfdr_waterfall,
    plot_spur_map,
    plot_sweep_1d,
    plot_sweep_2d,
    plot_tornado_risk,
    render_chain_svg,
    render_multichannel_system_svg,
    render_system_svg,
    resolve_report_spec_limits,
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
    linearity_mode: Literal["coherent", "incoherent"] = "incoherent"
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
    # Phase 3 Co-Site EW & Coherence / DF & TDOA state & caches
    cosite_profiles: dict[str, BlockerProfile] = field(default_factory=get_cosite_profiles)
    cosite_profile_name: str = "Tactical Multi-Band Co-Site EW (Unmitigated)"
    cosite_coupling_db: float = -38.0
    cosite_notch_enabled: bool = False
    cosite_blanking_enabled: bool = False
    pll_f_loop_khz: float = 200.0
    ping_pong_lo: bool = False
    df_n_antennas: int = 5
    df_n_channels: int = 5
    df_baseline_m: float = 0.45
    df_agc_mode: Literal["ganged", "independent"] = "ganged"
    df_clock_skew_ps: float = 3.5
    df_cal_directivity_db: float = 20.0
    df_cal_ant_isolated: bool = True
    df_tdoa_sync_ns: float = 60.0
    df_signal_power_dbm: float = -100.0
    active_lo: LO | None = None
    cosite_result: CoSiteResult | None = None
    pll_trade_result: PLLLoopBWSweepResult | None = None
    channel_array: ChannelArray | None = None
    coherence_result: CoherenceResult | None = None
    aoa_snr_sweep: AOASNRSweepResult | None = None
    scan_budget: ScanBudgetResult | None = None
    tdoa_budget: TDOABudgetResult | None = None
    # Phase 4 Rev A Readiness, Conservatism, EVB Overlay, MC/Tornado, Synthesis & Compliance state
    conservatism: ConservatismConfig = field(default_factory=ConservatismConfig.nominal)
    evb_overlay_enabled: bool = False
    evb_deembed_enabled: bool = True
    evb_overlay_target_stage_id: str | None = None
    reva_target_metric: Literal["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS"] = "NF_IEEE"
    rail_rollup: SupplyRailRollup | None = None
    evb_diff: EVBDiffResult | None = None
    mc_result: MonteCarloResult | None = None
    tornado_result: TornadoResult | None = None
    compliance_result: ComplianceResult | None = None
    last_synthesis_result: GainSynthesisResult | None = None
    pending_synthesis_result: GainSynthesisResult | None = None
    mc_cache_key: str | None = None
    tornado_cache_key: str | None = None
    warnings: list[AuditWarning] = field(default_factory=list)

    def effective_temp_c(self) -> float | None:
        """Single owner for single-corner session temperature (None when multi-corner/preset corner active)."""
        return float(self.temp_c) if self.conservatism.temp_corner == "nom" else None

    def effective_temp_corners(self) -> tuple[float, ...]:
        """Single owner for resolved evaluation temperature corner(s) across cascade, MC, Tornado & report."""
        return resolve_eval_temp_corners(temp_c=self.effective_temp_c(), conservatism=self.conservatism)

    def _mc_cache_key(self) -> str:
        eff_limits = resolve_report_spec_limits(self.spec, None)
        mc_id = build_evaluation_identity(
            kind="monte_carlo",
            chain=self.chain,
            freqs_hz=self.freqs_hz,
            temp_corners=self.effective_temp_corners(),
            linearity_mode=self.conservatism.linearity_mode,
            conservatism=self.conservatism,
            p_avail_s_dbm=self.max_blocker_dbm,
            extra={
                "use_fidelity_defaults": True,
                "spec_limits": {str(k): float(v) for k, v in sorted(eff_limits.items())},
            },
        )
        return mc_id.full_fingerprint

    def _tornado_cache_key(self) -> str:
        torn_id = build_evaluation_identity(
            kind="tornado",
            chain=self.chain,
            freqs_hz=self.freqs_hz,
            temp_c=self.effective_temp_c(),
            linearity_mode=self.conservatism.linearity_mode,
            conservatism=self.conservatism,
            extra={"target_metric": self.reva_target_metric, "use_fidelity_defaults": True},
        )
        return torn_id.full_fingerprint

    def recompute(self) -> None:
        """Re-run engine cascade, ID-aligned A/B diff, stage table, budget, spurs, AGC, LPI, MC & compliance."""
        self.freq_idx = max(0, min(self.freq_idx, self.freqs_hz.size - 1))
        self.linearity_mode = self.conservatism.linearity_mode
        eff_temp_c = self.effective_temp_c()
        eff_corners = self.effective_temp_corners()

        self.diff_result = diff_chains(
            self.baseline_chain,
            self.chain,
            self.freqs_hz,
            ref_freq_idx=self.freq_idx,
            max_blocker_dbm=self.max_blocker_dbm,
            linearity_mode=self.conservatism.linearity_mode,
            temp_c=eff_temp_c,
            conservatism=self.conservatism,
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
            temp_c=eff_temp_c,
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
            self.chain, f_ref, p_grid, agc_states, agc_dynamics="tracking", temp_c=eff_temp_c
        )
        self.agc_frozen = evaluate_agc_sweep(
            self.chain, f_ref, p_grid, agc_states, agc_dynamics="dwell_frozen", temp_c=eff_temp_c
        )
        self.lpi_result = evaluate_lpi_audit(
            self.chain,
            agc_states=agc_states,
            pcb_isolation_floor_db=self.spec.lpi_pcb_isolation_floor_db,
            max_lpi_dbm=self.spec.max_lpi_dbm,
            temp_c=eff_temp_c,
            conservatism=self.conservatism,
        )

        # Phase 3 Co-Site EW & Coherence computations (delegated strictly to engine/)
        lo_curr = self._build_active_lo()
        self.active_lo = lo_curr
        chain_with_lo = self._attach_lo_to_chain(self.chain, lo_curr)

        base_prof = self.cosite_profiles[self.cosite_profile_name]
        prof = base_prof.model_copy(
            update={
                "cosite_coupling_db": float(self.cosite_coupling_db),
                "notch_state": base_prof.notch_state.model_copy(update={"enabled": bool(self.cosite_notch_enabled)}),
                "blanking_state": base_prof.blanking_state.model_copy(
                    update={"enabled": bool(self.cosite_blanking_enabled)}
                ),
            }
        )
        self.cosite_result = evaluate_cosite(
            chain_with_lo,
            prof,
            self.freqs_hz,
            temp_c=eff_temp_c,
            conservatism=self.conservatism,
        )
        self.pll_trade_result = sweep_pll_loop_bw(
            chain_with_lo,
            prof,
            self.freqs_hz,
            np.geomspace(20e3, 1.5e6, 9),
            lo_template=lo_curr,
            target_scan_rate_thz_s=1.0,
            ping_pong_lo=self.ping_pong_lo,
        )

        arr_tpl = elint_dual_superhet_array() if self.spec.is_pulsed_elint else sub6_df_channel_array()
        cal_tpl = arr_tpl.cal_tree or CalTree(id="cal_ui", coupler=GenericCoupler("cal_cpl_ui"))
        cal_upd = cal_tpl.model_copy(
            update={
                "coupler": cal_tpl.coupler.model_copy(update={"directivity_db": float(self.df_cal_directivity_db)}),
                "antenna_isolated_during_cal": bool(self.df_cal_ant_isolated),
            }
        )
        lo1_tree_upd = (
            arr_tpl.lo1_tree.model_copy(update={"source": lo_curr}) if arr_tpl.lo1_tree is not None else None
        )
        n_ant = max(2, int(self.df_n_antennas))
        n_ch = max(1, min(int(self.df_n_channels), n_ant))
        self.channel_array = arr_tpl.model_copy(
            update={
                "base_chain": chain_with_lo,
                "n_antennas": n_ant,
                "n_channels": n_ch,
                "baseline_m": float(self.df_baseline_m),
                "agc_mode": self.df_agc_mode,
                "per_channel_rf_delay_s": None,
                "per_channel_if1_delay_s": None,
                "per_channel_if2_delay_s": None,
                "per_channel_clock_skew_ps": [0.0 if i == 0 else float(self.df_clock_skew_ps) for i in range(n_ch)],
                "per_channel_dsa_step_delta_db": None,
                "lo1_tree": lo1_tree_upd,
                "lo2_tree": None if lo1_tree_upd is None else arr_tpl.lo2_tree,
                "cal_tree": cal_upd,
                "tdoa_clock_sync_ns": float(self.df_tdoa_sync_ns),
            }
        )
        self.coherence_result = evaluate_coherence(
            self.channel_array,
            self.freqs_hz,
            signal_power_dbm=float(self.df_signal_power_dbm),
            blocker_power_dbm=float(self.max_blocker_dbm),
            temp_c=float(eff_temp_c) if eff_temp_c is not None else float(self.temp_c),
        )
        self.aoa_snr_sweep = sweep_aoa_vs_snr(
            self.channel_array,
            float(self.freqs_hz[self.freq_idx]),
            temp_c=float(eff_temp_c) if eff_temp_c is not None else float(self.temp_c),
        )
        self.scan_budget = evaluate_scan_budget(chain_with_lo, lo_source=lo_curr, target_scan_rate_thz_s=1.0)
        self.tdoa_budget = evaluate_tdoa_budget(
            self.channel_array,
            self.freqs_hz,
            signal_power_dbm=float(self.df_signal_power_dbm),
        )
        # Phase 4 supply-rail rollup, synthetic demo EVB diff, OAT/MC & unified compliance
        self.rail_rollup = compute_supply_rail_rollup(self.chain)
        evb_yaml = Path("parts/evb/lna_wb_2_18g_evb.yaml")
        thru_s2p = Path("parts/evb/evb_2x_thru.s2p")
        if self.evb_overlay_enabled and evb_yaml.exists():
            first_lna = next((s.id for s in self.chain.stages if isinstance(s, LNA) and not s.bypassed), None)
            self.evb_overlay_target_stage_id = first_lna
            if first_lna is not None:
                thru_map = {first_lna: thru_s2p} if (self.evb_deembed_enabled and thru_s2p.exists()) else None
                ov_chain = apply_evb_overlays(self.chain, {first_lna: evb_yaml}, deembed_thru_map=thru_map)
                self.evb_diff = diff_before_after_evb(
                    self.chain,
                    ov_chain,
                    self.freqs_hz,
                    before_label="Active Chain (Unmodified)",
                    after_label=f"Synthetic Demo EVB Overlay on '{first_lna}'",
                    conservatism=self.conservatism,
                    temp_c=eff_temp_c,
                    max_blocker_dbm=self.max_blocker_dbm,
                )
            else:
                self.evb_diff = None
        else:
            self.evb_overlay_target_stage_id = None
            self.evb_diff = None

        tornado_key = self._tornado_cache_key()
        if self.tornado_result is None or self.tornado_cache_key != tornado_key:
            self.tornado_result = run_oat_tornado(
                self.chain,
                self.freqs_hz,
                target_metric=self.reva_target_metric,
                conservatism=self.conservatism,
                temp_c=eff_temp_c,
            )
            self.tornado_cache_key = tornado_key

        eff_limits = resolve_report_spec_limits(self.spec, None)
        mc_key = self._mc_cache_key()
        if self.mc_result is None or self.mc_cache_key != mc_key:
            self.mc_result = run_monte_carlo(
                self.chain,
                self.freqs_hz,
                n_trials=200,
                conservatism=self.conservatism,
                temp_corners=eff_corners,
                spec_limits=eff_limits or None,
                use_fidelity_defaults=True,
                include_samples=True,
                max_blocker_dbm=self.max_blocker_dbm,
            )
            self.mc_cache_key = mc_key

        self.compliance_result = evaluate_compliance(
            self.chain,
            self.freqs_hz,
            spec=self.spec,
            cascade_result=self.result,
            mc_result=self.mc_result,
            rail_rollup=self.rail_rollup,
            spur_result=self.spur_result,
            lpi_result=self.lpi_result,
            conservatism=self.conservatism,
            temp_c=eff_temp_c,
            max_blocker_dbm=self.max_blocker_dbm,
        )
        self.warnings = [*self.result.warnings, *self.compliance_result.warnings]

    def _build_active_lo(self) -> LO:
        f_lo = next(
            (m.lo_freq_hz for m in self.chain.stages if isinstance(m, Mixer) and not m.bypassed),
            float(self.chain.adc.fs_hz) if self.chain.adc is not None else 3.0e9,
        )
        return GenericLO(
            "ui_lo_synth",
            freq_hz=float(f_lo),
            power_dbm=13.0,
            f_loop_hz=float(self.pll_f_loop_khz) * 1e3,
            ping_pong_lo=bool(self.ping_pong_lo),
        )

    def _attach_lo_to_chain(self, ch: Chain, lo: LO) -> Chain:
        mix_done = False
        new_stages = []
        for st in ch.stages:
            if isinstance(st, Mixer) and not st.bypassed and not mix_done:
                new_stages.append(st.model_copy(update={"lo_source": lo}))
                mix_done = True
            else:
                new_stages.append(st)
        adc_upd = (
            ch.adc.model_copy(
                update={
                    "clock_lo": lo,
                    "clock_skew_ps": float(self.df_clock_skew_ps),
                }
            )
            if ch.adc is not None
            else None
        )
        return ch.model_copy(update={"stages": new_stages, "adc": adc_upd})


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
    cosite_plot: ui.plotly | None = None
    pll_plot: ui.plotly | None = None
    coherence_plot: ui.plotly | None = None
    tornado_plot: ui.plotly | None = None
    mc_plot: ui.plotly | None = None
    stage_table_el: ui.table | None = None
    ab_table_el: ui.table | None = None
    spur_table_el: ui.table | None = None
    cosite_stress_table_el: ui.table | None = None
    cosite_harm_table_el: ui.table | None = None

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
                        ui.label(f"DC={adc.effective_dc_power_w():.2f} W").classes("text-[11px] text-slate-600")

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
                    "max_nf": (
                        "INFEASIBLE"
                        if np.any(~np.isfinite(b.max_nf_db))
                        else f"{float(np.min(b.max_nf_db)):.2f} dB"
                    ),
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
        if state.last_synthesis_result is not None:
            sr = state.last_synthesis_result
            badge_col = "green" if sr.feasible else "red"
            with ui.card().classes("w-full mt-2 p-3 border border-slate-300 bg-slate-50"):
                with ui.row().classes("items-center justify-between w-full flex-wrap gap-2"):
                    with ui.row().classes("items-center gap-2"):
                        ui.badge("FEASIBLE" if sr.feasible else "INFEASIBLE", color=badge_col)
                        ui.label(
                            f"Optimizer terminated={sr.optimizer_converged} | "
                            f"Validation ({sr.validation_grid_mode}): {sr.validation_grid_points_per_band} | "
                            f"Corners: {sr.temp_corners_evaluated_c} C | Params: {sr.parameter_values}"
                        ).classes("text-xs text-slate-700")
                    if state.pending_synthesis_result is not None:
                        with ui.row().classes("gap-2"):
                            ui.button(
                                "Adopt Infeasible Candidate Anyway",
                                color="warning",
                                on_click=_adopt_pending_synthesis,
                            ).props("dense unelevated")
                            ui.button("Discard", on_click=_discard_pending_synthesis).props("dense outline")
                for viol in sr.constraint_violations[:6]:
                    ui.label(f"• {viol}").classes("text-xs text-red-700")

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

    @ui.refreshable
    def cosite_kpi_panel() -> None:
        if state.cosite_result is None:
            return
        cr = state.cosite_result
        rm = cr.reciprocal_mixing
        f = state.freq_idx
        cards = [
            ("Survivable", "PASS" if cr.survivable else "FAIL"),
            ("Recip NF Deg", f"{float(rm.nf_deg_recip_db[f]):+.2f} dB"),
            ("Total Desense", f"{float(rm.total_desense_db[f]):+.2f} dB"),
            ("POI Loss", f"{cr.poi_loss_frac * 100:.1f} %"),
            ("Compression", "YES" if cr.any_in_compression else "NO"),
        ]
        with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
            for lbl, val in cards:
                with ui.card().classes("px-3 py-2 border border-slate-200 min-w-[130px]"):
                    ui.label(lbl).classes("text-xs text-slate-500")
                    ui.label(val).classes("text-base font-bold text-slate-900")
        for w in cr.warnings[:6]:
            color = "red" if w.severity.value == "critical" else ("amber" if w.severity.value == "warning" else "blue")
            with ui.row().classes("items-center gap-2 py-0.5"):
                ui.badge(w.code, color=color).props("dense")
                ui.label(w.message).classes("text-xs text-slate-700")

    @ui.refreshable
    def coherence_kpi_panel() -> None:
        if state.coherence_result is None or state.scan_budget is None or state.tdoa_budget is None:
            return
        coh = state.coherence_result
        sb = state.scan_budget
        tb = state.tdoa_budget
        f = state.freq_idx
        cards = [
            ("Total AOA RMS", f"{float(coh.aoa_total_rms_deg[f]):.2f} deg"),
            ("Cal RX / Ant / Hdg", f"{float(coh.aoa_rx_calibrated_deg[f]):.2f} / {float(coh.aoa_antenna_manifold_deg[f]):.2f} / {float(coh.aoa_heading_alignment_deg[f]):.2f}°"),
            ("SNR CRLB AOA", f"{float(coh.aoa_snr_crlb_deg[f]):.2f} deg"),
            ("Cal Refl Bias", f"+/-{float(coh.cal_directivity_bias_deg[f]):.2f} deg"),
            ("Scan Rate", f"{sb.scan_rate_thz_s:.2f} THz/s"),
            ("TDOA Range Err", f"{float(tb.range_diff_error_m[f]):.1f} m"),
        ]
        with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
            for lbl, val in cards:
                with ui.card().classes("px-3 py-2 border border-slate-200 min-w-[140px]"):
                    ui.label(lbl).classes("text-xs text-slate-500")
                    ui.label(val).classes("text-base font-bold text-slate-900")
        for w in coh.warnings[:6]:
            color = "red" if w.severity.value == "critical" else ("amber" if w.severity.value == "warning" else "blue")
            with ui.row().classes("items-center gap-2 py-0.5"):
                ui.badge(w.code, color=color).props("dense")
                ui.label(w.message).classes("text-xs text-slate-700")

    @ui.refreshable
    def multich_svg_panel() -> None:
        if state.channel_array is None:
            return
        svg_mc = render_multichannel_system_svg(
            state.channel_array,
            result=state.result,
            freq_idx=state.freq_idx,
        )
        ui.label("Multi-Channel Coherence, LOTree & CalTree Topology (Pure-Python SVG):").classes(
            "text-sm font-semibold mt-2"
        )
        with ui.scroll_area().classes("w-full border border-slate-200 rounded bg-white p-2"):
            ui.html(svg_mc, sanitize=False)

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
        if cosite_plot is not None and state.cosite_result is not None:
            cosite_plot.update_figure(plot_cosite_desense_breakdown(state.cosite_result))
        if pll_plot is not None and state.active_lo is not None:
            pll_plot.update_figure(
                plot_pll_phase_noise_mask(
                    state.active_lo,
                    f_loop_sweep=[50e3, state.pll_f_loop_khz * 1e3, 500e3],
                    scan_trade=state.pll_trade_result,
                )
            )
        if coherence_plot is not None and state.coherence_result is not None:
            coherence_plot.update_figure(
                plot_aoa_tdoa_breakdown(state.coherence_result, snr_sweep=state.aoa_snr_sweep)
            )
        if cosite_stress_table_el is not None and state.cosite_result is not None:
            cosite_stress_table_el.rows = [
                {
                    "stage_id": sr.stage_id,
                    "kind": sr.stage_kind,
                    "p_cw": f"{sr.p_cw_total_dbm:+.1f}",
                    "cw_mgn": f"{sr.cw_margin_db:+.1f}" if sr.cw_margin_db is not None else "-",
                    "v_pk": f"{sr.v_peak_multi_v:.2f}",
                    "i_rms": f"{sr.i_rms_multi_a:.3f}",
                    "comp": f"{sr.compression_db:.2f}",
                    "clamped": "YES" if sr.limiter_clamped else "NO",
                }
                for sr in state.cosite_result.stage_stress
            ]
            cosite_stress_table_el.update()
        if cosite_harm_table_el is not None and state.cosite_result is not None:
            h_rows = [
                {
                    "origin": s.source_origin.upper(),
                    "source": s.stage_id or s.blocker_id,
                    "order": f"HD{s.harmonic_order}",
                    "freq_mhz": f"{s.f_folded_hz / 1e6:.2f}",
                    "ant_dbm": f"{s.level_at_ant_dbm:+.1f}",
                    "in_rtbw": "YES" if s.in_rtbw else "NO",
                }
                for s in (*state.cosite_result.tx_harmonic_spurs, *state.cosite_result.rx_harmonic_spurs)
            ]
            h_rows.extend(
                {
                    "origin": "RX_IMD",
                    "source": p.pair_id,
                    "order": f"IM{p.order}",
                    "freq_mhz": f"{p.f_folded_hz / 1e6:.2f}",
                    "ant_dbm": f"{p.p_ant_equiv_coh_dbm:+.1f}",
                    "in_rtbw": "YES" if p.in_rtbw else "NO",
                }
                for p in state.cosite_result.oob_imd_products
            )
            cosite_harm_table_el.rows = h_rows[:30]
            cosite_harm_table_el.update()
        cosite_kpi_panel.refresh()
        coherence_kpi_panel.refresh()
        multich_svg_panel.refresh()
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
        reva_summary_panel.refresh()
        if tornado_plot is not None and state.tornado_result is not None:
            tornado_plot.update_figure(plot_tornado_risk(state.tornado_result))
        if mc_plot is not None and state.mc_result is not None:
            mc_plot.update_figure(plot_monte_carlo_distributions(state.mc_result, metric=state.reva_target_metric))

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
                    n_points=max(7, int(b.freqs_hz.size)),
                )
                for b in bands
            ]
            synth = synthesize_gain_distribution(
                state.chain,
                tunable,
                band_specs,
                temp_corners=state.effective_temp_corners(),
                conservatism=state.conservatism,
            )
            state.last_synthesis_result = synth
            if synth.feasible:
                state.pending_synthesis_result = None
                state.chain = synth.synthesized_chain
                refresh_all()
                ui.notify(
                    f"Synthesized FEASIBLE multi-band gain across {len(band_specs)} band(s): {synth.parameter_values}",
                    type="positive",
                )
            else:
                state.pending_synthesis_result = synth
                budget_summary_panel.refresh()
                ui.notify(
                    f"Synthesis candidate is INFEASIBLE ({len(synth.constraint_violations)} violation(s); "
                    f"optimizer_converged={synth.optimizer_converged}). Inspect diagnostics before adopting.",
                    type="negative",
                )
        except Exception as exc:
            ui.notify(f"Synthesis error: {exc}", type="negative")

    def _adopt_pending_synthesis() -> None:
        if state.pending_synthesis_result is None:
            return
        state.chain = state.pending_synthesis_result.synthesized_chain
        state.pending_synthesis_result = None
        refresh_all()
        ui.notify("Adopted INFEASIBLE synthesis candidate into active chain.", type="warning")

    def _discard_pending_synthesis() -> None:
        state.pending_synthesis_result = None
        budget_summary_panel.refresh()
        ui.notify("Discarded infeasible synthesis candidate.", type="info")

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

    @ui.refreshable
    def reva_summary_panel() -> None:
        if state.compliance_result is not None:
            cr = state.compliance_result
            c_col = "green" if cr.overall_status == ComplianceStatus.PASS else (
                "red" if cr.overall_status in (ComplianceStatus.FAIL, ComplianceStatus.INVALID, ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH) else "amber"
            )
            with ui.row().classes("items-center gap-2 mt-1 mb-1"):
                ui.label("Unified Requirements Compliance:").classes("text-sm font-bold text-slate-800")
                ui.badge(cr.overall_status.value, color=c_col)
            comp_cols = [
                {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                {"name": "nominal", "label": "Nominal", "field": "nominal", "align": "right"},
                {"name": "margin", "label": "Margin", "field": "margin", "align": "right"},
                {"name": "yield", "label": "MC Yield", "field": "yield", "align": "right"},
                {"name": "evidence", "label": "Coverage / Evidence", "field": "evidence", "align": "left"},
                {"name": "status", "label": "Status", "field": "status", "align": "center"},
            ]
            comp_rows = [
                {
                    "metric": r.metric,
                    "limit": f"{r.operator} {r.limit:.2f} {r.unit}" if r.limit is not None else "-",
                    "nominal": f"{r.nominal_value:.2f} {r.unit}" if r.nominal_value is not None else "-",
                    "margin": f"{r.nominal_margin:+.2f} {r.margin_unit}" if r.nominal_margin is not None else "-",
                    "yield": f"{r.yield_pct:.1f}%" if r.yield_pct is not None else "-",
                    "evidence": r.evidence_status,
                    "status": r.status.value,
                }
                for r in cr.rows
            ]
            ui.table(columns=comp_cols, rows=comp_rows, row_key="metric").props("flat bordered dense").classes("w-full mb-2")

        if state.mc_result is not None:
            mc = state.mc_result
            crit = ", ".join(f"{k}{v['operator']}{v['limit']:.1f}" for k, v in mc.checked_criteria.items()) or "none"
            ub_txt = f" | 95% fail UB <= {mc.empirical_failure_upper_95_pct:.2f}%" if mc.empirical_failure_upper_95_pct is not None else ""
            ui.label(
                f"Monte Carlo Yield Provenance: [{mc.uncertainty_regime}] N={mc.n_trials} | "
                f"Corners={mc.temp_corners_c} C | Criteria=[{crit}]{ub_txt} | {mc.dependence_assumption}"
            ).classes("text-xs text-slate-700 bg-blue-50 border border-blue-200 rounded p-2 mb-2")

        if state.rail_rollup is not None:
            ui.label(
                f"Supply-Rail Power Tree (Load={state.rail_rollup.total_load_power_w:.2f} W | "
                f"Input={state.rail_rollup.total_input_power_w:.2f} W)"
            ).classes("text-sm font-bold text-slate-800 mt-2")
            ui.html(format_supply_rail_table_html(state.rail_rollup), sanitize=False).classes("w-full overflow-x-auto")
        if state.evb_diff is not None:
            ui.label(
                f"Before vs. After EVB Characterization Diff ({state.evb_diff.before_label} -> {state.evb_diff.after_label}) "
                "— Synthetic Demo Variant Only (Primary KPIs use unmodified active chain)"
            ).classes("text-sm font-bold text-slate-800 mt-3")
            evb_cols = [
                {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                {"name": "before", "label": "Before", "field": "before", "align": "right"},
                {"name": "after", "label": "After", "field": "after", "align": "right"},
                {"name": "delta", "label": "Delta", "field": "delta", "align": "right"},
            ]
            evb_rows = [
                {
                    "metric": f"{r.metric} ({r.unit})",
                    "before": f"{r.before_value:.2f}",
                    "after": f"{r.after_value:.2f}",
                    "delta": f"{r.delta:+.2f}",
                }
                for r in state.evb_diff.metric_deltas.values()
            ]
            ui.table(columns=evb_cols, rows=evb_rows, row_key="metric").props("flat bordered dense").classes("w-full")

    def _set_conservatism_preset(preset_name: str) -> None:
        state.conservatism = ConservatismConfig.from_preset(preset_name)  # type: ignore[arg-type]
        state.linearity_mode = state.conservatism.linearity_mode
        refresh_all()

    def _run_mc_1000() -> None:
        eff_limits = resolve_report_spec_limits(state.spec, None)
        state.mc_result = run_monte_carlo(
            state.chain,
            state.freqs_hz,
            n_trials=1000,
            conservatism=state.conservatism,
            temp_corners=state.effective_temp_corners(),
            spec_limits=eff_limits or None,
            use_fidelity_defaults=True,
            include_samples=True,
            max_blocker_dbm=state.max_blocker_dbm,
        )
        state.mc_cache_key = state._mc_cache_key()
        state.compliance_result = evaluate_compliance(
            state.chain,
            state.freqs_hz,
            spec=state.spec,
            cascade_result=state.result,
            mc_result=state.mc_result,
            rail_rollup=state.rail_rollup,
            spur_result=state.spur_result,
            lpi_result=state.lpi_result,
            conservatism=state.conservatism,
            temp_c=state.effective_temp_c(),
            max_blocker_dbm=state.max_blocker_dbm,
        )
        reva_summary_panel.refresh()
        if mc_plot is not None and state.mc_result is not None:
            mc_plot.update_figure(plot_monte_carlo_distributions(state.mc_result, metric=state.reva_target_metric))
        ui.notify("Completed 1000-trial vectorized Monte Carlo.", type="positive")

    def _run_oat_tornado() -> None:
        state.tornado_result = run_oat_tornado(
            state.chain,
            state.freqs_hz,
            target_metric=state.reva_target_metric,
            conservatism=state.conservatism,
            temp_c=state.effective_temp_c(),
        )
        state.tornado_cache_key = state._tornado_cache_key()
        if tornado_plot is not None and state.tornado_result is not None:
            tornado_plot.update_figure(plot_tornado_risk(state.tornado_result))
        ui.notify(f"Updated OAT Tornado for {state.reva_target_metric}.", type="positive")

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
                value=state.conservatism.linearity_mode,
                label="Linearity",
                on_change=lambda e: (
                    setattr(state, "linearity_mode", e.value),
                    setattr(state, "conservatism", state.conservatism.model_copy(update={"linearity_mode": e.value})),
                    refresh_all(),
                ),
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
                    export_chain_sidecar_json(
                        state.chain,
                        diff=state.diff_result,
                        eval_conditions={
                            "freqs_hz": state.freqs_hz,
                            "temp_corners_c": list(state.effective_temp_corners()),
                            "conservatism": state.conservatism,
                            "max_blocker_dbm": state.max_blocker_dbm,
                        },
                    ).encode("utf-8"),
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
            tab_cosite = ui.tab("Co-Site EW", icon="shield")
            tab_coherence = ui.tab("Coherence / DF & TDOA", icon="radar")
            tab_reva = ui.tab("Rev A Readiness & Proof Report", icon="verified")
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

            with ui.tab_panel(tab_cosite):
                with ui.row().classes("items-end gap-3 mb-3 flex-wrap"):
                    ui.select(
                        options=list(state.cosite_profiles.keys()),
                        value=state.cosite_profile_name,
                        label="Blocker Profile",
                        on_change=lambda e: (setattr(state, "cosite_profile_name", e.value), refresh_all()),
                    ).props("outlined dense").classes("w-80")
                    ui.number(
                        label="Co-Site Coupling (dB)",
                        value=state.cosite_coupling_db,
                        min=-80.0,
                        max=0.0,
                        step=2.0,
                        on_change=lambda e: (
                            setattr(state, "cosite_coupling_db", float(e.value)) if e.value is not None else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-36")
                    ui.number(
                        label="PLL f_loop (kHz)",
                        value=state.pll_f_loop_khz,
                        min=10.0,
                        max=2000.0,
                        step=25.0,
                        on_change=lambda e: (
                            setattr(state, "pll_f_loop_khz", float(e.value)) if e.value is not None else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-36")
                    ui.switch(
                        "Switched Notch",
                        value=state.cosite_notch_enabled,
                        on_change=lambda e: (setattr(state, "cosite_notch_enabled", bool(e.value)), refresh_all()),
                    )
                    ui.switch(
                        "C2 Blanking",
                        value=state.cosite_blanking_enabled,
                        on_change=lambda e: (setattr(state, "cosite_blanking_enabled", bool(e.value)), refresh_all()),
                    )
                cosite_kpi_panel()
                assert state.cosite_result is not None and state.active_lo is not None
                cosite_plot = ui.plotly(plot_cosite_desense_breakdown(state.cosite_result)).classes("w-full mt-2")
                pll_plot = ui.plotly(
                    plot_pll_phase_noise_mask(
                        state.active_lo,
                        f_loop_sweep=[50e3, state.pll_f_loop_khz * 1e3, 500e3],
                        scan_trade=state.pll_trade_result,
                    )
                ).classes("w-full mt-2")
                ui.label("Stage Survivability & Multi-Tone Port V/I Stress").classes("text-sm font-bold mt-2")
                cs_cols = [
                    {"name": "stage_id", "label": "Stage", "field": "stage_id", "align": "left"},
                    {"name": "kind", "label": "Kind", "field": "kind", "align": "left"},
                    {"name": "p_cw", "label": "CW Total (dBm)", "field": "p_cw", "align": "right"},
                    {"name": "cw_mgn", "label": "CW Margin (dB)", "field": "cw_mgn", "align": "right"},
                    {"name": "v_pk", "label": "V_peak,multi (V)", "field": "v_pk", "align": "right"},
                    {"name": "i_rms", "label": "I_RMS,multi (A)", "field": "i_rms", "align": "right"},
                    {"name": "comp", "label": "Comp (dB)", "field": "comp", "align": "right"},
                    {"name": "clamped", "label": "Clamped", "field": "clamped", "align": "center"},
                ]
                cs_rows = [
                    {
                        "stage_id": sr.stage_id,
                        "kind": sr.stage_kind,
                        "p_cw": f"{sr.p_cw_total_dbm:+.1f}",
                        "cw_mgn": f"{sr.cw_margin_db:+.1f}" if sr.cw_margin_db is not None else "-",
                        "v_pk": f"{sr.v_peak_multi_v:.2f}",
                        "i_rms": f"{sr.i_rms_multi_a:.3f}",
                        "comp": f"{sr.compression_db:.2f}",
                        "clamped": "YES" if sr.limiter_clamped else "NO",
                    }
                    for sr in state.cosite_result.stage_stress
                ]
                cosite_stress_table_el = ui.table(columns=cs_cols, rows=cs_rows, row_key="stage_id").props(
                    "flat bordered dense"
                ).classes("w-full")

                ui.label("TX-Emitted Harmonics vs RX-Generated HD2/HD3 & OOB IMD").classes("text-sm font-bold mt-2")
                ch_cols = [
                    {"name": "origin", "label": "Origin", "field": "origin", "align": "left"},
                    {"name": "source", "label": "Source", "field": "source", "align": "left"},
                    {"name": "order", "label": "Order", "field": "order", "align": "center"},
                    {"name": "freq_mhz", "label": "Folded Freq (MHz)", "field": "freq_mhz", "align": "right"},
                    {"name": "ant_dbm", "label": "Ant-Equiv (dBm)", "field": "ant_dbm", "align": "right"},
                    {"name": "in_rtbw", "label": "In RTBW", "field": "in_rtbw", "align": "center"},
                ]
                ch_rows = [
                    {
                        "origin": s.source_origin.upper(),
                        "source": s.stage_id or s.blocker_id,
                        "order": f"HD{s.harmonic_order}",
                        "freq_mhz": f"{s.f_folded_hz / 1e6:.2f}",
                        "ant_dbm": f"{s.level_at_ant_dbm:+.1f}",
                        "in_rtbw": "YES" if s.in_rtbw else "NO",
                    }
                    for s in (*state.cosite_result.tx_harmonic_spurs, *state.cosite_result.rx_harmonic_spurs)
                ] + [
                    {
                        "origin": "RX_IMD",
                        "source": p.pair_id,
                        "order": f"IM{p.order}",
                        "freq_mhz": f"{p.f_folded_hz / 1e6:.2f}",
                        "ant_dbm": f"{p.p_ant_equiv_coh_dbm:+.1f}",
                        "in_rtbw": "YES" if p.in_rtbw else "NO",
                    }
                    for p in state.cosite_result.oob_imd_products
                ]
                cosite_harm_table_el = ui.table(columns=ch_cols, rows=ch_rows[:30]).props("flat bordered dense").classes("w-full")

            with ui.tab_panel(tab_coherence):
                with ui.row().classes("items-end gap-3 mb-3 flex-wrap"):
                    ui.number(
                        label="M Antennas",
                        value=state.df_n_antennas,
                        min=2,
                        max=16,
                        step=1,
                        on_change=lambda e: (
                            setattr(state, "df_n_antennas", int(e.value)) if e.value is not None else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-28")
                    ui.number(
                        label="N Channels",
                        value=state.df_n_channels,
                        min=1,
                        max=16,
                        step=1,
                        on_change=lambda e: (
                            setattr(state, "df_n_channels", int(e.value)) if e.value is not None else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-28")
                    ui.select(
                        options={"ganged": "Ganged AGC", "independent": "Independent AGC"},
                        value=state.df_agc_mode,
                        label="AGC Mode",
                        on_change=lambda e: (setattr(state, "df_agc_mode", e.value), refresh_all()),
                    ).props("outlined dense").classes("w-40")
                    ui.number(
                        label="Clock Skew (ps)",
                        value=state.df_clock_skew_ps,
                        min=0.0,
                        max=100.0,
                        step=0.5,
                        on_change=lambda e: (
                            setattr(state, "df_clock_skew_ps", float(e.value)) if e.value is not None else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-32")
                    ui.number(
                        label="Cal Directivity (dB)",
                        value=state.df_cal_directivity_db,
                        min=5.0,
                        max=40.0,
                        step=1.0,
                        on_change=lambda e: (
                            setattr(state, "df_cal_directivity_db", float(e.value)) if e.value is not None else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-36")
                    ui.switch(
                        "Cal Ant Iso Switch",
                        value=state.df_cal_ant_isolated,
                        on_change=lambda e: (setattr(state, "df_cal_ant_isolated", bool(e.value)), refresh_all()),
                    )
                    ui.switch(
                        "Ping-Pong LO",
                        value=state.ping_pong_lo,
                        on_change=lambda e: (setattr(state, "ping_pong_lo", bool(e.value)), refresh_all()),
                    )
                    ui.number(
                        label="TDOA Sync (ns)",
                        value=state.df_tdoa_sync_ns,
                        min=1.0,
                        max=500.0,
                        step=5.0,
                        on_change=lambda e: (
                            setattr(state, "df_tdoa_sync_ns", float(e.value)) if e.value is not None else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-32")
                coherence_kpi_panel()
                assert state.coherence_result is not None
                coherence_plot = ui.plotly(
                    plot_aoa_tdoa_breakdown(state.coherence_result, snr_sweep=state.aoa_snr_sweep)
                ).classes("w-full mt-2")
                multich_svg_panel()

            with ui.tab_panel(tab_reva):
                with ui.row().classes("items-end gap-3 mb-3 flex-wrap"):
                    ui.select(
                        options=["nominal", "pdr_rss", "worst_case_revA"],
                        value=state.conservatism.preset_name,
                        label="Conservatism Preset",
                        on_change=lambda e: _set_conservatism_preset(str(e.value)),
                    ).props("outlined dense").classes("w-48")
                    ui.select(
                        options=["nom", "min", "max", "worst"],
                        value=state.conservatism.temp_corner,
                        label="Temp Corner",
                        on_change=lambda e: (
                            setattr(state, "conservatism", state.conservatism.model_copy(update={"temp_corner": e.value})),
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-32")
                    ui.number(
                        label="PCB Iso Floor (dB)",
                        value=state.conservatism.pcb_isolation_floor_db,
                        min=-90.0,
                        max=-20.0,
                        step=1.0,
                        on_change=lambda e: (
                            setattr(
                                state,
                                "conservatism",
                                state.conservatism.model_copy(update={"pcb_isolation_floor_db": float(e.value)}),
                            )
                            if e.value is not None
                            else None,
                            refresh_all(),
                        ),
                    ).props("outlined dense").classes("w-36")
                    ui.switch(
                        "Worst VSWR Phase",
                        value=state.conservatism.worst_case_vswr_phase,
                        on_change=lambda e: (
                            setattr(
                                state,
                                "conservatism",
                                state.conservatism.model_copy(update={"worst_case_vswr_phase": bool(e.value)}),
                            ),
                            refresh_all(),
                        ),
                    )
                    ui.switch(
                        "Apply Sample EVB Overlay",
                        value=state.evb_overlay_enabled,
                        on_change=lambda e: (setattr(state, "evb_overlay_enabled", bool(e.value)), refresh_all()),
                    )
                    ui.switch(
                        "De-embed 2x Thru",
                        value=state.evb_deembed_enabled,
                        on_change=lambda e: (setattr(state, "evb_deembed_enabled", bool(e.value)), refresh_all()),
                    )
                with ui.row().classes("items-center gap-2 mb-3 flex-wrap"):
                    ui.select(
                        options=["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS"],
                        value=state.reva_target_metric,
                        label="Target Metric",
                        on_change=lambda e: (setattr(state, "reva_target_metric", e.value), refresh_all()),
                    ).props("outlined dense").classes("w-36")
                    ui.button("Run Monte Carlo (N=1000)", icon="casino", on_click=_run_mc_1000).props(
                        "unelevated color=primary dense"
                    )
                    ui.button("Run OAT Tornado", icon="tornado", on_click=_run_oat_tornado).props(
                        "unelevated color=teal dense"
                    )
                    ui.button(
                        "Export YAML Snapshot",
                        icon="description",
                        on_click=lambda: ui.download(
                            export_tuning_snapshot_yaml(state.chain, base_chain=state.baseline_chain).encode("utf-8"),
                            filename=f"{state.chain.id if hasattr(state.chain, 'id') else state.chain.name}_snapshot.yaml",
                        ),
                    ).props("outline dense")
                    ui.button(
                        "Download PDR/CDR HTML Report",
                        icon="picture_as_pdf",
                        on_click=lambda: ui.download(
                            generate_pdr_cdr_report(
                                state.chain,
                                state.freqs_hz,
                                spec=state.spec,
                                conservatism=state.conservatism,
                                temp_c=state.effective_temp_c(),
                                cascade_result=state.result,
                                budget_result=state.budget,
                                mc_result=state.mc_result,
                                tornado_result=state.tornado_result,
                                rail_rollup=state.rail_rollup,
                                evb_diff=state.evb_diff,
                                spur_result=state.spur_result,
                                lpi_result=state.lpi_result,
                                cosite_result=state.cosite_result,
                                coherence_result=state.coherence_result,
                                allow_alternate_phase3_scenarios=True,
                                max_blocker_dbm=state.max_blocker_dbm,
                            ).encode("utf-8"),
                            filename=f"{state.chain.name}_pdr_cdr_report.html",
                        ),
                    ).props("unelevated color=deep-purple dense")

                reva_summary_panel()
                assert state.tornado_result is not None and state.mc_result is not None
                tornado_plot = ui.plotly(plot_tornado_risk(state.tornado_result)).classes("w-full mt-2")
                mc_plot = ui.plotly(
                    plot_monte_carlo_distributions(state.mc_result, metric=state.reva_target_metric)
                ).classes("w-full mt-2")

            with ui.tab_panel(tab_svg):
                svg_export_panel()


def main(*, host: str = "127.0.0.1", port: int = 8080, show: bool = False) -> None:
    """Launch the NiceGUI RF-as-Code workbench server."""
    ui.run(host=host, port=port, title="corede RF Workbench", show=show, reload=False)


if __name__ == "__main__":
    main(show=True)
