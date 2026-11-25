"""Unified thin NiceGUI 4.x RF-as-Code Workbench.

Rules enforced (.agents/rules/ui-nicegui.md & SPEC_v10 §3.8):
- Zero RF physics math inside ui/: delegates strictly to engine/ and render/.
- Native NiceGUI Quasar cards for the horizontal clickable stage strip.
- Preserves Plotly camera zoom via layout.uirevision = "constant" and
  in-place plot.update_figure(fig).
- Three-tier evaluation: display-slice (<10 ms), hot-path cascade (<100 ms),
  and lazy dirty-flagged heavy diagnostics per tab.
- One-click verified "Copy Python .model_copy Override" and JSON sidecar export.
- Per-user page state created inside @ui.page('/'); ui.run() guarded in main().
"""

from __future__ import annotations

import json
import math
import re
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
    LOBranch,
    LOTree,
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
    align_chain_to_spec,
    analyze_spurs,
    apply_evb_overlays,
    build_chain_digest,
    build_evaluation_identity,
    bypass_stage,
    compute_budget,
    compute_supply_rail_rollup,
    diff_before_after_evb,
    diff_chains,
    eligible_sweep_fields,
    evaluate_agc_sweep,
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
    reslice_chain_diff,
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
    StageTableRow,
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

_REPO_ROOT = Path(__file__).resolve().parents[1]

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
    ("f_low_hz", "Passband f_low (Hz)", 1e5, 40e9, 1e6),
    ("f_high_hz", "Passband f_high (Hz)", 1e5, 40e9, 1e6),
    ("order", "Filter Order", 1.0, 15.0, 1.0),
    ("stopband_floor_db", "Stopband Floor (dB)", -120.0, -10.0, 2.0),
    ("switch_loss_db", "Switch Loss (dB)", 0.0, 10.0, 0.1),
    ("switch_isolation_db", "Switch Isolation (dB)", 10.0, 120.0, 1.0),
    ("dc_power_w", "DC Power (W)", 0.0, 20.0, 0.05),
]

_STAGE_TABLE_GROUPS: dict[str, list[str]] = {
    "RF Levels": ["p_in_mds", "p_in_blocker", "p_out_blocker"],
    "Stress & Margins": ["p1db_margin", "p_max_cw_margin", "vi_stress"],
    "Bottleneck %": ["nf_contrib", "t_sys_contrib", "iip3_contrib"],
    "Cumulative & DC": ["cum_gt", "cum_nf", "cum_iip3", "dc_power"],
}


def _safe_filename(name: str, suffix: str) -> str:
    """Sanitize a design name into a cross-platform safe filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return f"{cleaned or 'corede_export'}{suffix}"


def _resize_lo_tree(tree: LOTree | None, n_ch: int, *, source: LO | None = None) -> LOTree | None:
    """Safely adapt an LOTree's splitter and branch list to match ``n_ch`` channels."""
    if tree is None:
        return None
    upd_source = source if source is not None else tree.source
    upd_splitter = tree.splitter.model_copy(update={"n_ways": max(2, n_ch)}) if tree.splitter is not None else None
    src_branches = list(tree.branches)
    new_branches: list[LOBranch] = []
    for i in range(n_ch):
        if i < len(src_branches):
            new_branches.append(src_branches[i])
        elif src_branches:
            tpl = src_branches[-1]
            cloned_stages = [
                st.model_copy(update={"id": f"{st.id}_ch{i + 1}"})
                for st in tpl.stages
            ]
            new_branches.append(
                tpl.model_copy(
                    update={
                        "channel_id": f"ch{i + 1}",
                        "stages": cloned_stages,
                        "path_delay_s": float(tpl.path_delay_s) + (i - len(src_branches) + 1) * 2.0e-12,
                    }
                )
            )
        else:
            new_branches.append(LOBranch(channel_id=f"ch{i + 1}", stages=[], path_delay_s=0.15e-9 + i * 2.0e-12))
    return tree.model_copy(update={"source": upd_source, "splitter": upd_splitter, "branches": new_branches})


def _dedup_warnings(warnings_iter: list[AuditWarning]) -> list[AuditWarning]:
    seen: set[tuple[str, str | None, str]] = set()
    out: list[AuditWarning] = []
    for w in warnings_iter:
        sig = (w.code, w.stage_id, w.message)
        if sig not in seen:
            seen.add(sig)
            out.append(w)
    return out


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
    baseline_preset_label: str = "Direct-RF Shelter LNA (L/S-Band)"
    show_baseline_overlay_tab1: bool = False
    ladder_corner_c: float | None = None
    active_tab: str = "ladder"
    revision: int = 0
    # Leveler & Sweep controls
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
    sweep_2d_metric: Literal["nf_ieee_db", "iip3_dbm", "sfdr3_thermal_db", "min_p1db_margin_db"] = "nf_ieee_db"
    sweep_result: Sweep1DResult | Sweep2DResult | None = None
    sweep_source_key: str | None = None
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
    evb_span_notice: str | None = None
    reva_target_metric: Literal["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS"] = "NF_IEEE"
    rail_rollup: SupplyRailRollup | None = None
    evb_diff: EVBDiffResult | None = None
    mc_result: MonteCarloResult | None = None
    mc_trials_active: int = 200
    tornado_result: TornadoResult | None = None
    compliance_result: ComplianceResult | None = None
    last_synthesis_result: GainSynthesisResult | None = None
    pending_synthesis_result: GainSynthesisResult | None = None
    pending_synthesis_source_digest: str | None = None
    mc_cache_key: str | None = None
    tornado_cache_key: str | None = None
    domain_cache_keys: dict[str, str] = field(default_factory=dict)
    tab_errors: dict[str, str] = field(default_factory=dict)
    warnings: list[AuditWarning] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sync_array_defaults_for_spec()
        self.sync_sweep_defaults_for_chain()

    def effective_temp_c(self) -> float | None:
        """Single owner for single-corner session temperature (None when multi-corner/preset corner active)."""
        return float(self.temp_c) if self.conservatism.temp_corner == "nom" else None

    def effective_temp_corners(self) -> tuple[float, ...]:
        """Single owner for resolved evaluation temperature corner(s) across cascade, MC, Tornado & report."""
        return resolve_eval_temp_corners(temp_c=self.effective_temp_c(), conservatism=self.conservatism)

    def active_elint_kwargs(self) -> dict[str, Any]:
        """Return Pulsed-ELINT kwargs when active RequirementSpec defines a pulsed ELINT mode."""
        if self.spec.is_pulsed_elint and self.spec.pulse_width_s is not None:
            return {
                "pulse_width_s": float(self.spec.pulse_width_s),
                "pd": float(self.spec.pd or 0.9),
                "pfa": float(self.spec.pfa or 1e-6),
                "n_pulses": int(self.spec.n_pulses or 1),
            }
        return {"pulse_width_s": None, "pd": 0.9, "pfa": 1e-6, "n_pulses": 1}

    def sync_array_defaults_for_spec(self) -> None:
        """Align array dimensions & coherence defaults to the active preset archetype."""
        arr_tpl = elint_dual_superhet_array() if self.spec.is_pulsed_elint else sub6_df_channel_array()
        self.df_n_antennas = int(arr_tpl.n_antennas)
        self.df_n_channels = int(arr_tpl.n_channels)
        self.df_baseline_m = float(arr_tpl.baseline_m)
        self.df_agc_mode = arr_tpl.agc_mode
        if arr_tpl.per_channel_clock_skew_ps:
            self.df_clock_skew_ps = float(max(arr_tpl.per_channel_clock_skew_ps))
        if arr_tpl.cal_tree is not None:
            self.df_cal_directivity_db = float(arr_tpl.cal_tree.coupler.directivity_db)
            self.df_cal_ant_isolated = bool(arr_tpl.cal_tree.antenna_isolated_during_cal)
        self.df_tdoa_sync_ns = float(arr_tpl.tdoa_clock_sync_ns)
        if arr_tpl.lo1_tree is not None and arr_tpl.lo1_tree.source.parametric_pll is not None:
            self.pll_f_loop_khz = float(arr_tpl.lo1_tree.source.parametric_pll.f_loop_hz) / 1e3
            self.ping_pong_lo = bool(arr_tpl.lo1_tree.source.ping_pong_lo)

    def sync_sweep_defaults_for_chain(self) -> None:
        """Ensure sweep X/Y stage IDs and parameters are valid for the current chain."""
        stages = list(self.chain.stages)
        if not stages:
            return
        stage_by_id = {s.id: s for s in stages}
        # Leveler target
        if self.level_target_stage_id not in stage_by_id:
            first_dsa = next((s.id for s in stages if isinstance(s, DSA) and not s.bypassed), None)
            first_lna = next((s.id for s in stages if isinstance(s, LNA) and not s.bypassed), None)
            self.level_target_stage_id = first_dsa or first_lna or stages[0].id

        # Sweep X
        if self.sweep_stage_id not in stage_by_id:
            cand_x = next((s for s in stages if eligible_sweep_fields(s)), stages[0])
            self.sweep_stage_id = cand_x.id
        x_fields = eligible_sweep_fields(stage_by_id[self.sweep_stage_id])
        if x_fields and self.sweep_field not in {f[0] for f in x_fields}:
            self.sweep_field, _, self.sweep_min, self.sweep_max, _ = x_fields[0]

        # Sweep Y (prefer distinct stage/parameter from X)
        if self.sweep_stage_id_2 not in stage_by_id:
            cand_y = next(
                (s for s in stages if s.id != self.sweep_stage_id and eligible_sweep_fields(s)),
                stage_by_id[self.sweep_stage_id],
            )
            self.sweep_stage_id_2 = cand_y.id
        y_fields = eligible_sweep_fields(stage_by_id[self.sweep_stage_id_2])
        if y_fields:
            valid_y = [f for f in y_fields if (self.sweep_stage_id_2, f[0]) != (self.sweep_stage_id, self.sweep_field)]
            pool = valid_y or y_fields
            if (self.sweep_stage_id_2, self.sweep_field_2) == (self.sweep_stage_id, self.sweep_field) or self.sweep_field_2 not in {
                f[0] for f in y_fields
            }:
                self.sweep_field_2, _, self.sweep_min_2, self.sweep_max_2, _ = pool[0]

    def apply_cosite_profile_defaults(self, profile_name: str) -> None:
        """Load the selected Co-Site BlockerProfile defaults into session overrides."""
        self.cosite_profile_name = profile_name
        prof = self.cosite_profiles[profile_name]
        self.cosite_coupling_db = float(prof.cosite_coupling_db)
        self.cosite_notch_enabled = bool(prof.notch_state.enabled)
        self.cosite_blanking_enabled = bool(prof.blanking_state.enabled)

    def primary_eval_key(self) -> str:
        """Canonical identity fingerprint for primary chain + grid + temp + blocker + conservatism + ELINT."""
        elint = self.active_elint_kwargs()
        ev = build_evaluation_identity(
            kind="cascade",
            chain=self.chain,
            freqs_hz=self.freqs_hz,
            temp_c=self.effective_temp_c(),
            temp_corners=self.effective_temp_corners(),
            linearity_mode=self.conservatism.linearity_mode,
            conservatism=self.conservatism,
            p_avail_s_dbm=self.max_blocker_dbm,
            extra=elint,
        )
        return ev.full_fingerprint

    def is_sweep_stale(self) -> bool:
        """True if sweep_result was computed for different chain/scenario inputs than current state."""
        if self.sweep_result is None or self.sweep_source_key is None:
            return False
        return self.sweep_source_key != self.primary_eval_key()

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

    def _refresh_aggregated_warnings(self) -> None:
        all_w: list[AuditWarning] = []
        if self.result is not None:
            all_w.extend(self.result.warnings)
        if self.compliance_result is not None:
            all_w.extend(self.compliance_result.warnings)
        if self.budget is not None:
            all_w.extend(self.budget.warnings)
            for b in self.budget.bands.values():
                all_w.extend(b.warnings)
        if self.spur_result is not None:
            all_w.extend(self.spur_result.warnings)
        if self.lpi_result is not None:
            all_w.extend(self.lpi_result.warnings)
        if self.agc_tracking is not None:
            all_w.extend(self.agc_tracking.warnings)
        if self.agc_frozen is not None:
            all_w.extend(self.agc_frozen.warnings)
        if self.rail_rollup is not None:
            all_w.extend(self.rail_rollup.warnings)
        if self.mc_result is not None:
            all_w.extend(self.mc_result.warnings)
        if self.cosite_result is not None:
            all_w.extend(self.cosite_result.warnings)
        if self.coherence_result is not None:
            all_w.extend(self.coherence_result.warnings)
        self.warnings = _dedup_warnings(all_w)

    def recompute_display_slice(self) -> None:
        """Fast (<10 ms) display-only slice refresh on freq_idx or target-metric changes."""
        self.freq_idx = max(0, min(self.freq_idx, self.freqs_hz.size - 1))
        if self.diff_result is None or self.result is None:
            self.recompute_hot_path()
            return
        self.diff_result = reslice_chain_diff(self.diff_result, self.freq_idx)
        self.table_data = build_stage_table(
            self.chain,
            self.result,
            freq_idx=self.freq_idx,
            max_blocker_dbm=self.max_blocker_dbm,
            diff_result=self.diff_result,
        )

    def recompute_hot_path(self) -> None:
        """Fast (<100 ms) primary cascade + ID-aligned A/B diff + table + rail rollup."""
        self.freq_idx = max(0, min(self.freq_idx, self.freqs_hz.size - 1))
        self.linearity_mode = self.conservatism.linearity_mode
        eff_temp_c = self.effective_temp_c()
        elint = self.active_elint_kwargs()

        self.diff_result = diff_chains(
            self.baseline_chain,
            self.chain,
            self.freqs_hz,
            ref_freq_idx=self.freq_idx,
            max_blocker_dbm=self.max_blocker_dbm,
            linearity_mode=self.conservatism.linearity_mode,
            temp_c=eff_temp_c,
            conservatism=self.conservatism,
            **elint,
        )
        self.result = self.diff_result.result_b
        self.table_data = build_stage_table(
            self.chain,
            self.result,
            freq_idx=self.freq_idx,
            max_blocker_dbm=self.max_blocker_dbm,
            diff_result=self.diff_result,
        )
        self.rail_rollup = compute_supply_rail_rollup(self.chain)

        # Invalidate pending synthesis candidate if source chain changed
        if self.pending_synthesis_result is not None and self.pending_synthesis_source_digest is not None:
            curr_digest, _ = build_chain_digest(self.chain)
            if curr_digest != self.pending_synthesis_source_digest:
                self.pending_synthesis_result = None
                self.pending_synthesis_source_digest = None

        self.revision += 1
        self._refresh_aggregated_warnings()

    def ensure_domain(self, domain: str, *, force: bool = False) -> None:
        """Lazily compute a single diagnostic domain only if its cache key is stale."""
        if self.result is None:
            self.recompute_hot_path()
        base_key = self.primary_eval_key()
        eff_temp_c = self.effective_temp_c()
        eff_corners = self.effective_temp_corners()

        try:
            if domain == "budget":
                key = f"budget:{base_key}:{self.spec.name}"
                if not force and self.domain_cache_keys.get("budget") == key and self.budget is not None:
                    return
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
                self.domain_cache_keys["budget"] = key
                self.tab_errors.pop("budget", None)

            elif domain == "spurs":
                key = f"spurs:{base_key}"
                if not force and self.domain_cache_keys.get("spurs") == key and self.spur_result is not None:
                    return
                self.spur_result = analyze_spurs(
                    self.chain,
                    self.freqs_hz,
                    p_rf_dbm=self.max_blocker_dbm,
                    temp_c=eff_temp_c,
                )
                self.domain_cache_keys["spurs"] = key
                self.tab_errors.pop("spurs", None)

            elif domain == "agc":
                f_ref = float(self.freqs_hz[self.freq_idx])
                key = f"agc:{base_key}:{f_ref:.3f}"
                if not force and self.domain_cache_keys.get("agc") == key and self.agc_tracking is not None:
                    return
                dsa_ids = [s.id for s in self.chain.stages if isinstance(s, DSA) and not s.bypassed]
                agc_states = [
                    AGCState(name="high_gain", dsa_attenuations_db={sid: 0.0 for sid in dsa_ids}),
                    AGCState(name="mid_atten", dsa_attenuations_db={sid: 12.0 for sid in dsa_ids}),
                    AGCState(name="high_atten", dsa_attenuations_db={sid: 24.0 for sid in dsa_ids}),
                ]
                p_grid = np.linspace(-100.0, 10.0, 23)
                self.agc_tracking = evaluate_agc_sweep(
                    self.chain, f_ref, p_grid, agc_states, agc_dynamics="tracking", temp_c=eff_temp_c
                )
                self.agc_frozen = evaluate_agc_sweep(
                    self.chain, f_ref, p_grid, agc_states, agc_dynamics="dwell_frozen", temp_c=eff_temp_c
                )
                self.domain_cache_keys["agc"] = key
                self.tab_errors.pop("agc", None)

            elif domain == "lpi":
                key = f"lpi:{base_key}:{self.pll_f_loop_khz:.1f}:{self.ping_pong_lo}"
                if not force and self.domain_cache_keys.get("lpi") == key and self.lpi_result is not None:
                    return
                lo_curr = self._build_active_lo()
                self.active_lo = lo_curr
                chain_with_lo = self._attach_lo_to_chain(self.chain, lo_curr)
                dsa_ids = [s.id for s in self.chain.stages if isinstance(s, DSA) and not s.bypassed]
                agc_states = [
                    AGCState(name="high_gain", dsa_attenuations_db={sid: 0.0 for sid in dsa_ids}),
                    AGCState(name="mid_atten", dsa_attenuations_db={sid: 12.0 for sid in dsa_ids}),
                    AGCState(name="high_atten", dsa_attenuations_db={sid: 24.0 for sid in dsa_ids}),
                ]
                self.lpi_result = evaluate_lpi_audit(
                    chain_with_lo,
                    agc_states=agc_states,
                    pcb_isolation_floor_db=self.spec.lpi_pcb_isolation_floor_db,
                    max_lpi_dbm=self.spec.max_lpi_dbm,
                    temp_c=eff_temp_c,
                    conservatism=self.conservatism,
                )
                self.domain_cache_keys["lpi"] = key
                self.tab_errors.pop("lpi", None)

            elif domain == "cosite":
                key = (
                    f"cosite:{base_key}:{self.cosite_profile_name}:{self.cosite_coupling_db:.2f}:"
                    f"{self.cosite_notch_enabled}:{self.cosite_blanking_enabled}:"
                    f"{self.pll_f_loop_khz:.2f}:{self.ping_pong_lo}"
                )
                if not force and self.domain_cache_keys.get("cosite") == key and self.cosite_result is not None:
                    return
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
                self.domain_cache_keys["cosite"] = key
                self.tab_errors.pop("cosite", None)

            elif domain == "coherence":
                f_ref = float(self.freqs_hz[self.freq_idx])
                key = (
                    f"coherence:{base_key}:{f_ref:.3f}:{self.df_n_antennas}:{self.df_n_channels}:"
                    f"{self.df_baseline_m:.3f}:{self.df_agc_mode}:{self.df_clock_skew_ps:.2f}:"
                    f"{self.df_cal_directivity_db:.2f}:{self.df_cal_ant_isolated}:{self.df_tdoa_sync_ns:.2f}:"
                    f"{self.df_signal_power_dbm:.2f}:{self.pll_f_loop_khz:.2f}:{self.ping_pong_lo}"
                )
                if not force and self.domain_cache_keys.get("coherence") == key and self.coherence_result is not None:
                    return
                lo_curr = self._build_active_lo()
                self.active_lo = lo_curr
                chain_with_lo = self._attach_lo_to_chain(self.chain, lo_curr)
                arr_tpl = elint_dual_superhet_array() if self.spec.is_pulsed_elint else sub6_df_channel_array()
                cal_tpl = arr_tpl.cal_tree or CalTree(id="cal_ui", coupler=GenericCoupler("cal_cpl_ui"))
                cal_upd = cal_tpl.model_copy(
                    update={
                        "coupler": cal_tpl.coupler.model_copy(update={"directivity_db": float(self.df_cal_directivity_db)}),
                        "antenna_isolated_during_cal": bool(self.df_cal_ant_isolated),
                    }
                )
                n_ant = max(2, int(self.df_n_antennas))
                n_ch = max(1, min(int(self.df_n_channels), n_ant))
                lo1_tree_upd = _resize_lo_tree(arr_tpl.lo1_tree, n_ch, source=lo_curr)
                lo2_tree_upd = _resize_lo_tree(arr_tpl.lo2_tree, n_ch) if lo1_tree_upd is not None else None
                clk_tree_upd = _resize_lo_tree(arr_tpl.adc_clk_tree, n_ch)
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
                        "lo2_tree": lo2_tree_upd,
                        "adc_clk_tree": clk_tree_upd,
                        "cal_tree": cal_upd,
                        "tdoa_clock_sync_ns": float(self.df_tdoa_sync_ns),
                    }
                )
                self.coherence_result = evaluate_coherence(
                    self.channel_array,
                    self.freqs_hz,
                    signal_power_dbm=float(self.df_signal_power_dbm),
                    blocker_power_dbm=float(self.max_blocker_dbm),
                    temp_c=eff_temp_c,
                    conservatism=self.conservatism,
                )
                coh_temp = (
                    float(self.coherence_result.eval_identity.temp_corners_c[0])
                    if (self.coherence_result.eval_identity and self.coherence_result.eval_identity.temp_corners_c)
                    else (float(eff_temp_c) if eff_temp_c is not None else float(self.temp_c))
                )
                self.aoa_snr_sweep = sweep_aoa_vs_snr(
                    self.channel_array,
                    f_ref,
                    temp_c=coh_temp,
                )
                self.scan_budget = evaluate_scan_budget(chain_with_lo, lo_source=lo_curr, target_scan_rate_thz_s=1.0)
                self.tdoa_budget = evaluate_tdoa_budget(
                    self.channel_array,
                    self.freqs_hz,
                    signal_power_dbm=float(self.df_signal_power_dbm),
                )
                self.domain_cache_keys["coherence"] = key
                self.tab_errors.pop("coherence", None)

            elif domain == "reva":
                # Ensure prerequisites for compliance (spurs & LPI)
                self.ensure_domain("spurs")
                self.ensure_domain("lpi")
                evb_yaml = _REPO_ROOT / "parts/evb/lna_wb_2_18g_evb.yaml"
                thru_s2p = _REPO_ROOT / "parts/evb/evb_2x_thru.s2p"
                self.evb_span_notice = None
                if self.evb_overlay_enabled and evb_yaml.exists():
                    first_lna = next((s.id for s in self.chain.stages if isinstance(s, LNA) and not s.bypassed), None)
                    self.evb_overlay_target_stage_id = first_lna
                    if first_lna is not None:
                        if float(np.min(self.freqs_hz)) < 2.0e9 or float(np.max(self.freqs_hz)) > 18.0e9:
                            self.evb_span_notice = (
                                "Sample EVB overlay (2–18 GHz demo LNA) extends outside the active band "
                                f"({float(np.min(self.freqs_hz))/1e6:.1f}–{float(np.max(self.freqs_hz))/1e6:.1f} MHz); "
                                "out-of-band frequencies are extrapolated (comparison demo only)."
                            )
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
                if force or self.tornado_result is None or self.tornado_cache_key != tornado_key:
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
                if force or self.mc_result is None or self.mc_cache_key != mc_key:
                    self.mc_trials_active = 200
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
                self.domain_cache_keys["reva"] = f"reva:{base_key}:{self.reva_target_metric}:{self.evb_overlay_enabled}:{self.evb_deembed_enabled}"
                self.tab_errors.pop("reva", None)

        except Exception as exc:
            self.tab_errors[domain] = str(exc)

        self._refresh_aggregated_warnings()

    def recompute(self, *, full: bool = True) -> None:
        """Re-run hot-path cascade and (when ``full=True``) all cached diagnostic domains."""
        self.recompute_hot_path()
        if full:
            for dom in ("budget", "spurs", "agc", "lpi", "cosite", "coherence", "reva"):
                self.ensure_domain(dom)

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


def _stage_border_classes(stage: RFNode, row: StageTableRow | None, k_min: float | None = None) -> str:
    """Return Tailwind border/background classes reflecting explicit OSC/FAIL/MARGIN/PASS/LINEAR state."""
    if stage.bypassed:
        return "border-2 border-dashed border-slate-400 bg-slate-100 opacity-75"
    if row is None:
        return "border border-slate-300 bg-white"
    if row.oscillation_hazard or row.g_a_db is None:
        return "border-2 border-red-700 bg-red-100"
    if (row.p1db_margin_db is not None and row.p1db_margin_db < 0.0) or (
        row.p_max_cw_margin_db is not None and row.p_max_cw_margin_db < 0.0
    ):
        return "border-2 border-red-600 bg-red-50"
    if (row.p1db_margin_db is not None and row.p1db_margin_db < 3.0) or (k_min is not None and k_min < 1.0):
        return "border-2 border-amber-500 bg-amber-50"
    if row.p1db_margin_db is None and row.p_max_cw_margin_db is None:
        return "border-2 border-slate-400 bg-white"
    return "border-2 border-emerald-600 bg-white"


def _stage_rollett_k(result: CascadeResult, stage_id: str) -> float | None:
    for seg_res in result.segment_results:
        if stage_id in seg_res.rollett_k_min:
            return float(seg_res.rollett_k_min[stage_id])
    val = result.rf_segment_result.rollett_k_min.get(stage_id)
    if val is None and result.if_segment_result is not None:
        val = result.if_segment_result.rollett_k_min.get(stage_id)
    return float(val) if val is not None else None


@ui.page("/")
def index() -> None:
    """Render the unified NiceGUI RF-as-Code Workbench page."""
    ui.page_title("corede — Coherent RF Receiver Chain Designer")
    ui.query("body").classes("bg-slate-50")

    presets = {**get_presets(), **get_elint_presets()}
    default_preset = next(iter(presets.keys()))
    init_chain, init_spec, init_freqs = presets[default_preset]
    baseline_name = "Direct-RF Shelter LNA (L/S-Band)"
    baseline_chain = presets.get(baseline_name, (init_chain,))[0]

    state = WorkbenchState(
        presets=presets,
        preset_name=default_preset,
        chain=init_chain,
        baseline_chain=baseline_chain,
        baseline_preset_label=baseline_name if baseline_name in presets else default_preset,
        spec=init_spec,
        freqs_hz=init_freqs,
        freq_idx=init_freqs.size // 2,
    )
    # Fast startup: hot-path only (<20 ms); inactive tabs compute lazily on visit
    state.recompute_hot_path()

    # Re-entrancy guard when programmatically syncing dependent controls
    syncing_controls = False

    # Control widget references for two-way state sync
    freq_select: ui.select | None = None
    temp_select: ui.select | None = None
    temp_override_badge: ui.badge | None = None
    linearity_select: ui.select | None = None
    ab_baseline_select: ui.select | None = None
    sweep_stage_x_select: ui.select | None = None
    sweep_field_x_select: ui.select | None = None
    sweep_min_x_input: ui.number | None = None
    sweep_max_x_input: ui.number | None = None
    sweep_stage_y_select: ui.select | None = None
    sweep_field_y_select: ui.select | None = None
    sweep_min_y_input: ui.number | None = None
    sweep_max_y_input: ui.number | None = None
    cosite_coupling_input: ui.number | None = None
    cosite_notch_switch: ui.switch | None = None
    cosite_blank_switch: ui.switch | None = None
    df_n_ant_input: ui.number | None = None
    df_n_ch_input: ui.number | None = None
    df_agc_select: ui.select | None = None
    df_skew_input: ui.number | None = None
    df_cal_dir_input: ui.number | None = None
    df_cal_iso_switch: ui.switch | None = None
    df_pingpong_switch: ui.switch | None = None
    df_tdoa_sync_input: ui.number | None = None
    reva_preset_select: ui.select | None = None
    reva_temp_corner_select: ui.select | None = None
    reva_pcb_floor_input: ui.number | None = None
    reva_vswr_switch: ui.switch | None = None

    # Persistent Plotly & table containers (updated in-place via update_figure to preserve zoom)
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

    active_table_groups: dict[str, bool] = {k: True for k in _STAGE_TABLE_GROUPS}

    def _visible_stage_columns() -> list[dict[str, Any]]:
        assert state.table_data is not None
        allowed = {"stage", "fidelity"}
        for grp, cols in _STAGE_TABLE_GROUPS.items():
            if active_table_groups.get(grp, True):
                allowed.update(cols)
        return [c for c in state.table_data.columns if c["name"] in allowed]

    def _sync_dependent_controls() -> None:
        nonlocal syncing_controls
        syncing_controls = True
        try:
            if freq_select is not None:
                freq_select.options = {i: f"{f / 1e6:.1f} MHz" for i, f in enumerate(state.freqs_hz)}
                freq_select.value = state.freq_idx
                freq_select.update()
            if temp_select is not None:
                temp_select.value = state.temp_c
                is_nom = state.conservatism.temp_corner == "nom"
                if is_nom:
                    temp_select.enable()
                else:
                    temp_select.disable()
                temp_select.update()
            if temp_override_badge is not None:
                if state.conservatism.temp_corner == "nom":
                    temp_override_badge.set_visibility(False)
                else:
                    corners = "/".join(f"{t:+.0f}°C" for t in state.effective_temp_corners())
                    temp_override_badge.set_text(f"RevA Corner: {state.conservatism.temp_corner} ({corners})")
                    temp_override_badge.set_visibility(True)
            if linearity_select is not None:
                linearity_select.value = state.conservatism.linearity_mode
                linearity_select.update()
            if reva_preset_select is not None:
                reva_preset_select.value = state.conservatism.preset_name
                reva_preset_select.update()
            if reva_temp_corner_select is not None:
                reva_temp_corner_select.value = state.conservatism.temp_corner
                reva_temp_corner_select.update()
            if reva_pcb_floor_input is not None:
                reva_pcb_floor_input.value = state.conservatism.pcb_isolation_floor_db
                reva_pcb_floor_input.update()
            if reva_vswr_switch is not None:
                reva_vswr_switch.value = state.conservatism.worst_case_vswr_phase
                reva_vswr_switch.update()
            if ab_baseline_select is not None:
                opts = list(state.presets.keys())
                if state.baseline_preset_label not in opts:
                    opts.append(state.baseline_preset_label)
                ab_baseline_select.options = opts
                ab_baseline_select.value = state.baseline_preset_label
                ab_baseline_select.update()

            # Sync Sweep X/Y stage & eligible field selectors
            state.sync_sweep_defaults_for_chain()
            stage_ids = [s.id for s in state.chain.stages]
            stage_map = {s.id: s for s in state.chain.stages}
            if sweep_stage_x_select is not None:
                sweep_stage_x_select.options = stage_ids
                sweep_stage_x_select.value = state.sweep_stage_id
                sweep_stage_x_select.update()
            if sweep_field_x_select is not None and state.sweep_stage_id in stage_map:
                xf = eligible_sweep_fields(stage_map[state.sweep_stage_id])
                sweep_field_x_select.options = {f[0]: f[1] for f in xf} or {"gain_db": "Gain (dB)"}
                sweep_field_x_select.value = state.sweep_field
                sweep_field_x_select.update()
            if sweep_min_x_input is not None:
                sweep_min_x_input.value = state.sweep_min
                sweep_min_x_input.update()
            if sweep_max_x_input is not None:
                sweep_max_x_input.value = state.sweep_max
                sweep_max_x_input.update()

            if sweep_stage_y_select is not None:
                sweep_stage_y_select.options = stage_ids
                sweep_stage_y_select.value = state.sweep_stage_id_2
                sweep_stage_y_select.update()
            if sweep_field_y_select is not None and state.sweep_stage_id_2 in stage_map:
                yf = eligible_sweep_fields(stage_map[state.sweep_stage_id_2])
                sweep_field_y_select.options = {f[0]: f[1] for f in yf} or {"attenuation_db": "DSA Attenuation (dB)"}
                sweep_field_y_select.value = state.sweep_field_2
                sweep_field_y_select.update()
            if sweep_min_y_input is not None:
                sweep_min_y_input.value = state.sweep_min_2
                sweep_min_y_input.update()
            if sweep_max_y_input is not None:
                sweep_max_y_input.value = state.sweep_max_2
                sweep_max_y_input.update()

            # Sync Co-Site controls
            if cosite_coupling_input is not None:
                cosite_coupling_input.value = state.cosite_coupling_db
                cosite_coupling_input.update()
            if cosite_notch_switch is not None:
                cosite_notch_switch.value = state.cosite_notch_enabled
                cosite_notch_switch.update()
            if cosite_blank_switch is not None:
                cosite_blank_switch.value = state.cosite_blanking_enabled
                cosite_blank_switch.update()

            # Sync Coherence array controls
            if df_n_ant_input is not None:
                df_n_ant_input.value = state.df_n_antennas
                df_n_ant_input.update()
            if df_n_ch_input is not None:
                df_n_ch_input.value = state.df_n_channels
                df_n_ch_input.update()
            if df_agc_select is not None:
                df_agc_select.value = state.df_agc_mode
                df_agc_select.update()
            if df_skew_input is not None:
                df_skew_input.value = state.df_clock_skew_ps
                df_skew_input.update()
            if df_cal_dir_input is not None:
                df_cal_dir_input.value = state.df_cal_directivity_db
                df_cal_dir_input.update()
            if df_cal_iso_switch is not None:
                df_cal_iso_switch.value = state.df_cal_ant_isolated
                df_cal_iso_switch.update()
            if df_pingpong_switch is not None:
                df_pingpong_switch.value = state.ping_pong_lo
                df_pingpong_switch.update()
            if df_tdoa_sync_input is not None:
                df_tdoa_sync_input.value = state.df_tdoa_sync_ns
                df_tdoa_sync_input.update()
        finally:
            syncing_controls = False

    # -----------------------------------------------------------------------
    # Right Parameter Edit Drawer (Stages + Antenna + ADC; preserves typing focus)
    # -----------------------------------------------------------------------
    drawer = ui.right_drawer(value=False, bordered=True).classes("bg-white w-96 p-4")

    def _commit_stage_number(stage_id: str, field_name: str, widget: ui.number) -> None:
        raw_val = widget.value
        if raw_val is None:
            return
        stage = next((s for s in state.chain.stages if s.id == stage_id), None)
        if stage is None:
            return
        cur_val = getattr(stage, field_name, None)
        new_val = int(round(float(raw_val))) if field_name == "order" else float(raw_val)
        if cur_val is not None and math.isclose(float(cur_val), float(new_val), rel_tol=1e-9, abs_tol=1e-12):
            return
        try:
            updated = stage.model_copy(update={field_name: new_val})
            state.chain = replace_stage(state.chain, stage_id, updated)
            refresh_hot(rebuild_drawer=False)
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _commit_antenna_field(field_name: str, raw_val: Any) -> None:
        if state.chain.antenna is None or raw_val is None:
            return
        try:
            upd_dict: dict[str, Any] = {field_name: raw_val}
            if field_name == "t_ant_mode" and raw_val == "custom" and state.chain.antenna.t_ant_k is None:
                upd_dict["t_ant_k"] = 290.0
            ant_upd = state.chain.antenna.model_copy(update=upd_dict)
            state.chain = state.chain.model_copy(update={"antenna": ant_upd})
            refresh_hot(rebuild_drawer=(field_name == "t_ant_mode"))
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _commit_adc_field(field_name: str, raw_val: Any) -> None:
        if state.chain.adc is None or raw_val is None:
            return
        try:
            adc_upd = state.chain.adc.model_copy(update={field_name: float(raw_val)})
            state.chain = state.chain.model_copy(update={"adc": adc_upd})
            refresh_hot(rebuild_drawer=False)
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    @ui.refreshable
    def drawer_content() -> None:
        if state.selected_stage_id is None:
            ui.label("Click any stage, Antenna, or ADC card to edit parameters.").classes("text-slate-500")
            return

        if state.selected_stage_id == "__antenna__":
            ant = state.chain.antenna
            if ant is None:
                ui.label("No Antenna defined on this chain.").classes("text-slate-500")
                return
            with ui.row().classes("w-full items-center justify-between"):
                ui.label(f"Antenna: {ant.id}").classes("text-lg font-bold text-cyan-900")
                ui.button(icon="close", on_click=lambda: setattr(drawer, "value", False)).props("flat dense")
            ui.select(
                options=["ieee_290k", "quiet_rural", "residential", "urban", "custom"],
                value=ant.t_ant_mode,
                label="T_ant Model (ITU-R P.372)",
                on_change=lambda e: _commit_antenna_field("t_ant_mode", e.value),
            ).props("outlined dense").classes("w-full mb-2")
            if ant.t_ant_mode == "custom":
                t_in = ui.number(
                    label="Custom T_ant (K)",
                    value=float(ant.t_ant_k or 290.0),
                    min=0.0,
                    max=1e7,
                    step=10.0,
                ).props("outlined dense").classes("w-full mb-2")
                t_in.on("blur", lambda _, w=t_in: _commit_antenna_field("t_ant_k", float(w.value)))
                t_in.on("keydown.enter", lambda _, w=t_in: _commit_antenna_field("t_ant_k", float(w.value)))
            ui.select(
                options=["ieee", "realized"],
                value=ant.gain_type,
                label="Gain Type",
                on_change=lambda e: _commit_antenna_field("gain_type", e.value),
            ).props("outlined dense").classes("w-full mb-2")
            for fn, lbl, lo, hi, step in (
                ("gain_db", "Antenna Gain (dBi)", -30.0, 50.0, 0.5),
                ("vswr", "Antenna VSWR", 1.0, 10.0, 0.1),
            ):
                inp = ui.number(label=lbl, value=float(getattr(ant, fn)), min=lo, max=hi, step=step).props(
                    "outlined dense"
                ).classes("w-full mb-2")
                inp.on("blur", lambda _, f=fn, w=inp: _commit_antenna_field(f, float(w.value)))
                inp.on("keydown.enter", lambda _, f=fn, w=inp: _commit_antenna_field(f, float(w.value)))
            ui.label("Press Enter or click outside a field to commit.").classes("text-[11px] text-slate-500 mt-1")
            return

        if state.selected_stage_id == "__adc__":
            adc = state.chain.adc
            if adc is None:
                ui.label("No ADC defined on this chain.").classes("text-slate-500")
                return
            with ui.row().classes("w-full items-center justify-between"):
                ui.label(f"ADC: {adc.id}").classes("text-lg font-bold text-violet-900")
                ui.button(icon="close", on_click=lambda: setattr(drawer, "value", False)).props("flat dense")
            adc_fields = [
                ("fs_hz", "Sample Rate fs (Hz)", 1e6, 50e9, 1e7),
                ("nsd_dbfs_hz", "NSD (dBFS/Hz)", -180.0, -100.0, 0.5),
                ("sfdr_db", "ADC SFDR (dB)", 40.0, 120.0, 1.0),
                ("dc_power_w", "DC Power (W)", 0.0, 30.0, 0.1),
            ]
            if adc.p_fs_dbm is not None:
                adc_fields.append(("p_fs_dbm", "Full-Scale P_FS (dBm)", -20.0, 30.0, 0.5))
            if adc.v_fs_pp_v is not None:
                adc_fields.append(("v_fs_pp_v", "Die-Pin V_FS,pp (V)", 0.1, 10.0, 0.05))
            for fn, lbl, lo, hi, step in adc_fields:
                inp = ui.number(label=lbl, value=float(getattr(adc, fn)), min=lo, max=hi, step=step).props(
                    "outlined dense"
                ).classes("w-full mb-2")
                inp.on("blur", lambda _, f=fn, w=inp: _commit_adc_field(f, float(w.value)))
                inp.on("keydown.enter", lambda _, f=fn, w=inp: _commit_adc_field(f, float(w.value)))
            ui.label("Press Enter or click outside a field to commit.").classes("text-[11px] text-slate-500 mt-1")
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
        ui.label("Edit values and press Enter or blur to commit (preserves typing focus).").classes(
            "text-[11px] text-slate-500 mb-2"
        )

        # Dynamic numeric editors (commit on blur / Enter; never tear down drawer mid-keystroke)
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
            num_inp = ui.number(
                label=label,
                value=num_val,
                min=lo,
                max=hi,
                step=step,
            ).props("outlined dense").classes("w-full mb-1")
            num_inp.on("blur", lambda _, sid=stage.id, fn=field_name, w=num_inp: _commit_stage_number(sid, fn, w))
            num_inp.on(
                "keydown.enter",
                lambda _, sid=stage.id, fn=field_name, w=num_inp: _commit_stage_number(sid, fn, w),
            )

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
        ]
        if res.mds_elint_dbm is not None and "mds_elint_dbm" in deltas:
            cards.append(("MDS (ELINT)", f"{float(res.mds_elint_dbm[f]):.1f} dBm", deltas["mds_elint_dbm"]))
        cards.extend(
            [
                ("IIP3", f"{float(res.iip3_dbm[f]):+.1f} dBm", deltas["iip3_dbm"]),
                ("SFDR3", f"{float(res.sfdr3_thermal_db[f]):.1f} dB", deltas["sfdr3_thermal_db"]),
                ("DC Power", f"{deltas['dc_power_w'].value_b:.2f} W", deltas["dc_power_w"]),
            ]
        )
        with ui.row().classes("w-full gap-2 flex-wrap"):
            for title_lbl, val_str, md in cards:
                d_color = (
                    "text-emerald-700"
                    if md.improved is True
                    else ("text-red-700" if md.improved is False else "text-slate-500")
                )
                with ui.card().classes("px-3 py-1.5 shadow-sm border border-slate-200 min-w-[124px]"):
                    ui.label(title_lbl).classes("text-[11px] text-slate-500 font-medium")
                    ui.label(val_str).classes("text-sm font-bold text-slate-900")
                    ui.label(f"Δ {md.delta:+.2f} {md.unit}".strip()).classes(f"text-[11px] font-semibold {d_color}")

    @ui.refreshable
    def stage_strip() -> None:
        assert state.result is not None and state.table_data is not None and state.diff_result is not None
        diff_map = {sd.stage_id: sd for sd in state.diff_result.stage_diffs}
        row_map = {r.stage_id: r for r in state.table_data.rows if r.row_kind == "stage"}
        multi_c = state.table_data.multi_corner

        with ui.scroll_area().classes("w-full h-52"):
            with ui.row().classes("flex-nowrap gap-2 items-stretch p-1"):
                if state.chain.antenna is not None:
                    ant = state.chain.antenna
                    sel_ring = " ring-2 ring-blue-500" if state.selected_stage_id == "__antenna__" else ""
                    with (
                        ui.card()
                        .classes(
                            f"w-40 shrink-0 p-2 border-2 border-cyan-600 bg-cyan-50 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500{sel_ring}"
                        )
                        .props('tabindex="0" role="button"')
                        .on("click", lambda: _select_stage("__antenna__"))
                        .on("keydown.enter", lambda: _select_stage("__antenna__"))
                        .on("keydown.space", lambda: _select_stage("__antenna__"))
                    ):
                        ui.label(ant.id).classes("text-xs font-bold text-cyan-900")
                        ui.label(f"antenna ({ant.gain_type})").classes("text-[11px] text-cyan-800")
                        ui.label(f"G={ant.gain_db:+.1f} dBi").classes("text-xs font-semibold")
                        ui.label(f"T_ant={float(state.result.t_ant_sig_k[state.freq_idx]):.0f} K").classes("text-xs")
                        ui.label(f"VSWR={ant.vswr:.2f} | {ant.t_ant_mode}").classes("text-[11px] text-slate-600")

                for st in state.chain.stages:
                    row = row_map.get(st.id)
                    sd = diff_map.get(st.id)
                    k_min = _stage_rollett_k(state.result, st.id)
                    cls = _stage_border_classes(st, row, k_min=k_min)
                    sel_ring = " ring-2 ring-blue-500" if state.selected_stage_id == st.id else ""
                    with (
                        ui.card()
                        .classes(
                            f"w-48 shrink-0 p-2 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500 {cls}{sel_ring}"
                        )
                        .props('tabindex="0" role="button"')
                        .on("click", lambda sid=st.id: _select_stage(sid))
                        .on("keydown.enter", lambda sid=st.id: _select_stage(sid))
                        .on("keydown.space", lambda sid=st.id: _select_stage(sid))
                    ):
                        with ui.row().classes("w-full justify-between items-center no-wrap gap-1"):
                            ui.label(st.id).classes("text-xs font-bold text-slate-900 truncate")
                            ui.badge(st.fidelity.value[:4], color="grey-7").props("dense")
                        ui.label(f"{st.kind}{' [BYP]' if st.bypassed else ''}").classes("text-[11px] text-slate-500")
                        if row is not None and row.oscillation_hazard:
                            ui.label("G_A: NaN (OSC)").classes("text-xs font-bold text-red-700")
                        elif row is not None and row.g_a_db is not None:
                            ga_delta_s = (
                                f" ({sd.g_a_db_delta:+.1f})"
                                if (sd is not None and sd.g_a_db_delta is not None and abs(sd.g_a_db_delta) >= 0.05)
                                else ""
                            )
                            ui.label(f"G_A: {row.g_a_db:+.2f} dB{ga_delta_s}").classes("text-xs font-semibold text-slate-800")
                        else:
                            ui.label("G_A: N/A").classes("text-xs font-semibold text-red-700")

                        if row is not None:
                            nf_s = f"{row.nf_contrib_pct:.1f}%" if row.nf_contrib_pct is not None else "-"
                            ts_s = f"{row.t_sys_contrib_pct:.1f}%" if row.t_sys_contrib_pct is not None else "-"
                            i3_s = f"{row.iip3_contrib_pct:.1f}%" if row.iip3_contrib_pct is not None else "-"
                            ui.label(f"NF:{nf_s} Tsys:{ts_s}").classes("text-[11px] text-slate-700")
                            ui.label(f"IIP3:{i3_s} | {row.dc_power_w or 0.0:.2f}W").classes(
                                "text-[11px] text-slate-700"
                            )
                            if row.oscillation_hazard:
                                ui.label("STATUS: OSC / INVALID").classes("text-[11px] font-bold text-red-700")
                            elif row.p1db_margin_db is not None:
                                tc_s = f" @{row.p1db_corner_c:+.0f}°C" if (multi_c and row.p1db_corner_c is not None) else ""
                                mgn_col = (
                                    "text-red-700"
                                    if row.p1db_margin_db < 0.0
                                    else ("text-amber-700" if row.p1db_margin_db < 3.0 else "text-emerald-700")
                                )
                                ui.label(f"P1dB: {row.p1db_margin_db:+.1f} dB{tc_s}").classes(
                                    f"text-[11px] font-semibold {mgn_col}"
                                )
                            else:
                                ui.label("Linear / Passive").classes("text-[11px] text-slate-500")

                        with ui.row().classes("gap-1 flex-wrap mt-0.5"):
                            if k_min is not None and k_min < 1.0:
                                ui.badge(f"K={k_min:.2f}<1", color="warning").props("dense")
                            if sd is not None and sd.status != "unchanged":
                                ui.badge(sd.status.upper(), color="blue").props("dense")

                if state.chain.adc is not None:
                    adc = state.chain.adc
                    sel_ring = " ring-2 ring-blue-500" if state.selected_stage_id == "__adc__" else ""
                    with (
                        ui.card()
                        .classes(
                            f"w-44 shrink-0 p-2 border-2 border-violet-600 bg-violet-50 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500{sel_ring}"
                        )
                        .props('tabindex="0" role="button"')
                        .on("click", lambda: _select_stage("__adc__"))
                        .on("keydown.enter", lambda: _select_stage("__adc__"))
                        .on("keydown.space", lambda: _select_stage("__adc__"))
                    ):
                        ui.label(adc.id).classes("text-xs font-bold text-violet-900")
                        ui.label(f"adc fs={adc.fs_hz / 1e9:.2f} GHz").classes("text-[11px] text-violet-800")
                        ui.label(f"NSD={adc.nsd_dbfs_hz:.1f} dBFS/Hz").classes("text-xs font-semibold")
                        ui.label(f"SFDR={adc.sfdr_db:.1f} dB").classes("text-xs")
                        ui.label(f"DC={adc.effective_dc_power_w():.2f} W").classes("text-[11px] text-slate-600")

    @ui.refreshable
    def ladder_context_bar() -> None:
        assert state.result is not None
        f_mhz = float(state.freqs_hz[state.freq_idx]) / 1e6
        corners_s = "/".join(f"{t:+.0f}°C" for t in state.effective_temp_corners())
        elint_s = (
            f" | B_det={(1.0 / state.spec.pulse_width_s) / 1e6:.2f} MHz"
            if (state.spec.is_pulsed_elint and state.spec.pulse_width_s)
            else ""
        )
        with ui.row().classes("w-full items-center justify-between bg-slate-100 rounded px-3 py-1.5 mb-2 flex-wrap gap-2"):
            ui.label(
                f"Active: {state.chain.name}  vs  Baseline A: {state.baseline_chain.name} | "
                f"f={f_mhz:.2f} MHz | Corner(s): {corners_s} | Blk={state.max_blocker_dbm:.0f} dBm | "
                f"RBW={state.chain.rbw_hz/1e3:.1f} kHz | RTBW={state.chain.rtbw_hz/1e6:.1f} MHz{elint_s}"
            ).classes("text-xs font-medium text-slate-700")
            with ui.row().classes("items-center gap-3"):
                ui.switch(
                    "Show Baseline A Overlay",
                    value=state.show_baseline_overlay_tab1,
                    on_change=lambda e: (
                        setattr(state, "show_baseline_overlay_tab1", bool(e.value)),
                        refresh_display(),
                    ),
                ).props("dense")
                if state.result.corner_results:
                    corner_opts: dict[str, str] = {"auto": "Envelope (Worst Noise / Worst Blk)"}
                    for tc in sorted(state.result.corner_results.keys()):
                        corner_opts[str(tc)] = f"Single Corner {tc:+.0f}°C"
                    cur_v = "auto" if state.ladder_corner_c is None else str(state.ladder_corner_c)
                    ui.select(
                        options=corner_opts,
                        value=cur_v if cur_v in corner_opts else "auto",
                        label="Ladder Corner",
                        on_change=lambda e: (
                            setattr(state, "ladder_corner_c", None if e.value == "auto" else float(e.value)),
                            refresh_display(),
                        ),
                    ).props("outlined dense").classes("w-56")

    @ui.refreshable
    def warnings_panel() -> None:
        if not state.warnings:
            ui.label("No active AuditWarnings.").classes("text-xs text-emerald-700")
            return
        ui.label(f"{len(state.warnings)} unique AuditWarning(s) across evaluated solvers:").classes(
            "text-xs font-semibold text-slate-700 mb-1"
        )
        for w in state.warnings:
            color = "red" if w.severity.value == "critical" else ("amber" if w.severity.value == "warning" else "blue")
            with ui.row().classes("w-full items-center gap-2 py-0.5"):
                ui.badge(w.code, color=color).props("dense")
                if w.stage_id:
                    ui.badge(w.stage_id, color="grey-7").props("dense outline")
                ui.label(w.message).classes("text-xs text-slate-700")

    @ui.refreshable
    def budget_summary_panel() -> None:
        if "budget" in state.tab_errors:
            ui.label(f"Budget solver error: {state.tab_errors['budget']}").classes("text-xs text-red-700")
            return
        if state.budget is None:
            ui.label("Open Budget tab to compute top-down band envelopes.").classes("text-xs text-slate-500")
            return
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
    def sweep_status_banner() -> None:
        corners_s = "/".join(f"{t:+.0f}°C" for t in state.effective_temp_corners())
        if state.sweep_result is None:
            ui.label(
                f"Click 'Run Sweep' to evaluate under active conditions "
                f"(T={corners_s}, {state.conservatism.preset_name}/{state.conservatism.linearity_mode}, "
                f"Blk={state.max_blocker_dbm:.0f} dBm)."
            ).classes("text-xs text-slate-600 mb-2")
        elif state.is_sweep_stale():
            with ui.row().classes("items-center gap-2 bg-amber-50 border border-amber-300 rounded px-3 py-1.5 mb-2"):
                ui.badge("STALE SWEEP", color="warning").props("dense")
                ui.label(
                    "Active chain or evaluation conditions changed since this sweep ran. Click 'Run Sweep' to update."
                ).classes("text-xs text-amber-900")
        else:
            ui.label(
                f"Sweep synchronized with active design @ f={float(state.freqs_hz[state.freq_idx])/1e6:.2f} MHz "
                f"(T={corners_s}, {state.conservatism.preset_name}/{state.conservatism.linearity_mode}, "
                f"Blk={state.max_blocker_dbm:.0f} dBm)."
            ).classes("text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded px-3 py-1 mb-2")

    @ui.refreshable
    def spur_lead_panel() -> None:
        if "spurs" in state.tab_errors:
            ui.label(f"Spurs error: {state.tab_errors['spurs']}").classes("text-xs text-red-700")
            return
        if state.spur_result is None:
            return
        sr = state.spur_result
        min_fix = float(np.nanmin(sr.fixed_spur_sfdr_db)) if sr.fixed_spur_sfdr_db.size else float("nan")
        min_eff = float(np.nanmin(sr.effective_sfdr_db)) if sr.effective_sfdr_db.size else float("nan")
        ibs_hits = [w for w in sr.warnings if "IBS" in w.code]
        dith_hits = [w for w in sr.warnings if "DITHER" in w.code]
        with ui.row().classes("w-full gap-2 flex-wrap mb-2 items-center"):
            for lbl, val in (
                ("Worst Fixed-Spur SFDR", f"{min_fix:.1f} dB" if math.isfinite(min_fix) else "N/A"),
                ("Worst Effective SFDR", f"{min_eff:.1f} dB" if math.isfinite(min_eff) else "N/A"),
                ("In-RTBW Spurs", f"{len(sr.in_band_spurs)} (of {len(sr.spurs)} total)"),
                ("PLL IBS Collisions", str(len(ibs_hits))),
                ("Dither Collisions", str(len(dith_hits))),
            ):
                with ui.card().classes("px-3 py-1.5 border border-slate-200 min-w-[130px]"):
                    ui.label(lbl).classes("text-[11px] text-slate-500")
                    ui.label(val).classes("text-sm font-bold text-slate-900")
        if len(sr.in_band_spurs) > 40:
            ui.label(
                f"Showing worst 40 of {len(sr.in_band_spurs)} in-RTBW spurs (sorted by rejection severity)."
            ).classes("text-xs text-amber-800")

    @ui.refreshable
    def lpi_lead_panel() -> None:
        if "lpi" in state.tab_errors:
            ui.label(f"LPI audit error: {state.tab_errors['lpi']}").classes("text-xs text-red-700")
            return
        if state.lpi_result is None:
            return
        lr = state.lpi_result
        if not lr.emissions or not math.isfinite(lr.worst_case_emission_dbm):
            ui.label(
                "No active LO or ADC clock emitters detected on this chain (LPI radiation N/A)."
            ).classes("text-xs text-slate-600 bg-slate-100 rounded p-2 mb-2")
            return
        worst_em = max(lr.emissions, key=lambda e: e.antenna_emission_dbm)
        mgn = lr.max_lpi_dbm - worst_em.antenna_emission_dbm
        clamped = any(e.oob_s12_clamped for e in lr.emissions)
        with ui.row().classes("w-full gap-2 flex-wrap mb-2 items-center"):
            for lbl, val in (
                ("Worst Emission", f"{worst_em.antenna_emission_dbm:+.1f} dBm"),
                ("LPI Limit Margin", f"{mgn:+.1f} dB ({'PASS' if mgn >= 0 else 'FAIL'})"),
                ("Governing State / Emitter", f"{worst_em.state_name} / {worst_em.emitter_id}"),
                ("Frequency", f"{worst_em.freq_hz / 1e9:.3f} GHz"),
                ("OOB S12 Clamped", "YES (Bounding Floor)" if clamped else "NO"),
            ):
                with ui.card().classes("px-3 py-1.5 border border-slate-200 min-w-[140px]"):
                    ui.label(lbl).classes("text-[11px] text-slate-500")
                    ui.label(val).classes("text-sm font-bold text-slate-900")
        for w in lr.warnings[:5]:
            ui.label(f"[{w.code}] {w.message}").classes("text-xs text-amber-800")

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
        with ui.row().classes("gap-2 mb-2 flex-wrap"):
            ui.button(
                "Download Active-Path SVG",
                icon="download",
                on_click=lambda s=svg_str: ui.download(
                    s.encode("utf-8"), filename=_safe_filename(state.chain.name, "_active_chain.svg")
                ),
            ).props("outline dense")
            ui.button(
                "Download System SVG",
                icon="download",
                on_click=lambda s=sys_svg_str: ui.download(
                    s.encode("utf-8"), filename=_safe_filename(state.chain.name, "_system_diagram.svg")
                ),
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
        ui.label(f"Generated Python Override (relative to Baseline A: '{state.baseline_chain.name}'):").classes(
            "text-sm font-semibold mt-3"
        )
        ui.code(snippet, language="python").classes("w-full")

    @ui.refreshable
    def cosite_kpi_panel() -> None:
        if "cosite" in state.tab_errors:
            ui.label(f"Co-Site solver error: {state.tab_errors['cosite']}").classes(
                "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mb-2"
            )
            return
        if state.cosite_result is None:
            return
        cr = state.cosite_result
        rm = cr.reciprocal_mixing
        f = state.freq_idx
        eval_t = (
            ", ".join(f"{t:+.0f}°C" for t in cr.eval_identity.temp_corners_c)
            if cr.eval_identity
            else f"{state.temp_c:+.0f}°C"
        )
        ui.label(
            f"Evaluated Co-Site Scenario: '{cr.profile_name}' | T={eval_t} | "
            f"Coupling={state.cosite_coupling_db:.1f} dB | Notch={'ON' if state.cosite_notch_enabled else 'OFF'} | "
            f"Blanking={'ON' if state.cosite_blanking_enabled else 'OFF'}"
        ).classes("text-xs text-slate-700 bg-slate-100 rounded px-3 py-1 mb-2")
        cards = [
            ("Survivable", "PASS" if cr.survivable else "FAIL"),
            ("Recip NF Deg", f"{float(rm.nf_deg_recip_db[f]):+.2f} dB"),
            ("Total Desense", f"{float(rm.total_desense_db[f]):+.2f} dB"),
            ("POI Loss", f"{cr.poi_loss_frac * 100:.1f} %"),
            ("Compression", "YES" if cr.any_in_compression else "NO"),
        ]
        with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
            for lbl, val in cards:
                with ui.card().classes("px-3 py-1.5 border border-slate-200 min-w-[128px]"):
                    ui.label(lbl).classes("text-[11px] text-slate-500")
                    ui.label(val).classes("text-sm font-bold text-slate-900")
        n_harm_tot = len(cr.tx_harmonic_spurs) + len(cr.rx_harmonic_spurs) + len(cr.oob_imd_products)
        if n_harm_tot > 30:
            ui.label(
                f"Harmonic/IMD table below shows top 30 of {n_harm_tot} products (in-RTBW & highest level first)."
            ).classes("text-xs text-amber-800")
        for w in cr.warnings[:6]:
            color = "red" if w.severity.value == "critical" else ("amber" if w.severity.value == "warning" else "blue")
            with ui.row().classes("items-center gap-2 py-0.5"):
                ui.badge(w.code, color=color).props("dense")
                ui.label(w.message).classes("text-xs text-slate-700")

    @ui.refreshable
    def coherence_kpi_panel() -> None:
        if "coherence" in state.tab_errors:
            ui.label(f"Coherence solver error: {state.tab_errors['coherence']}").classes(
                "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mb-2"
            )
            return
        if state.coherence_result is None or state.scan_budget is None or state.tdoa_budget is None:
            return
        coh = state.coherence_result
        sb = state.scan_budget
        tb = state.tdoa_budget
        f = state.freq_idx
        eval_t = (
            ", ".join(f"{t:+.0f}°C" for t in coh.eval_identity.temp_corners_c)
            if coh.eval_identity
            else f"{state.temp_c:+.0f}°C"
        )
        d_lam = float(coh.d_over_lambda[f]) if coh.d_over_lambda.size > f else 0.0
        ui.label(
            f"Effective Array: {state.df_n_antennas} Ant / {state.df_n_channels} Ch | "
            f"d={state.df_baseline_m:.2f} m (d/λ={d_lam:.2f} @ {float(state.freqs_hz[f])/1e6:.1f} MHz) | "
            f"P_sig={state.df_signal_power_dbm:.1f} dBm | T={eval_t}"
        ).classes("text-xs text-slate-700 bg-slate-100 rounded px-3 py-1 mb-2")
        cards = [
            ("Total AOA RMS", f"{float(coh.aoa_total_rms_deg[f]):.2f} deg"),
            (
                "Cal RX / Ant / Hdg",
                f"{float(coh.aoa_rx_calibrated_deg[f]):.2f} / {float(coh.aoa_antenna_manifold_deg[f]):.2f} / {float(coh.aoa_heading_alignment_deg[f]):.2f}°",
            ),
            ("SNR CRLB AOA", f"{float(coh.aoa_snr_crlb_deg[f]):.2f} deg"),
            ("Cal Refl Bias", f"+/-{float(coh.cal_directivity_bias_deg[f]):.2f} deg"),
            ("Scan Rate", f"{sb.scan_rate_thz_s:.2f} THz/s"),
            ("TDOA Range Err", f"{float(tb.range_diff_error_m[f]):.1f} m"),
        ]
        with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
            for lbl, val in cards:
                with ui.card().classes("px-3 py-1.5 border border-slate-200 min-w-[136px]"):
                    ui.label(lbl).classes("text-[11px] text-slate-500")
                    ui.label(val).classes("text-sm font-bold text-slate-900")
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
        with ui.row().classes("items-center justify-between w-full mt-2"):
            ui.label("Multi-Channel Coherence, LOTree & CalTree Topology (Pure-Python SVG):").classes(
                "text-sm font-semibold"
            )
            ui.button(
                "Download Multi-Channel SVG",
                icon="download",
                on_click=lambda s=svg_mc: ui.download(
                    s.encode("utf-8"),
                    filename=_safe_filename(state.channel_array.id if state.channel_array else state.chain.name, "_multichannel.svg"),
                ),
            ).props("outline dense")
        with ui.scroll_area().classes("w-full border border-slate-200 rounded bg-white p-2"):
            ui.html(svg_mc, sanitize=False)

    @ui.refreshable
    def reva_summary_panel() -> None:
        if "reva" in state.tab_errors:
            ui.label(f"Rev A solver error: {state.tab_errors['reva']}").classes("text-xs text-red-700")
            return
        if state.evb_span_notice:
            ui.label(state.evb_span_notice).classes(
                "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2"
            )
        if state.compliance_result is not None:
            cr = state.compliance_result
            c_col = (
                "green"
                if cr.overall_status == ComplianceStatus.PASS
                else (
                    "red"
                    if cr.overall_status
                    in (ComplianceStatus.FAIL, ComplianceStatus.INVALID, ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH)
                    else "amber"
                )
            )
            with ui.row().classes("items-center gap-2 mt-1 mb-1 flex-wrap"):
                ui.label("Unified Requirements Compliance:").classes("text-sm font-bold text-slate-800")
                ui.badge(cr.overall_status.value, color=c_col)
                ui.badge(f"Active MC: N={state.mc_trials_active}", color="blue-grey").props("outline dense")
            comp_cols = [
                {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                {"name": "conditions", "label": "Evaluated vs. Required Conditions", "field": "conditions", "align": "left"},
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
                    "conditions": f"Eval: {r.evaluated_conditions} | Req: {r.required_conditions}",
                    "nominal": f"{r.nominal_value:.2f} {r.unit}"
                    if (r.nominal_value is not None and math.isfinite(r.nominal_value))
                    else "-",
                    "margin": f"{r.nominal_margin:+.2f} {r.margin_unit}"
                    if (r.nominal_margin is not None and math.isfinite(r.nominal_margin))
                    else "-",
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
            ub_txt = (
                f" | 95% fail UB <= {mc.empirical_failure_upper_95_pct:.2f}%"
                if mc.empirical_failure_upper_95_pct is not None
                else ""
            )
            ui.label(
                f"Monte Carlo Yield Provenance: [{mc.uncertainty_regime}] N={mc.n_trials} | "
                f"Corners={mc.temp_corners_c} C | Criteria=[{crit}]{ub_txt} | {mc.dependence_assumption}"
            ).classes("text-xs text-slate-700 bg-blue-50 border border-blue-200 rounded p-2 mb-2")

        if state.rail_rollup is not None:
            ui.label(
                f"Supply-Rail Power Tree (Load={state.rail_rollup.total_load_power_w:.2f} W | "
                f"Reg Loss={state.rail_rollup.total_regulator_loss_w:.2f} W | "
                f"Input={state.rail_rollup.total_input_power_w:.2f} W | x{state.rail_rollup.channel_multiplier} ch)"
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

    # -----------------------------------------------------------------------
    # Scoped Tab Visual Updaters (Zero wasted work on hidden tabs)
    # -----------------------------------------------------------------------
    def _update_active_tab_visuals() -> None:
        assert state.result is not None and state.table_data is not None and state.diff_result is not None
        tab = state.active_tab

        if tab == "ladder":
            ladder_context_bar.refresh()
            if ladder_plot is not None:
                ladder_plot.update_figure(
                    plot_level_ladder(
                        state.chain,
                        state.result,
                        freq_idx=state.freq_idx,
                        max_blocker_dbm=state.max_blocker_dbm,
                        diff_result=state.diff_result,
                        show_baseline_overlay=state.show_baseline_overlay_tab1,
                        corner_temp_c=state.ladder_corner_c,
                    )
                )
            if stage_table_el is not None:
                stage_table_el.columns = _visible_stage_columns()
                stage_table_el.rows = state.table_data.to_dict_rows()
                stage_table_el.update()
            warnings_panel.refresh()

        elif tab == "budget":
            state.ensure_domain("budget")
            state.ensure_domain("spurs")
            budget_summary_panel.refresh()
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

        elif tab == "ab":
            if ab_ladder_plot is not None:
                ab_ladder_plot.update_figure(
                    plot_level_ladder(
                        state.chain,
                        state.result,
                        freq_idx=state.freq_idx,
                        max_blocker_dbm=state.max_blocker_dbm,
                        diff_result=state.diff_result,
                        show_baseline_overlay=True,
                        corner_temp_c=state.ladder_corner_c,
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

        elif tab == "sweep":
            sweep_status_banner.refresh()
            if sweep_plot is not None and state.sweep_result is not None and not state.is_sweep_stale():
                f_idx = min(state.freq_idx, state.sweep_result.freqs_hz.size - 1)
                if isinstance(state.sweep_result, Sweep2DResult):
                    sweep_plot.update_figure(
                        plot_sweep_2d(state.sweep_result, metric=state.sweep_2d_metric, ref_freq_idx=f_idx)
                    )
                else:
                    sweep_plot.update_figure(plot_sweep_1d(state.sweep_result, ref_freq_idx=f_idx))

        elif tab == "agc":
            state.ensure_domain("agc")
            if agc_plot is not None and state.agc_tracking is not None:
                agc_plot.update_figure(plot_agc_sweep(state.agc_tracking, state.agc_frozen))

        elif tab == "spurs":
            state.ensure_domain("spurs")
            spur_lead_panel.refresh()
            if spur_plot is not None and state.spur_result is not None:
                spur_plot.update_figure(plot_spur_map(state.spur_result))
            if spur_table_el is not None and state.spur_result is not None:
                ordered_spurs = sorted(state.spur_result.in_band_spurs, key=lambda s: s.rejection_dbc)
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
                    for sp in ordered_spurs[:40]
                ]
                spur_table_el.update()

        elif tab == "lpi":
            state.ensure_domain("lpi")
            lpi_lead_panel.refresh()
            if lpi_plot is not None and state.lpi_result is not None:
                lpi_plot.update_figure(plot_lpi_spectrum(state.lpi_result))

        elif tab == "cosite":
            state.ensure_domain("cosite")
            cosite_kpi_panel.refresh()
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
                h_raw: list[tuple[int, float, dict[str, str]]] = []
                for s in (*state.cosite_result.tx_harmonic_spurs, *state.cosite_result.rx_harmonic_spurs):
                    h_raw.append(
                        (
                            0 if s.in_rtbw else 1,
                            -float(s.level_at_ant_dbm),
                            {
                                "origin": s.source_origin.upper(),
                                "source": s.stage_id or s.blocker_id,
                                "order": f"HD{s.harmonic_order}",
                                "freq_mhz": f"{s.f_folded_hz / 1e6:.2f}",
                                "ant_dbm": f"{s.level_at_ant_dbm:+.1f}",
                                "in_rtbw": "YES" if s.in_rtbw else "NO",
                            },
                        )
                    )
                for p in state.cosite_result.oob_imd_products:
                    h_raw.append(
                        (
                            0 if p.in_rtbw else 1,
                            -float(p.p_ant_equiv_coh_dbm),
                            {
                                "origin": "RX_IMD",
                                "source": p.pair_id,
                                "order": f"IM{p.order}",
                                "freq_mhz": f"{p.f_folded_hz / 1e6:.2f}",
                                "ant_dbm": f"{p.p_ant_equiv_coh_dbm:+.1f}",
                                "in_rtbw": "YES" if p.in_rtbw else "NO",
                            },
                        )
                    )
                h_raw.sort(key=lambda t: (t[0], t[1]))
                cosite_harm_table_el.rows = [t[2] for t in h_raw[:30]]
                cosite_harm_table_el.update()

        elif tab == "coherence":
            state.ensure_domain("coherence")
            coherence_kpi_panel.refresh()
            if coherence_plot is not None and state.coherence_result is not None:
                coherence_plot.update_figure(
                    plot_aoa_tdoa_breakdown(
                        state.coherence_result,
                        snr_sweep=state.aoa_snr_sweep,
                        tdoa_budget=state.tdoa_budget,
                    )
                )
            multich_svg_panel.refresh()

        elif tab == "reva":
            state.ensure_domain("reva")
            reva_summary_panel.refresh()
            if tornado_plot is not None and state.tornado_result is not None:
                tornado_plot.update_figure(plot_tornado_risk(state.tornado_result))
            if mc_plot is not None and state.mc_result is not None:
                mc_plot.update_figure(plot_monte_carlo_distributions(state.mc_result, metric=state.reva_target_metric))

        elif tab == "svg":
            svg_export_panel.refresh()

    def refresh_display() -> None:
        """Display-only refresh (<10 ms): zero cascade calls, updates active tab & strips."""
        state.recompute_display_slice()
        kpi_strip.refresh()
        stage_strip.refresh()
        _update_active_tab_visuals()

    def refresh_hot(*, rebuild_drawer: bool = True, sync_controls: bool = False) -> None:
        """Hot-path refresh (<100 ms): primary cascade + active tab only."""
        state.recompute_hot_path()
        if sync_controls:
            _sync_dependent_controls()
        kpi_strip.refresh()
        stage_strip.refresh()
        if rebuild_drawer:
            drawer_content.refresh()
        _update_active_tab_visuals()

    # -----------------------------------------------------------------------
    # Action Callbacks
    # -----------------------------------------------------------------------
    def _select_stage(stage_id: str) -> None:
        state.selected_stage_id = stage_id
        drawer.value = True
        stage_strip.refresh()
        drawer_content.refresh()

    def _apply_stage_replace(new_stage: RFNode) -> None:
        state.chain = replace_stage(state.chain, new_stage.id, new_stage)
        refresh_hot(rebuild_drawer=True, sync_controls=True)

    def _do_bypass(stage_id: str, bypassed: bool) -> None:
        state.chain = bypass_stage(state.chain, stage_id, bypassed=bypassed)
        refresh_hot(rebuild_drawer=True, sync_controls=True)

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
        refresh_hot(rebuild_drawer=True, sync_controls=True)

    def _insert_pad_before(stage_id: str) -> None:
        existing = {s.id for s in state.chain.stages}
        idx = 1
        while f"pad_{idx}" in existing:
            idx += 1
        pad = GenericDSA(f"pad_{idx}", attenuation_db=3.0, min_loss_db=0.0, step_db=0.5)
        state.chain = insert_stage(state.chain, stage_id, pad)
        refresh_hot(rebuild_drawer=True, sync_controls=True)

    def _delete_stage(stage_id: str) -> None:
        new_stages = [s for s in state.chain.stages if s.id != stage_id]
        state.chain = state.chain.model_copy(update={"stages": new_stages})
        if state.selected_stage_id == stage_id:
            state.selected_stage_id = None
            drawer.value = False
        refresh_hot(rebuild_drawer=True, sync_controls=True)

    def _switch_preset(name: str) -> None:
        if syncing_controls or name not in state.presets:
            return
        prev = (
            state.preset_name,
            state.chain,
            state.spec,
            state.freqs_hz,
            state.freq_idx,
            state.selected_stage_id,
            state.ladder_corner_c,
        )
        try:
            ch, sp, freqs = state.presets[name]
            state.preset_name = name
            state.chain = ch
            state.spec = sp
            state.freqs_hz = freqs
            state.freq_idx = freqs.size // 2
            state.selected_stage_id = None
            state.ladder_corner_c = None
            state.sweep_result = None
            state.sweep_source_key = None
            state.pending_synthesis_result = None
            state.pending_synthesis_source_digest = None
            state.tab_errors.clear()
            state.sync_array_defaults_for_spec()
            state.sync_sweep_defaults_for_chain()
            state.recompute_hot_path()
        except Exception as exc:
            (
                state.preset_name,
                state.chain,
                state.spec,
                state.freqs_hz,
                state.freq_idx,
                state.selected_stage_id,
                state.ladder_corner_c,
            ) = prev
            ui.notify(f"Failed to load preset '{name}': {exc}", type="negative")
            return
        drawer.value = False
        _sync_dependent_controls()
        kpi_strip.refresh()
        stage_strip.refresh()
        drawer_content.refresh()
        _update_active_tab_visuals()

    def _synthesize_multiband() -> None:
        try:
            state.ensure_domain("budget")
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
                state.pending_synthesis_source_digest = None
                state.chain = synth.synthesized_chain
                refresh_hot(rebuild_drawer=True, sync_controls=True)
                ui.notify(
                    f"Synthesized FEASIBLE multi-band gain across {len(band_specs)} band(s): {synth.parameter_values}",
                    type="positive",
                )
            else:
                src_digest, _ = build_chain_digest(state.chain)
                state.pending_synthesis_result = synth
                state.pending_synthesis_source_digest = src_digest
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
        curr_digest, _ = build_chain_digest(state.chain)
        if state.pending_synthesis_source_digest and curr_digest != state.pending_synthesis_source_digest:
            state.pending_synthesis_result = None
            state.pending_synthesis_source_digest = None
            budget_summary_panel.refresh()
            ui.notify("Discarded stale synthesis candidate (chain changed after synthesis).", type="warning")
            return
        state.chain = state.pending_synthesis_result.synthesized_chain
        state.pending_synthesis_result = None
        state.pending_synthesis_source_digest = None
        refresh_hot(rebuild_drawer=True, sync_controls=True)
        ui.notify("Adopted INFEASIBLE synthesis candidate into active chain.", type="warning")

    def _discard_pending_synthesis() -> None:
        state.pending_synthesis_result = None
        state.pending_synthesis_source_digest = None
        budget_summary_panel.refresh()
        ui.notify("Discarded infeasible synthesis candidate.", type="info")

    def _apply_suggested(arch_kind: str) -> None:
        for sug in suggest_architectures(state.spec, antenna=state.chain.antenna, adc=state.chain.adc):
            if sug.architecture_kind == arch_kind:
                state.chain = sug.chain
                refresh_hot(rebuild_drawer=True, sync_controls=True)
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
                temp_c=state.effective_temp_c(),
                linearity_mode=state.conservatism.linearity_mode,
                conservatism=state.conservatism,
            )
            state.chain = lvl.leveled_chain
            refresh_hot(rebuild_drawer=True, sync_controls=True)
            ui.notify(
                f"Leveled {lvl.stage_id}.{lvl.parameter_name}: {lvl.old_value:.2f} -> {lvl.new_value:.2f} "
                f"(min ADC load {lvl.min_achieved_loading_db:+.2f} dB)",
                type="positive" if lvl.converged else "warning",
            )
        except Exception as exc:
            ui.notify(f"Leveler error: {exc}", type="negative")

    async def _copy_to_clipboard(text: str) -> None:
        try:
            ok = await ui.run_javascript(
                f"navigator.clipboard ? navigator.clipboard.writeText({json.dumps(text)}).then(() => true, () => false) : false",
                timeout=3.0,
            )
            if ok:
                ui.notify("Copied Python override snippet to clipboard.", type="positive")
            else:
                ui.notify(
                    "Browser clipboard unavailable (requires HTTPS/localhost). Copy from 'SVG & Code Export' tab.",
                    type="warning",
                )
        except Exception as exc:
            ui.notify(f"Clipboard copy failed: {exc}", type="warning")

    def _set_conservatism_preset(preset_name: str) -> None:
        if syncing_controls:
            return
        state.conservatism = ConservatismConfig.from_preset(preset_name)  # type: ignore[arg-type]
        state.linearity_mode = state.conservatism.linearity_mode
        state.ladder_corner_c = None
        refresh_hot(rebuild_drawer=False, sync_controls=True)

    def _run_mc_1000() -> None:
        eff_limits = resolve_report_spec_limits(state.spec, None)
        state.mc_trials_active = 1000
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
        state.ensure_domain("spurs")
        state.ensure_domain("lpi")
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
        state._refresh_aggregated_warnings()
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

    def _on_sweep_stage_change(axis: Literal["x", "y"], stage_id: str) -> None:
        if syncing_controls:
            return
        st = next((s for s in state.chain.stages if s.id == stage_id), None)
        if st is None:
            return
        elig = eligible_sweep_fields(st)
        if axis == "x":
            state.sweep_stage_id = stage_id
            if elig:
                state.sweep_field, _, state.sweep_min, state.sweep_max, _ = elig[0]
        else:
            state.sweep_stage_id_2 = stage_id
            if elig:
                alt = [f for f in elig if (stage_id, f[0]) != (state.sweep_stage_id, state.sweep_field)]
                pick = (alt or elig)[0]
                state.sweep_field_2, _, state.sweep_min_2, state.sweep_max_2, _ = pick
        _sync_dependent_controls()

    def _on_sweep_field_change(axis: Literal["x", "y"], fname: str) -> None:
        if syncing_controls:
            return
        sid = state.sweep_stage_id if axis == "x" else state.sweep_stage_id_2
        st = next((s for s in state.chain.stages if s.id == sid), None)
        if axis == "x":
            state.sweep_field = fname
            if st is not None:
                match = next((f for f in eligible_sweep_fields(st) if f[0] == fname), None)
                if match:
                    state.sweep_min, state.sweep_max = match[2], match[3]
        else:
            state.sweep_field_2 = fname
            if st is not None:
                match = next((f for f in eligible_sweep_fields(st) if f[0] == fname), None)
                if match:
                    state.sweep_min_2, state.sweep_max_2 = match[2], match[3]
        _sync_dependent_controls()

    def _run_sweep() -> None:
        if sweep_plot is None:
            return
        try:
            state.ensure_domain("budget")
            elint = state.active_elint_kwargs()
            vals = np.linspace(float(state.sweep_min), float(state.sweep_max), int(state.sweep_steps))
            if state.sweep_2d_enabled:
                if (state.sweep_stage_id, state.sweep_field) == (state.sweep_stage_id_2, state.sweep_field_2):
                    ui.notify("2D Sweep X and Y axes must target different stage/parameter pairs.", type="negative")
                    return
                vals2 = np.linspace(float(state.sweep_min_2), float(state.sweep_max_2), int(state.sweep_steps_2))
                sw2 = sweep_2d(
                    state.chain,
                    (state.sweep_stage_id, state.sweep_field),
                    vals,
                    (state.sweep_stage_id_2, state.sweep_field_2),
                    vals2,
                    state.freqs_hz,
                    max_blocker_dbm=state.max_blocker_dbm,
                    linearity_mode=state.conservatism.linearity_mode,
                    temp_c=state.effective_temp_c(),
                    spec=state.spec,
                    budget=state.budget,
                    conservatism=state.conservatism,
                    **elint,
                )
                state.sweep_result = sw2
                state.sweep_source_key = state.primary_eval_key()
                sweep_plot.update_figure(
                    plot_sweep_2d(sw2, metric=state.sweep_2d_metric, ref_freq_idx=state.freq_idx)
                )
            else:
                sw = sweep(
                    state.chain,
                    (state.sweep_stage_id, state.sweep_field),
                    vals,
                    state.freqs_hz,
                    max_blocker_dbm=state.max_blocker_dbm,
                    linearity_mode=state.conservatism.linearity_mode,
                    temp_c=state.effective_temp_c(),
                    spec=state.spec,
                    budget=state.budget,
                    conservatism=state.conservatism,
                    **elint,
                )
                state.sweep_result = sw
                state.sweep_source_key = state.primary_eval_key()
                assert isinstance(sw, Sweep1DResult)
                sweep_plot.update_figure(plot_sweep_1d(sw, ref_freq_idx=state.freq_idx))
            sweep_status_banner.refresh()
        except Exception as exc:
            ui.notify(f"Sweep error: {exc}", type="negative")

    def _download_pdr_cdr_report() -> None:
        try:
            # Ensure all diagnostic domains are freshly computed for the active revision
            state.recompute(full=True)
            html_doc = generate_pdr_cdr_report(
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
                channel_array=state.channel_array,
                allow_alternate_phase3_scenarios=True,
                max_blocker_dbm=state.max_blocker_dbm,
                ref_freq_idx=state.freq_idx,
            )
            ui.download(
                html_doc.encode("utf-8"),
                filename=_safe_filename(state.chain.name, "_pdr_cdr_report.html"),
            )
        except Exception as exc:
            ui.notify(f"Report generation error: {exc}", type="negative")

    def _on_tab_change(tab_name: str) -> None:
        state.active_tab = tab_name
        _update_active_tab_visuals()

    # -----------------------------------------------------------------------
    # Header Toolbar (Compact, synchronized, zero wrapping clutter at 1440px)
    # -----------------------------------------------------------------------
    with ui.header().classes("bg-slate-900 text-white px-3 py-1.5 items-center justify-between flex-wrap gap-2"):
        with ui.row().classes("items-center gap-2 flex-wrap"):
            ui.label("corede").classes("text-lg font-bold tracking-tight mr-1")
            ui.select(
                options=list(presets.keys()),
                value=state.preset_name,
                label="Preset",
                on_change=lambda e: _switch_preset(str(e.value)),
            ).props("dark outlined dense").classes("w-64")
            freq_select = ui.select(
                options={i: f"{f / 1e6:.1f} MHz" for i, f in enumerate(state.freqs_hz)},
                value=state.freq_idx,
                label="Freq",
                on_change=lambda e: (
                    None
                    if syncing_controls
                    else (setattr(state, "freq_idx", int(e.value)), refresh_display())
                ),
            ).props("dark outlined dense").classes("w-28")
            temp_select = ui.select(
                options={-40.0: "-40°C", 25.0: "+25°C", 85.0: "+85°C"},
                value=state.temp_c,
                label="Temp",
                on_change=lambda e: (
                    None
                    if syncing_controls
                    else (setattr(state, "temp_c", float(e.value)), refresh_hot(rebuild_drawer=False))
                ),
            ).props("dark outlined dense").classes("w-24")
            temp_override_badge = ui.badge("", color="amber-8").props("dense")
            temp_override_badge.set_visibility(False)
            blk_inp = ui.number(
                label="Blk (dBm)",
                value=state.max_blocker_dbm,
                min=-90.0,
                max=20.0,
                step=2.0,
            ).props("dark outlined dense").classes("w-24")
            blk_inp.on(
                "blur",
                lambda _, w=blk_inp: (
                    setattr(state, "max_blocker_dbm", float(w.value)) if w.value is not None else None,
                    refresh_hot(rebuild_drawer=False),
                ),
            )
            blk_inp.on(
                "keydown.enter",
                lambda _, w=blk_inp: (
                    setattr(state, "max_blocker_dbm", float(w.value)) if w.value is not None else None,
                    refresh_hot(rebuild_drawer=False),
                ),
            )
            linearity_select = ui.select(
                options={"coherent": "Coherent IIP3", "incoherent": "Incoherent IIP3"},
                value=state.conservatism.linearity_mode,
                label="Linearity",
                on_change=lambda e: (
                    None
                    if syncing_controls
                    else (
                        setattr(state, "linearity_mode", e.value),
                        setattr(
                            state,
                            "conservatism",
                            state.conservatism.model_copy(update={"linearity_mode": e.value}),
                        ),
                        refresh_hot(rebuild_drawer=False, sync_controls=True),
                    )
                ),
            ).props("dark outlined dense").classes("w-36")

        with ui.row().classes("items-center gap-1.5 flex-wrap"):
            # Chain RBW / RTBW / SNR Settings Popover
            with ui.button("Chain BW", icon="settings").props("outline color=white dense"):
                with ui.menu().classes("p-3 w-72 bg-white text-slate-900"):
                    ui.label("Chain Bandwidth & SNR Settings").classes("text-xs font-bold mb-2")
                    rbw_in = ui.number(label="RBW (Hz)", value=float(state.chain.rbw_hz), min=1.0, max=1e8, step=100.0).props(
                        "outlined dense"
                    ).classes("w-full mb-1")
                    rtbw_in = ui.number(
                        label="RTBW (Hz)", value=float(state.chain.rtbw_hz), min=1e3, max=5e9, step=1e6
                    ).props("outlined dense").classes("w-full mb-1")
                    snr_in = ui.number(
                        label="Min SNR (dB)", value=float(state.chain.snr_min_db), min=0.0, max=40.0, step=1.0
                    ).props("outlined dense").classes("w-full mb-2")

                    def _apply_chain_bw() -> None:
                        try:
                            state.chain = state.chain.model_copy(
                                update={
                                    "rbw_hz": float(rbw_in.value or state.chain.rbw_hz),
                                    "rtbw_hz": float(rtbw_in.value or state.chain.rtbw_hz),
                                    "snr_min_db": float(snr_in.value if snr_in.value is not None else state.chain.snr_min_db),
                                }
                            )
                            refresh_hot(rebuild_drawer=False)
                            ui.notify("Updated chain RBW/RTBW/SNR.", type="positive")
                        except Exception as exc:
                            ui.notify(str(exc), type="negative")

                    def _align_to_spec_click() -> None:
                        state.chain = align_chain_to_spec(state.chain, state.spec)
                        rbw_in.value = float(state.chain.rbw_hz)
                        rtbw_in.value = float(state.chain.rtbw_hz)
                        snr_in.value = float(state.chain.snr_min_db)
                        refresh_hot(rebuild_drawer=False)
                        ui.notify("Aligned chain RBW/RTBW/SNR to RequirementSpec.", type="positive")

                    with ui.row().classes("gap-1"):
                        ui.button("Apply", on_click=_apply_chain_bw).props("unelevated color=primary dense")
                        ui.button("Align to Spec", on_click=_align_to_spec_click).props("outline color=teal dense")

            # Auto-Level Popover (configurable stage + ADC loading dB)
            with ui.button("Auto-Level", icon="tune").props("unelevated color=teal dense"):
                with ui.menu().classes("p-3 w-64 bg-white text-slate-900"):
                    ui.label("1-DOF Gain Leveler").classes("text-xs font-bold mb-2")
                    lvl_st_sel = ui.select(
                        options=[s.id for s in state.chain.stages],
                        value=state.level_target_stage_id,
                        label="Target Stage",
                        on_change=lambda e: setattr(state, "level_target_stage_id", str(e.value)),
                    ).props("outlined dense").classes("w-full mb-1")
                    ui.number(
                        label="ADC Noise Load (dB)",
                        value=state.target_adc_loading_db,
                        min=1.0,
                        max=25.0,
                        step=1.0,
                        on_change=lambda e: setattr(state, "target_adc_loading_db", float(e.value or 8.0)),
                    ).props("outlined dense").classes("w-full mb-2")
                    ui.button(
                        "Run Leveler",
                        on_click=lambda: (
                            setattr(lvl_st_sel, "options", [s.id for s in state.chain.stages]),
                            _auto_level(),
                        ),
                    ).props("unelevated color=teal dense").classes("w-full")

            ui.button(
                "Set Baseline A",
                icon="flag",
                on_click=lambda: (
                    setattr(state, "baseline_chain", state.chain.model_copy(deep=True)),
                    setattr(state, "baseline_preset_label", f"Snapshot: {state.chain.name}"),
                    refresh_hot(rebuild_drawer=False, sync_controls=True),
                    ui.notify(f"Baseline A set to '{state.chain.name}'.", type="info"),
                ),
            ).props("outline color=white dense")
            ui.button(
                "Copy Override",
                icon="content_copy",
                on_click=lambda: _copy_to_clipboard(generate_override_snippet(state.baseline_chain, state.chain)),
            ).props("unelevated color=primary dense")
            ui.button(
                "JSON",
                icon="download",
                on_click=lambda: ui.download(
                    export_chain_sidecar_json(
                        state.chain,
                        diff=state.diff_result,
                        eval_conditions={
                            "freqs_hz": state.freqs_hz,
                            "ref_freq_idx": state.freq_idx,
                            "temp_corners_c": list(state.effective_temp_corners()),
                            "linearity_mode": state.conservatism.linearity_mode,
                            "conservatism": state.conservatism,
                            "max_blocker_dbm": state.max_blocker_dbm,
                            "elint_params": state.active_elint_kwargs(),
                            "baseline_name": state.baseline_chain.name,
                        },
                    ).encode("utf-8"),
                    filename=_safe_filename(state.chain.name, "_sidecar.json"),
                ),
            ).props("outline color=white dense")

    # -----------------------------------------------------------------------
    # Main Workspace
    # -----------------------------------------------------------------------
    with ui.column().classes("w-full max-w-[1600px] mx-auto p-3 gap-2.5"):
        kpi_strip()
        stage_strip()

        with ui.tabs(on_change=lambda e: _on_tab_change(str(e.value))).props(
            "dense outside-arrows mobile-arrows align=left"
        ).classes("w-full bg-white rounded shadow-sm") as tabs:
            tab_ladder = ui.tab("ladder", label="Level Ladder", icon="stacked_line_chart")
            tab_budget = ui.tab("budget", label="Budget", icon="analytics")
            tab_ab = ui.tab("ab", label="A/B Diff", icon="compare_arrows")
            tab_sweep = ui.tab("sweep", label="1D/2D Sweep", icon="tune")
            tab_agc = ui.tab("agc", label="AGC", icon="compress")
            tab_spurs = ui.tab("spurs", label="Spurs", icon="blur_on")
            tab_lpi = ui.tab("lpi", label="LPI", icon="visibility_off")
            tab_cosite = ui.tab("cosite", label="Co-Site EW", icon="shield")
            tab_coherence = ui.tab("coherence", label="Coherence / DF", icon="radar")
            tab_reva = ui.tab("reva", label="Rev A & Report", icon="verified")
            tab_svg = ui.tab("svg", label="SVG & Code", icon="schema")

        assert state.result is not None and state.table_data is not None and state.diff_result is not None

        with ui.tab_panels(tabs, value=tab_ladder).classes("w-full bg-white rounded shadow-sm p-3"):
            with ui.tab_panel(tab_ladder):
                ladder_context_bar()
                ladder_plot = ui.plotly(
                    plot_level_ladder(
                        state.chain,
                        state.result,
                        freq_idx=state.freq_idx,
                        max_blocker_dbm=state.max_blocker_dbm,
                        diff_result=state.diff_result,
                        show_baseline_overlay=state.show_baseline_overlay_tab1,
                        corner_temp_c=state.ladder_corner_c,
                    )
                ).classes("w-full")
                with ui.row().classes("w-full items-center justify-between mt-2 flex-wrap gap-2"):
                    ui.label("Stage-by-Stage Power & Closed-Sum Bottleneck Table").classes(
                        "text-sm font-bold text-slate-800"
                    )
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        for grp_name in _STAGE_TABLE_GROUPS:
                            ui.checkbox(
                                grp_name,
                                value=True,
                                on_change=lambda e, g=grp_name: (
                                    active_table_groups.__setitem__(g, bool(e.value)),
                                    setattr(stage_table_el, "columns", _visible_stage_columns()) if stage_table_el else None,
                                    stage_table_el.update() if stage_table_el else None,
                                ),
                            ).props("dense")
                stage_table_el = (
                    ui.table(
                        columns=_visible_stage_columns(),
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
                    ui.button("Suggest Single-Superhet", on_click=lambda: _apply_suggested("single_superhet")).props(
                        "outline dense"
                    )
                    ui.button("Suggest Dual-Superhet", on_click=lambda: _apply_suggested("dual_superhet")).props(
                        "outline dense"
                    )
                budget_summary_panel()
                freq_plot = ui.plotly(
                    plot_frequency_response(state.result, baseline_result=state.diff_result.result_a)
                ).classes("w-full mt-3")
                sfdr_plot = ui.plotly(
                    plot_sfdr_waterfall(state.result, spec=state.spec, baseline_result=state.diff_result.result_a)
                ).classes("w-full mt-3")

            with ui.tab_panel(tab_ab):
                with ui.row().classes("items-center gap-3 mb-2 flex-wrap"):
                    ab_baseline_select = ui.select(
                        options=list(presets.keys()),
                        value=state.baseline_preset_label,
                        label="Load Baseline A Preset",
                        on_change=lambda e: (
                            None
                            if (syncing_controls or e.value not in state.presets)
                            else (
                                setattr(state, "baseline_chain", state.presets[e.value][0]),
                                setattr(state, "baseline_preset_label", str(e.value)),
                                refresh_hot(rebuild_drawer=False),
                            )
                        ),
                    ).props("outlined dense").classes("w-80")
                ab_ladder_plot = ui.plotly(
                    plot_level_ladder(
                        state.chain,
                        state.result,
                        freq_idx=state.freq_idx,
                        max_blocker_dbm=state.max_blocker_dbm,
                        diff_result=state.diff_result,
                        show_baseline_overlay=True,
                        corner_temp_c=state.ladder_corner_c,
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
                ab_table_el = ui.table(columns=ab_cols, rows=[], row_key="stage_id").props(
                    "flat bordered dense"
                ).classes("w-full mt-2")

            with ui.tab_panel(tab_sweep):
                sweep_status_banner()
                st_map_init = {s.id: s for s in state.chain.stages}
                x_opts_init = (
                    {f[0]: f[1] for f in eligible_sweep_fields(st_map_init[state.sweep_stage_id])}
                    if state.sweep_stage_id in st_map_init
                    else {"gain_db": "Gain (dB)"}
                )
                y_opts_init = (
                    {f[0]: f[1] for f in eligible_sweep_fields(st_map_init[state.sweep_stage_id_2])}
                    if state.sweep_stage_id_2 in st_map_init
                    else {"attenuation_db": "DSA Attenuation (dB)"}
                )
                with ui.row().classes("items-end gap-2 mb-2 flex-wrap"):
                    sweep_stage_x_select = ui.select(
                        options=[s.id for s in state.chain.stages],
                        value=state.sweep_stage_id,
                        label="X Stage ID",
                        on_change=lambda e: _on_sweep_stage_change("x", str(e.value)),
                    ).props("outlined dense").classes("w-40")
                    sweep_field_x_select = ui.select(
                        options=x_opts_init,
                        value=state.sweep_field,
                        label="X Parameter",
                        on_change=lambda e: _on_sweep_field_change("x", str(e.value)),
                    ).props("outlined dense").classes("w-44")
                    sweep_min_x_input = ui.number(
                        label="Min",
                        value=state.sweep_min,
                        on_change=lambda e: None if syncing_controls else setattr(state, "sweep_min", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-24")
                    sweep_max_x_input = ui.number(
                        label="Max",
                        value=state.sweep_max,
                        on_change=lambda e: None if syncing_controls else setattr(state, "sweep_max", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-24")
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
                    ui.button("Run Sweep", icon="play_arrow", on_click=_run_sweep).props("unelevated color=primary")

                with ui.row().classes("items-end gap-2 mb-2 flex-wrap"):
                    sweep_stage_y_select = ui.select(
                        options=[s.id for s in state.chain.stages],
                        value=state.sweep_stage_id_2,
                        label="Y Stage ID (2D)",
                        on_change=lambda e: _on_sweep_stage_change("y", str(e.value)),
                    ).props("outlined dense").classes("w-40")
                    sweep_field_y_select = ui.select(
                        options=y_opts_init,
                        value=state.sweep_field_2,
                        label="Y Parameter",
                        on_change=lambda e: _on_sweep_field_change("y", str(e.value)),
                    ).props("outlined dense").classes("w-44")
                    sweep_min_y_input = ui.number(
                        label="Y Min",
                        value=state.sweep_min_2,
                        on_change=lambda e: None if syncing_controls else setattr(state, "sweep_min_2", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-24")
                    sweep_max_y_input = ui.number(
                        label="Y Max",
                        value=state.sweep_max_2,
                        on_change=lambda e: None if syncing_controls else setattr(state, "sweep_max_2", float(e.value or 0.0)),
                    ).props("outlined dense").classes("w-24")
                    ui.number(
                        label="Y Pts",
                        value=state.sweep_steps_2,
                        min=2,
                        max=31,
                        step=1,
                        on_change=lambda e: setattr(state, "sweep_steps_2", int(e.value or 7)),
                    ).props("outlined dense").classes("w-24")
                    ui.select(
                        options={
                            "nf_ieee_db": "Surface: NF_IEEE",
                            "iip3_dbm": "Surface: IIP3",
                            "sfdr3_thermal_db": "Surface: SFDR3",
                            "min_p1db_margin_db": "Surface: Min P1dB Mgn",
                        },
                        value=state.sweep_2d_metric,
                        label="2D Metric",
                        on_change=lambda e: (
                            setattr(state, "sweep_2d_metric", e.value),
                            _update_active_tab_visuals(),
                        ),
                    ).props("outlined dense").classes("w-44")

                sweep_plot = ui.plotly(
                    plot_level_ladder(state.chain, state.result, freq_idx=state.freq_idx, max_blocker_dbm=state.max_blocker_dbm, show_baseline_overlay=False)
                ).classes("w-full")

            with ui.tab_panel(tab_agc):
                agc_plot = ui.plotly(
                    plot_frequency_response(state.result)
                ).classes("w-full")

            with ui.tab_panel(tab_spurs):
                spur_lead_panel()
                spur_plot = ui.plotly(plot_frequency_response(state.result)).classes("w-full")
                spur_cols = [
                    {"name": "source", "label": "Source", "field": "source", "align": "left"},
                    {"name": "cat", "label": "Category", "field": "cat", "align": "left"},
                    {"name": "order", "label": "Order", "field": "order", "align": "center"},
                    {"name": "rf_mhz", "label": "RF (MHz)", "field": "rf_mhz", "align": "right"},
                    {"name": "if_mhz", "label": "Folded IF (MHz)", "field": "if_mhz", "align": "right"},
                    {"name": "rej_dbc", "label": "Rej (dBc)", "field": "rej_dbc", "align": "right"},
                    {"name": "fixed", "label": "Fixed", "field": "fixed", "align": "center"},
                ]
                spur_table_el = ui.table(columns=spur_cols, rows=[]).props("flat bordered dense").classes("w-full mt-2")

            with ui.tab_panel(tab_lpi):
                lpi_lead_panel()
                lpi_plot = ui.plotly(plot_frequency_response(state.result)).classes("w-full")

            with ui.tab_panel(tab_cosite):
                with ui.row().classes("items-end gap-3 mb-2 flex-wrap"):
                    ui.select(
                        options=list(state.cosite_profiles.keys()),
                        value=state.cosite_profile_name,
                        label="Blocker Profile",
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (
                                state.apply_cosite_profile_defaults(str(e.value)),
                                _sync_dependent_controls(),
                                _update_active_tab_visuals(),
                            )
                        ),
                    ).props("outlined dense").classes("w-80")
                    cosite_coupling_input = ui.number(
                        label="Co-Site Coupling (dB)",
                        value=state.cosite_coupling_db,
                        min=-80.0,
                        max=0.0,
                        step=2.0,
                    ).props("outlined dense").classes("w-36")
                    cosite_coupling_input.on(
                        "blur",
                        lambda _, w=cosite_coupling_input: (
                            setattr(state, "cosite_coupling_db", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    cosite_coupling_input.on(
                        "keydown.enter",
                        lambda _, w=cosite_coupling_input: (
                            setattr(state, "cosite_coupling_db", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    pll_inp = ui.number(
                        label="PLL f_loop (kHz)",
                        value=state.pll_f_loop_khz,
                        min=10.0,
                        max=2000.0,
                        step=25.0,
                    ).props("outlined dense").classes("w-36")
                    pll_inp.on(
                        "blur",
                        lambda _, w=pll_inp: (
                            setattr(state, "pll_f_loop_khz", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    pll_inp.on(
                        "keydown.enter",
                        lambda _, w=pll_inp: (
                            setattr(state, "pll_f_loop_khz", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    cosite_notch_switch = ui.switch(
                        "Switched Notch",
                        value=state.cosite_notch_enabled,
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (setattr(state, "cosite_notch_enabled", bool(e.value)), _update_active_tab_visuals())
                        ),
                    )
                    cosite_blank_switch = ui.switch(
                        "C2 Blanking",
                        value=state.cosite_blanking_enabled,
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (setattr(state, "cosite_blanking_enabled", bool(e.value)), _update_active_tab_visuals())
                        ),
                    )
                cosite_kpi_panel()
                cosite_plot = ui.plotly(plot_frequency_response(state.result)).classes("w-full mt-2")
                pll_plot = ui.plotly(plot_frequency_response(state.result)).classes("w-full mt-2")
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
                cosite_stress_table_el = ui.table(columns=cs_cols, rows=[], row_key="stage_id").props(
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
                cosite_harm_table_el = ui.table(columns=ch_cols, rows=[]).props("flat bordered dense").classes("w-full")

            with ui.tab_panel(tab_coherence):
                with ui.row().classes("items-end gap-2.5 mb-2 flex-wrap"):
                    df_n_ant_input = ui.number(
                        label="M Antennas",
                        value=state.df_n_antennas,
                        min=2,
                        max=16,
                        step=1,
                        on_change=lambda e: (
                            None
                            if (syncing_controls or e.value is None)
                            else (setattr(state, "df_n_antennas", int(e.value)), _update_active_tab_visuals())
                        ),
                    ).props("outlined dense").classes("w-24")
                    df_n_ch_input = ui.number(
                        label="N Channels",
                        value=state.df_n_channels,
                        min=1,
                        max=16,
                        step=1,
                        on_change=lambda e: (
                            None
                            if (syncing_controls or e.value is None)
                            else (setattr(state, "df_n_channels", int(e.value)), _update_active_tab_visuals())
                        ),
                    ).props("outlined dense").classes("w-24")
                    df_agc_select = ui.select(
                        options={"ganged": "Ganged AGC", "independent": "Independent AGC"},
                        value=state.df_agc_mode,
                        label="AGC Mode",
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (setattr(state, "df_agc_mode", e.value), _update_active_tab_visuals())
                        ),
                    ).props("outlined dense").classes("w-36")
                    df_skew_input = ui.number(
                        label="Clock Skew (ps)",
                        value=state.df_clock_skew_ps,
                        min=0.0,
                        max=100.0,
                        step=0.5,
                        on_change=lambda e: (
                            None
                            if (syncing_controls or e.value is None)
                            else (setattr(state, "df_clock_skew_ps", float(e.value)), _update_active_tab_visuals())
                        ),
                    ).props("outlined dense").classes("w-28")
                    df_cal_dir_input = ui.number(
                        label="Cal Dir (dB)",
                        value=state.df_cal_directivity_db,
                        min=5.0,
                        max=40.0,
                        step=1.0,
                        on_change=lambda e: (
                            None
                            if (syncing_controls or e.value is None)
                            else (setattr(state, "df_cal_directivity_db", float(e.value)), _update_active_tab_visuals())
                        ),
                    ).props("outlined dense").classes("w-28")
                    df_sig_in = ui.number(
                        label="P_sig (dBm)",
                        value=state.df_signal_power_dbm,
                        min=-150.0,
                        max=-20.0,
                        step=5.0,
                    ).props("outlined dense").classes("w-28")
                    df_sig_in.on(
                        "blur",
                        lambda _, w=df_sig_in: (
                            setattr(state, "df_signal_power_dbm", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    df_sig_in.on(
                        "keydown.enter",
                        lambda _, w=df_sig_in: (
                            setattr(state, "df_signal_power_dbm", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    df_cal_iso_switch = ui.switch(
                        "Cal Ant Iso",
                        value=state.df_cal_ant_isolated,
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (setattr(state, "df_cal_ant_isolated", bool(e.value)), _update_active_tab_visuals())
                        ),
                    )
                    df_pingpong_switch = ui.switch(
                        "Ping-Pong LO",
                        value=state.ping_pong_lo,
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (setattr(state, "ping_pong_lo", bool(e.value)), _update_active_tab_visuals())
                        ),
                    )
                    df_tdoa_sync_input = ui.number(
                        label="TDOA Sync (ns)",
                        value=state.df_tdoa_sync_ns,
                        min=1.0,
                        max=500.0,
                        step=5.0,
                        on_change=lambda e: (
                            None
                            if (syncing_controls or e.value is None)
                            else (setattr(state, "df_tdoa_sync_ns", float(e.value)), _update_active_tab_visuals())
                        ),
                    ).props("outlined dense").classes("w-28")
                coherence_kpi_panel()
                coherence_plot = ui.plotly(plot_frequency_response(state.result)).classes("w-full mt-2")
                multich_svg_panel()

            with ui.tab_panel(tab_reva):
                with ui.row().classes("items-end gap-3 mb-2 flex-wrap"):
                    reva_preset_select = ui.select(
                        options=["nominal", "pdr_rss", "worst_case_revA"],
                        value=state.conservatism.preset_name,
                        label="Conservatism Preset",
                        on_change=lambda e: _set_conservatism_preset(str(e.value)),
                    ).props("outlined dense").classes("w-44")
                    reva_temp_corner_select = ui.select(
                        options=["nom", "min", "max", "worst"],
                        value=state.conservatism.temp_corner,
                        label="Temp Corner",
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (
                                setattr(
                                    state,
                                    "conservatism",
                                    state.conservatism.model_copy(update={"temp_corner": e.value}),
                                ),
                                setattr(state, "ladder_corner_c", None),
                                refresh_hot(rebuild_drawer=False, sync_controls=True),
                            )
                        ),
                    ).props("outlined dense").classes("w-32")
                    reva_pcb_floor_input = ui.number(
                        label="PCB Iso Floor (dB)",
                        value=state.conservatism.pcb_isolation_floor_db,
                        min=-90.0,
                        max=-20.0,
                        step=1.0,
                    ).props("outlined dense").classes("w-36")
                    reva_pcb_floor_input.on(
                        "blur",
                        lambda _, w=reva_pcb_floor_input: (
                            None
                            if (syncing_controls or w.value is None)
                            else (
                                setattr(
                                    state,
                                    "conservatism",
                                    state.conservatism.model_copy(update={"pcb_isolation_floor_db": float(w.value)}),
                                ),
                                refresh_hot(rebuild_drawer=False),
                            )
                        ),
                    )
                    reva_vswr_switch = ui.switch(
                        "Worst VSWR Phase",
                        value=state.conservatism.worst_case_vswr_phase,
                        on_change=lambda e: (
                            None
                            if syncing_controls
                            else (
                                setattr(
                                    state,
                                    "conservatism",
                                    state.conservatism.model_copy(update={"worst_case_vswr_phase": bool(e.value)}),
                                ),
                                refresh_hot(rebuild_drawer=False),
                            )
                        ),
                    )
                    ui.switch(
                        "Synthetic Demo EVB Overlay (Comparison Only)",
                        value=state.evb_overlay_enabled,
                        on_change=lambda e: (
                            setattr(state, "evb_overlay_enabled", bool(e.value)),
                            _update_active_tab_visuals(),
                        ),
                    )
                    ui.switch(
                        "De-embed 2x Thru",
                        value=state.evb_deembed_enabled,
                        on_change=lambda e: (
                            setattr(state, "evb_deembed_enabled", bool(e.value)),
                            _update_active_tab_visuals(),
                        ),
                    )
                with ui.row().classes("items-center gap-2 mb-3 flex-wrap"):
                    ui.select(
                        options=["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS"],
                        value=state.reva_target_metric,
                        label="Target Metric",
                        on_change=lambda e: (
                            setattr(state, "reva_target_metric", e.value),
                            _update_active_tab_visuals(),
                        ),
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
                            filename=_safe_filename(
                                state.chain.id if hasattr(state.chain, "id") else state.chain.name, "_snapshot.yaml"
                            ),
                        ),
                    ).props("outline dense")
                    ui.button(
                        "Download PDR/CDR HTML Report",
                        icon="picture_as_pdf",
                        on_click=_download_pdr_cdr_report,
                    ).props("unelevated color=deep-purple dense")

                reva_summary_panel()
                tornado_plot = ui.plotly(plot_frequency_response(state.result)).classes("w-full mt-2")
                mc_plot = ui.plotly(plot_frequency_response(state.result)).classes("w-full mt-2")

            with ui.tab_panel(tab_svg):
                svg_export_panel()


def main(*, host: str = "127.0.0.1", port: int = 8080, show: bool = False) -> None:
    """Launch the NiceGUI RF-as-Code workbench server."""
    ui.run(host=host, port=port, title="corede RF Workbench", show=show, reload=False)


if __name__ == "__main__":
    main(show=True)
