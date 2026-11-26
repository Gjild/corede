"""Unified thin NiceGUI 4.x RF-as-Code Workbench.

Rules enforced (.agents/rules/ui-nicegui.md & SPEC_v10 §3.8):
- Zero RF physics math inside ui/: delegates strictly to engine/ and render/.
- Native NiceGUI Quasar cards for the responsive wrapping clickable stage chain.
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
from nicegui import background_tasks, run, ui

from corede.designs.presets.cosite_coherence import (
    elint_dual_superhet_array,
    get_cosite_profiles,
    sub6_df_channel_array,
)
from corede.designs.presets.elint_dual_superhet import elint_default_bands, get_elint_presets
from corede.designs.presets.sub6_baseline import get_presets, sub6_default_bands
from corede.engine import (
    DSA,
    LNA,
    LO,
    ADCInterfaceResult,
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
    classify_chain_topology,
    compute_budget,
    compute_supply_rail_rollup,
    create_generic_adc,
    diff_before_after_evb,
    diff_chains,
    eligible_sweep_fields,
    evaluate_agc_sweep,
    evaluate_coherence,
    evaluate_compliance,
    evaluate_cosite,
    evaluate_design_with_details,
    evaluate_lpi_audit,
    evaluate_scan_budget,
    evaluate_tdoa_budget,
    export_chain_sidecar_json,
    export_tuning_snapshot_yaml,
    generate_override_snippet,
    insert_stage,
    level_chain_gain,
    load_chain_sidecar_json,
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
from corede.engine.compare import (
    SweepConstraintFinding,
    describe_sweep_constraints,
    sweep_point_findings,
)
from corede.engine.identity import canonical_digest
from corede.render import (
    StageTableData,
    StageTableRow,
    build_stage_table,
    format_supply_rail_table_html,
    generate_pdr_cdr_report,
    plot_agc_sweep,
    plot_aoa_tdoa_breakdown,
    plot_bottleneck_breakdown,
    plot_coherence_phase_mechanisms,
    plot_cosite_desense_breakdown,
    plot_empty_state,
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
from corede.render.plots import evaluate_reference_adc
from corede.render.report import report_scenario_id
from corede.ui.compare_view import build_compare_panel
from corede.ui.session import OpenDesignSlot, WorkbenchSession
from corede.ui.stage_editor import (
    open_add_stage_dialog,
    render_adc_drawer_actions,
    render_stage_evidence_panel,
    render_stage_structural_actions,
)
from corede.ui.wizard import open_new_design_wizard
from corede.ui.workspace import EvaluationView, WorkspaceSettings, WorkspaceSidecar, chain_from_payload, chain_payload

_PKG_ROOT = Path(__file__).resolve().parents[1]  # src/corede (bundled parts/ data lives here)
_WORKSPACE_STORAGE_KEY = "corede.workspace.v1"
_WORKBENCH_TABS = ("ladder", "budget", "ab", "sweep", "agc", "spurs", "lpi", "cosite", "coherence", "reva", "svg")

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
class DesignCandidate:
    title: str
    description: str
    comparison: ChainDiffResult
    source_key: str
    adc_margin: float | None


@dataclass
class WorkbenchState:
    """Per-session reactive state for the RF-as-Code workbench."""

    presets: dict[str, tuple[Chain, RequirementSpec, np.ndarray]]
    preset_name: str
    chain: Chain
    baseline_chain: Chain
    spec: RequirementSpec
    freqs_hz: np.ndarray
    requirement_source: str = ""
    freq_idx: int = 0
    max_blocker_dbm: float = -30.0
    temp_c: float = 25.0
    linearity_mode: Literal["coherent", "incoherent"] = "incoherent"
    selected_stage_id: str | None = None
    last_selected_stage_id: str | None = None
    baseline_preset_label: str = "Direct-RF Shelter LNA (L/S-Band)"
    baseline_freq_span_hz: tuple[float, float] | None = None
    preset_drafts: dict[str, Chain] = field(default_factory=dict)
    preset_views: dict[str, EvaluationView] = field(default_factory=dict)
    override_export_mode: Literal["preset", "baseline"] = "preset"
    svg_zoom_pct: int = 0  # 0 = Fit to container width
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
    sweep_evaluated_summary: str = ""
    # Computed caches
    result: CascadeResult | None = None
    adc_interface: ADCInterfaceResult | None = None
    adc_interface_cache_key: str | None = None
    adc_interface_unavailable: str | None = None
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
    mc_cache_key: str | None = None
    tornado_cache_key: str | None = None
    domain_cache_keys: dict[str, str] = field(default_factory=dict)
    tab_errors: dict[str, str] = field(default_factory=dict)
    warnings: list[AuditWarning] = field(default_factory=list)
    tagged_warnings: list[tuple[str, str, AuditWarning]] = field(default_factory=list)
    guided_warnings: list[AuditWarning] = field(default_factory=list)
    _synced_slot_rev: tuple[str, str] | None = None
    is_guided_slot: bool = False

    def __post_init__(self) -> None:
        if not self.requirement_source:
            self.requirement_source = self.preset_name
        if self.baseline_freq_span_hz is None and self.baseline_preset_label in self.presets:
            bf = self.presets[self.baseline_preset_label][2]
            self.baseline_freq_span_hz = (float(np.min(bf)), float(np.max(bf)))
        self.sync_array_defaults_for_spec()
        self.sync_sweep_defaults_for_chain()

    def source_preset_chain(self) -> Chain:
        """Return the immutable pristine chain for the active preset (reproducible export base)."""
        if self.preset_name in self.presets:
            return self.presets[self.preset_name][0]
        return self.baseline_chain

    def save_active_draft(self) -> None:
        """Persist current chain edits under the active preset name (or clear if back to pristine)."""
        if self.preset_name not in self.presets:
            return
        if self.is_preset_dirty():
            self.preset_drafts[self.preset_name] = self.chain.model_copy(deep=True)
        else:
            self.preset_drafts.pop(self.preset_name, None)

    def is_preset_dirty(self) -> bool:
        """True if active chain differs from the pristine factory preset."""
        if self.preset_name not in self.presets:
            return False
        curr_d, _ = build_chain_digest(self.chain)
        base_d, _ = build_chain_digest(self.presets[self.preset_name][0])
        return curr_d != base_d

    def evaluation_view(self) -> EvaluationView:
        return EvaluationView(
            requirement=self.spec, requirement_source=self.requirement_source,
            freqs_hz=self.freqs_hz.tolist(), freq_idx=self.freq_idx, ladder_corner_c=self.ladder_corner_c,
        )

    def set_evaluation_view(self, view: EvaluationView) -> None:
        self.spec = view.requirement
        self.requirement_source = view.requirement_source
        self.freqs_hz = np.asarray(view.freqs_hz, dtype=float)
        self.freq_idx = view.freq_idx
        self.ladder_corner_c = view.ladder_corner_c

    def workspace_settings(self) -> WorkspaceSettings:
        return WorkspaceSettings.model_validate(self, from_attributes=True)

    def report_context(self) -> dict[str, Any]:
        assert self.diff_result is not None
        comparable = self.diff_result.ref_freq_baseline_in_scope
        label = "RF comparison available" if comparable else "RF comparison unavailable at reference frequency"
        return {
            "requirement_source": self.requirement_source,
            "baseline_description": f"Baseline A: {self.baseline_preset_label} ({label})",
            "baseline_digest": build_chain_digest(self.baseline_chain)[0],
            "baseline_span_hz": self.baseline_freq_span_hz,
            "settings": self.workspace_settings(),
        }

    def scenario_id(self, context: dict[str, Any] | None = None) -> str:
        return report_scenario_id(
            self.primary_eval_key(), ref_freq_hz=float(self.freqs_hz[self.freq_idx]),
            corner_temp_c=self.ladder_corner_c, spec=self.spec, context=context or self.report_context(),
        )

    def workspace_json(self) -> str:
        snapshot = WorkspaceSidecar(
            source_preset=self.preset_name, active_view=self.evaluation_view(), settings=self.workspace_settings(),
            baseline_label=self.baseline_preset_label, baseline_span_hz=self.baseline_freq_span_hz,
            baseline=chain_payload(self.baseline_chain),
            draft_views={name: view for name, view in self.preset_views.items() if name != self.preset_name},
            drafts={name: chain_payload(chain) for name, chain in self.preset_drafts.items() if name != self.preset_name},
            active_tab=self.active_tab, show_baseline_overlay=self.show_baseline_overlay_tab1,
        )
        return export_chain_sidecar_json(
            self.chain, diff=self.diff_result, eval_conditions={
                "workspace": snapshot.model_dump(mode="json"),
                "freqs_hz": self.freqs_hz, "ref_freq_idx": self.freq_idx,
                "temp_corners_c": self.effective_temp_corners(), "linearity_mode": self.conservatism.linearity_mode,
                "conservatism": self.conservatism, "max_blocker_dbm": self.max_blocker_dbm,
                "elint_params": self.active_elint_kwargs(), "source_preset_name": self.preset_name,
                "baseline_name": self.baseline_chain.name,
                "scenario_id": self.scenario_id(),
            },
        )

    @classmethod
    def restore_workspace(
        cls, presets: dict[str, tuple[Chain, RequirementSpec, np.ndarray]], chain: Chain, snapshot: WorkspaceSidecar,
    ) -> WorkbenchState:
        if snapshot.source_preset not in presets or not (snapshot.drafts.keys() | snapshot.draft_views.keys()) <= presets.keys():
            raise ValueError("Workspace references a source preset unavailable in this checkout.")
        state = cls(
            presets=presets, preset_name=snapshot.source_preset, chain=chain,
            baseline_chain=chain_from_payload(snapshot.baseline), spec=snapshot.active_view.requirement,
            freqs_hz=np.asarray(snapshot.active_view.freqs_hz, dtype=float),
            baseline_preset_label=snapshot.baseline_label, baseline_freq_span_hz=snapshot.baseline_span_hz,
        )
        state.set_evaluation_view(snapshot.active_view)
        for name in WorkspaceSettings.model_fields:
            setattr(state, name, getattr(snapshot.settings, name))
        if state.cosite_profile_name not in state.cosite_profiles:
            raise ValueError("Workspace references an unavailable co-site profile.")
        state.preset_views = snapshot.draft_views
        state.preset_drafts = {name: chain_from_payload(data) for name, data in snapshot.drafts.items()}
        state.active_tab = snapshot.active_tab if snapshot.active_tab in _WORKBENCH_TABS else "ladder"
        state.show_baseline_overlay_tab1 = snapshot.show_baseline_overlay
        state.recompute_hot_path()

        return state

    def clear_lazy_domain_caches(self) -> None:
        """Drop all lazy diagnostic domain results so prior-preset results never leak."""
        self.budget = None
        self.spur_result = None
        self.agc_tracking = None
        self.agc_frozen = None
        self.lpi_result = None
        self.cosite_result = None
        self.pll_trade_result = None
        self.coherence_result = None
        self.aoa_snr_sweep = None
        self.scan_budget = None
        self.tdoa_budget = None
        self.mc_result = None
        self.tornado_result = None
        self.compliance_result = None
        self.evb_diff = None
        self.adc_interface = None
        self.adc_interface_cache_key = None
        self.adc_interface_unavailable = None
        self.mc_cache_key = None
        self.tornado_cache_key = None
        self.domain_cache_keys.clear()
        self.tab_errors.clear()

    def level_target_param_name(self, stage_id: str) -> str:
        """Return the parameter name that ``level_chain_gain`` adjusts on ``stage_id``."""
        st = next((s for s in self.chain.stages if s.id == stage_id), None)
        if st is None:
            return "unknown"
        if isinstance(st, DSA):
            return "attenuation_db"
        if isinstance(st, LNA):
            return "gain_delta_db" if st.is_sparam_backed else "gain_db"
        if st.is_sparam_backed:
            return "gain_delta_db"
        for cand in ("attenuation_db", "gain_db", "insertion_loss_db", "conversion_gain_db"):
            if hasattr(st, cand):
                return cand
        return "gain_db"

    def tunable_level_stage_options(self) -> dict[str, str]:
        """Return ordered {stage_id: readable label with target parameter} for Auto-Level."""
        opts: dict[str, str] = {}
        for st in self.chain.stages:
            if st.bypassed:
                continue
            if isinstance(st, (DSA, LNA)):
                opts[st.id] = f"{st.id} ({self.level_target_param_name(st.id)})"
        if not opts:
            for st in self.chain.stages:
                opts[st.id] = f"{st.id} ({self.level_target_param_name(st.id)})"
        return opts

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

    def current_sweep_request_key(self) -> str:
        """Full sweep identity including scenario + mode + X/Y parameter axes, bounds, and step counts."""
        x_part = (
            f"x={self.sweep_stage_id}.{self.sweep_field}:"
            f"{float(self.sweep_min):.6g}:{float(self.sweep_max):.6g}:{int(self.sweep_steps)}"
        )
        if self.sweep_2d_enabled:
            y_part = (
                f"|y={self.sweep_stage_id_2}.{self.sweep_field_2}:"
                f"{float(self.sweep_min_2):.6g}:{float(self.sweep_max_2):.6g}:{int(self.sweep_steps_2)}"
            )
            return f"2d|{self.primary_eval_key()}|{canonical_digest(self.spec)}|{x_part}{y_part}"
        return f"1d|{self.primary_eval_key()}|{canonical_digest(self.spec)}|{x_part}"

    def is_sweep_stale(self) -> bool:
        """True if sweep_result was computed for different chain, scenario, or sweep-request inputs."""
        if self.sweep_result is None or self.sweep_source_key is None:
            return False
        return self.sweep_source_key != self.current_sweep_request_key()

    def expected_domain_key(self, domain: str) -> str:
        """Canonical cache key for a lazy diagnostic domain under the active scenario."""
        base_key = self.primary_eval_key()
        f_ref = float(self.freqs_hz[max(0, min(self.freq_idx, self.freqs_hz.size - 1))])
        if domain == "budget":
            return f"budget:{base_key}:{canonical_digest(self.spec)}"
        if domain == "spurs":
            return f"spurs:{base_key}"
        if domain == "agc":
            return f"agc:{base_key}:{f_ref:.3f}"
        if domain == "lpi":
            return f"lpi:{base_key}:{self.pll_f_loop_khz:.1f}:{self.ping_pong_lo}"
        if domain == "cosite":
            return (
                f"cosite:{base_key}:{self.cosite_profile_name}:{self.cosite_coupling_db:.2f}:"
                f"{self.cosite_notch_enabled}:{self.cosite_blanking_enabled}:"
                f"{self.pll_f_loop_khz:.2f}:{self.ping_pong_lo}"
            )
        if domain == "coherence":
            return (
                f"coherence:{base_key}:{f_ref:.3f}:{self.df_n_antennas}:{self.df_n_channels}:"
                f"{self.df_baseline_m:.3f}:{self.df_agc_mode}:{self.df_clock_skew_ps:.2f}:"
                f"{self.df_cal_directivity_db:.2f}:{self.df_cal_ant_isolated}:{self.df_tdoa_sync_ns:.2f}:"
                f"{self.df_signal_power_dbm:.2f}:{self.pll_f_loop_khz:.2f}:{self.ping_pong_lo}"
            )
        if domain == "reva":
            return (
                f"reva:{base_key}:{canonical_digest(self.spec)}:{self.reva_target_metric}:"
                f"{self.evb_overlay_enabled}:{self.evb_deembed_enabled}:{self.mc_trials_active}:"
                f"{self.pll_f_loop_khz:.1f}:{self.ping_pong_lo}"
            )
        return f"{domain}:{base_key}"

    def is_domain_fresh(self, domain: str) -> bool:
        """True if cached result for ``domain`` matches the active evaluation identity."""
        return self.domain_cache_keys.get(domain) == self.expected_domain_key(domain)

    def adc_key(self) -> str:
        return f"adc_if:{self.primary_eval_key()}:{self.freq_idx}:{self.ladder_corner_c}"

    def ensure_adc_interface(self, *, force: bool = False) -> None:
        """Compute composite die-pin ADC interface check for the active frequency & blocker corner."""
        if self.result is None:
            self.recompute_hot_path()
        key = self.adc_key()
        if not force and self.adc_interface_cache_key == key:
            return
        self.adc_interface = None
        self.adc_interface_unavailable = None
        self.adc_interface_cache_key = key
        try:
            assert self.result is not None
            self.adc_interface = evaluate_reference_adc(
                self.chain, self.result, freq_idx=self.freq_idx, max_blocker_dbm=self.max_blocker_dbm,
                corner_temp_c=self.ladder_corner_c,
            )
            if self.adc_interface is None:
                self.adc_interface_unavailable = "ADC full-scale data is missing" if self.chain.adc else "No ADC in this design"
            elif not math.isfinite(self.adc_interface.clipping_margin_hard_db):
                self.adc_interface_unavailable = "Clipping margin could not be evaluated"
        except Exception as exc:
            self.adc_interface_unavailable = str(exc)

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
                "n_trials": self.mc_trials_active,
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
        """Aggregate warnings strictly from results whose evaluation identity matches the active scenario."""
        tagged: list[tuple[str, str, AuditWarning]] = []
        f_lo = float(np.min(self.freqs_hz)) / 1e6
        f_hi = float(np.max(self.freqs_hz)) / 1e6
        span_lbl = f"{f_lo:.1f}–{f_hi:.1f} MHz"
        f_ref_lbl = f"{float(self.freqs_hz[max(0, min(self.freq_idx, self.freqs_hz.size - 1))]) / 1e6:.1f} MHz"

        if self.result is not None:
            for w in self.result.warnings:
                tagged.append(("Cascade", span_lbl, w))
        if self.rail_rollup is not None:
            for w in self.rail_rollup.warnings:
                tagged.append(("Power Tree", "DC Rails", w))
        expected_adc_key = self.adc_key()
        if self.adc_interface is not None and self.adc_interface_cache_key == expected_adc_key:
            for w in self.adc_interface.warnings:
                tagged.append(("ADC Interface", f"f={f_ref_lbl}", w))
        if self.budget is not None and self.is_domain_fresh("budget"):
            for w in self.budget.warnings:
                tagged.append(("Budget", span_lbl, w))
            for bid, b in self.budget.bands.items():
                for w in b.warnings:
                    tagged.append(("Budget", f"band:{bid}", w))
        if self.spur_result is not None and self.is_domain_fresh("spurs"):
            for w in self.spur_result.warnings:
                tagged.append(("Spurs", span_lbl, w))
        if self.lpi_result is not None and self.is_domain_fresh("lpi"):
            for w in self.lpi_result.warnings:
                tagged.append(("LPI", "Multi-State", w))
        if self.agc_tracking is not None and self.is_domain_fresh("agc"):
            for w in self.agc_tracking.warnings:
                tagged.append(("AGC", f"f={f_ref_lbl}", w))
        if self.agc_frozen is not None and self.is_domain_fresh("agc"):
            for w in self.agc_frozen.warnings:
                tagged.append(("AGC", f"f={f_ref_lbl}", w))
        if self.cosite_result is not None and self.is_domain_fresh("cosite"):
            for w in self.cosite_result.warnings:
                tagged.append(("Co-Site", self.cosite_profile_name, w))
        if self.coherence_result is not None and self.is_domain_fresh("coherence"):
            for w in self.coherence_result.warnings:
                tagged.append(("Coherence", f"{self.df_n_antennas}A/{self.df_n_channels}C", w))
        if self.compliance_result is not None and self.is_domain_fresh("reva"):
            for w in self.compliance_result.warnings:
                tagged.append(("Compliance", self.spec.name, w))
        if self.mc_result is not None and self.mc_cache_key == self._mc_cache_key():
            for w in self.mc_result.warnings:
                tagged.append(("Monte Carlo", f"N={self.mc_trials_active}", w))
        for w in self.guided_warnings:
            tagged.append(("Guided", self.spec.name, w))

        seen: set[tuple[str, str | None, str, float | None]] = set()
        dedup_tagged: list[tuple[str, str, AuditWarning]] = []
        for src, scope, w in tagged:
            f_key = round(float(w.freq_hz), 1) if w.freq_hz is not None else None
            sig = (w.code, w.stage_id, w.message, f_key)
            if sig not in seen:
                seen.add(sig)
                dedup_tagged.append((src, scope, w))
        priority = {"critical": 0, "warning": 1, "info": 2}
        self.tagged_warnings = sorted(dedup_tagged, key=lambda entry: priority[entry[2].severity.value])
        self.warnings = [warning for _, _, warning in self.tagged_warnings]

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
        self.ensure_adc_interface()
        self._refresh_aggregated_warnings()

    def recompute_hot_path(self) -> None:
        """Fast (<100 ms) primary cascade + ID-aligned A/B diff + table + rail rollup."""
        self.freq_idx = max(0, min(self.freq_idx, self.freqs_hz.size - 1))
        self.linearity_mode = self.conservatism.linearity_mode
        self.diff_result = self.compare_designs(self.baseline_chain, self.chain, self.baseline_freq_span_hz)
        self.result = self.diff_result.result_b
        self.table_data = build_stage_table(
            self.chain,
            self.result,
            freq_idx=self.freq_idx,
            max_blocker_dbm=self.max_blocker_dbm,
            diff_result=self.diff_result,
        )
        self.rail_rollup = compute_supply_rail_rollup(self.chain)

        self.revision += 1
        self.save_active_draft()
        if self.ladder_corner_c not in (self.result.corner_results or {}):
            self.ladder_corner_c = None
        self.ensure_adc_interface()
        self._refresh_aggregated_warnings()

    def compare_designs(
        self, chain_a: Chain, chain_b: Chain, baseline_span: tuple[float, float] | None = None,
    ) -> ChainDiffResult:
        return diff_chains(
            chain_a, chain_b, self.freqs_hz, ref_freq_idx=self.freq_idx, max_blocker_dbm=self.max_blocker_dbm,
            linearity_mode=self.conservatism.linearity_mode, temp_c=self.effective_temp_c(),
            conservatism=self.conservatism, baseline_supported_span_hz=baseline_span, **self.active_elint_kwargs(),
        )

    def ensure_domain(self, domain: str, *, force: bool = False) -> None:
        """Lazily compute a single diagnostic domain only if its cache key is stale."""
        if self.result is None:
            self.recompute_hot_path()
        base_key = self.primary_eval_key()
        eff_temp_c = self.effective_temp_c()
        eff_corners = self.effective_temp_corners()

        try:
            if domain == "budget":
                key = self.expected_domain_key("budget")
                if not force and self.domain_cache_keys.get("budget") == key and self.budget is not None:
                    return
                band = BandSpec(
                    band_id="active",
                    f_low_hz=float(self.freqs_hz[0]),
                    f_high_hz=float(self.freqs_hz[-1]),
                    max_blocker_dbm=self.max_blocker_dbm,
                    n_points=int(self.freqs_hz.size),
                )
                extra_bands = (
                    []
                    if self.is_guided_slot
                    else (elint_default_bands() if self.spec.is_pulsed_elint else sub6_default_bands())
                )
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
                evb_yaml = _PKG_ROOT / "parts/evb/lna_wb_2_18g_evb.yaml"
                thru_s2p = _PKG_ROOT / "parts/evb/evb_2x_thru.s2p"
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
                    self.mc_result = run_monte_carlo(
                        self.chain,
                        self.freqs_hz,
                        n_trials=self.mc_trials_active,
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
                self.domain_cache_keys["reva"] = self.expected_domain_key("reva")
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
    baseline_tuple = presets.get(baseline_name, (init_chain, init_spec, init_freqs))
    baseline_chain = baseline_tuple[0]
    baseline_freqs = baseline_tuple[2]

    state = WorkbenchState(
        presets=presets,
        preset_name=default_preset,
        chain=init_chain.model_copy(deep=True),
        baseline_chain=baseline_chain,
        baseline_preset_label=baseline_name if baseline_name in presets else default_preset,
        baseline_freq_span_hz=(float(np.min(baseline_freqs)), float(np.max(baseline_freqs))),
        spec=init_spec,
        freqs_hz=init_freqs,
        freq_idx=init_freqs.size // 2,
    )
    state.recompute_hot_path()

    # Milestone 2 multi-document session (alongside legacy WorkbenchState)
    session = WorkbenchSession()
    page_client = ui.context.client
    compare_refresh_fn: Any = None
    coherence_mechanisms_plot: ui.plotly | None = None

    def _sync_legacy_state_from_slot(slot: OpenDesignSlot) -> None:
        """Mirror an evaluated OpenDesignSlot into WorkbenchState for existing plot/table renderers."""
        from corede.engine import ArtifactMaterializer

        doc = slot.doc
        slot_rev = (slot.slot_id, doc.content_revision)
        if state._synced_slot_rev != slot_rev:
            state.domain_cache_keys.clear()
            state.tab_errors.clear()
            state.clear_lazy_domain_caches()
            state._synced_slot_rev = slot_rev

        if slot.last_resolved_chain is not None:
            resolved_chain = slot.last_resolved_chain
        else:
            try:
                resolved_chain = ArtifactMaterializer().resolve_chain_artifacts(
                    doc.chain, doc.artifacts, doc.evidence_bindings
                )
            except Exception:
                resolved_chain = doc.chain

        state.is_guided_slot = True
        state.chain = resolved_chain
        state.spec = doc.requirements.spec
        state.requirement_source = doc.name
        state.max_blocker_dbm = float(doc.scenario.max_blocker_dbm)
        state.temp_c = float(doc.scenario.temp_c if doc.scenario.temp_c is not None else 25.0)
        state.conservatism = doc.scenario.conservatism
        state.linearity_mode = doc.scenario.linearity_mode or doc.scenario.conservatism.linearity_mode
        state.selected_stage_id = slot.selected_stage_id
        state.last_selected_stage_id = slot.last_selected_stage_id
        state.df_n_antennas = int(doc.coherence.n_antennas)
        state.df_n_channels = int(doc.coherence.n_channels)
        state.df_baseline_m = float(doc.coherence.baseline_m)
        state.df_agc_mode = doc.coherence.agc_mode
        state.df_clock_skew_ps = float(
            max(doc.coherence.per_channel_clock_skew_ps) if doc.coherence.per_channel_clock_skew_ps else 0.0
        )
        state.df_tdoa_sync_ns = float(doc.coherence.tdoa_clock_sync_ns)
        state.df_signal_power_dbm = float(doc.coherence.signal_power_dbm)
        if slot.last_record is not None and slot.last_record.evaluated_grid_hz:
            state.freqs_hz = np.asarray(slot.last_record.evaluated_grid_hz, dtype=float)
        elif doc.scenario.freqs_hz is not None:
            state.freqs_hz = np.asarray(doc.scenario.freqs_hz, dtype=float)
        else:
            state.freqs_hz = np.linspace(
                float(doc.scenario.f_min_hz or 2.1e9),
                float(doc.scenario.f_max_hz or 2.3e9),
                int(doc.scenario.n_points),
            )
        state.freq_idx = max(0, min(doc.reference_view.freq_idx, state.freqs_hz.size - 1))
        state.ladder_corner_c = doc.reference_view.ladder_corner_c
        if slot.last_cascade is not None:
            state.result = slot.last_cascade
            state.adc_interface = slot.last_adc_res
            state.adc_interface_cache_key = state.adc_key()
            state.adc_interface_unavailable = (
                slot.last_record.metrics["ADC_CLIPPING_HEADROOM"].unavailable_reason
                if (slot.last_record and "ADC_CLIPPING_HEADROOM" in slot.last_record.metrics)
                else None
            )
            state.coherence_result = slot.last_coherence
            state.compliance_result = slot.last_compliance
            state.rail_rollup = compute_supply_rail_rollup(resolved_chain)
            try:
                state.diff_result = diff_chains(
                    resolved_chain,
                    resolved_chain,
                    state.freqs_hz,
                    ref_freq_idx=state.freq_idx,
                    max_blocker_dbm=state.max_blocker_dbm,
                    linearity_mode=state.linearity_mode,
                    temp_c=state.temp_c,
                    conservatism=state.conservatism,
                )
            except Exception:
                pass
            state.table_data = build_stage_table(
                resolved_chain,
                slot.last_cascade,
                freq_idx=state.freq_idx,
                max_blocker_dbm=state.max_blocker_dbm,
                diff_result=None,
            )
            if slot.last_record is not None:
                state.guided_warnings = list(slot.last_record.warnings)
                state._refresh_aggregated_warnings()

    def _refresh_active_slot_ui(
        *,
        rebuild_drawer: bool = True,
        reset_zoom: bool = False,
    ) -> None:
        active_sl = session.active_slot
        if active_sl is not None:
            _sync_legacy_state_from_slot(active_sl)
        if _editable_stage_id(state.selected_stage_id) is None:
            state.selected_stage_id = None
            if active_sl is not None:
                active_sl.selected_stage_id = None
            drawer.value = False
        _sync_dependent_controls()
        _build_or_update_stage_strip()
        if rebuild_drawer:
            drawer_content.refresh()
        open_docs_bar.refresh()
        diagnosis_strip.refresh()
        kpi_strip.refresh()
        _update_active_tab_visuals()
        if reset_zoom:
            _reset_plotly_autorange()

    def _schedule_slot_eval(slot_id: str) -> None:
        slot = session.slots.get(slot_id)
        if slot is None:
            return
        ticket = session.begin_evaluation(slot_id)
        doc_snap = slot.doc
        mode_snap = slot.eval_mode

        async def _worker() -> None:
            outcome = None
            err: str | None = None
            try:
                outcome = await run.io_bound(evaluate_design_with_details, doc_snap, mode=mode_snap)
            except Exception as exc:
                err = str(exc)
            if getattr(page_client, "is_deleted", False):
                return
            with page_client:
                committed = session.commit_evaluation(ticket, outcome, error=err)
                if not committed:
                    return
                if session.active_slot_id == slot_id:
                    _refresh_active_slot_ui(rebuild_drawer=True)
                else:
                    open_docs_bar.refresh()

        background_tasks.create(_worker(), name=f"eval-{slot_id}")

    def _activate_slot(slot_id: str, *, evaluate_if_needed: bool = False) -> None:
        slot = session.switch_slot(slot_id)
        if evaluate_if_needed and (slot.last_record is None or slot.result_stale):
            session.evaluate_slot_sync(slot_id)
        _refresh_active_slot_ui(rebuild_drawer=True, reset_zoom=True)

    def _on_guided_slot_mutated(slot_id: str) -> None:
        slot = session.slots.get(slot_id)
        if slot is None:
            return
        if session.active_slot_id == slot_id:
            _refresh_active_slot_ui(rebuild_drawer=True)
        else:
            open_docs_bar.refresh()
        _schedule_slot_eval(slot_id)

    def _export_active_slot(fmt: Literal["json", "csv"]) -> None:
        sl = session.active_slot
        if sl is None:
            return
        try:
            j_txt, c_txt, base = session.export_active_evaluation(sl.slot_id)
            if fmt == "json":
                ui.download(j_txt.encode("utf-8"), filename=f"{base}.results.json")
            else:
                ui.download(c_txt.encode("utf-8"), filename=f"{base}.results.csv")
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _open_new_design() -> None:
        open_new_design_wizard(
            session,
            on_created=lambda sl: _activate_slot(sl.slot_id, evaluate_if_needed=False),
        )

    def _save_active_slot() -> None:
        sl = session.active_slot
        if sl is None:
            _download_workspace()
            return
        try:
            raw_json, fname, unresolved = session.save_slot_json(sl.slot_id)
            ui.download(raw_json.encode("utf-8"), filename=fname)
            open_docs_bar.refresh()
            if unresolved:
                ui.notify(f"Saved with unresolved legacy assets: {', '.join(unresolved)}", type="warning")
            else:
                ui.notify(f"Saved '{sl.doc.name}' as {fname}.", type="positive")
        except Exception as exc:
            ui.notify(f"Save error: {exc}", type="negative")

    def _fork_active_slot() -> None:
        sl = session.active_slot
        if sl is None:
            return
        with ui.dialog() as dlg, ui.card().classes("w-96 p-4"):
            ui.label("Save as New Design (Fork)").classes("text-base font-bold text-slate-900 mb-2")
            name_in = ui.input("New Design Name", value=f"{sl.doc.name} (Fork)").props("outlined dense").classes("w-full mb-3")

            def _do_fork() -> None:
                forked = session.fork_slot(sl.slot_id, new_name=str(name_in.value or "").strip() or None)
                dlg.close()
                _activate_slot(forked.slot_id, evaluate_if_needed=False)
                ui.notify(f"Forked '{forked.doc.name}' (lineage preserved).", type="positive")

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button("Create Fork", icon="call_split", on_click=_do_fork).props("unelevated color=primary dense")
        dlg.open()

    def _confirm_close_slot(slot_id: str) -> None:
        sl = session.slots.get(slot_id)
        if sl is None:
            return
        if not sl.is_dirty:
            session.close_slot(slot_id)
            _refresh_active_slot_ui(rebuild_drawer=True, reset_zoom=True)
            return
        with ui.dialog() as dlg, ui.card().classes("w-96 p-4 bg-white"):
            ui.label("Unsaved Changes").classes("text-base font-bold text-slate-900")
            ui.label(f"Design '{sl.doc.name}' has unsaved edits. Close anyway or save first?").classes(
                "text-xs text-slate-600 mt-1 mb-3"
            )
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")

                def _save_and_close() -> None:
                    raw_j, fname_j, _ = session.save_slot_json(slot_id)
                    ui.download(raw_j.encode("utf-8"), filename=fname_j)
                    session.close_slot(slot_id)
                    dlg.close()
                    _refresh_active_slot_ui(rebuild_drawer=True, reset_zoom=True)

                def _discard_and_close() -> None:
                    session.close_slot(slot_id)
                    dlg.close()
                    _refresh_active_slot_ui(rebuild_drawer=True, reset_zoom=True)

                ui.button("Save & Close", on_click=_save_and_close).props("outline color=primary dense")
                ui.button("Discard & Close", color="negative", on_click=_discard_and_close).props("unelevated dense")
        dlg.open()

    def _open_guided_file_dialog() -> None:
        with ui.dialog() as dlg, ui.card().classes("w-full max-w-lg p-4"):
            ui.label("Open Design, Saved Result, or Legacy File").classes("text-base font-bold text-slate-900 mb-1")
            ui.label("Supports .corede.json designs, SharedEvaluationRecord JSONs, legacy workspaces, and chain sidecars.").classes(
                "text-xs text-slate-600 mb-2"
            )

            async def _on_upload(event: Any) -> None:
                try:
                    raw = await event.file.text()
                    res = session.open_json_text(raw, filename=event.file.name)
                except Exception as exc:
                    ui.notify(f"Could not open file: {exc}", type="negative")
                    return
                dlg.close()
                kind = res["kind"]
                if kind == "design":
                    _activate_slot(res["slot"].slot_id, evaluate_if_needed=False)
                    ui.notify(f"Opened design '{res['slot'].doc.name}'.", type="positive")
                elif kind == "evaluation_result":
                    open_docs_bar.refresh()
                    if compare_refresh_fn is not None:
                        compare_refresh_fn()
                    ui.notify(f"Imported result '{res['entry'].label}' (Inspection only).", type="info")
                elif kind == "comparison_replay":
                    rep = res["replay"]
                    state.active_tab = "ab"
                    tabs.set_value("ab")
                    if compare_refresh_fn is not None:
                        compare_refresh_fn()
                    _update_active_tab_visuals()
                    ui.notify(
                        "Replayed comparison from embedded snapshots: "
                        + ("Reconciled." if rep.reconciled else f"Discrepancies: {len(rep.discrepancies)}."),
                        type="positive" if rep.reconciled else "warning",
                    )
                elif kind == "comparison_inspection":
                    state.active_tab = "ab"
                    tabs.set_value("ab")
                    if compare_refresh_fn is not None:
                        compare_refresh_fn()
                    _update_active_tab_visuals()
                    ui.notify("Opened inspection-only comparison record (no snapshots).", type="info")
                elif kind == "legacy_sidecar":
                    _activate_slot(res["slot"].slot_id, evaluate_if_needed=False)
                    missing = res.get("missing_fields") or []
                    ui.notify(
                        f"Imported legacy chain; review missing settings: {', '.join(missing)}" if missing else "Imported legacy chain.",
                        type="warning" if missing else "info",
                    )
                elif kind == "legacy_workspace":
                    conv = res["conversion"]
                    with ui.dialog() as ws_dlg, ui.card().classes("w-full max-w-md p-4"):
                        ui.label("Import Legacy Workspace").classes("text-base font-bold text-slate-900 mb-1")
                        ui.label(
                            f"Found Active ('{conv.active.name}'), Baseline ('{conv.baseline.name}'), "
                            f"and {len(conv.drafts)} draft(s). Open as independent designs:"
                        ).classes("text-xs text-slate-600 mb-2")

                        def _open_all_ws() -> None:
                            s_act = session.open_document(conv.active, evaluate=True)
                            session.open_document(conv.baseline, evaluate=True)
                            for d_doc in conv.drafts.values():
                                session.open_document(d_doc, evaluate=True)
                            ws_dlg.close()
                            _activate_slot(s_act.slot_id, evaluate_if_needed=False)

                        with ui.row().classes("w-full justify-end gap-2 mt-2"):
                            ui.button("Open Active Only", on_click=lambda: (ws_dlg.close(), _activate_slot(session.open_document(conv.active, evaluate=True).slot_id))).props("outline dense")
                            ui.button("Open All Independently", on_click=_open_all_ws).props("unelevated color=primary dense")
                    ws_dlg.open()

            ui.upload(label="Select .corede.json or .json file", auto_upload=True, on_upload=_on_upload).props('accept=".json"').classes("w-full")
            with ui.row().classes("w-full justify-end mt-2"):
                ui.button("Close", on_click=dlg.close).props("flat dense")
        dlg.open()

    # Re-entrancy guard when programmatically syncing dependent controls
    syncing_controls = False
    workspace_loaded = False
    workspace_last_saved: str | None = None
    undo_chain: Chain | None = None
    pending_candidate: DesignCandidate | None = None

    # Control widget references for two-way state sync
    preset_select: ui.select | None = None
    dirty_preset_badge: ui.badge | None = None
    reset_preset_btn: ui.button | None = None
    undo_btn: ui.button | None = None
    blocker_input: ui.number | None = None
    freq_select: ui.select | None = None
    temp_select: ui.select | None = None
    temp_override_badge: ui.badge | None = None
    linearity_select: ui.select | None = None
    rbw_in: ui.number | None = None
    rtbw_in: ui.number | None = None
    snr_in: ui.number | None = None
    lvl_st_sel: ui.select | None = None
    lvl_adc_load_in: ui.number | None = None
    lvl_run_btn: ui.button | None = None
    ab_baseline_select: ui.select | None = None
    sweep_stage_x_select: ui.select | None = None
    sweep_field_x_select: ui.select | None = None
    sweep_min_x_input: ui.number | None = None
    sweep_max_x_input: ui.number | None = None
    sweep_steps_x_input: ui.number | None = None
    sweep_2d_switch: ui.switch | None = None
    sweep_2d_row: ui.row | None = None
    sweep_stage_y_select: ui.select | None = None
    sweep_field_y_select: ui.select | None = None
    sweep_min_y_input: ui.number | None = None
    sweep_max_y_input: ui.number | None = None
    sweep_steps_y_input: ui.number | None = None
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
    warnings_expansion: ui.expansion | None = None
    stage_count_label: ui.label | None = None
    stage_cards_row: ui.row | None = None
    rendered_card_order: list[str] = []
    card_refs: dict[str, dict[str, Any]] = {}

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
    co_site_profile_select: ui.select | None = None
    pll_loop_input: ui.number | None = None
    df_signal_input: ui.number | None = None
    reva_evb_switch: ui.switch | None = None
    reva_deembed_switch: ui.switch | None = None
    reva_metric_select: ui.select | None = None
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

    def _stage_table_rows() -> list[dict[str, Any]]:
        assert state.table_data is not None
        rows = state.table_data.to_dict_rows()
        for row in rows:
            stage_id = _editable_stage_id(row["stage_id"]) if row["row_kind"] != "removed_stage" else None
            row["editable_stage"] = stage_id
            row["is_selected"] = stage_id is not None and stage_id == state.selected_stage_id
        return rows

    def _sync_chain_bw_inputs() -> None:
        nonlocal syncing_controls
        prev_sync = syncing_controls
        syncing_controls = True
        try:
            sl_bw = session.active_slot
            cur_rbw = float(sl_bw.doc.scenario.rbw_hz) if sl_bw is not None else float(state.chain.rbw_hz)
            cur_rtbw = float(sl_bw.doc.scenario.rtbw_hz) if sl_bw is not None else float(state.chain.rtbw_hz)
            cur_snr = float(sl_bw.doc.scenario.snr_min_db) if sl_bw is not None else float(state.chain.snr_min_db)
            if rbw_in is not None:
                rbw_in.value = cur_rbw
                rbw_in.update()
            if rtbw_in is not None:
                rtbw_in.value = cur_rtbw
                rtbw_in.update()
            if snr_in is not None:
                snr_in.value = cur_snr
                snr_in.update()
        finally:
            syncing_controls = prev_sync

    def _sync_auto_level_controls() -> None:
        nonlocal syncing_controls
        prev_sync = syncing_controls
        syncing_controls = True
        try:
            state.sync_sweep_defaults_for_chain()
            lvl_opts = state.tunable_level_stage_options()
            if state.level_target_stage_id not in lvl_opts and lvl_opts:
                state.level_target_stage_id = next(iter(lvl_opts.keys()))
            if lvl_st_sel is not None:
                lvl_st_sel.options = lvl_opts
                lvl_st_sel.value = state.level_target_stage_id if state.level_target_stage_id in lvl_opts else None
                lvl_st_sel.update()
            if lvl_adc_load_in is not None:
                lvl_adc_load_in.value = float(state.target_adc_loading_db)
                lvl_adc_load_in.update()
            if lvl_run_btn is not None:
                if state.level_target_stage_id in lvl_opts:
                    p_name = state.level_target_param_name(state.level_target_stage_id)
                    lvl_run_btn.set_text(f"Level {state.level_target_stage_id}.{p_name}")
                    lvl_run_btn.enable()
                else:
                    lvl_run_btn.set_text("No Tunable Stage")
                    lvl_run_btn.disable()
                lvl_run_btn.update()
        finally:
            syncing_controls = prev_sync

    def _sync_dirty_indicators() -> None:
        in_guided = session.active_slot is not None
        dirty = (not in_guided) and state.is_preset_dirty()
        if preset_select is not None:
            preset_select.set_visibility(not in_guided)
        if dirty_preset_badge is not None:
            dirty_preset_badge.set_visibility(dirty)
        if reset_preset_btn is not None:
            reset_preset_btn.set_visibility(dirty)
        if undo_btn is not None:
            undo_btn.set_visibility((not in_guided) and (undo_chain is not None))

    def _sync_dependent_controls() -> None:
        nonlocal syncing_controls
        syncing_controls = True
        try:
            if preset_select is not None:
                preset_select.value = state.preset_name
                preset_select.update()
            _sync_dirty_indicators()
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
            if blocker_input is not None:
                blocker_input.value = state.max_blocker_dbm
                blocker_input.update()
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
            _sync_chain_bw_inputs()
            _sync_auto_level_controls()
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
            if reva_evb_switch is not None:
                reva_evb_switch.value = state.evb_overlay_enabled
            if reva_deembed_switch is not None:
                reva_deembed_switch.value = state.evb_deembed_enabled
            if reva_metric_select is not None:
                reva_metric_select.value = state.reva_target_metric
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
            if sweep_steps_x_input is not None:
                sweep_steps_x_input.value = state.sweep_steps
                sweep_steps_x_input.update()
            if sweep_2d_switch is not None:
                sweep_2d_switch.value = state.sweep_2d_enabled
                sweep_2d_switch.update()
            if sweep_2d_row is not None:
                sweep_2d_row.set_visibility(state.sweep_2d_enabled)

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
            if sweep_steps_y_input is not None:
                sweep_steps_y_input.value = state.sweep_steps_2
                sweep_steps_y_input.update()

            # Sync Co-Site controls
            if co_site_profile_select is not None:
                co_site_profile_select.value = state.cosite_profile_name
            if pll_loop_input is not None:
                pll_loop_input.value = state.pll_f_loop_khz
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
            if df_signal_input is not None:
                df_signal_input.value = state.df_signal_power_dbm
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
    drawer = ui.right_drawer(value=False, bordered=True).props('id="corede-edit-drawer"').classes("bg-white w-96 p-4")

    def _close_drawer(*, restore_focus: bool = True) -> None:
        target_id = state.selected_stage_id or state.last_selected_stage_id
        drawer.value = False
        if restore_focus and target_id:
            ui.run_javascript(
                f"""
                setTimeout(() => {{
                  const card = document.querySelector('[data-stage-id={json.dumps(target_id)}]');
                  if (card) {{
                    card.scrollIntoView({{block: 'nearest', inline: 'nearest'}});
                    card.focus({{preventScroll: true}});
                  }}
                }}, 60);
                """
            )

    drawer.on("keydown.escape", lambda: _close_drawer(restore_focus=True))

    def _commit_stage_number(stage_id: str, field_name: str, widget: ui.number, *, allow_none: bool = False) -> None:
        raw_val = widget.value
        if raw_val is None and not allow_none:
            return
        if session.active_slot is not None:
            sl = session.active_slot
            st_g = next((s for s in sl.doc.chain.stages if s.id == stage_id), None)
            if st_g is None:
                return
            cur_v = getattr(st_g, field_name, None)
            if raw_val is None:
                if cur_v is None:
                    return
                try:
                    session.update_stage_scalar_datasheet(sl.slot_id, stage_id, {}, clear_fields=(field_name,))
                    _on_guided_slot_mutated(sl.slot_id)
                except Exception as exc:
                    ui.notify(str(exc), type="negative")
                return
            new_v = int(round(float(raw_val))) if field_name == "order" else float(raw_val)
            if cur_v is not None and math.isclose(float(cur_v), float(new_v), rel_tol=1e-9, abs_tol=1e-12):
                return
            try:
                if field_name in ("gain_db", "insertion_loss_db", "conversion_gain_db", "gain_delta_db", "nf_db", "iip3_dbm", "iip2_dbm", "p1db_dbm", "p_max_cw_dbm", "dc_power_w"):
                    session.update_stage_scalar_datasheet(sl.slot_id, stage_id, {field_name: new_v})
                else:
                    upd_st = st_g.model_copy(update={field_name: new_v})
                    session.update_doc(sl.slot_id, lambda doc: doc.model_copy(update={"chain": replace_stage(doc.chain, stage_id, upd_st)}))
                _on_guided_slot_mutated(sl.slot_id)
            except Exception as exc:
                ui.notify(str(exc), type="negative")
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
            _replace_chain(replace_stage(state.chain, stage_id, updated), rebuild_drawer=False)
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _commit_antenna_field(field_name: str, raw_val: Any) -> None:
        if session.active_slot is not None:
            sl = session.active_slot
            if sl.doc.chain.antenna is None or raw_val is None:
                return
            try:
                upd_dict_g: dict[str, Any] = {field_name: raw_val}
                if field_name == "t_ant_mode" and raw_val == "custom" and sl.doc.chain.antenna.t_ant_k is None:
                    upd_dict_g["t_ant_k"] = 290.0
                ant_upd_g = sl.doc.chain.antenna.model_copy(update=upd_dict_g)
                session.update_doc(sl.slot_id, lambda doc: doc.model_copy(update={"chain": doc.chain.model_copy(update={"antenna": ant_upd_g})}))
                _on_guided_slot_mutated(sl.slot_id)
            except Exception as exc:
                ui.notify(str(exc), type="negative")
            return
        if state.chain.antenna is None or raw_val is None:
            return
        try:
            upd_dict: dict[str, Any] = {field_name: raw_val}
            if field_name == "t_ant_mode" and raw_val == "custom" and state.chain.antenna.t_ant_k is None:
                upd_dict["t_ant_k"] = 290.0
            ant_upd = state.chain.antenna.model_copy(update=upd_dict)
            _replace_chain(state.chain.model_copy(update={"antenna": ant_upd}), rebuild_drawer=(field_name == "t_ant_mode"))
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _commit_adc_field(field_name: str, raw_val: Any, *, allow_none: bool = False) -> None:
        if session.active_slot is not None:
            sl = session.active_slot
            if sl.doc.chain.adc is None:
                return
            nv_g: float | None = None if (raw_val is None or raw_val == "") else float(raw_val)
            if nv_g is None and not allow_none:
                return
            try:
                adc_upd_g = sl.doc.chain.adc.model_copy(update={field_name: nv_g})
                session.update_doc(sl.slot_id, lambda doc: doc.model_copy(update={"chain": doc.chain.model_copy(update={"adc": adc_upd_g})}))
                _on_guided_slot_mutated(sl.slot_id)
            except Exception as exc:
                ui.notify(str(exc), type="negative")
            return
        if state.chain.adc is None:
            return
        if raw_val is None or raw_val == "":
            if not allow_none:
                return
            new_val: float | None = None
        else:
            new_val = float(raw_val)
        cur_val = getattr(state.chain.adc, field_name, None)
        if cur_val is None and new_val is None:
            return
        if cur_val is not None and new_val is not None and math.isclose(float(cur_val), float(new_val), rel_tol=1e-9, abs_tol=1e-12):
            return
        try:
            adc_upd = state.chain.adc.model_copy(update={field_name: new_val})
            _replace_chain(state.chain.model_copy(update={"adc": adc_upd}), rebuild_drawer=False)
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
                ui.button(icon="close", on_click=lambda: _close_drawer(restore_focus=True)).props(
                    'flat dense aria-label="Close drawer"'
                )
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
                ui.button(icon="close", on_click=lambda: _close_drawer(restore_focus=True)).props(
                    'flat dense aria-label="Close drawer"'
                )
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
                inp.on("blur", lambda _, f=fn, w=inp: _commit_adc_field(f, w.value))
                inp.on("keydown.enter", lambda _, f=fn, w=inp: _commit_adc_field(f, w.value))
            kb_inp = (
                ui.number(
                    label="Clock Kickback (dBm, LPI optional)",
                    value=float(adc.clock_kickback_dbm) if adc.clock_kickback_dbm is not None else None,
                    placeholder="Unset (e.g. -65)",
                    min=-140.0,
                    max=10.0,
                    step=1.0,
                )
                .props("outlined dense clearable")
                .classes("w-full mb-2")
            )
            kb_inp.on("blur", lambda _, w=kb_inp: _commit_adc_field("clock_kickback_dbm", w.value, allow_none=True))
            kb_inp.on(
                "keydown.enter",
                lambda _, w=kb_inp: _commit_adc_field("clock_kickback_dbm", w.value, allow_none=True),
            )
            kb_inp.on("clear", lambda _: _commit_adc_field("clock_kickback_dbm", None, allow_none=True))
            ui.label(
                "Leave Clock Kickback empty when datasheet/EVB value is unknown (LPI reports it as unevaluated)."
            ).classes("text-[11px] text-slate-500 mb-1")
            ui.label("Press Enter or click outside a field to commit.").classes("text-[11px] text-slate-500 mt-1")
            if session.active_slot is not None:
                render_adc_drawer_actions(
                    session,
                    session.active_slot.slot_id,
                    on_changed=lambda: _on_guided_slot_mutated(session.active_slot.slot_id) if session.active_slot else None,
                )
            return

        stage = next((s for s in state.chain.stages if s.id == state.selected_stage_id), None)
        if stage is None:
            ui.label(f"Stage '{state.selected_stage_id}' removed.").classes("text-slate-500")
            return

        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"{stage.id} ({stage.kind})").classes("text-lg font-bold text-slate-800")
            ui.button(icon="close", on_click=lambda: _close_drawer(restore_focus=True)).props(
                'flat dense aria-label="Close drawer"'
            )

        ui.badge(stage.fidelity.value, color="primary").classes("mb-2")
        if stage.is_sparam_backed:
            ui.label(
                "S-parameter backed: scalar gain_db is locked. Use gain_delta_db or detach to parametric."
            ).classes("text-xs text-amber-800 bg-amber-50 p-2 rounded mb-2")
            ui.button(
                "Detach .s2p -> Parametric",
                on_click=lambda s=stage: _apply_stage_replace(s.to_parametric()),
            ).props("outline dense color=warning").classes("mb-2")

        # Structural & evidence actions
        if session.active_slot is not None:
            render_stage_structural_actions(
                session,
                session.active_slot.slot_id,
                stage,
                on_changed=lambda: _on_guided_slot_mutated(session.active_slot.slot_id) if session.active_slot else None,
            )
            render_stage_evidence_panel(
                session,
                session.active_slot.slot_id,
                stage,
                on_changed=lambda: _on_guided_slot_mutated(session.active_slot.slot_id) if session.active_slot else None,
                on_compare_open=lambda: (
                    _on_guided_slot_mutated(session.active_slot.slot_id) if session.active_slot else None,
                    setattr(state, "active_tab", "ab"),
                    compare_refresh_fn() if compare_refresh_fn is not None else None,
                    _update_active_tab_visuals(),
                ),
            )
        else:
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
        optional_nullable = {"iip3_dbm", "iip2_dbm", "p1db_dbm", "p_max_cw_dbm"}
        for field_name, label, lo, hi, step in _EDITABLE_STAGE_FIELDS:
            if not hasattr(stage, field_name):
                continue
            if stage.is_sparam_backed and field_name in ("gain_db", "insertion_loss_db", "conversion_gain_db"):
                continue
            if not stage.is_sparam_backed and field_name == "gain_delta_db":
                continue
            val = getattr(stage, field_name)
            is_clearable = (session.active_slot is not None) and (field_name in optional_nullable)
            if val is None and field_name not in ("gain_delta_db",) and not is_clearable:
                continue
            num_val = (0.0 if field_name == "gain_delta_db" else None) if val is None else float(val)
            num_inp = ui.number(
                label=label,
                value=num_val,
                placeholder="unknown" if is_clearable else None,
                min=lo,
                max=hi,
                step=step,
            ).props("outlined dense" + (" clearable" if is_clearable else "")).classes("w-full mb-1")
            num_inp.on("blur", lambda _, sid=stage.id, fn=field_name, w=num_inp, cl=is_clearable: _commit_stage_number(sid, fn, w, allow_none=cl))
            num_inp.on(
                "keydown.enter",
                lambda _, sid=stage.id, fn=field_name, w=num_inp, cl=is_clearable: _commit_stage_number(sid, fn, w, allow_none=cl),
            )
            if is_clearable:
                num_inp.on("clear", lambda _, sid=stage.id, fn=field_name, w=num_inp: _commit_stage_number(sid, fn, w, allow_none=True))

    with drawer:
        drawer_content()

    # -----------------------------------------------------------------------
    # Refreshable Sections
    # -----------------------------------------------------------------------
    def _fmt_delta_text(md: Any, *, oob: bool) -> str:
        if oob:
            return "RF comparison unavailable"
        if not math.isfinite(md.delta):
            return "Δ N/A"
        if abs(md.delta) >= 1e6:
            txt = f"Δ {md.delta:+.2e} {md.unit}".strip()
        else:
            txt = f"Δ {md.delta:+.2f} {md.unit}".strip()
        return txt

    def _diagnose_stage(
        stage_id: str, freq_hz: float | None = None, corner_temp_c: float | None = None, *, target_tab: str = "ladder",
    ) -> None:
        reslice = False
        if freq_hz is not None and state.freqs_hz[0] <= freq_hz <= state.freqs_hz[-1]:
            state.freq_idx = int(np.argmin(np.abs(state.freqs_hz - freq_hz)))
            if session.active_slot is not None:
                sl = session.active_slot
                sl.doc = sl.doc.model_copy(
                    update={"reference_view": sl.doc.reference_view.model_copy(update={"freq_idx": state.freq_idx})}
                )
            _sync_dependent_controls()
            reslice = True
        if state.result is not None and corner_temp_c in (state.result.corner_results or {}):
            state.ladder_corner_c = corner_temp_c
            reslice = True
        if reslice:
            state.recompute_display_slice()
        if tabs.value != target_tab:
            tabs.set_value(target_tab)
        if stage_id:
            _select_stage(stage_id, reveal=True)
        ui.run_javascript(
            "setTimeout(() => document.getElementById('corede-ladder')?.scrollIntoView({block:'nearest'}), 80)"
        )

    def _editable_stage_id(stage_id: str | None) -> str | None:
        if state.chain.adc is not None and stage_id in ("ADC / Load", "__adc__", state.chain.adc.id):
            return "__adc__"
        if state.chain.antenna is not None and stage_id in ("__antenna__", "__antenna_noise__", state.chain.antenna.id):
            return "__antenna__"
        return stage_id if any(stage.id == stage_id for stage in state.chain.stages) else None

    def _on_ladder_click(event: Any) -> None:
        if isinstance(event.args, str):
            stage_id = _editable_stage_id(event.args)
            if stage_id is not None:
                _select_stage(stage_id, reveal=True)

    @ui.refreshable
    def open_docs_bar() -> None:
        if not session.slots:
            with ui.card().classes("w-full px-3 py-2 bg-blue-50/70 border border-blue-200 shadow-sm"):
                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.column().classes("gap-0"):
                        ui.label("Guided Coherent Receiver Workbench").classes("text-sm font-bold text-slate-900")
                        ui.label(
                            "Start a fresh two-channel trade study with New Design, open a saved .corede.json / result / legacy file, "
                            "or explore the reference preset loaded below."
                        ).classes("text-xs text-slate-600")
                    with ui.row().classes("items-center gap-2"):
                        ui.button("New Design", icon="add_circle", on_click=_open_new_design).props(
                            "unelevated color=primary dense no-caps"
                        )
                        ui.button("Open File", icon="folder_open", on_click=_open_guided_file_dialog).props(
                            "outline color=primary dense no-caps"
                        )
            return

        with ui.card().classes("w-full px-2.5 py-1.5 bg-white border border-slate-200 shadow-sm"):
            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                with ui.row().classes("items-center gap-1.5 flex-wrap"):
                    ui.label("Designs:").classes("text-xs font-bold text-slate-600")
                    for sid, sl in list(session.slots.items()):
                        is_active = sid == session.active_slot_id
                        topo = classify_chain_topology(sl.doc.chain)
                        with ui.row().classes(
                            f"items-center gap-1 px-2 py-0.5 rounded border cursor-pointer "
                            + ("bg-blue-50 border-blue-500" if is_active else "bg-slate-50 border-slate-200")
                        ):
                            ui.button(
                                session.slot_display_label(sl),
                                on_click=lambda s_id=sid: _activate_slot(s_id, evaluate_if_needed=True),
                            ).props(f"flat dense size=sm no-caps color={'primary' if is_active else 'dark'}")
                            ui.badge(topo.kind, color="blue-grey").props("outline dense")
                            ui.button(
                                icon="close",
                                on_click=lambda s_id=sid: _confirm_close_slot(s_id),
                            ).props("flat dense size=xs color=grey-7")
                with ui.row().classes("items-center gap-1.5 flex-wrap"):
                    ui.button("New Design", icon="add", on_click=_open_new_design).props("unelevated color=primary dense size=sm no-caps")
                    ui.button("Open", icon="folder_open", on_click=_open_guided_file_dialog).props("outline dense size=sm no-caps")
                    ui.button("Save", icon="save", on_click=_save_active_slot).props("outline dense size=sm no-caps")
                    ui.button("Save as New", icon="call_split", on_click=_fork_active_slot).props("outline dense size=sm no-caps")
                    ui.button("Export JSON", icon="download", on_click=lambda: _export_active_slot("json")).props("outline dense size=sm no-caps")
                    ui.button("Export CSV", icon="table_view", on_click=lambda: _export_active_slot("csv")).props("outline dense size=sm no-caps")
                    ui.button(
                        "Legacy Presets",
                        on_click=lambda: (
                            setattr(session, "active_slot_id", None),
                            open_docs_bar.refresh(),
                            _update_active_tab_visuals(),
                        ),
                    ).props("flat dense size=sm no-caps")

    @ui.refreshable
    def diagnosis_strip() -> None:
        active_sl = session.active_slot
        if active_sl is not None:
            doc = active_sl.doc
            rec = active_sl.last_record
            topo = classify_chain_topology(doc.chain)
            with ui.card().classes("w-full px-3 py-2 gap-1 border border-slate-200 shadow-sm"):
                if active_sl.result_stale or active_sl.is_evaluating:
                    with ui.row().classes("w-full items-center gap-2 bg-amber-50 border border-amber-300 rounded px-2 py-1"):
                        ui.badge("EVALUATING..." if active_sl.is_evaluating else "STALE RESULT", color="warning").props("dense")
                        ui.label("Inputs changed; displayed metrics reflect the previous run until evaluation completes.").classes("text-xs text-amber-900")
                if active_sl.incomplete_edit_errors:
                    ui.label("Topology error: " + "; ".join(active_sl.incomplete_edit_errors)).classes("text-xs text-red-700 bg-red-50 rounded px-2 py-1")
                if active_sl.legacy_missing_fields:
                    ui.label("Legacy chain missing scenario inputs: " + ", ".join(active_sl.legacy_missing_fields)).classes("text-xs text-amber-900 bg-amber-50 rounded px-2 py-1")

                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.label(doc.name).classes("text-base font-bold text-slate-900")
                        ui.badge(topo.label, color="primary" if topo.supported else "negative").props("outline dense")
                        if rec is not None:
                            arr = rec.array_summary
                            ui.badge(
                                f"{arr.n_antennas} Ant / {arr.n_channels} Ch · {arr.array_mode}",
                                color="positive" if arr.in_guided_scope else "warning",
                            ).props("outline dense")
                            ui.label(f"Eval ID: {rec.full_short_id}").tooltip(rec.full_evaluation_id).classes("text-[11px] font-mono text-slate-600")
                    ui.button("Requirements & grid", on_click=_open_requirements).props("flat dense size=sm no-caps")

                if rec is not None:
                    ec = rec.effective_conditions
                    ui.label(
                        f"Scenario: {rec.evaluated_grid_hz[0]/1e6:g}–{rec.evaluated_grid_hz[-1]/1e6:g} MHz | "
                        f"RBW={float(ec.get('rbw_hz', 0))/1e3:g} kHz | RTBW={float(ec.get('rtbw_hz', 0))/1e6:g} MHz | "
                        f"T_casc={ec.get('temp_corners_cascade_c')} °C | T_coh={ec.get('temp_corners_coherence_c')} °C | "
                        f"T_hr={ec.get('temp_corners_headroom_c')} °C"
                    ).classes("text-xs text-slate-700")

                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        hr_m = rec.metrics.get("ADC_CLIPPING_HEADROOM")
                        if hr_m is not None and hr_m.values and hr_m.values[0] is not None:
                            hr_v = float(hr_m.values[0])
                            hr_f = float(hr_m.freqs_hz[0])
                            hr_t = hr_m.evaluated_temps_c[0] if hr_m.evaluated_temps_c else None
                            ui.button(
                                f"ADC clipping {hr_v:+.1f} dB @ {hr_f/1e6:.1f} MHz",
                                icon="warning" if hr_v < 0 else "show_chart",
                                color="negative" if hr_v < 0 else ("warning" if hr_v < 3 else "positive"),
                                on_click=lambda f_h=hr_f, t_h=hr_t: _diagnose_stage("__adc__", f_h, t_h),
                            ).props("outline dense size=sm no-caps")
                        else:
                            reason = hr_m.unavailable_reason if hr_m else "No ADC endpoint"
                            ui.badge(f"ADC clipping unavailable: {reason}", color="warning").props("outline dense")

                        if state.table_data is not None:
                            stage_margins = [
                                (value, label, row.stage_id, corner)
                                for row in state.table_data.rows if row.row_kind == "stage"
                                for value, label, corner in (
                                    (row.p1db_margin_db, "P1dB", row.p1db_corner_c),
                                    (row.p_max_cw_margin_db, "CW limit", row.pmax_corner_c),
                                ) if value is not None and math.isfinite(value)
                            ]
                            if stage_margins:
                                margin, label, stage_id, corner = min(stage_margins)
                                ui.button(
                                    f"{stage_id} {label} {margin:+.1f} dB",
                                    color="negative" if margin < 0 else "primary",
                                    on_click=lambda sid=stage_id, temp=corner: _diagnose_stage(sid, corner_temp_c=temp),
                                ).props("flat dense size=sm no-caps")

                        for tr in rec.target_rows:
                            t_col = "positive" if tr.status == ComplianceStatus.PASS else ("negative" if tr.status == ComplianceStatus.FAIL else "warning")
                            mgn_s = f"{tr.nominal_margin:+.2f} {tr.margin_unit}" if tr.nominal_margin is not None else ""
                            freq_s = f" @ {tr.limiting_freq_hz/1e6:g} MHz" if tr.limiting_freq_hz is not None else ""
                            paren_s = f" ({mgn_s}{freq_s})" if (mgn_s or freq_s) else ""
                            dest_tab = "coherence" if tr.metric == "RF_DELAY_PHASE" else "ladder"
                            impl_stage = tr.affected_stages[0] if tr.affected_stages else (
                                next((s.id for s in doc.chain.stages if not s.bypassed), "")
                            )
                            reason_s = f" | {tr.evidence_status}" if tr.evidence_status else ""
                            ui.button(
                                f"{tr.metric}: {tr.status.value}{paren_s}",
                                color=t_col,
                                on_click=lambda r=tr, sid=impl_stage, tb=dest_tab: _diagnose_stage(
                                    sid, r.limiting_freq_hz, r.limiting_temp_c, target_tab=tb
                                ),
                            ).props("outline dense size=sm no-caps").tooltip(
                                f"Eval: {tr.evaluated_conditions} | Req: {tr.required_conditions} | Qual: {tr.evidence_qualification}{reason_s}"
                            )
            return

        assert state.table_data is not None
        corners = state.effective_temp_corners()
        required = state.spec
        grid = state.freqs_hz
        freq_covered = grid[0] <= required.f_min_hz * (1 + 1e-6) and grid[-1] >= required.f_max_hz * (1 - 1e-6)
        temp_covered = min(corners) <= required.temp_min_c and max(corners) >= required.temp_max_c
        with ui.card().classes("w-full px-3 py-2 gap-1 border border-slate-200 shadow-sm"):
            with ui.row().classes("w-full items-center justify-between gap-1"):
                ui.label(state.chain.name).classes("text-base font-bold text-slate-900")
                baseline_status = ""
                if state.diff_result is not None and not state.diff_result.ref_freq_baseline_in_scope:
                    baseline_status = " · RF comparison unavailable"
                ui.label(f"Baseline A · {state.baseline_preset_label}{baseline_status}").classes("text-xs text-slate-600")
            with ui.row().classes("w-full items-center gap-x-4 gap-y-1"):
                ui.label(
                    f"Required · {required.f_min_hz/1e6:g}–{required.f_max_hz/1e6:g} MHz · "
                    f"{required.temp_min_c:+g} to {required.temp_max_c:+g} °C"
                ).tooltip(f"{required.name} · {state.requirement_source}").classes("text-xs text-slate-700")
                ui.label(
                    f"Evaluated · {grid[0]/1e6:g}–{grid[-1]/1e6:g} MHz · "
                    f"{'/'.join(f'{temp:+g}' for temp in corners)} °C"
                ).classes("text-xs text-slate-700")
                if not (freq_covered and temp_covered):
                    ui.badge("Partial frequency / temperature coverage" if not freq_covered and not temp_covered
                             else "Partial frequency coverage" if not freq_covered else "Partial temperature coverage",
                             color="amber-9").props("outline")
                ui.button("Requirements & grid", on_click=_open_requirements).props("flat dense size=sm no-caps")
            with ui.row().classes("w-full items-center gap-x-4 gap-y-1"):
                ui.label(
                    f"Reference · {grid[state.freq_idx]/1e6:g} MHz · blocker {state.max_blocker_dbm:g} dBm"
                ).classes("text-xs text-slate-600")
                adc = state.adc_interface
                if adc is not None and math.isfinite(adc.clipping_margin_hard_db):
                    margin = adc.clipping_margin_hard_db
                    color = "negative" if margin < 0 else "warning" if margin < 3 else "positive"
                    ui.button(
                        f"ADC clipping {margin:+.1f} dB", icon="warning" if margin < 0 else "show_chart",
                        color=color, on_click=lambda: _diagnose_stage("__adc__"),
                    ).props("outline dense size=sm no-caps").tooltip(
                        f"Evaluated at {grid[state.freq_idx]/1e6:.2f} MHz · blocker {state.max_blocker_dbm:g} dBm"
                    )
                else:
                    reason = state.adc_interface_unavailable
                    ui.label(f"ADC clipping · {'unavailable' if reason else 'pending'}").classes(
                        "text-xs text-amber-800"
                    ).tooltip(reason or "Awaiting evaluation")
                stage_margins = [
                    (value, label, row.stage_id, corner)
                    for row in state.table_data.rows if row.row_kind == "stage"
                    for value, label, corner in (
                        (row.p1db_margin_db, "P1dB", row.p1db_corner_c),
                        (row.p_max_cw_margin_db, "CW limit", row.pmax_corner_c),
                    ) if value is not None and math.isfinite(value)
                ]
                if stage_margins:
                    margin, label, stage_id, corner = min(stage_margins)
                    tc = f" at {corner:+g} °C" if corner is not None else ""
                    ui.button(
                        f"{stage_id} {label} {margin:+.1f} dB{tc}",
                        color="negative" if margin < 0 else "primary",
                        on_click=lambda sid=stage_id, temp=corner: _diagnose_stage(sid, corner_temp_c=temp),
                    ).props("flat dense size=sm no-caps")
                core_critical = [
                    warning for source, _, warning in state.tagged_warnings
                    if source in ("Cascade", "ADC Interface", "Power Tree") and warning.severity.value == "critical"
                ]
                if core_critical:
                    warning = core_critical[0]
                    text = "ADC clipping exceeded" if warning.code == "ADC_CLIPPING_EXCEEDED" else warning.code
                    ui.button(text, on_click=_jump_to_warnings, color="negative").props(
                        "flat dense size=sm no-caps"
                    ).tooltip(warning.message)
                else:
                    ui.button("Diagnostics", on_click=_jump_to_warnings).props("flat dense size=sm no-caps")

    def _jump_to_warnings() -> None:
        if state.active_tab != "ladder":
            state.active_tab = "ladder"
            tabs.set_value("ladder")
            _update_active_tab_visuals()
        if warnings_expansion is not None:
            warnings_expansion.value = True
            warnings_expansion.update()
        ui.run_javascript(
            "setTimeout(() => { const el = document.getElementById('corede-warnings-section'); if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'}); }, 60);"
        )

    @ui.refreshable
    def kpi_strip() -> None:
        if session.active_slot is not None and session.active_slot.last_record is not None:
            rec = session.active_slot.last_record
            f = max(0, min(state.freq_idx, len(rec.evaluated_grid_hz) - 1)) if rec.evaluated_grid_hz else 0
            lead_keys = [
                ("G_T", "Gain (G_T)"),
                ("NF_IEEE", "IEEE NF"),
                ("MDS", "MDS (RBW)"),
                ("SFDR3", "Thermal SFDR3"),
                ("ADC_CLIPPING_HEADROOM", "ADC Headroom"),
                ("CLOCK_SKEW_PHASE", "ADC Skew Phase"),
                ("RF_DELAY_PHASE", "RF Delay (±RTBW/2)"),
            ]
            with ui.row().classes("corede-metrics w-full gap-1.5 flex-wrap items-stretch"):
                for mk, title_lbl in lead_keys:
                    ms = rec.metrics.get(mk)
                    if ms is None:
                        continue
                    idx = 0 if mk == "ADC_CLIPPING_HEADROOM" else min(f, len(ms.values) - 1)
                    val = ms.values[idx] if ms.values else None
                    val_str = f"{val:.2f} {ms.units}" if val is not None else "Unavailable"
                    with ui.card().classes("px-2.5 py-1 shadow-sm border border-slate-200 min-w-[122px]"):
                        ui.label(title_lbl).classes("text-[10px] text-slate-500 font-medium leading-tight")
                        ui.label(val_str).classes("text-sm font-bold text-slate-900 leading-snug")
                        ui.label(ms.evidence_qualification.replace("_", " ")).classes(
                            "text-[10px] font-semibold leading-tight "
                            + ("text-emerald-700" if ms.evidence_qualification == "supported" else "text-amber-700")
                        )
            return

        assert state.result is not None and state.diff_result is not None
        res = state.result
        diff = state.diff_result
        f = state.freq_idx
        deltas = diff.summary_deltas
        oob_rf = not diff.ref_freq_baseline_in_scope

        if oob_rf and diff.baseline_supported_span_hz is not None:
            b_lo, b_hi = diff.baseline_supported_span_hz
            a_lo, a_hi = float(np.min(state.freqs_hz)), float(np.max(state.freqs_hz))
            ov_txt = (
                f"{diff.common_freq_span_hz[0]/1e6:.1f}–{diff.common_freq_span_hz[1]/1e6:.1f} MHz"
                if diff.common_freq_span_hz is not None
                else "None"
            )
            with ui.row().classes(
                "w-full items-center justify-between bg-amber-50 border border-amber-300 rounded px-2.5 py-1 gap-2 flex-wrap"
            ):
                ui.label(
                    f"Out-of-Band Baseline Comparison: Active {a_lo/1e6:.1f}–{a_hi/1e6:.1f} MHz vs "
                    f"Baseline A '{state.baseline_preset_label}' ({b_lo/1e6:.1f}–{b_hi/1e6:.1f} MHz) | "
                    f"Common span: {ov_txt}. RF comparison unavailable at {float(state.freqs_hz[f])/1e6:.1f} MHz."
                ).classes("text-[11px] font-medium text-amber-900")
                ui.button(
                    "Align Baseline A to Active Preset",
                    on_click=_align_baseline_to_active_preset,
                ).props("dense outline color=warning")

        cards: list[tuple[str, str, Any, bool]] = [
            ("G_T", f"{float(res.g_t_tot_db[f]):+.2f} dB", deltas["g_t_tot_db"], True),
            ("NF_IEEE", f"{float(res.nf_ieee_db[f]):.2f} dB", deltas["nf_ieee_db"], True),
            ("T_sys", f"{float(res.t_sys_k[f]):.0f} K", deltas["t_sys_k"], True),
            ("MDS (RBW)", f"{float(res.mds_rbw_dbm[f]):.1f} dBm", deltas["mds_rbw_dbm"], True),
        ]
        if res.mds_elint_dbm is not None and "mds_elint_dbm" in deltas:
            cards.append(("MDS (ELINT)", f"{float(res.mds_elint_dbm[f]):.1f} dBm", deltas["mds_elint_dbm"], True))
        cards.extend(
            [
                ("IIP3", f"{float(res.iip3_dbm[f]):+.1f} dBm", deltas["iip3_dbm"], True),
                ("SFDR3", f"{float(res.sfdr3_thermal_db[f]):.1f} dB", deltas["sfdr3_thermal_db"], True),
                ("DC Power", f"{deltas['dc_power_w'].value_b:.2f} W", deltas["dc_power_w"], False),
            ]
        )

        core = [warning for source, _, warning in state.tagged_warnings if source in ("Cascade", "ADC Interface", "Power Tree")]
        n_crit = sum(1 for w in core if w.severity.value == "critical")
        n_warn = sum(1 for w in core if w.severity.value == "warning")
        n_tot = len(core)

        with ui.row().classes("corede-metrics w-full gap-1.5 flex-wrap items-stretch"):
            for title_lbl, val_str, md, is_rf in cards:
                card_oob = bool(oob_rf and is_rf)
                if card_oob:
                    d_color = "text-amber-700"
                elif md.improved is True:
                    d_color = "text-emerald-700"
                elif md.improved is False:
                    d_color = "text-red-700"
                else:
                    d_color = "text-slate-500"
                with ui.card().classes("px-2.5 py-1 shadow-sm border border-slate-200 min-w-[112px]"):
                    ui.label(title_lbl).classes("text-[10px] text-slate-500 font-medium leading-tight")
                    ui.label(val_str).classes("text-sm font-bold text-slate-900 leading-snug")
                    ui.label(_fmt_delta_text(md, oob=card_oob)).classes(
                        f"text-[10px] font-semibold leading-tight {d_color}"
                    )

            # Above-the-fold clickable AuditWarnings severity summary pill
            w_btn_col = "negative" if n_crit > 0 else ("warning" if n_warn > 0 else ("info" if n_tot > 0 else "positive"))
            w_lbl = (
                f"{n_crit} Crit · {n_warn} Warn"
                if n_crit > 0
                else (f"{n_tot} AuditWarning{'s' if n_tot != 1 else ''}" if n_tot > 0 else "0 Warnings")
            )
            with ui.card().classes("px-2 py-1 shadow-sm border border-slate-200 flex items-center justify-center"):
                ui.button(
                    f"Core · {w_lbl}",
                    icon="warning" if n_tot > 0 else "check_circle",
                    on_click=_jump_to_warnings,
                ).props(f"dense outline color={w_btn_col} no-caps").classes("text-xs")

    def _build_or_update_stage_strip() -> None:
        """Update stage strip cards in-place when topology IDs are unchanged (preserves scroll & focus)."""
        nonlocal rendered_card_order
        if stage_cards_row is None or state.result is None or state.table_data is None or state.diff_result is None:
            return
        diff_map = {sd.stage_id: sd for sd in state.diff_result.stage_diffs}
        row_map = {r.stage_id: r for r in state.table_data.rows if r.row_kind == "stage"}
        multi_c = state.table_data.multi_corner

        desired_order: list[str] = []
        if state.chain.antenna is not None:
            desired_order.append("__antenna__")
        desired_order.extend(st.id for st in state.chain.stages)
        if state.chain.adc is not None:
            desired_order.append("__adc__")

        if stage_count_label is not None:
            stage_count_label.set_text(
                f"Active Chain ({len(state.chain.stages)} stages"
                f"{' + Ant' if state.chain.antenna else ''}{' + ADC' if state.chain.adc else ''})"
            )

        if desired_order != rendered_card_order:
            stage_cards_row.clear()
            card_refs.clear()
            with stage_cards_row:
                if state.chain.antenna is not None:
                    ant = state.chain.antenna
                    card = (
                        ui.card()
                        .classes("w-44 shrink-0 p-1.5 border-2 border-cyan-600 bg-cyan-50 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500")
                        .props('tabindex="0" role="button" data-stage-id="__antenna__"')
                        .on("click", lambda: _select_stage("__antenna__", from_keyboard=False))
                        .on("keydown.enter", lambda: _select_stage("__antenna__", from_keyboard=True))
                        .on("keydown.space.prevent", lambda: _select_stage("__antenna__", from_keyboard=True))
                    )
                    with card:
                        l_id = ui.label(ant.id).classes("text-xs font-bold text-cyan-900 leading-tight")
                        l_sub = ui.label("").classes("text-[10px] text-cyan-800 leading-tight")
                        l_g = ui.label("").classes("text-[11px] font-semibold leading-tight")
                        l_t = ui.label("").classes("text-[11px] leading-tight")
                        l_v = ui.label("").classes("text-[10px] text-slate-600 leading-tight")
                    card_refs["__antenna__"] = {"card": card, "l_id": l_id, "l_sub": l_sub, "l_g": l_g, "l_t": l_t, "l_v": l_v}

                for st in state.chain.stages:
                    byp_init = " corede-stage-bypassed" if st.bypassed else ""
                    card = (
                        ui.card()
                        .classes(f"w-44 shrink-0 p-1.5 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500{byp_init}")
                        .props(f'tabindex="0" role="button" data-stage-id="{st.id}"')
                        .on("click", lambda sid=st.id: _select_stage(sid, from_keyboard=False))
                        .on("keydown.enter", lambda sid=st.id: _select_stage(sid, from_keyboard=True))
                        .on("keydown.space.prevent", lambda sid=st.id: _select_stage(sid, from_keyboard=True))
                    )
                    with card:
                        with ui.row().classes("w-full justify-between items-center no-wrap gap-1"):
                            l_id = ui.label(st.id).classes("text-xs font-bold text-slate-900 truncate leading-tight")
                            fid_lbl = "EVB" if st.fidelity.value == "EVB_MEASURED" else st.fidelity.value[:4]
                            b_fid = ui.badge(fid_lbl, color="grey-7").props("dense").tooltip(st.fidelity.value)
                        l_kind = ui.label("").classes("text-[10px] text-slate-500 leading-tight")
                        l_ga = ui.label("").classes("text-[11px] font-semibold leading-tight")
                        l_nf = ui.label("").classes("text-[10px] text-slate-700 leading-tight")
                        l_i3 = ui.label("").classes("text-[10px] text-slate-700 leading-tight")
                        l_p1 = ui.label("").classes("text-[10px] font-semibold leading-tight")
                        with ui.row().classes("gap-1 flex-wrap mt-0.5"):
                            b_k = ui.badge("", color="warning").props("dense")
                            b_diff = ui.badge("", color="blue").props("dense")
                    card_refs[st.id] = {
                        "card": card,
                        "l_id": l_id,
                        "b_fid": b_fid,
                        "l_kind": l_kind,
                        "l_ga": l_ga,
                        "l_nf": l_nf,
                        "l_i3": l_i3,
                        "l_p1": l_p1,
                        "b_k": b_k,
                        "b_diff": b_diff,
                    }

                if state.chain.adc is not None:
                    adc = state.chain.adc
                    card = (
                        ui.card()
                        .classes("w-44 shrink-0 p-1.5 border-2 border-violet-600 bg-violet-50 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500")
                        .props('tabindex="0" role="button" data-stage-id="__adc__"')
                        .on("click", lambda: _select_stage("__adc__", from_keyboard=False))
                        .on("keydown.enter", lambda: _select_stage("__adc__", from_keyboard=True))
                        .on("keydown.space.prevent", lambda: _select_stage("__adc__", from_keyboard=True))
                    )
                    with card:
                        l_id = ui.label(adc.id).classes("text-xs font-bold text-violet-900 leading-tight")
                        l_fs = ui.label("").classes("text-[10px] text-violet-800 leading-tight")
                        l_nsd = ui.label("").classes("text-[11px] font-semibold leading-tight")
                        l_sfdr = ui.label("").classes("text-[11px] leading-tight")
                        l_dc = ui.label("").classes("text-[10px] text-slate-600 leading-tight")
                    card_refs["__adc__"] = {"card": card, "l_id": l_id, "l_fs": l_fs, "l_nsd": l_nsd, "l_sfdr": l_sfdr, "l_dc": l_dc}

            rendered_card_order = desired_order

        # In-place update of classes & labels (zero DOM tear-down -> zero scroll/focus loss)
        if state.chain.antenna is not None and "__antenna__" in card_refs:
            ant = state.chain.antenna
            ref = card_refs["__antenna__"]
            sel_ring = " ring-2 ring-blue-500" if state.selected_stage_id == "__antenna__" else ""
            ref["card"].classes(
                replace=f"w-44 shrink-0 p-1.5 border-2 border-cyan-600 bg-cyan-50 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500{sel_ring}"
            )
            ref["l_id"].set_text(ant.id)
            ref["l_sub"].set_text(f"antenna ({ant.gain_type})")
            ref["l_g"].set_text(f"G={ant.gain_db:+.1f} dBi")
            ref["l_t"].set_text(f"T_ant={float(state.result.t_ant_sig_k[state.freq_idx]):.0f} K")
            ref["l_v"].set_text(f"VSWR={ant.vswr:.2f} | {ant.t_ant_mode}")

        for st in state.chain.stages:
            if st.id not in card_refs:
                continue
            ref = card_refs[st.id]
            row = row_map.get(st.id)
            sd = diff_map.get(st.id)
            k_min = _stage_rollett_k(state.result, st.id)
            cls = _stage_border_classes(st, row, k_min=k_min)
            byp_cls = " corede-stage-bypassed" if st.bypassed else ""
            sel_ring = " ring-2 ring-blue-500" if state.selected_stage_id == st.id else ""
            ref["card"].classes(
                replace=f"w-44 shrink-0 p-1.5 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500 {cls}{byp_cls}{sel_ring}"
            )
            fid_lbl = "EVB" if st.fidelity.value == "EVB_MEASURED" else st.fidelity.value[:4]
            ref["b_fid"].set_text(fid_lbl)
            ref["b_fid"].tooltip(st.fidelity.value)
            ref["l_kind"].set_text(f"{st.kind}{' [BYP]' if st.bypassed else ''}")

            if row is not None and row.oscillation_hazard:
                ref["l_ga"].set_text("G_A: NaN (OSC)")
                ref["l_ga"].classes(replace="text-[11px] font-bold text-red-700 leading-tight")
            elif row is not None and row.g_a_db is not None:
                ga_delta_s = (
                    f" ({sd.g_a_db_delta:+.1f})"
                    if (
                        sd is not None
                        and sd.g_a_db_delta is not None
                        and abs(sd.g_a_db_delta) >= 0.05
                        and state.diff_result.ref_freq_baseline_in_scope
                    )
                    else ""
                )
                ref["l_ga"].set_text(f"G_A: {row.g_a_db:+.2f} dB{ga_delta_s}")
                ref["l_ga"].classes(replace="text-[11px] font-semibold text-slate-800 leading-tight")
            elif st.bypassed:
                ref["l_ga"].set_text("G_A: 0.00 dB (BYP)")
                ref["l_ga"].classes(replace="text-[11px] font-semibold text-slate-500 leading-tight")
            elif st.is_passive:
                ref["l_ga"].set_text("Passive / Bank")
                ref["l_ga"].classes(replace="text-[11px] font-semibold text-slate-600 leading-tight")
            else:
                ref["l_ga"].set_text("G_A: N/A")
                ref["l_ga"].classes(replace="text-[11px] font-semibold text-red-700 leading-tight")

            if row is not None:
                nf_s = f"{row.nf_contrib_pct:.1f}%" if row.nf_contrib_pct is not None else "-"
                ts_s = f"{row.t_sys_contrib_pct:.1f}%" if row.t_sys_contrib_pct is not None else "-"
                i3_s = f"{row.iip3_contrib_pct:.1f}%" if row.iip3_contrib_pct is not None else "-"
                ref["l_nf"].set_text(f"NF:{nf_s} Tsys:{ts_s}")
                ref["l_i3"].set_text(f"IIP3:{i3_s} | {row.dc_power_w or 0.0:.2f}W")
                if row.oscillation_hazard:
                    ref["l_p1"].set_text("STATUS: OSC / INVALID")
                    ref["l_p1"].classes(replace="text-[10px] font-bold text-red-700 leading-tight")
                elif row.p1db_margin_db is not None:
                    tc_s = f" @{row.p1db_corner_c:+.0f}°C" if (multi_c and row.p1db_corner_c is not None) else ""
                    mgn_col = (
                        "text-red-700"
                        if row.p1db_margin_db < 0.0
                        else ("text-amber-700" if row.p1db_margin_db < 3.0 else "text-emerald-700")
                    )
                    ref["l_p1"].set_text(f"P1dB: {row.p1db_margin_db:+.1f} dB{tc_s}")
                    ref["l_p1"].classes(replace=f"text-[10px] font-semibold {mgn_col} leading-tight")
                else:
                    ref["l_p1"].set_text("Linear / Passive")
                    ref["l_p1"].classes(replace="text-[10px] text-slate-500 leading-tight")

            if k_min is not None and k_min < 1.0:
                ref["b_k"].set_text(f"K={k_min:.2f}<1")
                ref["b_k"].set_visibility(True)
            else:
                ref["b_k"].set_visibility(False)

            if sd is not None and sd.status != "unchanged":
                ref["b_diff"].set_text(sd.status.upper())
                ref["b_diff"].set_visibility(True)
            else:
                ref["b_diff"].set_visibility(False)

        if state.chain.adc is not None and "__adc__" in card_refs:
            adc = state.chain.adc
            ref = card_refs["__adc__"]
            sel_ring = " ring-2 ring-blue-500" if state.selected_stage_id == "__adc__" else ""
            ref["card"].classes(
                replace=f"w-44 shrink-0 p-1.5 border-2 border-violet-600 bg-violet-50 cursor-pointer hover:shadow-md focus:outline-none focus:ring-2 focus:ring-blue-500{sel_ring}"
            )
            ref["l_id"].set_text(adc.id)
            ref["l_fs"].set_text(f"adc fs={adc.fs_hz / 1e9:.2f} GHz")
            ref["l_nsd"].set_text(f"NSD={adc.nsd_dbfs_hz:.1f} dBFS/Hz")
            ref["l_sfdr"].set_text(f"SFDR={adc.sfdr_db:.1f} dB")
            ref["l_dc"].set_text(f"DC={adc.effective_dc_power_w():.2f} W")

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
        fresh_domains = [d for d in ("budget", "spurs", "agc", "lpi", "cosite", "coherence", "reva") if state.is_domain_fresh(d)]
        uneval_domains = [d for d in ("budget", "spurs", "agc", "lpi", "cosite", "coherence", "reva") if not state.is_domain_fresh(d)]
        scope_note = "Evaluated for active scenario: Cascade, Power Tree"
        if state.adc_interface is not None and state.adc_interface_unavailable is None:
            scope_note += ", ADC Interface"
        elif state.adc_interface_unavailable:
            scope_note += f" | ADC Interface unavailable ({state.adc_interface_unavailable})"
        if fresh_domains:
            scope_note += ", " + ", ".join(d.upper() for d in fresh_domains)
        unavailable_domains = [d for d in uneval_domains if d in state.tab_errors]
        pending_domains = [d for d in uneval_domains if d not in state.tab_errors]
        if pending_domains:
            scope_note += f" | Pending: {', '.join(d.upper() for d in pending_domains)}"
        if unavailable_domains:
            scope_note += f" | Unavailable: {', '.join(d.upper() for d in unavailable_domains)}"
        ui.label(scope_note).classes("text-[11px] text-slate-500 mb-1")
        if not state.tagged_warnings:
            ui.label("No active AuditWarnings for evaluated solvers.").classes("text-xs text-emerald-700")
            return
        grouped: dict[tuple[str, str | None, str], list[tuple[str, str, AuditWarning]]] = {}
        for entry in state.tagged_warnings:
            w = entry[2]
            grouped.setdefault((w.code, w.stage_id, w.message), []).append(entry)
        ui.label(f"{len(grouped)} unique AuditWarning(s) for active scenario:").classes(
            "text-xs font-semibold text-slate-700 mb-1"
        )
        for (_, _, _), entries in grouped.items():
            src, scope, w = entries[0]
            count = len(entries)
            freqs_mhz = sorted({round(float(e[2].freq_hz) / 1e6, 2) for e in entries if e[2].freq_hz is not None})
            freq_txt = (
                f" @ {', '.join(f'{f:g}' for f in freqs_mhz[:4])}{'…' if len(freqs_mhz) > 4 else ''} MHz"
                if freqs_mhz
                else ""
            )
            color = "red" if w.severity.value == "critical" else ("amber" if w.severity.value == "warning" else "blue")
            with ui.row().classes("w-full items-center gap-1.5 py-0.5 flex-wrap"):
                ui.badge(w.code, color=color).props("dense")
                if count > 1:
                    ui.badge(f"{count}x", color="grey-7").props("dense")
                ui.badge(f"{src}: {scope}{freq_txt}", color="blue-grey").props("dense outline")
                if w.stage_id:
                    stage_id = _editable_stage_id(w.stage_id)
                    if stage_id is None:
                        ui.badge(w.stage_id, color="grey-7").props("dense outline")
                    else:
                        ui.button(
                            w.stage_id, on_click=lambda sid=stage_id, f=w.freq_hz: _diagnose_stage(sid, f),
                        ).props("flat dense size=sm no-caps")
                ui.label(w.message).classes("text-xs text-slate-700")

    def _comparison_adc_margin(chain: Chain, result: CascadeResult) -> float | None:
        try:
            adc = evaluate_reference_adc(
                chain, result, freq_idx=state.freq_idx, max_blocker_dbm=state.max_blocker_dbm,
                corner_temp_c=state.ladder_corner_c,
            )
        except Exception:
            return None
        return None if adc is None else adc.clipping_margin_hard_db

    def comparison_summary(
        diff: ChainDiffResult, *,
        adc_margins: tuple[float | None, float | None],
        left: str = "Baseline A", right: str = "Working design",
    ) -> None:
        metrics = [("g_t_tot_db", None, None), ("nf_ieee_db", None, None)]
        if state.budget is not None and state.is_domain_fresh("budget"):
            band = state.budget.bands["active"]
            freq = diff.freqs_hz[diff.ref_freq_idx]
            metrics[1] = ("nf_ieee_db", float(np.interp(freq, band.freqs_hz, band.max_nf_db)), "<=")
            metrics.append(("iip3_dbm", float(np.interp(freq, band.freqs_hz, band.min_iip3_dbm)), ">="))
        else:
            metrics.append(("iip3_dbm", None, None))
        metrics.extend([
            ("mds_rbw_dbm", state.spec.target_mds_dbm, "<="),
            ("mds_elint_dbm", state.spec.target_elint_mds_dbm, "<="),
            ("sfdr3_thermal_db", state.spec.sfdr3_db, ">="),
            ("dc_power_w", state.spec.max_dc_power_w, "<="),
        ])

        def number(value: float | None, unit: str, *, signed: bool = False) -> str:
            if value is None or not math.isfinite(value):
                return "—"
            return f"{value:+.2f} {unit}" if signed else f"{value:.2f} {unit}"

        adc_a, adc_b = adc_margins
        adc_delta = adc_b - adc_a if adc_a is not None and adc_b is not None else None
        rows = [{
            "metric": "ADC clipping headroom",
            "a": number(adc_a, "dB", signed=True) if diff.ref_freq_baseline_in_scope else "Unavailable",
            "b": number(adc_b, "dB", signed=True),
            "delta": number(adc_delta, "dB", signed=True) if diff.ref_freq_baseline_in_scope else "Unavailable",
            "limit": "≥ 0 dB",
            "margin": number(adc_b, "dB", signed=True),
        }]
        for key, limit, direction in metrics:
            if key not in diff.summary_deltas:
                continue
            metric = diff.summary_deltas[key]
            available = diff.ref_freq_baseline_in_scope or key == "dc_power_w"
            margin = None if limit is None else (
                limit - metric.value_b if direction == "<=" else metric.value_b - limit
            )
            rows.append({
                "metric": metric.name,
                "a": number(metric.value_a, metric.unit) if available else "Unavailable",
                "b": number(metric.value_b, metric.unit),
                "delta": number(metric.delta, "dB" if metric.unit == "dBm" else metric.unit, signed=True)
                if available else "Unavailable",
                "limit": f"{direction} {number(limit, metric.unit)}" if limit is not None and math.isfinite(limit) else "—",
                "margin": number(margin, "dB" if metric.unit == "dBm" else metric.unit, signed=True),
            })
        columns = [
            {"name": name, "field": name, "label": label, "align": "left" if name == "metric" else "right"}
            for name, label in (("metric", "Metric"), ("a", left), ("b", right), ("delta", "Change"),
                                ("limit", "Limit"), ("margin", f"{right} margin"))
        ]
        ui.table(columns=columns, rows=rows, row_key="metric", pagination={"rowsPerPage": 0}).props(
            "flat bordered dense hide-bottom"
        ).classes("w-full")

    @ui.refreshable
    def ab_summary() -> None:
        diff = state.diff_result
        assert diff is not None
        label = (
            f"{diff.common_freq_span_hz[0]/1e6:g}–{diff.common_freq_span_hz[1]/1e6:g} MHz"
            if diff.common_freq_span_hz is not None else "none"
        )
        with ui.row().classes("items-center gap-2 mb-2"):
            ui.label(
                f"Common span {label} · Reference {state.freqs_hz[state.freq_idx]/1e6:g} MHz"
            ).classes("text-sm text-slate-700")
            if not diff.ref_freq_baseline_in_scope:
                ui.badge("RF comparison unavailable at this frequency", color="amber-9").props("outline")
        baseline_margin = _comparison_adc_margin(diff.chain_a, diff.result_a) if diff.ref_freq_baseline_in_scope else None
        working_margin = state.adc_interface.clipping_margin_hard_db if state.adc_interface is not None else None
        comparison_summary(diff, adc_margins=(baseline_margin, working_margin))

    @ui.refreshable
    def candidate_panel() -> None:
        if pending_candidate is None:
            return
        item = pending_candidate
        stale = item.source_key != state.scenario_id()
        with ui.card().classes("w-full p-3 gap-2 border border-blue-200 shadow-sm"):
            with ui.row().classes("w-full justify-between items-center"):
                ui.label(f"Candidate · {item.title}").classes("text-base font-bold")
                with ui.row().classes("gap-2"):
                    ui.button("Discard candidate", on_click=_discard_candidate).props("flat dense no-caps")
                    if not stale:
                        ui.button("Adopt candidate", on_click=_adopt_candidate).props("unelevated dense no-caps")
            if stale:
                ui.label("Scenario or source design changed. Preview the candidate again to adopt it.").classes(
                    "text-sm text-amber-900"
                )
                return
            ui.label(item.description).classes("text-sm text-slate-700 whitespace-pre-line")
            changes = item.comparison
            if changes.added_ids or changes.removed_ids:
                ui.label(
                    f"Added {' · '.join(changes.added_ids) or '—'} | Removed {' · '.join(changes.removed_ids) or '—'}"
                ).classes("text-xs text-slate-600")
            working_margin = state.adc_interface.clipping_margin_hard_db if state.adc_interface is not None else None
            comparison_summary(
                changes, adc_margins=(working_margin, item.adc_margin), left="Working design", right="Candidate",
            )

    @ui.refreshable
    def budget_actions() -> None:
        with ui.row().classes("items-center gap-2 mb-3 flex-wrap"):
            ui.button("Synthesize Multi-Band Gain", icon="auto_fix_high", on_click=_synthesize_multiband).props(
                "unelevated color=teal dense no-caps"
            )
            for suggestion in suggest_architectures(state.spec, antenna=state.chain.antenna, adc=state.chain.adc):
                ui.button(
                    f"Preview {suggestion.architecture_kind.replace('_', ' ').title()}",
                    on_click=lambda item=suggestion: _preview_candidate(item.title, item.chain, item.rationale),
                ).props("outline dense no-caps")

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

    @ui.refreshable
    def sweep_status_banner() -> None:
        if session.active_slot is not None and not state.sweep_2d_enabled:
            sl = session.active_slot
            reqs = sl.doc.requirements
            scen = sl.doc.scenario
            c_specs = describe_sweep_constraints(
                reqs.spec,
                None,
                enabled_targets=set(reqs.enabled_targets),
                max_blocker_dbm=float(scen.max_blocker_dbm),
                freqs_hz=sl.last_record.evaluated_grid_hz if sl.last_record else None,
                target_freq_span_hz=(float(reqs.spec.f_min_hz), float(reqs.spec.f_max_hz)),
            )
            with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2 mb-2 gap-1"):
                ui.label(
                    f"Guided 1D Sweep (Fixed Scenario: RBW={scen.rbw_hz/1e3:g} kHz, "
                    f"RTBW={scen.rtbw_hz/1e6:g} MHz, T={scen.temp_c:g} °C, Blk={scen.max_blocker_dbm:g} dBm)"
                ).classes("text-xs font-bold text-slate-800")
                if not reqs.enabled_targets:
                    ui.label("Enabled Targets: None (requirements verdict omitted; checking model validity & operating headroom only).").classes(
                        "text-[11px] text-amber-900"
                    )
                with ui.row().classes("gap-1 flex-wrap"):
                    for cs in c_specs:
                        ui.badge(f"{cs.name} [{cs.source} · {cs.scope}]: {cs.limit_text}", color="blue-grey").props(
                            "outline dense"
                        )
        corners_s = "/".join(f"{t:+.0f}°C" for t in state.effective_temp_corners())
        if state.sweep_result is None:
            ui.label(
                f"Click 'Run Sweep' to evaluate under active conditions "
                f"(T={corners_s}, {state.conservatism.preset_name}/{state.conservatism.linearity_mode}, "
                f"Blk={state.max_blocker_dbm:.0f} dBm)."
            ).classes("text-xs text-slate-600 mb-2")
        elif state.is_sweep_stale():
            with ui.row().classes("items-center gap-2 bg-amber-50 border border-amber-300 rounded px-3 py-1.5 mb-2 flex-wrap"):
                ui.badge("STALE SWEEP", color="warning").props("dense")
                stored = f" Stored plot: {state.sweep_evaluated_summary}." if state.sweep_evaluated_summary else ""
                ui.label(
                    f"Sweep controls, chain, or scenario changed since last run.{stored} Click 'Run Sweep' to update."
                ).classes("text-xs text-amber-900")
        else:
            eval_info = f" [{state.sweep_evaluated_summary}]" if state.sweep_evaluated_summary else ""
            mask = state.sweep_result.feasible_mask
            counts = ""
            if mask is not None:
                at_reference = mask[..., state.freq_idx]
                counts = (
                    f" · {np.count_nonzero(at_reference)}/{at_reference.size} feasible at reference"
                    f" · {np.count_nonzero(np.all(mask, axis=-1))}/{at_reference.size} feasible at all {mask.shape[-1]} sampled frequencies"
                )
            ui.label(
                f"Sweep synchronized with active design @ f={float(state.freqs_hz[state.freq_idx])/1e6:.2f} MHz{eval_info} "
                f"(T={corners_s}, {state.conservatism.preset_name}/{state.conservatism.linearity_mode}, "
                f"Blk={state.max_blocker_dbm:.0f} dBm){counts}"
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
        if lr.audit_status == "unevaluated_missing_inputs":
            missing_txt = "; ".join(lr.unevaluated_emitters) or "ADC clock_kickback_dbm unset"
            with ui.card().classes("w-full bg-amber-50 border border-amber-300 p-3 mb-2"):
                with ui.row().classes("items-center justify-between gap-3 flex-wrap"):
                    with ui.column().classes("gap-0.5"):
                        with ui.row().classes("items-center gap-2"):
                            ui.badge("UNEVALUATED — MISSING INPUT", color="warning").props("dense")
                            ui.label("Direct-RF ADC Clock Kickback Not Modeled").classes("text-xs font-bold text-amber-950")
                        ui.label(
                            f"{missing_txt}. Enter a datasheet or EVB clock-kickback level below (or in the ADC drawer) "
                            "to audit reverse-path clock radiation across all gain/bypass states."
                        ).classes("text-xs text-amber-900")
                    if state.chain.adc is not None:
                        with ui.row().classes("items-end gap-2"):
                            lpi_kb_in = (
                                ui.number(
                                    label=f"{state.chain.adc.id} Kickback (dBm)",
                                    value=(
                                        float(state.chain.adc.clock_kickback_dbm)
                                        if state.chain.adc.clock_kickback_dbm is not None
                                        else None
                                    ),
                                    placeholder="-65",
                                    min=-140.0,
                                    max=10.0,
                                    step=1.0,
                                )
                                .props("outlined dense clearable")
                                .classes("w-44 bg-white")
                            )
                            ui.button(
                                "Apply & Audit",
                                on_click=lambda w=lpi_kb_in: _commit_adc_field(
                                    "clock_kickback_dbm", w.value, allow_none=True
                                ),
                            ).props("unelevated color=amber-9 dense")
            return
        if lr.audit_status == "no_emitters" or not lr.emissions or not math.isfinite(lr.worst_case_emission_dbm):
            ui.label(
                "No LO or ADC clock emitters exist in this topology (LPI reverse-path audit N/A)."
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
            if state.chain.adc is not None:
                lpi_kb_edit = (
                    ui.number(
                        label=f"{state.chain.adc.id} Kickback (dBm)",
                        value=(
                            float(state.chain.adc.clock_kickback_dbm)
                            if state.chain.adc.clock_kickback_dbm is not None
                            else None
                        ),
                        placeholder="Unset",
                        min=-140.0,
                        max=10.0,
                        step=1.0,
                    )
                    .props("outlined dense clearable")
                    .classes("w-44")
                )
                lpi_kb_edit.on(
                    "blur",
                    lambda _, w=lpi_kb_edit: _commit_adc_field("clock_kickback_dbm", w.value, allow_none=True),
                )
                lpi_kb_edit.on(
                    "keydown.enter",
                    lambda _, w=lpi_kb_edit: _commit_adc_field("clock_kickback_dbm", w.value, allow_none=True),
                )
                lpi_kb_edit.on("clear", lambda _: _commit_adc_field("clock_kickback_dbm", None, allow_none=True))
        for w in lr.warnings[:5]:
            ui.label(f"[{w.code}] {w.message}").classes("text-xs text-amber-800")

    def _svg_preview_html(svg_str: str, zoom_pct: int) -> str:
        if zoom_pct == 0:
            # Fit cleanly to viewport width with preserved aspect ratio
            return (
                '<div class="corede-svg-fit" style="width:100%;overflow:auto;">'
                "<style>.corede-svg-fit svg{max-width:100%;height:auto;display:block;}</style>"
                f"{svg_str}</div>"
            )
        scale = zoom_pct / 100.0
        return (
            f'<div style="overflow:auto;width:100%;">'
            f'<div style="display:inline-block;transform:scale({scale:.2f});transform-origin:top left;">'
            f"{svg_str}</div></div>"
        )

    def _set_svg_zoom(pct: int) -> None:
        state.svg_zoom_pct = pct
        if state.active_tab == "svg":
            svg_export_panel.refresh()
        elif state.active_tab == "coherence":
            multich_svg_panel.refresh()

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
        if state.override_export_mode == "preset":
            export_base = state.source_preset_chain()
            export_ref_label = f"Source Preset: {state.preset_name}"
        else:
            export_base = state.baseline_chain
            export_ref_label = f"Baseline A: {state.baseline_preset_label}"
        snippet = generate_override_snippet(export_base, state.chain, source_label=export_ref_label)

        with ui.row().classes("gap-2 mb-2 flex-wrap items-center justify-between w-full"):
            with ui.row().classes("gap-2 flex-wrap items-center"):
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
            with ui.row().classes("gap-1 items-center"):
                ui.label("Preview Zoom:").classes("text-xs text-slate-600")
                for pct, lbl in ((0, "Fit"), (75, "75%"), (100, "100%"), (150, "150%")):
                    active_p = state.svg_zoom_pct == pct
                    ui.button(lbl, on_click=lambda p=pct: _set_svg_zoom(p)).props(
                        f"dense {'unelevated color=primary' if active_p else 'outline color=grey-8'}"
                    )

        ui.label("Multi-Branch System Topology (Pure-Python SVG):").classes("text-sm font-semibold mt-1")
        with ui.element("div").classes(
            "w-full border border-slate-200 rounded bg-white p-2 mb-3 overflow-auto max-h-[60vh] min-h-[300px]"
        ):
            ui.html(_svg_preview_html(sys_svg_str, state.svg_zoom_pct), sanitize=False)

        ui.label("Active Signal Path Strip (Pure-Python SVG):").classes("text-sm font-semibold mt-1")
        with ui.element("div").classes(
            "w-full border border-slate-200 rounded bg-white p-2 overflow-auto max-h-[45vh] min-h-[210px]"
        ):
            ui.html(_svg_preview_html(svg_str, state.svg_zoom_pct), sanitize=False)

        with ui.row().classes("w-full items-center justify-between mt-3 flex-wrap gap-2"):
            ui.label(f"Generated Python Override ({export_ref_label}):").classes("text-sm font-semibold")
            with ui.row().classes("items-center gap-2 flex-wrap"):
                ui.select(
                    options={
                        "preset": "Diff vs Source Preset (Reproducible)",
                        "baseline": "Diff vs Baseline A (A/B Target)",
                    },
                    value=state.override_export_mode,
                    label="Override Base",
                    on_change=lambda e: (
                        setattr(state, "override_export_mode", e.value),
                        svg_export_panel.refresh(),
                    ),
                ).props("outlined dense").classes("w-64")
                if state.override_export_mode == "baseline" and state.baseline_preset_label.startswith("Snapshot:"):
                    ui.button(
                        "Download Baseline A JSON",
                        icon="download",
                        on_click=lambda: ui.download(
                            export_chain_sidecar_json(state.baseline_chain).encode("utf-8"),
                            filename=_safe_filename(state.baseline_chain.name, "_baselineA_sidecar.json"),
                        ),
                    ).props("outline dense color=warning")
        if state.override_export_mode == "baseline" and state.baseline_preset_label.startswith("Snapshot:"):
            ui.label(
                "Note: Baseline A is an in-memory session snapshot. Pair this snippet with the Baseline A JSON sidecar "
                "or switch Override Base to 'Source Preset (Reproducible)'."
            ).classes("text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1 mt-1")
        ui.code(snippet, language="python").classes("w-full mt-1")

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
        with ui.row().classes("items-center justify-between w-full mt-2 flex-wrap gap-2"):
            ui.label("Multi-Channel Coherence, LOTree & CalTree Topology (Pure-Python SVG):").classes(
                "text-sm font-semibold"
            )
            with ui.row().classes("items-center gap-1.5"):
                for pct, lbl in ((0, "Fit"), (100, "100%"), (150, "150%")):
                    active_p = state.svg_zoom_pct == pct
                    ui.button(lbl, on_click=lambda p=pct: _set_svg_zoom(p)).props(
                        f"dense {'unelevated color=primary' if active_p else 'outline color=grey-8'}"
                    )
                ui.button(
                    "Download Multi-Channel SVG",
                    icon="download",
                    on_click=lambda s=svg_mc: ui.download(
                        s.encode("utf-8"),
                        filename=_safe_filename(
                            state.channel_array.id if state.channel_array else state.chain.name, "_multichannel.svg"
                        ),
                    ),
                ).props("outline dense")
        with ui.element("div").classes(
            "w-full border border-slate-200 rounded bg-white p-2 overflow-auto max-h-[60vh] min-h-[280px]"
        ):
            ui.html(_svg_preview_html(svg_mc, state.svg_zoom_pct), sanitize=False)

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
                        adc_interface=state.adc_interface,
                        selected_stage_id="ADC / Load" if state.selected_stage_id == "__adc__" else state.selected_stage_id,
                    )
                )
            if stage_table_el is not None:
                stage_table_el.columns = _visible_stage_columns()
                stage_table_el.rows = _stage_table_rows()
                stage_table_el.update()
            warnings_panel.refresh()

        elif tab == "budget":
            state.ensure_domain("budget")
            state.ensure_domain("spurs")
            budget_actions.refresh()
            budget_summary_panel.refresh()
            if freq_plot is not None and state.budget is not None:
                freq_plot.update_figure(
                    plot_frequency_response(
                        state.result,
                        budget_band=state.budget.bands["active"],
                        baseline_result=state.diff_result.result_a if state.diff_result.common_freq_span_hz else None,
                        baseline_coverage=state.diff_result.baseline_coverage(state.freqs_hz),
                    )
                )
            if sfdr_plot is not None:
                sfdr_plot.update_figure(
                    plot_sfdr_waterfall(
                        state.result,
                        spec=state.spec,
                        baseline_result=state.diff_result.result_a if state.diff_result.common_freq_span_hz else None,
                        baseline_coverage=state.diff_result.baseline_coverage(state.freqs_hz),
                        spur_result=state.spur_result,
                    )
                )

        elif tab == "ab":
            if (session.slots or session.imported_results) and compare_refresh_fn is not None:
                compare_refresh_fn()
            else:
                state.ensure_domain("budget")
                ab_summary.refresh()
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
                            adc_interface=state.adc_interface,
                            selected_stage_id="ADC / Load" if state.selected_stage_id == "__adc__" else state.selected_stage_id,
                        )
                    )
                if bottleneck_plot is not None:
                    bottleneck_plot.update_figure(plot_bottleneck_breakdown(state.table_data))
                if ab_table_el is not None:
                    comparable = state.diff_result.ref_freq_baseline_in_scope
                    ab_table_el.rows = [
                        {
                            "stage_id": sd.stage_id,
                            "kind": sd.kind,
                            "status": "+".join(sd.flags).upper(),
                            "ga_delta": f"{sd.g_a_db_delta:+.2f}" if comparable and sd.g_a_db_delta is not None else "—",
                            "cum_nf_delta": f"{sd.cum_nf_db_delta:+.2f}" if comparable and sd.cum_nf_db_delta is not None else "—",
                            "cum_iip3_delta": f"{sd.cum_iip3_dbm_delta:+.2f}" if comparable and sd.cum_iip3_dbm_delta is not None else "—",
                            "p1db_delta": f"{sd.p1db_margin_db_delta:+.2f}" if comparable and sd.p1db_margin_db_delta is not None else "—",
                            "changes": ", ".join(f"{k}: {v[0]}->{v[1]}" for k, v in sd.changed_params.items()) or "-",
                        }
                        for sd in state.diff_result.stage_diffs
                    ]
                    ab_table_el.update()

        elif tab == "sweep":
            _refresh_sweep()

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
            if session.active_slot is not None and session.active_slot.last_coherence is not None:
                sl_c = session.active_slot
                coh_c = sl_c.last_coherence
                assert coh_c is not None
                guided_coherence_panel.refresh()
                if coherence_mechanisms_plot is not None:
                    coherence_mechanisms_plot.update_figure(
                        plot_coherence_phase_mechanisms(
                            coh_c,
                            rtbw_hz=float(sl_c.doc.scenario.rtbw_hz),
                            rf_delay_limit_deg=sl_c.doc.requirements.max_rf_delay_phase_deg,
                            mapped_adc_freqs_hz=sl_c.last_cascade.freqs_if_hz if sl_c.last_cascade else None,
                        )
                    )
                if coherence_plot is not None:
                    coherence_plot.update_figure(plot_aoa_tdoa_breakdown(coh_c))
                ch_arr_c = sl_c.doc.coherence.to_channel_array(sl_c.doc.chain, array_id=f"{sl_c.doc.design_id}_array")
                state.channel_array = ch_arr_c
                multich_svg_panel.refresh()
            else:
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

        diagnosis_strip.refresh()
        kpi_strip.refresh()
        candidate_panel.refresh()
        _save_local_workspace()

    def refresh_display() -> None:
        """Reslice RF metrics and update the ADC check for the reference frequency."""
        state.recompute_display_slice()
        _build_or_update_stage_strip()
        _update_active_tab_visuals()

    def refresh_hot(*, rebuild_drawer: bool = True, sync_controls: bool = False) -> None:
        """Hot-path refresh (<100 ms): primary cascade + active tab only."""
        state.recompute_hot_path()

        _sync_dirty_indicators()
        if sync_controls:
            _sync_dependent_controls()
        _build_or_update_stage_strip()
        if rebuild_drawer:
            drawer_content.refresh()
        _update_active_tab_visuals()

    # -----------------------------------------------------------------------
    # Action Callbacks
    # -----------------------------------------------------------------------
    def _select_stage(stage_id: str, *, from_keyboard: bool = False, reveal: bool = False) -> None:
        state.selected_stage_id = stage_id
        state.last_selected_stage_id = stage_id
        if session.active_slot is not None:
            session.active_slot.selected_stage_id = stage_id
            session.active_slot.last_selected_stage_id = stage_id
        drawer.value = True
        _build_or_update_stage_strip()
        drawer_content.refresh()
        _update_active_tab_visuals()
        if reveal:
            ui.run_javascript(
                f"setTimeout(() => document.querySelector('[data-stage-id=' + CSS.escape({json.dumps(stage_id)}) + ']')"
                "?.scrollIntoView({block:'nearest', inline:'nearest'}), 280)"
            )
        if from_keyboard:
            ui.run_javascript(
                """
                setTimeout(() => {
                  const drw = document.getElementById('corede-edit-drawer');
                  if (!drw) return;
                  const focusable = drw.querySelector('input:not([disabled]), select:not([disabled]), button:not([disabled]), [tabindex="0"]');
                  if (focusable) focusable.focus();
                }, 80);
                """
            )

    def _replace_chain(chain: Chain, *, rebuild_drawer: bool = True, remember: bool = True) -> None:
        nonlocal undo_chain, pending_candidate
        previous = state.chain
        if chain is previous:
            return
        state.chain = chain
        try:
            state.recompute_hot_path()

        except Exception:
            state.chain = previous
            state.recompute_hot_path()

            raise
        undo_chain = previous if remember else None
        pending_candidate = None
        if _editable_stage_id(state.selected_stage_id) is None:
            state.selected_stage_id = None
            drawer.value = False
        if rebuild_drawer:
            _sync_dependent_controls()
            drawer_content.refresh()
        else:
            _sync_dirty_indicators()
        _build_or_update_stage_strip()
        _update_active_tab_visuals()

    def _undo_edit() -> None:
        if undo_chain is not None:
            _replace_chain(undo_chain, remember=False)
            ui.notify("Restored the prior working design.", type="info")

    def _download_workspace() -> None:
        ui.download(state.workspace_json().encode(), filename=_safe_filename(state.chain.name, "_workspace.json"))

    def _open_workspace_json(raw: str) -> None:
        nonlocal undo_chain, pending_candidate
        chain, meta = load_chain_sidecar_json(raw)
        settings = meta.get("eval_conditions") or {}
        if "workspace" not in settings:
            _replace_chain(chain)
            ui.notify(f"Opened design using {state.requirement_source} requirements.", type="info")
            return
        restored = WorkbenchState.restore_workspace(
            state.presets, chain, WorkspaceSidecar.model_validate(settings["workspace"]),
        )
        saved_scenario = settings.get("scenario_id")
        if saved_scenario and saved_scenario != restored.scenario_id():
            ui.notify("The restored scenario ID differs from the saved ID. Check referenced model data.", type="warning")
        state.__dict__.update(restored.__dict__)
        undo_chain = None
        pending_candidate = None
        drawer.value = False
        _sync_dependent_controls()
        _build_or_update_stage_strip()
        drawer_content.refresh()
        tabs.set_value(state.active_tab)
        _update_active_tab_visuals()

    pending_legacy_workspace_raw: str | None = None
    legacy_restore_banner: ui.row | None = None

    async def _restore_local_workspace() -> None:
        nonlocal workspace_loaded, workspace_last_saved, pending_legacy_workspace_raw
        try:
            raw = await ui.run_javascript(f"localStorage.getItem({json.dumps(_WORKSPACE_STORAGE_KEY)})")
            if raw and not session.slots:
                pending_legacy_workspace_raw = str(raw)
                workspace_last_saved = str(raw)
                if legacy_restore_banner is not None:
                    legacy_restore_banner.set_visibility(True)
        except Exception as exc:
            ui.notify(f"Local workspace check failed. {exc}", type="warning")
        finally:
            workspace_loaded = True

    def _apply_pending_legacy_workspace() -> None:
        nonlocal pending_legacy_workspace_raw
        if not pending_legacy_workspace_raw:
            return
        try:
            _open_workspace_json(pending_legacy_workspace_raw)
        except Exception as exc:
            ui.notify(f"Local workspace could not be restored. {exc}", type="negative")
            return
        pending_legacy_workspace_raw = None
        if legacy_restore_banner is not None:
            legacy_restore_banner.set_visibility(False)

    def _discard_pending_legacy_workspace() -> None:
        nonlocal pending_legacy_workspace_raw, workspace_last_saved
        pending_legacy_workspace_raw = None
        workspace_last_saved = ""
        if legacy_restore_banner is not None:
            legacy_restore_banner.set_visibility(False)
        ui.run_javascript(f"try {{ localStorage.removeItem({json.dumps(_WORKSPACE_STORAGE_KEY)}); }} catch (_) {{}}")

    def _save_local_workspace() -> None:
        nonlocal workspace_last_saved
        if not workspace_loaded or session.active_slot is not None:
            return
        data = state.workspace_json()
        if data == workspace_last_saved:
            return
        workspace_last_saved = data
        ui.run_javascript(
            f"try {{ localStorage.setItem({json.dumps(_WORKSPACE_STORAGE_KEY)}, {json.dumps(data)}); }}"
            "catch (error) { Quasar.Notify.create({type:'warning', message:'Local workspace storage is unavailable. "
            "Use Save workspace to keep a copy.'}); }"
        )

    def _show_workspace_files() -> None:
        with ui.dialog() as dialog, ui.card().classes("w-full max-w-lg"):
            ui.label("Workspace files").classes("text-lg font-bold")

            async def open_file(event: Any) -> None:
                try:
                    _open_workspace_json(await event.file.text())
                except Exception as exc:
                    ui.notify(f"Could not open design. {exc}", type="negative")
                    return
                dialog.close()

            ui.upload(label="Open workspace or chain sidecar", auto_upload=True, on_upload=open_file).props(
                'accept=".json"'
            ).classes("w-full")
            ui.label("Saved workspaces include the active design, requirements, evaluation settings and Baseline A.").classes(
                "text-sm text-slate-600"
            )
            with ui.row().classes("justify-end w-full"):
                ui.button("Close", on_click=dialog.close).props("flat")
                ui.button("Save workspace", icon="download", on_click=_download_workspace)
        dialog.open()

    def _open_requirements() -> None:
        with ui.dialog() as dialog, ui.card().classes("w-full max-w-xl"):
            ui.label("Requirements and evaluation grid").classes("text-lg font-bold")
            ui.label(f"{state.spec.name} · {state.requirement_source}").classes("text-sm text-slate-600")
            with ui.row().classes("gap-2 flex-wrap"):
                low = ui.number("Start (MHz)", value=float(state.freqs_hz[0]) / 1e6, min=0.001).classes("w-32")
                high = ui.number("Stop (MHz)", value=float(state.freqs_hz[-1]) / 1e6, min=0.001).classes("w-32")
                count = ui.number("Samples", value=state.freqs_hz.size, min=2, max=201, step=1).classes("w-24")

            def apply_view(view: EvaluationView) -> None:
                previous = state.evaluation_view()
                state.set_evaluation_view(view)
                try:
                    refresh_hot(rebuild_drawer=False, sync_controls=True)
                except Exception:
                    state.set_evaluation_view(previous)
                    refresh_hot(rebuild_drawer=False, sync_controls=True)
                    raise

            def apply_grid() -> None:
                try:
                    n_points = int(count.value)
                    start, stop = float(low.value) * 1e6, float(high.value) * 1e6
                    if not (2 <= n_points <= 201 and math.isfinite(start) and math.isfinite(stop) and 0 < start < stop):
                        raise ValueError("Enter an increasing positive frequency range and 2–201 samples.")
                    old_freq = state.freqs_hz[state.freq_idx]
                    grid = np.linspace(start, stop, n_points)
                    apply_view(EvaluationView(
                        requirement=state.spec, requirement_source=state.requirement_source,
                        freqs_hz=grid.tolist(), freq_idx=int(np.argmin(np.abs(grid - old_freq))),
                        ladder_corner_c=state.ladder_corner_c,
                    ))
                except Exception as exc:
                    ui.notify(str(exc), type="negative")
                    return
                dialog.close()

            async def import_spec(event: Any) -> None:
                try:
                    requirements = RequirementSpec.model_validate_json(await event.file.text())
                    view = state.evaluation_view().model_copy(
                        update={"requirement": requirements, "requirement_source": event.file.name},
                    )
                    apply_view(view)
                except Exception as exc:
                    ui.notify(f"Could not open requirements. {exc}", type="negative")
                    return
                dialog.close()

            with ui.row().classes("gap-2 flex-wrap"):
                ui.button("Use required band", on_click=lambda: (
                    low.set_value(state.spec.f_min_hz / 1e6), high.set_value(state.spec.f_max_hz / 1e6),
                )).props("outline")
                ui.button("Apply evaluation grid", on_click=apply_grid)
            ui.upload(label="Open RequirementSpec JSON", auto_upload=True, on_upload=import_spec).props(
                'accept=".json"'
            ).classes("w-full")
            with ui.row().classes("justify-between w-full"):
                ui.button("Download current requirements", on_click=lambda: ui.download(
                    state.spec.model_dump_json(indent=2).encode(), filename=_safe_filename(state.spec.name, "_requirements.json"),
                )).props("flat no-caps")
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    def _apply_stage_replace(new_stage: RFNode) -> None:
        _replace_chain(replace_stage(state.chain, new_stage.id, new_stage))

    def _do_bypass(stage_id: str, bypassed: bool) -> None:
        _replace_chain(bypass_stage(state.chain, stage_id, bypassed=bypassed))

    def _move_stage(stage_id: str, delta: int) -> None:
        stages = list(state.chain.stages)
        idx = next((i for i, s in enumerate(stages) if s.id == stage_id), None)
        if idx is None:
            return
        new_idx = idx + delta
        if not (0 <= new_idx < len(stages)):
            return
        stages[idx], stages[new_idx] = stages[new_idx], stages[idx]
        _replace_chain(state.chain.model_copy(update={"stages": stages}))

    def _insert_pad_before(stage_id: str) -> None:
        existing = {s.id for s in state.chain.stages}
        idx = 1
        while f"pad_{idx}" in existing:
            idx += 1
        pad = GenericDSA(f"pad_{idx}", attenuation_db=3.0, min_loss_db=0.0, step_db=0.5)
        _replace_chain(insert_stage(state.chain, stage_id, pad))

    def _delete_stage(stage_id: str) -> None:
        new_stages = [s for s in state.chain.stages if s.id != stage_id]
        _replace_chain(state.chain.model_copy(update={"stages": new_stages}))

    def _align_baseline_to_active_preset() -> None:
        base_ch = state.source_preset_chain().model_copy(deep=True)
        state.baseline_chain = base_ch
        state.baseline_preset_label = state.preset_name
        preset_grid = state.presets[state.preset_name][2]
        state.baseline_freq_span_hz = (float(preset_grid[0]), float(preset_grid[-1]))
        refresh_hot(rebuild_drawer=False, sync_controls=True)
        ui.notify(f"Aligned Baseline A to '{state.preset_name}'.", type="info")

    def _confirm_reset_preset() -> None:
        with ui.dialog() as dlg, ui.card().classes("p-4 w-80"):
            ui.label("Reset Preset Draft?").classes("text-base font-bold text-slate-900")
            ui.label(
                f"Discard local edits on '{state.preset_name}' and restore the factory preset parameters?"
            ).classes("text-xs text-slate-600 mt-1 mb-3")
            with ui.row().classes("justify-end gap-2 w-full"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")

                def _do_reset() -> None:
                    dlg.close()
                    _replace_chain(state.source_preset_chain().model_copy(deep=True))
                    ui.notify(f"Restored factory preset '{state.preset_name}'.", type="info")

                ui.button("Reset Preset", color="negative", on_click=_do_reset).props("unelevated dense")
        dlg.open()

    def _reset_plotly_autorange() -> None:
        """Reset Plotly axis zoom cleanly on preset switch while preserving uirevision='constant'."""
        ui.run_javascript(
            """
            setTimeout(() => {
              if (typeof Plotly === 'undefined') return;
              document.querySelectorAll('.js-plotly-plot').forEach((gd) => {
                if (!gd || gd.offsetParent === null || gd.clientWidth <= 0 || gd.clientHeight <= 0) return;
                try {
                  Plotly.relayout(gd, {'xaxis.autorange': true, 'yaxis.autorange': true});
                } catch (_) {}
              });
            }, 80);
            """
        )

    def _switch_preset(name: str) -> None:
        nonlocal undo_chain, pending_candidate
        if syncing_controls or name not in state.presets or name == state.preset_name:
            return
        state.save_active_draft()
        state.preset_views[state.preset_name] = state.evaluation_view()
        previous = state.__dict__.copy()
        try:
            pristine, spec, freqs = state.presets[name]
            state.is_guided_slot = False
            state.preset_name = name
            state.chain = state.preset_drafts.get(name, pristine).model_copy(deep=True)
            view = state.preset_views.get(name)
            if view is None:
                view = EvaluationView(
                    requirement=spec, requirement_source=name, freqs_hz=freqs.tolist(), freq_idx=freqs.size // 2,
                )
            state.set_evaluation_view(view)
            state.selected_stage_id = None
            state.last_selected_stage_id = None
            state.sweep_result = None
            state.sweep_source_key = None
            state.sweep_evaluated_summary = ""
            state.domain_cache_keys = {}
            state.tab_errors = {}
            state.clear_lazy_domain_caches()
            state.sync_array_defaults_for_spec()
            state.recompute_hot_path()

        except Exception as exc:
            state.__dict__.update(previous)
            _sync_dependent_controls()
            ui.notify(f"Failed to load preset '{name}': {exc}", type="negative")
            return
        undo_chain = None
        pending_candidate = None
        drawer.value = False
        _sync_dependent_controls()
        _build_or_update_stage_strip()
        drawer_content.refresh()
        _update_active_tab_visuals()
        _reset_plotly_autorange()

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
            outcome = "Feasible" if synth.feasible else "Infeasible"
            details = [
                f"{outcome} across {len(band_specs)} band(s) · optimizer converged: {synth.optimizer_converged}",
                f"Validation {synth.validation_grid_mode} · corners {synth.temp_corners_evaluated_c} °C",
                ", ".join(f"{name} = {value:g}" for name, value in synth.parameter_values.items()),
                *synth.constraint_violations[:6],
            ]
            _preview_candidate("Multi-band gain synthesis", synth.synthesized_chain, "\n".join(details))
        except Exception as exc:
            ui.notify(f"Synthesis error: {exc}", type="negative")

    def _preview_candidate(title: str, chain: Chain, description: str) -> None:
        nonlocal pending_candidate
        try:
            state.ensure_domain("budget")
            comparison = state.compare_designs(state.chain, chain)
            adc_margin = _comparison_adc_margin(chain, comparison.result_b)
            pending_candidate = DesignCandidate(
                title, description, comparison, state.scenario_id(), adc_margin,
            )
        except Exception as exc:
            ui.notify(f"Candidate could not be evaluated. {exc}", type="negative")
            return
        candidate_panel.refresh()
        ui.run_javascript("document.getElementById('corede-candidate')?.scrollIntoView({block:'nearest'})")

    def _adopt_candidate() -> None:
        if session.active_slot is not None:
            sl = session.active_slot
            if not session.is_preview_current(sl.slot_id):
                ui.notify("Scenario or design changed since preview; rerun sweep and preview again before adopting.", type="warning")
                return
            if session.adopt_preview(sl.slot_id):
                _discard_candidate()
                _on_guided_slot_mutated(sl.slot_id)
                ui.notify("Candidate adopted into guided design. Undo is available.", type="positive")
                return
        if pending_candidate is None or pending_candidate.source_key != state.scenario_id():
            ui.notify("Preview the candidate for the current scenario before adopting it.", type="warning")
            return
        try:
            _replace_chain(pending_candidate.comparison.chain_b)
        except Exception as exc:
            ui.notify(f"Candidate could not be adopted. {exc}", type="negative")
            return
        _discard_candidate()
        ui.notify("Candidate adopted. Undo is available in the toolbar.", type="positive")

    def _discard_candidate() -> None:
        nonlocal pending_candidate
        if session.active_slot is not None:
            session.active_slot.pending_preview = None
        pending_candidate = None
        candidate_panel.refresh()

    def _auto_level() -> None:
        try:
            stage_ids = {s.id for s in state.chain.stages}
            selected_id = str(lvl_st_sel.value) if (lvl_st_sel is not None and lvl_st_sel.value is not None) else state.level_target_stage_id
            if selected_id not in stage_ids:
                _sync_auto_level_controls()
                ui.notify(
                    f"Target stage '{selected_id}' is no longer in the chain. Confirm the updated target stage and click Run again.",
                    type="warning",
                )
                return
            state.level_target_stage_id = selected_id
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
            _preview_candidate(
                "Auto-Level", lvl.leveled_chain,
                f"{lvl.stage_id}.{lvl.parameter_name}: {lvl.old_value:.2f} → {lvl.new_value:.2f} dB. "
                f"Minimum ADC noise load {lvl.min_achieved_loading_db:+.2f} dB. "
                f"{'Target reached.' if lvl.converged else 'Target unmet.'}",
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
        _update_active_tab_visuals()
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
        if state.active_tab == "reva" and tornado_plot is not None and state.tornado_result is not None:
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
        sweep_status_banner.refresh()
        sweep_picker.refresh()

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
        sweep_status_banner.refresh()
        sweep_picker.refresh()

    def _sweep_axes() -> list[tuple[str, str]]:
        axes = [(state.sweep_stage_id, state.sweep_field)]
        if isinstance(state.sweep_result, Sweep2DResult):
            axes.append((state.sweep_stage_id_2, state.sweep_field_2))
        return axes

    @ui.refreshable
    def sweep_picker() -> None:
        result = state.sweep_result
        if result is None or state.is_sweep_stale():
            return
        grids = (result.values_x, result.values_y) if isinstance(result, Sweep2DResult) else (result.values,)
        with ui.row().classes("items-center gap-2 flex-wrap"):
            picks = [
                ui.select(
                    {idx: f"{value:g}" for idx, value in enumerate(grid)}, value=0, label=".".join(axis),
                ).props("outlined dense").classes("w-44")
                for axis, grid in zip(_sweep_axes(), grids)
            ]
            ui.button(
                "Preview sweep point", on_click=lambda: _preview_sweep_point(tuple(int(pick.value) for pick in picks)),
            ).props("outline dense no-caps")

    def _preview_sweep_point(indices: tuple[int, ...]) -> None:
        if session.active_slot is not None and not state.sweep_2d_enabled:
            sl = session.active_slot
            if not session.is_guided_sweep_current(sl.slot_id):
                ui.notify("Guided sweep is stale; rerun sweep first.", type="warning")
                return
            try:
                prev_meta, findings, cmp_rec = session.preview_guided_sweep_point(sl.slot_id, int(indices[0]))
            except Exception as exc:
                ui.notify(str(exc), type="negative")
                return
            cand_chain = prev_meta["chain"]
            _preview_candidate(prev_meta["title"], cand_chain, prev_meta["description"])
            return
        result = state.sweep_result
        if result is None or state.is_sweep_stale():
            return
        grids = (result.values_x, result.values_y) if isinstance(result, Sweep2DResult) else (result.values,)
        if len(indices) != len(grids) or any(not 0 <= idx < grid.size for idx, grid in zip(indices, grids)):
            return
        chain = state.chain
        changes = []
        for (stage_id, field_name), grid, idx in zip(_sweep_axes(), grids, indices):
            stage = next(st for st in chain.stages if st.id == stage_id)
            value = float(grid[idx])
            chain = replace_stage(chain, stage_id, stage.model_copy(update={field_name: value}))
            changes.append(f"{stage_id}.{field_name} = {value:g}")
        findings = sweep_point_findings(result, indices, spec=state.spec, budget=state.budget)
        ref_hz = result.freqs_hz[state.freq_idx]

        def describe(label: str, checks: list[SweepConstraintFinding]) -> str:
            failed = [check for check in checks if not check.passed]
            ranked = [check for check in checks if check.margin is not None and check.unit == "dB"]
            if failed:
                check = min(failed, key=lambda item: item.freq_hz)
                outcome = "First failed constraint"
            elif ranked:
                check = min(ranked, key=lambda item: float(item.margin))
                outcome = "Tightest dB margin"
            else:
                return f"{label} · All available checks passed"
            margin = f" ({check.margin:+.2f} {check.unit})" if check.margin is not None else ""
            return f"{label} · {outcome} · {check.name}{margin} at {check.freq_hz/1e6:g} MHz"

        _preview_candidate(
            "Sweep point", chain,
            "\n".join([
                " · ".join(changes),
                describe("Reference", [check for check in findings if check.freq_hz == ref_hz]),
                describe("Evaluated band", findings),
            ]),
        )

    def _on_sweep_plot_click(event: Any) -> None:
        result = state.sweep_result
        selected = event.args
        if result is None or not isinstance(selected, list):
            return
        grids = (result.values_x, result.values_y) if isinstance(result, Sweep2DResult) else (result.values,)
        if len(selected) < len(grids):
            return
        indices = []
        for grid, value in zip(grids, selected):
            if not isinstance(value, (float, int)) or not math.isfinite(value):
                return
            idx = int(np.argmin(np.abs(grid - value)))
            if not np.isclose(grid[idx], value, rtol=1e-8, atol=1e-10):
                return
            indices.append(idx)
        _preview_sweep_point(tuple(indices))

    def _refresh_sweep() -> None:
        sweep_status_banner.refresh()
        sweep_picker.refresh()
        if state.active_tab != "sweep" or sweep_plot is None:
            return
        result = state.sweep_result
        if result is None:
            sweep_plot.update_figure(plot_empty_state("Trade Sweep", "Choose parameters and run the sweep."))
            return
        if state.is_sweep_stale():
            return
        stages = {stage.id: stage for stage in state.chain.stages}
        working = [float(getattr(stages[sid], name) or 0.0) for sid, name in _sweep_axes()]
        if isinstance(result, Sweep2DResult):
            fig = plot_sweep_2d(
                result, metric=state.sweep_2d_metric, ref_freq_idx=state.freq_idx,
                working_values=(working[0], working[1]),
            )
        else:
            fig = plot_sweep_1d(result, ref_freq_idx=state.freq_idx, working_value=working[0])
        sweep_plot.update_figure(fig)

    def _run_sweep() -> None:
        if sweep_plot is None:
            return
        try:
            if session.active_slot is not None and not state.sweep_2d_enabled:
                sl = session.active_slot
                vals = np.linspace(float(state.sweep_min), float(state.sweep_max), int(state.sweep_steps))
                sw, _ = session.run_guided_sweep_1d(sl.slot_id, state.sweep_stage_id, state.sweep_field, vals)
                state.sweep_result = sw
                state.sweep_evaluated_summary = (
                    f"Guided 1D: {state.sweep_stage_id}.{state.sweep_field} [{state.sweep_min:g}..{state.sweep_max:g}, {int(state.sweep_steps)} pts]"
                )
                state.sweep_source_key = state.current_sweep_request_key()
                _refresh_sweep()
                return
            state.ensure_domain("budget")
            if not state.is_domain_fresh("budget"):
                raise ValueError("A current budget is required for sweep feasibility.")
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
                state.sweep_evaluated_summary = (
                    f"2D: {state.sweep_stage_id}.{state.sweep_field} [{state.sweep_min:g}..{state.sweep_max:g}, {int(state.sweep_steps)} pts] × "
                    f"{state.sweep_stage_id_2}.{state.sweep_field_2} [{state.sweep_min_2:g}..{state.sweep_max_2:g}, {int(state.sweep_steps_2)} pts]"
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
                state.sweep_evaluated_summary = (
                    f"1D: {state.sweep_stage_id}.{state.sweep_field} [{state.sweep_min:g}..{state.sweep_max:g}, {int(state.sweep_steps)} pts]"
                )
            state.sweep_source_key = state.current_sweep_request_key()
            _refresh_sweep()
        except Exception as exc:
            ui.notify(f"Sweep error: {exc}", type="negative")

    def _download_pdr_cdr_report() -> None:
        try:
            if session.active_slot is not None:
                sl = session.active_slot
                if sl.last_record is None or sl.result_stale:
                    session.evaluate_slot_sync(sl.slot_id)
                    _sync_legacy_state_from_slot(sl)
                if sl.last_record is None:
                    ui.notify(
                        sl.last_error or "Cannot generate PDR/CDR report: active design has no valid evaluation.",
                        type="negative",
                        timeout=8000,
                    )
                    return
                rec = sl.last_record
                rep_chain = sl.last_resolved_chain or sl.doc.chain
                rep_freqs = np.asarray(rec.evaluated_grid_hz, dtype=float)
                html_doc = generate_pdr_cdr_report(
                    rep_chain,
                    rep_freqs,
                    spec=sl.doc.requirements.spec,
                    conservatism=sl.doc.scenario.conservatism,
                    temp_c=sl.doc.scenario.temp_c,
                    temp_corners_c=sl.doc.scenario.temp_corners_c,
                    linearity_mode=sl.doc.scenario.linearity_mode or sl.doc.scenario.conservatism.linearity_mode,
                    p_avail_s_dbm=sl.doc.scenario.effective_p_avail_s_dbm,
                    cascade_result=sl.last_cascade,
                    coherence_result=sl.last_coherence,
                    adc_interface=sl.last_adc_res,
                    ladder_corner_c=sl.doc.reference_view.ladder_corner_c,
                    allow_alternate_phase3_scenarios=True,
                    max_blocker_dbm=float(sl.doc.scenario.max_blocker_dbm),
                    ref_freq_idx=sl.freq_idx,
                    shared_record=rec,
                )
                fname = _safe_filename(sl.doc.name, f"_{rec.full_short_id}_pdr_cdr_report.html")
                ui.download(html_doc.encode("utf-8"), filename=fname)
                ui.notify(f"Downloaded {fname}", type="positive")
                return
            # Ensure all diagnostic domains are freshly computed for the active revision
            state.recompute(full=True)
            context = state.report_context()
            scenario = state.scenario_id(context)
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
                adc_interface=state.adc_interface,
                ladder_corner_c=state.ladder_corner_c,
                adc_unavailable_reason=state.adc_interface_unavailable,
                scenario_context=context,
                allow_alternate_phase3_scenarios=True,
                max_blocker_dbm=state.max_blocker_dbm,
                ref_freq_idx=state.freq_idx,
            )
            fname = _safe_filename(state.chain.name, f"_{scenario}_pdr_cdr_report.html")
            ui.download(html_doc.encode("utf-8"), filename=fname)
            ui.notify(f"Downloaded {fname}", type="positive")
            _update_active_tab_visuals()
        except Exception as exc:
            ui.notify(f"Report generation error: {exc}", type="negative", timeout=8000)

    def _on_tab_change(tab_name: str) -> None:
        if tab_name not in _WORKBENCH_TABS:
            return
        state.active_tab = tab_name
        _update_active_tab_visuals()

    # -----------------------------------------------------------------------
    # Header Toolbar (Single-row compact desktop; collapsible controls on narrow mobile)
    # -----------------------------------------------------------------------
    ui.add_head_html(
        """<style>
        .corede-mobile-only { display: none !important; }
        .corede-stage-table :is(th, td):first-child {
          position: sticky; left: 0; z-index: 1; background: #fff; box-shadow: 1px 0 #e2e8f0;
        }
        .corede-stage-table th:first-child { background: #f8fafc; }
        .corede-stage-table tr:has(.corede-row-selected) td { background: #dbeafe; }
        .corede-plot-scroll { overflow-x: auto; max-width: 100%; }
        #corede-warnings-section, #corede-candidate, #corede-ladder { scroll-margin-top: 7rem; }
        #corede-stage-wrap { position: relative; padding: 12px 24px; }
        #corede-stage-cards {
          position: relative; z-index: 1; display: flex; flex-wrap: wrap; align-items: stretch;
          column-gap: 28px; row-gap: 28px;
        }
        .corede-stage-threads-host { position: absolute; inset: 0; pointer-events: none; z-index: 0; overflow: visible; }
        .corede-stage-threads { display: block; width: 100%; height: 100%; overflow: visible; }
        @media (max-width: 767px) {
          .corede-mobile-only { display: inline-flex !important; }
          .corede-mobile-collapsible:not(.corede-open) { display: none !important; }
          .corede-design-details:not(.corede-open) { display: none !important; }
          .corede-plot-scroll .js-plotly-plot { min-width: 660px; }
          #corede-stage-wrap { padding: 10px 18px; }
          #corede-stage-cards { column-gap: 22px; row-gap: 24px; }
        }
        </style>
        <script>
        (() => {
          let rafId = 0;
          function schedule() {
            if (rafId) return;
            rafId = requestAnimationFrame(() => {
              rafId = 0;
              redraw();
            });
          }
          function redraw() {
            const wrap = document.getElementById('corede-stage-wrap');
            const cardsHost = document.getElementById('corede-stage-cards');
            const svg = document.getElementById('corede-stage-threads');
            if (!wrap || !cardsHost || !svg) return;
            const cards = Array.from(cardsHost.querySelectorAll('[data-stage-id]'));
            if (cards.length < 2 || wrap.clientWidth === 0) {
              svg.innerHTML = '';
              return;
            }
            const wrapRect = wrap.getBoundingClientRect();
            const wrapW = Math.ceil(wrapRect.width);
            const wrapH = Math.ceil(wrapRect.height);
            svg.setAttribute('width', String(wrapW));
            svg.setAttribute('height', String(wrapH));
            svg.setAttribute('viewBox', `0 0 ${wrapW} ${wrapH}`);

            const boxes = cards.map((el) => {
              const r = el.getBoundingClientRect();
              const top = r.top - wrapRect.top;
              const bottom = r.bottom - wrapRect.top;
              return {
                left: r.left - wrapRect.left,
                right: r.right - wrapRect.left,
                top,
                bottom,
                midY: (top + bottom) / 2,
                height: r.height,
                bypassed: el.classList.contains('corede-stage-bypassed'),
                rowIndex: 0,
              };
            });

            const rows = [];
            for (const box of boxes) {
              if (rows.length === 0) {
                box.rowIndex = 0;
                rows.push({ top: box.top, bottom: box.bottom, last: box });
              } else {
                const cur = rows[rows.length - 1];
                const prev = cur.last;
                const sameRow =
                  box.left >= prev.right - 2 &&
                  Math.abs(box.midY - prev.midY) < Math.max(prev.height, box.height) * 0.6;
                if (sameRow) {
                  box.rowIndex = rows.length - 1;
                  cur.top = Math.min(cur.top, box.top);
                  cur.bottom = Math.max(cur.bottom, box.bottom);
                  cur.last = box;
                } else {
                  box.rowIndex = rows.length;
                  rows.push({ top: box.top, bottom: box.bottom, last: box });
                }
              }
            }

            const parts = [
              '<defs>',
              '<marker id="corede-thread-arrow" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="7" refX="7" refY="3.5" orient="auto">',
              '<polygon points="0 0, 8 3.5, 0 7" fill="#475569" />',
              '</marker>',
              '<marker id="corede-thread-arrow-muted" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="7" refX="7" refY="3.5" orient="auto">',
              '<polygon points="0 0, 8 3.5, 0 7" fill="#94a3b8" />',
              '</marker>',
              '</defs>',
            ];

            for (let i = 0; i < boxes.length - 1; i++) {
              const a = boxes[i];
              const b = boxes[i + 1];
              const muted = a.bypassed || b.bypassed;
              const stroke = muted ? '#94a3b8' : '#475569';
              const dashAttr = muted ? ' stroke-dasharray="5,4"' : '';
              const markerId = muted ? 'corede-thread-arrow-muted' : 'corede-thread-arrow';
              const yStart = a.midY;
              parts.push(`<circle cx="${a.right.toFixed(1)}" cy="${yStart.toFixed(1)}" r="2.5" fill="${stroke}" />`);

              if (a.rowIndex === b.rowIndex) {
                const y = Math.round((a.midY + b.midY) / 2);
                const x1 = a.right;
                const x2 = b.left - 1;
                if (x2 > x1 + 2) {
                  parts.push(
                    `<line x1="${x1.toFixed(1)}" y1="${y}" x2="${x2.toFixed(1)}" y2="${y}" ` +
                    `stroke="${stroke}" stroke-width="2" stroke-linecap="round"${dashAttr} marker-end="url(#${markerId})" />`
                  );
                }
              } else {
                const xStart = a.right;
                const xEnd = b.left - 1;
                const yEnd = b.midY;
                const yChannel = (rows[a.rowIndex].bottom + rows[b.rowIndex].top) / 2;
                const stub = 14;
                const xRight = Math.min(xStart + stub, wrapW - 5);
                const xLeft = Math.max(xEnd - stub, 5);
                const dy1 = Math.max(0, yChannel - yStart);
                const dy2 = Math.max(0, yEnd - yChannel);
                const dxR = Math.max(0, xRight - xStart);
                const dxL = Math.max(0, xEnd - xLeft);
                const dxSpan = Math.max(0, xRight - xLeft);
                const r1 = Math.min(7, dxR, dy1 / 2);
                const r2 = Math.min(7, dxSpan / 2, dy1 / 2);
                const r3 = Math.min(7, dxSpan / 2, dy2 / 2);
                const r4 = Math.min(6, Math.max(0, dxL - 6), dy2 / 2);
                const d =
                  `M ${xStart.toFixed(1)} ${yStart.toFixed(1)} ` +
                  `L ${(xRight - r1).toFixed(1)} ${yStart.toFixed(1)} ` +
                  `Q ${xRight.toFixed(1)} ${yStart.toFixed(1)} ${xRight.toFixed(1)} ${(yStart + r1).toFixed(1)} ` +
                  `L ${xRight.toFixed(1)} ${(yChannel - r2).toFixed(1)} ` +
                  `Q ${xRight.toFixed(1)} ${yChannel.toFixed(1)} ${(xRight - r2).toFixed(1)} ${yChannel.toFixed(1)} ` +
                  `L ${(xLeft + r3).toFixed(1)} ${yChannel.toFixed(1)} ` +
                  `Q ${xLeft.toFixed(1)} ${yChannel.toFixed(1)} ${xLeft.toFixed(1)} ${(yChannel + r3).toFixed(1)} ` +
                  `L ${xLeft.toFixed(1)} ${(yEnd - r4).toFixed(1)} ` +
                  `Q ${xLeft.toFixed(1)} ${yEnd.toFixed(1)} ${(xLeft + r4).toFixed(1)} ${yEnd.toFixed(1)} ` +
                  `L ${xEnd.toFixed(1)} ${yEnd.toFixed(1)}`;
                parts.push(
                  `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"${dashAttr} marker-end="url(#${markerId})" />`
                );
                if (dxSpan > 90) {
                  const midX = (xRight + xLeft) / 2;
                  parts.push(
                    `<polygon points="${(midX + 4).toFixed(1)},${(yChannel - 3.5).toFixed(1)} ${(midX - 4).toFixed(1)},${yChannel.toFixed(1)} ${(midX + 4).toFixed(1)},${(yChannel + 3.5).toFixed(1)}" fill="${stroke}" />`
                  );
                }
              }
            }
            svg.innerHTML = parts.join('');
          }

          function init() {
            const wrap = document.getElementById('corede-stage-wrap');
            const cardsHost = document.getElementById('corede-stage-cards');
            if (!wrap || !cardsHost) return false;
            if (cardsHost._coredeObserved) {
              schedule();
              return true;
            }
            cardsHost._coredeObserved = true;
            const ro = new ResizeObserver(() => schedule());
            ro.observe(wrap);
            ro.observe(cardsHost);
            const observeCards = () => {
              cardsHost.querySelectorAll('[data-stage-id]').forEach((c) => ro.observe(c));
            };
            observeCards();
            const mo = new MutationObserver((mutations) => {
              if (mutations.some((m) => m.type === 'childList')) observeCards();
              schedule();
            });
            mo.observe(cardsHost, { childList: true, subtree: true, attributes: true, attributeFilter: ['class', 'style'] });
            if (!window.__coredeStageThreadsResizeBound) {
              window.__coredeStageThreadsResizeBound = true;
              window.addEventListener('resize', schedule, { passive: true });
            }
            if (document.fonts && document.fonts.ready) {
              document.fonts.ready.then(schedule);
            }
            schedule();
            return true;
          }

          window.__coredeRedrawStageThreads = schedule;
          window.__coredeInitStageThreads = init;

          if (!init()) {
            const bootObserver = new MutationObserver(() => {
              if (init()) bootObserver.disconnect();
            });
            bootObserver.observe(document.documentElement, { childList: true, subtree: true });
          }
        })();
        </script>"""
    )
    mobile_controls_open = False
    secondary_controls_row: ui.row | None = None

    def _toggle_mobile_controls() -> None:
        nonlocal mobile_controls_open
        mobile_controls_open = not mobile_controls_open
        if secondary_controls_row is not None:
            if mobile_controls_open:
                secondary_controls_row.classes(add="corede-open")
            else:
                secondary_controls_row.classes(remove="corede-open")

    with ui.header().classes("bg-slate-900 text-white px-2 py-1 items-center justify-between flex-wrap gap-1"):
        # Always-visible compact primary row (fits cleanly in ~52px on narrow viewports)
        with ui.row().classes("items-center gap-1 flex-nowrap md:flex-wrap w-full md:w-auto justify-between md:justify-start"):
            with ui.row().classes("items-center gap-1 flex-nowrap min-w-0 flex-1 md:flex-initial"):
                ui.label("corede").classes("text-sm font-bold tracking-tight shrink-0 mr-0.5")
                preset_select = ui.select(
                    options=list(presets.keys()),
                    value=state.preset_name,
                    label="Source preset",
                    on_change=lambda e: _switch_preset(str(e.value)),
                ).props("dark outlined dense options-dense").classes("min-w-0 flex-1 md:w-64 md:flex-initial text-xs")
                dirty_preset_badge = ui.badge("Modified", color="amber-8").props("dense")
                dirty_preset_badge.set_visibility(state.is_preset_dirty())
                reset_preset_btn = ui.button(icon="restart_alt", on_click=_confirm_reset_preset).props(
                    'flat dense size=sm color=amber-4 aria-label="Reset preset draft"'
                ).tooltip("Reset preset to factory defaults")
                reset_preset_btn.set_visibility(state.is_preset_dirty())
                undo_btn = ui.button(icon="undo", on_click=_undo_edit).props(
                    'flat dense size=sm color=white aria-label="Undo design change"'
                ).tooltip("Undo design change")
                undo_btn.set_visibility(False)
            ui.button("Controls", icon="tune", on_click=_toggle_mobile_controls).props(
                "outline color=white dense size=sm no-caps"
            ).classes("corede-mobile-only shrink-0")

        # Secondary scenario & action controls (single row on >=1280px desktop, collapsible on mobile <768px)
        secondary_controls_row = ui.row().classes(
            "corede-mobile-collapsible w-full md:w-auto items-center gap-1 flex-wrap"
        )
        with secondary_controls_row:
            freq_select = ui.select(
                options={i: f"{f / 1e6:.1f} MHz" for i, f in enumerate(state.freqs_hz)},
                value=state.freq_idx,
                label="Freq",
                on_change=lambda e: (
                    None
                    if syncing_controls
                    else (setattr(state, "freq_idx", int(e.value)), refresh_display())
                ),
            ).props("dark outlined dense options-dense").classes("w-32 text-xs")
            temp_select = ui.select(
                options={-40.0: "-40°C", 25.0: "+25°C", 85.0: "+85°C"},
                value=state.temp_c,
                label="Temp",
                on_change=lambda e: (
                    None
                    if syncing_controls
                    else (
                        (
                            session.update_operating_temp(session.active_slot.slot_id, float(e.value)),
                            _on_guided_slot_mutated(session.active_slot.slot_id),
                        )
                        if session.active_slot is not None
                        else (setattr(state, "temp_c", float(e.value)), refresh_hot(rebuild_drawer=False))
                    )
                ),
            ).props("dark outlined dense options-dense").classes("w-[96px] text-xs")
            temp_override_badge = ui.badge("", color="amber-8").props("dense")
            temp_override_badge.set_visibility(False)
            blocker_input = ui.number(
                label="Blk (dBm)",
                value=state.max_blocker_dbm,
                min=-90.0,
                max=20.0,
                step=2.0,
            ).props("dark outlined dense").classes("w-[74px] text-xs")

            def _apply_blocker_input(raw_v: Any) -> None:
                if raw_v is None:
                    return
                val_f = float(raw_v)
                if session.active_slot is not None:
                    sl = session.active_slot
                    session.update_doc(
                        sl.slot_id,
                        lambda doc: doc.model_copy(
                            update={
                                "scenario": doc.scenario.model_copy(
                                    update={"max_blocker_dbm": val_f, "p_avail_s_dbm": val_f}
                                )
                            }
                        ),
                    )
                    _on_guided_slot_mutated(sl.slot_id)
                else:
                    state.max_blocker_dbm = val_f
                    refresh_hot(rebuild_drawer=False)

            blocker_input.on("blur", lambda _, w=blocker_input: _apply_blocker_input(w.value))
            blocker_input.on("keydown.enter", lambda _, w=blocker_input: _apply_blocker_input(w.value))
            linearity_select = ui.select(
                options={"coherent": "Coherent", "incoherent": "Incoherent"},
                value=state.conservatism.linearity_mode,
                label="IIP3 Mode",
                on_change=lambda e: (
                    None
                    if syncing_controls
                    else (
                        (
                            session.update_doc(
                                session.active_slot.slot_id,
                                lambda doc: doc.model_copy(
                                    update={
                                        "scenario": doc.scenario.model_copy(
                                            update={
                                                "linearity_mode": e.value,
                                                "conservatism": doc.scenario.conservatism.model_copy(
                                                    update={"linearity_mode": e.value}
                                                ),
                                            }
                                        )
                                    }
                                ),
                            ),
                            _on_guided_slot_mutated(session.active_slot.slot_id),
                        )
                        if session.active_slot is not None
                        else (
                            setattr(state, "linearity_mode", e.value),
                            setattr(
                                state,
                                "conservatism",
                                state.conservatism.model_copy(update={"linearity_mode": e.value}),
                            ),
                            refresh_hot(rebuild_drawer=False, sync_controls=True),
                        )
                    )
                ),
            ).props("dark outlined dense options-dense").classes("w-[120px] text-xs")

            # Chain RBW / RTBW / SNR Settings Popover (always synced on open)
            with ui.button("Chain BW", icon="settings").props("outline color=white dense size=sm no-caps").classes("px-1.5"):
                bw_menu = ui.menu().classes("p-3 w-72 bg-white text-slate-900")
                bw_menu.on("before-show", lambda: _sync_chain_bw_inputs())
                with bw_menu:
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
                            sl_bw = session.active_slot
                            cur_rbw = float(sl_bw.doc.scenario.rbw_hz) if sl_bw is not None else float(state.chain.rbw_hz)
                            cur_rtbw = float(sl_bw.doc.scenario.rtbw_hz) if sl_bw is not None else float(state.chain.rtbw_hz)
                            cur_snr = float(sl_bw.doc.scenario.snr_min_db) if sl_bw is not None else float(state.chain.snr_min_db)
                            new_rbw = float(rbw_in.value if rbw_in.value is not None else cur_rbw)
                            new_rtbw = float(rtbw_in.value if rtbw_in.value is not None else cur_rtbw)
                            new_snr = float(snr_in.value if snr_in.value is not None else cur_snr)
                            if (
                                math.isclose(new_rbw, cur_rbw, rel_tol=1e-9, abs_tol=1e-9)
                                and math.isclose(new_rtbw, cur_rtbw, rel_tol=1e-9, abs_tol=1e-9)
                                and math.isclose(new_snr, cur_snr, rel_tol=1e-9, abs_tol=1e-9)
                            ):
                                ui.notify("Chain RBW/RTBW/SNR already match these values (no changes applied).", type="info")
                                return
                            if sl_bw is not None:
                                session.update_scenario_bw(
                                    sl_bw.slot_id,
                                    rbw_hz=new_rbw,
                                    rtbw_hz=new_rtbw,
                                    snr_min_db=new_snr,
                                )
                                _on_guided_slot_mutated(sl_bw.slot_id)
                            else:
                                _replace_chain(state.chain.model_copy(
                                    update={
                                        "rbw_hz": new_rbw,
                                        "rtbw_hz": new_rtbw,
                                        "snr_min_db": new_snr,
                                    }
                                ), rebuild_drawer=False)
                            ui.notify("Updated chain RBW/RTBW/SNR.", type="positive")
                        except Exception as exc:
                            ui.notify(str(exc), type="negative")

                    def _align_to_spec_click() -> None:
                        sl_bw = session.active_slot
                        if sl_bw is not None:
                            sp = sl_bw.doc.requirements.spec
                            session.update_scenario_bw(
                                sl_bw.slot_id,
                                rbw_hz=float(sp.rbw_hz),
                                rtbw_hz=float(sp.rtbw_hz),
                                snr_min_db=float(sp.ref_snr_db),
                            )
                            _on_guided_slot_mutated(sl_bw.slot_id)
                        else:
                            _replace_chain(align_chain_to_spec(state.chain, state.spec), rebuild_drawer=False)
                        _sync_chain_bw_inputs()
                        ui.notify("Aligned chain RBW/RTBW/SNR to RequirementSpec.", type="positive")

                    with ui.row().classes("gap-1"):
                        ui.button("Apply", on_click=_apply_chain_bw).props("unelevated color=primary dense")
                        ui.button("Align to Spec", on_click=_align_to_spec_click).props("outline color=teal dense")

            # Auto-Level Popover (always synced on open & shows target stage.param in action button)
            with ui.button("Auto-Level", icon="tune").props("unelevated color=teal dense size=sm no-caps").classes("px-1.5"):
                lvl_menu = ui.menu().classes("p-3 w-72 bg-white text-slate-900")
                lvl_menu.on("before-show", lambda: _sync_auto_level_controls())
                with lvl_menu:
                    ui.label("1-DOF Gain Leveler").classes("text-xs font-bold mb-2")
                    init_lvl_opts = state.tunable_level_stage_options()
                    lvl_st_sel = ui.select(
                        options=init_lvl_opts,
                        value=state.level_target_stage_id if state.level_target_stage_id in init_lvl_opts else next(iter(init_lvl_opts), None),
                        label="Target Stage",
                        on_change=lambda e: (
                            None
                            if (syncing_controls or e.value is None)
                            else (
                                setattr(state, "level_target_stage_id", str(e.value)),
                                lvl_run_btn.set_text(
                                    f"Level {e.value}.{state.level_target_param_name(str(e.value))}"
                                )
                                if lvl_run_btn is not None
                                else None,
                            )
                        ),
                    ).props("outlined dense").classes("w-full mb-1")
                    lvl_adc_load_in = ui.number(
                        label="ADC Noise Load (dB)",
                        value=state.target_adc_loading_db,
                        min=1.0,
                        max=25.0,
                        step=1.0,
                        on_change=lambda e: None if syncing_controls else setattr(state, "target_adc_loading_db", float(e.value or 8.0)),
                    ).props("outlined dense").classes("w-full mb-2")
                    lvl_run_btn = ui.button(
                        f"Level {state.level_target_stage_id}.{state.level_target_param_name(state.level_target_stage_id)}",
                        on_click=_auto_level,
                    ).props("unelevated color=teal dense no-caps").classes("w-full")

            ui.button(
                "Set Baseline A",
                icon="flag",
                on_click=lambda: (
                    setattr(state, "baseline_chain", state.chain.model_copy(deep=True)),
                    setattr(state, "baseline_preset_label", f"Snapshot: {state.chain.name}"),
                    setattr(
                        state,
                        "baseline_freq_span_hz",
                        (float(np.min(state.freqs_hz)), float(np.max(state.freqs_hz))),
                    ),
                    refresh_hot(rebuild_drawer=False, sync_controls=True),
                    ui.notify(
                        f"Baseline A set to snapshot of '{state.chain.name}' (Python Override still diffs vs source preset).",
                        type="info",
                    ),
                ),
            ).props("outline color=white dense size=sm no-caps").classes("px-1.5")
            ui.button(
                "Copy Override",
                icon="content_copy",
                on_click=lambda: _copy_to_clipboard(
                    generate_override_snippet(
                        state.source_preset_chain(),
                        state.chain,
                        source_label=f"Source Preset: {state.preset_name}",
                    )
                ),
            ).props("unelevated color=primary dense size=sm no-caps").classes("px-1.5")
            ui.button("Workspace", icon="folder_open", on_click=_show_workspace_files).props(
                "outline color=white dense size=sm no-caps"
            ).classes("px-1.5")

    # -----------------------------------------------------------------------
    # Main Workspace (Condensed above-the-fold hierarchy for 1280x720 & 390x844)
    # -----------------------------------------------------------------------
    with ui.column().classes("w-full max-w-[1600px] mx-auto px-2 py-1.5 gap-1"):
        open_docs_bar()
        diagnosis_strip()
        with ui.element("div").classes("w-full").props('id="corede-candidate"'):
            candidate_panel()
        ui.button(
            "Metrics & stages", icon="analytics",
            on_click=lambda: details.classes(toggle="corede-open"),
        ).props("flat dense no-caps").classes("corede-mobile-only")
        with ui.column().classes("corede-design-details w-full gap-1") as details:
            kpi_strip()

            # Responsive wrapping stage chain with SVG signal-flow threads
            with ui.column().classes("w-full gap-0.5"):
                with ui.row().classes("w-full items-center justify-between px-0.5"):
                    with ui.row().classes("items-center gap-2"):
                        stage_count_label = ui.label("").classes("text-[11px] font-semibold text-slate-600")
                        ui.button(
                            "+ Add Stage",
                            icon="add",
                            on_click=lambda: (
                                open_add_stage_dialog(
                                    session,
                                    session.active_slot.slot_id,
                                    on_changed=lambda: _on_guided_slot_mutated(session.active_slot.slot_id) if session.active_slot else None,
                                )
                                if session.active_slot is not None
                                else ui.notify("Create or open a DesignDocument via New Design to add generic stages.", type="info")
                            ),
                        ).props("flat dense size=sm no-caps color=primary")
                        ui.button(
                            "+ Restore / Add ADC",
                            icon="memory",
                            on_click=lambda: (
                                (
                                    session.restore_adc(session.active_slot.slot_id),
                                    _on_guided_slot_mutated(session.active_slot.slot_id),
                                )
                                if (session.active_slot is not None and session.active_slot.doc.chain.adc is None)
                                else ui.notify("ADC endpoint is already present.", type="info")
                            ),
                        ).props("flat dense size=sm no-caps color=deep-purple")
                    ui.label("Click or Enter any card to edit").classes("text-[10px] text-slate-400 hidden sm:inline")
                legacy_restore_banner = ui.row().classes(
                    "w-full items-center justify-between bg-amber-50 border border-amber-300 rounded px-3 py-1.5"
                )
                legacy_restore_banner.set_visibility(False)
                with legacy_restore_banner:
                    ui.label("A legacy browser-saved workspace draft was found in localStorage.").classes(
                        "text-xs text-amber-900"
                    )
                    with ui.row().classes("items-center gap-2"):
                        ui.button("Restore Legacy Workspace", on_click=_apply_pending_legacy_workspace).props(
                            "unelevated color=amber-8 dense size=sm no-caps"
                        )
                        ui.button("Discard", on_click=_discard_pending_legacy_workspace).props(
                            "flat color=slate dense size=sm no-caps"
                        )
                with (
                    ui.element("div")
                    .props('id="corede-stage-wrap"')
                    .classes("relative w-full bg-slate-50/70 border border-slate-200/80 rounded")
                ):
                    ui.html(
                        '<svg id="corede-stage-threads" class="corede-stage-threads" aria-hidden="true"></svg>',
                        sanitize=False,
                    ).classes("corede-stage-threads-host")
                    stage_cards_row = (
                        ui.row()
                        .props('id="corede-stage-cards"')
                        .classes("w-full items-stretch")
                    )
            _build_or_update_stage_strip()

        with ui.tabs(on_change=lambda e: _on_tab_change(str(e.value))).props(
            "dense inline-label outside-arrows mobile-arrows align=left"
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

        with ui.tab_panels(tabs, value=tab_ladder).classes("w-full bg-white rounded shadow-sm p-2.5"):
            with ui.tab_panel(tab_ladder).classes("p-1"):
                ladder_context_bar()
                with ui.element("div").classes("corede-plot-scroll w-full").props('id="corede-ladder"'):
                    ladder_plot = ui.plotly(
                        plot_level_ladder(
                            state.chain,
                            state.result,
                            freq_idx=state.freq_idx,
                            max_blocker_dbm=state.max_blocker_dbm,
                            diff_result=state.diff_result,
                            show_baseline_overlay=state.show_baseline_overlay_tab1,
                            corner_temp_c=state.ladder_corner_c,
                            adc_interface=state.adc_interface,
                        )
                    ).classes("w-full")
                ladder_plot.on(
                    "plotly_click", _on_ladder_click,
                    js_handler="(event) => { const pt = event.points?.[0]; if (pt) emit(pt.x); }",
                )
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
                with ui.element("div").classes("w-full overflow-x-auto"):
                    stage_table_el = (
                        ui.table(
                            columns=_visible_stage_columns(),
                            rows=_stage_table_rows(),
                            row_key="stage_id",
                            pagination={"rowsPerPage": 0},
                        )
                        .props("flat bordered dense hide-bottom")
                        .classes("corede-stage-table w-full")
                    )
                    stage_table_el.add_slot("body-cell-stage", """
                        <q-td :props="props" :class="{'corede-row-selected': props.row.is_selected}">
                          <button v-if="props.row.editable_stage" type="button" :data-editable-stage="props.row.editable_stage"
                            class="text-blue-800 underline text-left"
                            :aria-pressed="props.row.is_selected">{{ props.value }}</button>
                          <span v-else>{{ props.value }}</span>
                        </q-td>
                    """)
                    stage_table_el.on(
                        "click", lambda event: _select_stage(event.args, reveal=True),
                        js_handler="""(event) => {
                            const button = event.target.closest('button[data-editable-stage]');
                            if (button) emit(button.dataset.editableStage);
                        }""",
                    )
                warnings_expansion = ui.expansion("Solver AuditWarnings", icon="warning").props(
                    'id="corede-warnings-section"'
                ).classes("w-full mt-2")
                with warnings_expansion:
                    warnings_panel()

            with ui.tab_panel(tab_budget).classes("p-1"):
                budget_actions()
                budget_summary_panel()
                freq_plot = ui.plotly(
                    plot_empty_state("Frequency Response", "Opening Budget tab computes frequency response and gain window.")
                ).classes("w-full mt-3")
                sfdr_plot = ui.plotly(
                    plot_empty_state("Dynamic Range / SFDR Waterfall", "Opening Budget tab computes thermal & fixed-spur SFDR.")
                ).classes("w-full mt-3")

            with ui.tab_panel(tab_ab).classes("p-1"):
                legacy_ab_box: ui.column | None = None

                @ui.refreshable
                def compare_mode_host() -> None:
                    has_guided = bool(session.slots or session.imported_results or session.compare.last_comparison)
                    if legacy_ab_box is not None:
                        legacy_ab_box.set_visibility(not has_guided)
                    if has_guided:
                        nonlocal compare_refresh_fn
                        compare_refresh_fn = build_compare_panel(session, on_open_file_dialog=_open_guided_file_dialog)
                    else:
                        ui.label(
                            "Showing legacy Preset/Snapshot A/B Diff. Use New Design or Open File to compare independent .corede.json documents."
                        ).classes("text-xs text-slate-600 mb-2")

                compare_mode_host()
                with ui.column().classes("w-full") as legacy_ab_box:
                    with ui.row().classes("items-center gap-3 mb-2 flex-wrap"):
                        def _on_ab_baseline_change(val: str) -> None:
                            if syncing_controls or val not in state.presets:
                                return
                            b_ch, _, b_f = state.presets[val]
                            state.baseline_chain = b_ch
                            state.baseline_preset_label = str(val)
                            state.baseline_freq_span_hz = (float(np.min(b_f)), float(np.max(b_f)))
                            refresh_hot(rebuild_drawer=False)

                        ab_baseline_select = ui.select(
                            options=list(presets.keys()),
                            value=state.baseline_preset_label,
                            label="Load Baseline A Preset",
                            on_change=lambda e: _on_ab_baseline_change(str(e.value)),
                        ).props("outlined dense").classes("w-80")
                    ab_summary()
                    ab_ladder_plot = ui.plotly(
                        plot_level_ladder(
                            state.chain,
                            state.result,
                            freq_idx=state.freq_idx,
                            max_blocker_dbm=state.max_blocker_dbm,
                            diff_result=state.diff_result,
                            show_baseline_overlay=True,
                            corner_temp_c=state.ladder_corner_c,
                            adc_interface=state.adc_interface,
                        )
                    ).classes("w-full")
                    ab_ladder_plot.on(
                        "plotly_click", _on_ladder_click,
                        js_handler="(event) => { const pt = event.points?.[0]; if (pt) emit(pt.x); }",
                    )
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
                    with ui.element("div").classes("w-full overflow-x-auto"):
                        ab_table_el = ui.table(columns=ab_cols, rows=[], row_key="stage_id").props(
                            "flat bordered dense"
                        ).classes("corede-stage-table w-full mt-2")
                legacy_ab_box.set_visibility(not bool(session.slots or session.imported_results))
                compare_refresh_fn = compare_mode_host.refresh

            with ui.tab_panel(tab_sweep).classes("p-1"):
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

                def _on_sweep_num_edit(attr: str, raw_val: Any, *, is_int: bool = False, default: float = 0.0) -> None:
                    if syncing_controls or raw_val is None:
                        return
                    setattr(state, attr, int(round(float(raw_val))) if is_int else float(raw_val))
                    sweep_status_banner.refresh()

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
                        on_change=lambda e: _on_sweep_num_edit("sweep_min", e.value),
                    ).props("outlined dense").classes("w-24")
                    sweep_min_x_input.on("blur", lambda _, w=sweep_min_x_input: _on_sweep_num_edit("sweep_min", w.value))
                    sweep_max_x_input = ui.number(
                        label="Max",
                        value=state.sweep_max,
                        on_change=lambda e: _on_sweep_num_edit("sweep_max", e.value),
                    ).props("outlined dense").classes("w-24")
                    sweep_max_x_input.on("blur", lambda _, w=sweep_max_x_input: _on_sweep_num_edit("sweep_max", w.value))
                    sweep_steps_x_input = ui.number(
                        label="Points",
                        value=state.sweep_steps,
                        min=2,
                        max=101,
                        step=1,
                        on_change=lambda e: _on_sweep_num_edit("sweep_steps", e.value, is_int=True, default=11),
                    ).props("outlined dense").classes("w-24")
                    sweep_steps_x_input.on(
                        "blur", lambda _, w=sweep_steps_x_input: _on_sweep_num_edit("sweep_steps", w.value, is_int=True, default=11)
                    )

                    def _on_sweep_2d_toggle(enabled: bool) -> None:
                        if syncing_controls:
                            return
                        state.sweep_2d_enabled = enabled
                        if sweep_2d_row is not None:
                            sweep_2d_row.set_visibility(enabled)
                        sweep_status_banner.refresh()

                    sweep_2d_switch = ui.switch(
                        "2D Pareto Mode",
                        value=state.sweep_2d_enabled,
                        on_change=lambda e: _on_sweep_2d_toggle(bool(e.value)),
                    )
                    ui.button("Run Sweep", icon="play_arrow", on_click=_run_sweep).props("unelevated color=primary")

                sweep_2d_row = ui.row().classes("items-end gap-2 mb-2 flex-wrap")
                sweep_2d_row.set_visibility(state.sweep_2d_enabled)
                with sweep_2d_row:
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
                        on_change=lambda e: _on_sweep_num_edit("sweep_min_2", e.value),
                    ).props("outlined dense").classes("w-24")
                    sweep_min_y_input.on("blur", lambda _, w=sweep_min_y_input: _on_sweep_num_edit("sweep_min_2", w.value))
                    sweep_max_y_input = ui.number(
                        label="Y Max",
                        value=state.sweep_max_2,
                        on_change=lambda e: _on_sweep_num_edit("sweep_max_2", e.value),
                    ).props("outlined dense").classes("w-24")
                    sweep_max_y_input.on("blur", lambda _, w=sweep_max_y_input: _on_sweep_num_edit("sweep_max_2", w.value))
                    sweep_steps_y_input = ui.number(
                        label="Y Pts",
                        value=state.sweep_steps_2,
                        min=2,
                        max=31,
                        step=1,
                        on_change=lambda e: _on_sweep_num_edit("sweep_steps_2", e.value, is_int=True, default=7),
                    ).props("outlined dense").classes("w-24")
                    sweep_steps_y_input.on(
                        "blur", lambda _, w=sweep_steps_y_input: _on_sweep_num_edit("sweep_steps_2", w.value, is_int=True, default=7)
                    )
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

                sweep_picker()
                sweep_plot = ui.plotly(
                    plot_empty_state(
                        "1D / 2D Parametric Trade Sweep",
                        "Select sweep axes and bounds above, then click 'Run Sweep' to compute trade curves or Pareto surfaces.",
                    )
                ).classes("w-full")
                sweep_plot.on(
                    "plotly_click", _on_sweep_plot_click,
                    js_handler="""(event) => {
                        const p = event.points?.[0];
                        if (p && p.data?.name !== 'Working design') {
                            emit(p.customdata != null ? Array.from(p.customdata) : [p.x, p.y]);
                        }
                    }""",
                )

            with ui.tab_panel(tab_agc).classes("p-1"):
                agc_plot = ui.plotly(
                    plot_empty_state("AGC Transfer Sweep", "Opening AGC tab evaluates tracking vs. dwell-frozen transfer curves.")
                ).classes("w-full")

            with ui.tab_panel(tab_spurs).classes("p-1"):
                spur_lead_panel()
                spur_plot = ui.plotly(
                    plot_empty_state("Spur Map", "Opening Spurs tab evaluates mixer m×n, harmonic, and ADC spurs.")
                ).classes("w-full")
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

            with ui.tab_panel(tab_lpi).classes("p-1"):
                lpi_lead_panel()
                lpi_plot = ui.plotly(
                    plot_empty_state("Multi-State LPI Audit", "Opening LPI tab audits reverse-path LO and ADC clock emissions.")
                ).classes("w-full")

            with ui.tab_panel(tab_cosite):
                with ui.row().classes("items-end gap-3 mb-2 flex-wrap"):
                    co_site_profile_select = ui.select(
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
                    pll_loop_input = ui.number(
                        label="PLL f_loop (kHz)",
                        value=state.pll_f_loop_khz,
                        min=10.0,
                        max=2000.0,
                        step=25.0,
                    ).props("outlined dense").classes("w-36")
                    pll_loop_input.on(
                        "blur",
                        lambda _, w=pll_loop_input: (
                            setattr(state, "pll_f_loop_khz", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    pll_loop_input.on(
                        "keydown.enter",
                        lambda _, w=pll_loop_input: (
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
                cosite_plot = ui.plotly(
                    plot_empty_state("Co-Site Desense Breakdown", "Opening Co-Site EW tab evaluates blocker survivability and desense.")
                ).classes("w-full mt-2")
                pll_plot = ui.plotly(
                    plot_empty_state("PLL Phase Noise Mask", "Opening Co-Site EW tab evaluates LO phase noise vs. scan trade.")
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
                @ui.refreshable
                def guided_coherence_panel() -> None:
                    sl = session.active_slot
                    if sl is None:
                        return
                    coh_s = sl.doc.coherence
                    scen_s = sl.doc.scenario
                    rec = sl.last_record
                    n_ch = max(1, int(coh_s.n_channels))
                    cur_skew = float(max(coh_s.per_channel_clock_skew_ps)) if coh_s.per_channel_clock_skew_ps else 0.0
                    cur_rf_ns = round(
                        float(max(coh_s.per_channel_rf_delay_s) - min(coh_s.per_channel_rf_delay_s)) * 1e9
                        if coh_s.per_channel_rf_delay_s and len(coh_s.per_channel_rf_delay_s) >= 2
                        else (float(coh_s.per_channel_rf_delay_s[0]) * 1e9 if coh_s.per_channel_rf_delay_s else 0.0),
                        6,
                    )
                    multi_coh = bool(scen_s.coherence_temp_corners_c and len(scen_s.coherence_temp_corners_c) > 1)

                    def _upd_coh(**kw: Any) -> None:
                        session.update_doc(
                            sl.slot_id,
                            lambda doc: doc.model_copy(update={"coherence": doc.coherence.model_copy(update=kw)}),
                        )
                        _on_guided_slot_mutated(sl.slot_id)

                    with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-3 mb-2"):
                        ui.label("Guided Two-Channel Coherence Setup").classes("text-xs font-bold text-slate-800 mb-1")
                        with ui.row().classes("w-full gap-2 flex-wrap items-end"):
                            ui.number(
                                "Antennas",
                                value=coh_s.n_antennas,
                                min=2,
                                max=16,
                                step=1,
                                on_change=lambda e: _upd_coh(n_antennas=int(e.value or 2)) if e.value is not None else None,
                            ).props("outlined dense").classes("w-24")
                            ui.number(
                                "Channels",
                                value=coh_s.n_channels,
                                min=1,
                                max=16,
                                step=1,
                                on_change=lambda e: _upd_coh(
                                    n_channels=int(e.value or 2),
                                    per_channel_clock_skew_ps=[0.0] * (max(1, int(e.value or 2)) - 1) + [cur_skew],
                                    per_channel_rf_delay_s=[0.0] * (max(1, int(e.value or 2)) - 1) + [cur_rf_ns * 1e-9],
                                )
                                if e.value is not None
                                else None,
                            ).props("outlined dense").classes("w-24")
                            ui.number(
                                "ADC Clock Skew (ps)",
                                value=cur_skew,
                                min=0.0,
                                max=500.0,
                                step=1.0,
                                on_change=lambda e: _upd_coh(
                                    per_channel_clock_skew_ps=[0.0] * (n_ch - 1) + [float(e.value)]
                                    if n_ch >= 2
                                    else [float(e.value)]
                                )
                                if e.value is not None
                                else None,
                            ).props("outlined dense").classes("w-36")
                            ui.number(
                                "Skew Tempco (ps/°C)",
                                value=float(coh_s.clock_skew_tempco_ps_per_c),
                                min=-20.0,
                                max=20.0,
                                step=0.1,
                                on_change=lambda e: _upd_coh(clock_skew_tempco_ps_per_c=float(e.value))
                                if e.value is not None
                                else None,
                            ).props("outlined dense").classes("w-36")
                            ui.number(
                                "RF Delay Spread (ns)",
                                value=cur_rf_ns,
                                min=0.0,
                                max=100.0,
                                step=0.25,
                                on_change=lambda e: _upd_coh(
                                    per_channel_rf_delay_s=[0.0] * (n_ch - 1) + [float(e.value) * 1e-9]
                                    if n_ch >= 2
                                    else [float(e.value) * 1e-9]
                                )
                                if e.value is not None
                                else None,
                            ).props("outlined dense").classes("w-36")
                            ui.select(
                                options={"nom": "Nominal Temp Only", "corners": "All Corners (-40/+25/+85 °C)"},
                                value="corners" if multi_coh else "nom",
                                label="Coherence Corners",
                                on_change=lambda e: (
                                    session.update_doc(
                                        sl.slot_id,
                                        lambda doc: doc.model_copy(
                                            update={
                                                "scenario": doc.scenario.model_copy(
                                                    update={
                                                        "coherence_temp_corners_c": (-40.0, 25.0, 85.0)
                                                        if e.value == "corners"
                                                        else None
                                                    }
                                                )
                                            }
                                        ),
                                    ),
                                    _on_guided_slot_mutated(sl.slot_id),
                                ),
                            ).props("outlined dense").classes("w-52")

                        if rec is not None:
                            sk_m = rec.metrics.get("CLOCK_SKEW_PHASE")
                            rf_m = rec.metrics.get("RF_DELAY_PHASE")
                            with ui.row().classes("w-full gap-2 flex-wrap mt-2"):
                                if sk_m is not None:
                                    sk_vals = [v for v in sk_m.values if v is not None]
                                    sk_txt = f"{min(sk_vals):.2f}–{max(sk_vals):.2f} deg" if sk_vals else (sk_m.unavailable_reason or "Unavailable")
                                    with ui.card().classes("px-3 py-1.5 border border-slate-200 min-w-[240px]"):
                                        ui.label(f"ADC Clock-Skew Phase ({sk_m.channel_pair})").classes("text-[11px] font-bold text-blue-900")
                                        ui.label(sk_txt).classes("text-sm font-bold text-slate-900")
                                        ui.label(f"Temps: {sk_m.evaluated_temps_c} °C | Plane: {sk_m.reference_plane}").classes("text-[10px] text-slate-500")
                                if rf_m is not None:
                                    rf_vals = [v for v in rf_m.values if v is not None]
                                    rf_txt = f"{max(rf_vals):.2f} deg" if rf_vals else "Unavailable"
                                    with ui.card().classes("px-3 py-1.5 border border-slate-200 min-w-[240px]"):
                                        ui.label(f"RF Delay Phase ±RTBW/2 ({rf_m.channel_pair})").classes("text-[11px] font-bold text-teal-900")
                                        ui.label(rf_txt).classes("text-sm font-bold text-slate-900")
                                        ui.label(f"RTBW={float(rf_m.metadata.get('rtbw_hz', 0))/1e6:g} MHz | Temps: {rf_m.evaluated_temps_c} °C").classes("text-[10px] text-slate-500")

                guided_coherence_panel()
                coherence_mechanisms_plot = ui.plotly(
                    plot_empty_state("Coherence Phase Mechanisms", "Open Coherence / DF tab to inspect clock skew vs. RF delay.")
                ).classes("w-full mb-2")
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
                    df_signal_input = ui.number(
                        label="P_sig (dBm)",
                        value=state.df_signal_power_dbm,
                        min=-150.0,
                        max=-20.0,
                        step=5.0,
                    ).props("outlined dense").classes("w-28")
                    df_signal_input.on(
                        "blur",
                        lambda _, w=df_signal_input: (
                            setattr(state, "df_signal_power_dbm", float(w.value)) if w.value is not None else None,
                            _update_active_tab_visuals(),
                        ),
                    )
                    df_signal_input.on(
                        "keydown.enter",
                        lambda _, w=df_signal_input: (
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
                coherence_plot = ui.plotly(
                    plot_empty_state("AOA / TDOA Coherence Breakdown", "Opening Coherence / DF tab evaluates array error budgets.")
                ).classes("w-full mt-2")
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
                    reva_evb_switch = ui.switch(
                        "Synthetic Demo EVB Overlay (Comparison Only)",
                        value=state.evb_overlay_enabled,
                        on_change=lambda e: (
                            setattr(state, "evb_overlay_enabled", bool(e.value)),
                            _update_active_tab_visuals(),
                        ),
                    )
                    reva_deembed_switch = ui.switch(
                        "De-embed 2x Thru",
                        value=state.evb_deembed_enabled,
                        on_change=lambda e: (
                            setattr(state, "evb_deembed_enabled", bool(e.value)),
                            _update_active_tab_visuals(),
                        ),
                    )
                with ui.row().classes("items-center gap-2 mb-3 flex-wrap"):
                    reva_metric_select = ui.select(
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
                                session.active_slot.doc.name
                                if session.active_slot is not None
                                else (state.chain.id if hasattr(state.chain, "id") else state.chain.name),
                                "_snapshot.yaml",
                            ),
                        ),
                    ).props("outline dense")
                    ui.button(
                        "Download PDR/CDR HTML Report",
                        icon="picture_as_pdf",
                        on_click=_download_pdr_cdr_report,
                    ).props("unelevated color=deep-purple dense")

                reva_summary_panel()
                tornado_plot = ui.plotly(
                    plot_empty_state("OAT Tornado Risk Register", "Opening Rev A tab computes parameter sensitivity ranking.")
                ).classes("w-full mt-2")
                mc_plot = ui.plotly(
                    plot_empty_state("Monte Carlo Yield Distributions", "Opening Rev A tab computes statistical yield distributions.")
                ).classes("w-full mt-2")

            with ui.tab_panel(tab_svg):
                svg_export_panel()

    ui.timer(0, _restore_local_workspace, once=True)
    ui.timer(0.05, lambda: ui.run_javascript("window.__coredeInitStageThreads?.()"), once=True)


def main(*, host: str = "127.0.0.1", port: int = 8080, show: bool = False) -> None:
    """Launch the NiceGUI RF-as-Code workbench server."""
    ui.run(host=host, port=port, title="corede RF Workbench", show=show, reload=False)


if __name__ == "__main__":
    main(show=True)
