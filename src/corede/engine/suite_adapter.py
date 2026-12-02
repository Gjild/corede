"""Narrow, verified member cascade adapter for SystemSuite evaluation.

Zero NiceGUI imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from corede.engine.cascade import (
    CascadeResult,
    FrequencyPlanError,
    apply_agc_state,
    evaluate_adc_headroom_corners,
    evaluate_adc_interface,
    evaluate_cascade,
    map_single_mixer_freqs,
    split_domain_segments,
    validate_chain_topology,
)
from corede.engine.coherence import evaluate_coherence
from corede.engine.evidence import ArtifactMaterializer
from corede.engine.models import (
    LNA,
    AuditWarning,
    Chain,
    Filter,
    Mixer,
    RFNode,
    SwitchedBank,
    T0_K,
    WarningSeverity,
)
from corede.engine.suite_models import (
    ReceiverDefinition,
    SourceNoiseBasis,
    UnresolvedAssetEntry,
    find_unbound_machine_locators,
)


@dataclass(frozen=True)
class SamplePointEval:
    """Evaluated scalar sample for one (freq_hz, temp_c, metric) with evidence/validity status."""

    freq_hz: float
    temp_c: float
    metric: Literal["MDS", "SFDR3"]
    value: float | None
    status: Literal[
        "admissible",
        "invalid",
        "open_extrapolated",
        "open_missing_iip3",
        "open_omitted_bank_iip3",
        "open_unverified_source",
        "open_synthetic",
        "open_unverified_origin",
        "open_measured_method_unavailable",
        "open_ambiguous_warning",
        "open_missing_input",
        "open_unresolved_asset",
        "open_unsupported_state",
        "open_unavailable",
    ]
    is_estimated: bool = False
    reason: str = ""
    warnings: tuple[str, ...] = ()
    stage_ids: tuple[str, ...] = ()
    member_eval_id: str | None = None


@dataclass(frozen=True)
class MemberEvalBundle:
    """All evaluated exact samples and provenance for one member definition + condition set."""

    definition_id: str
    rf_state_name: str | None
    resolved_inputs: dict[str, Any]
    member_eval_ids: dict[float, str]
    samples: dict[tuple[float, float, Literal["MDS", "SFDR3"]], SamplePointEval]
    cascade_warnings: list[AuditWarning] = field(default_factory=list)
    adc_warnings: list[AuditWarning] = field(default_factory=list)
    coherence_warnings: list[AuditWarning] = field(default_factory=list)
    noise_source_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    diagnostic_samples: dict[tuple[float, float, Literal["NF_IEEE", "G_T", "IMAGE_REJECTION"]], float | None] = field(default_factory=dict)
    frequency_plan_issues: list[dict[str, Any]] = field(default_factory=list)
    effective_chain_digest: str | None = None
    open_reason: str | None = None
    adc_headroom_hard_db: float | None = None
    adc_headroom_stat_db: float | None = None
    adc_headroom_ref_freq_hz: float | None = None
    adc_headroom_limiting_temp_c: float | None = None
    adc_headroom_available: bool = False
    adc_headroom_p_avail_dbm: float | None = None


def collect_exact_member_breakpoints_hz(
    chain: Chain,
    f_min_hz: float,
    f_max_hz: float,
) -> list[float]:
    """Collect exact binary64 Hz breakpoints (filter/bank edges and table knots) without rounding."""
    pts: set[float] = set()
    mixers_before: list[Mixer] = []

    def _map_to_rf(f_local: float) -> float | None:
        f_cur = float(f_local)
        for m in reversed(mixers_before):
            if m.lo_mode == "tuned_if":
                return None
            if m.mixing_mode == "diff":
                f_cur = m.lo_freq_hz + f_cur if m.lo_side == "low" else m.lo_freq_hz - f_cur
            else:
                f_cur = f_cur - m.lo_freq_hz
            if f_cur <= 0.0:
                return None
        return f_cur

    def _add(f_local: float) -> None:
        f_rf = _map_to_rf(f_local)
        if f_rf is not None and f_min_hz <= f_rf <= f_max_hz:
            pts.add(float(f_rf))

    def _visit(st: RFNode) -> None:
        if isinstance(st, Filter):
            if st.f_low_hz is not None:
                _add(st.f_low_hz)
            if st.f_high_hz is not None:
                _add(st.f_high_hz)
        elif isinstance(st, SwitchedBank):
            for f_c in st.crossover_frequencies_hz():
                _add(f_c)
            for br in st.branches:
                for sub in br.stages:
                    _visit(sub)
        if st.nf_vs_freq_hz:
            for f_k, _ in st.nf_vs_freq_hz:
                _add(f_k)
        if st.iip3_vs_freq_hz:
            for f_k, _ in st.iip3_vs_freq_hz:
                _add(f_k)

    for st in chain.stages:
        if st.bypassed:
            continue
        _visit(st)
        if isinstance(st, Mixer):
            mixers_before.append(st)

    return sorted(pts)


def _node_is_nonlinear(node: RFNode) -> bool:
    if node.bypassed:
        return False
    return (
        isinstance(node, (LNA, Mixer))
        or (not node.is_passive)
        or (getattr(node, "iip3_dbm", None) is not None)
        or bool(getattr(node, "iip3_vs_freq_hz", None))
    )


def detect_omitted_bank_nonlinearity(chain: Chain, freqs_rf_hz: np.ndarray) -> np.ndarray:
    """Return True where an active SwitchedBank's selected branch has nonlinear stages omitted by cascade."""
    mask = np.zeros(freqs_rf_hz.shape, dtype=bool)
    mixers_before: list[Mixer] = []

    def _local_freqs() -> np.ndarray:
        f_cur = np.asarray(freqs_rf_hz, dtype=float)
        for m in mixers_before:
            if m.lo_mode == "tuned_if":
                f_cur = np.full_like(f_cur, float(m.if_freq_hz or m.lo_freq_hz))
            elif m.mixing_mode == "diff":
                f_cur = np.abs(f_cur - m.lo_freq_hz) if m.lo_side == "low" else (m.lo_freq_hz - f_cur)
            else:
                f_cur = f_cur + m.lo_freq_hz
        return f_cur

    for st in chain.stages:
        if st.bypassed:
            continue
        if isinstance(st, SwitchedBank):
            f_loc = _local_freqs()
            for idx, f_val in enumerate(f_loc):
                br = st.select_branch_for_freq(float(f_val))
                if any(_node_is_nonlinear(sub) for sub in br.stages):
                    mask[idx] = True
        elif isinstance(st, Mixer):
            mixers_before.append(st)
    return mask


def resolve_chain_embedded_only(
    def_obj: ReceiverDefinition,
    unresolved_assets: Sequence[UnresolvedAssetEntry],
    materializer: ArtifactMaterializer,
) -> Chain:
    """Resolve chain artifacts strictly from embedded bytes; forbid unbound live disk locators."""
    unbound = find_unbound_machine_locators(def_obj, list(unresolved_assets))
    if unbound:
        desc = ", ".join(f"{sid}.{fld}={loc}" for sid, fld, _, loc in unbound)
        raise ValueError(f"Unbound machine-consumed locator(s) on '{def_obj.definition_id}': {desc}.")
    doc = def_obj.design
    return materializer.resolve_chain_artifacts(doc.chain, doc.artifacts, doc.evidence_bindings)


def _resolve_chain_for_state(
    def_obj: ReceiverDefinition,
    unresolved_assets: Sequence[UnresolvedAssetEntry],
    rf_state_name: str | None,
    materializer: ArtifactMaterializer,
    rbw_hz: float,
    rtbw_hz: float,
    snr_min_db: float,
) -> tuple[Chain | None, str | None]:
    doc = def_obj.design
    chain = resolve_chain_embedded_only(def_obj, unresolved_assets, materializer)
    if rf_state_name is not None:
        by_name = {s.name: s for s in doc.agc_states}
        if rf_state_name not in by_name:
            return None, f"Unsupported RF state '{rf_state_name}' on definition '{def_obj.definition_id}'."
        chain = apply_agc_state(chain, by_name[rf_state_name])
    chain = chain.model_copy(
        update={
            "rbw_hz": float(rbw_hz),
            "rtbw_hz": float(rtbw_hz),
            "snr_min_db": float(snr_min_db),
        }
    )
    errs = validate_chain_topology(chain)
    if errs:
        return None, f"Unsupported chain topology on '{def_obj.definition_id}': {' '.join(errs)}"
    return chain, None


def _analyze_definition_origins(
    def_obj: ReceiverDefinition,
    chain: Chain,
) -> tuple[bool, bool, bool]:
    """Return (has_estimated, has_synthetic, has_unverified_legacy_nf_origin) for active stages."""
    doc = def_obj.design
    has_estimated = False
    has_synthetic = False
    has_unverified_legacy_nf = False

    nf_bindings = {b.stage_id: b for b in doc.evidence_bindings if b.param_group == "nf"}

    def _visit(node: RFNode) -> None:
        nonlocal has_estimated, has_synthetic, has_unverified_legacy_nf
        if node.bypassed:
            return
        if isinstance(node, SwitchedBank):
            for br in node.branches:
                for sub in br.stages:
                    _visit(sub)
        if node.data_origin == "synthetic_demo":
            has_synthetic = True
        for grp in ("s_params", "nf", "iip3"):
            prov = node.get_param_provenance(grp)
            if prov.is_synthetic or prov.source == "synthetic_demo":
                has_synthetic = True
            elif prov.source == "estimated":
                has_estimated = True
        for b in doc.evidence_bindings:
            if b.stage_id == node.id:
                if b.is_synthetic or b.evidence_origin == "synthetic":
                    has_synthetic = True
        if isinstance(node, LNA) and node.nf_vs_freq_hz:
            b_nf = nf_bindings.get(node.id)
            if b_nf is None or (b_nf.source == "evb_measured" and b_nf.evidence_origin is None):
                has_unverified_legacy_nf = True
            elif b_nf.evidence_origin == "unknown":
                has_unverified_legacy_nf = True
            elif b_nf.evidence_origin in ("modeled", "engineering_judgment"):
                has_estimated = True

    if chain.antenna is not None and chain.antenna.get_param_provenance("s_params").source == "estimated":
        has_estimated = True
    for st in chain.stages:
        _visit(st)
    return has_estimated, has_synthetic, has_unverified_legacy_nf


def _warning_scope_is_ambiguous(w: AuditWarning, metric: Literal["MDS", "SFDR3"]) -> bool:
    """True if a warning affects metric validity without a narrow per-frequency coordinate."""
    if w.code in ("BENCH_NF_SOURCE_UNKNOWN", "ACTIVE_MISMATCH_NF_UNCERTAINTY"):
        return False  # tracked via noise_source_unverified_stages
    if w.code in ("OOB_SPARAM_EXTRAPOLATED", "OOB_NOISE_PARAM_EXTRAPOLATED", "OOB_TABLE_EXTRAPOLATED"):
        return False  # tracked via extrapolated masks / details
    if w.code in ("OSCILLATION_HAZARD", "MIXER_NF_SPEC_INCONSISTENT"):
        return False  # tracked via oscillation_hazard_mask / NaN values
    if w.severity.value == "critical" and w.freq_hz is None:
        return True
    if w.details and w.details.get("ambiguous_rf_scope"):
        if metric == "MDS" and w.details.get("affects_mds", True):
            return True
        if metric == "SFDR3" and w.details.get("affects_sfdr3", True):
            return True
    return False


def evaluate_member_exact_samples(
    def_obj: ReceiverDefinition,
    *,
    unresolved_assets: Sequence[UnresolvedAssetEntry],
    freqs_hz: Sequence[float],
    temp_corners_c: Sequence[float],
    rbw_hz: float | None,
    rtbw_hz: float | None,
    snr_min_db: float | None,
    linearity_mode: Literal["coherent", "incoherent"] | None,
    source_noise_basis: SourceNoiseBasis,
    rf_state_name: str | None = None,
    materializer: ArtifactMaterializer | None = None,
    measured_only: bool = False,
) -> MemberEvalBundle:
    """Evaluate exact binary64 coordinates & corners for one embedded ReceiverDefinition."""
    def_unresolved = [u for u in unresolved_assets if u.definition_id == def_obj.definition_id]
    if def_unresolved:
        msg = "; ".join(f"{u.stage_id}.{u.field_name}" for u in def_unresolved)
        samples: dict[tuple[float, float, Literal["MDS", "SFDR3"]], SamplePointEval] = {}
        for tc in temp_corners_c:
            for f in freqs_hz:
                for m in ("MDS", "SFDR3"):
                    samples[(float(f), float(tc), m)] = SamplePointEval(  # type: ignore[index]
                        freq_hz=float(f),
                        temp_c=float(tc),
                        metric=m,  # type: ignore[arg-type]
                        value=None,
                        status="open_unresolved_asset",
                        reason=f"Unresolved asset(s) on definition '{def_obj.definition_id}': {msg}",
                    )
        return MemberEvalBundle(
            definition_id=def_obj.definition_id,
            rf_state_name=rf_state_name,
            resolved_inputs={},
            member_eval_ids={},
            samples=samples,
            open_reason=f"Unresolved asset(s): {msg}",
        )

    eff_rbw_for_chain = float(rbw_hz) if rbw_hz is not None else 1e3
    eff_rtbw_for_chain = float(rtbw_hz) if rtbw_hz is not None else 20e6
    eff_snr_for_chain = float(snr_min_db) if snr_min_db is not None else 10.0
    eff_lin_for_chain: Literal["coherent", "incoherent"] = linearity_mode or "coherent"

    mat = materializer or ArtifactMaterializer()
    chain, state_err = _resolve_chain_for_state(
        def_obj,
        unresolved_assets,
        rf_state_name,
        mat,
        eff_rbw_for_chain,
        eff_rtbw_for_chain,
        eff_snr_for_chain,
    )
    if state_err is not None or chain is None:
        samples = {}
        for tc in temp_corners_c:
            for f in freqs_hz:
                for m in ("MDS", "SFDR3"):
                    samples[(float(f), float(tc), m)] = SamplePointEval(  # type: ignore[index]
                        freq_hz=float(f),
                        temp_c=float(tc),
                        metric=m,  # type: ignore[arg-type]
                        value=None,
                        status="open_unsupported_state",
                        reason=state_err or "Unsupported RF state.",
                    )
        return MemberEvalBundle(
            definition_id=def_obj.definition_id,
            rf_state_name=rf_state_name,
            resolved_inputs={},
            member_eval_ids={},
            samples=samples,
            open_reason=state_err,
        )

    # Check source/noise/stimulus basis strictly without silent fallbacks
    missing_basis_reasons: list[str] = []
    gamma_s_ov: complex | None = None
    if source_noise_basis.source_mode == "unset":
        missing_basis_reasons.append("source impedance basis is unset")
    elif source_noise_basis.source_mode == "brief_explicit":
        gamma_s_ov = complex(source_noise_basis.gamma_s_real or 0.0, source_noise_basis.gamma_s_imag or 0.0)
    elif source_noise_basis.source_mode == "nominal_50ohm":
        gamma_s_ov = 0.0 + 0.0j
    elif source_noise_basis.source_mode == "member_antenna" and chain.antenna is None:
        missing_basis_reasons.append("brief requires member_antenna source, but chain has no antenna")

    n_mix = sum(1 for st in chain.stages if isinstance(st, Mixer) and not st.bypassed)
    t_ant_ov: float | None = None
    t_ant_im_ov: float | None = None
    t_ant_leaves_ov: dict[str, float] | None = None
    if source_noise_basis.noise_mode == "unset":
        missing_basis_reasons.append("antenna noise basis is unset")
    elif source_noise_basis.noise_mode == "brief_explicit":
        leaf_map = dict(source_noise_basis.t_ant_leaves_k or {})
        sig_sig = leaf_map.get("sig_sig", source_noise_basis.t_ant_signal_k)
        if sig_sig is None:
            missing_basis_reasons.append("brief_explicit noise_mode missing signal temperature (sig_sig)")
        else:
            t_ant_ov = float(sig_sig)
            t_ant_leaves_ov = {"sig_sig": float(sig_sig)}
        if n_mix >= 1:
            sig_im1 = leaf_map.get("sig_im1", source_noise_basis.t_ant_image_k)
            if sig_im1 is None:
                missing_basis_reasons.append(
                    "brief_explicit noise_mode missing first-mixer image temperature (t_ant_image_k / sig_im1)"
                )
            else:
                t_ant_im_ov = float(sig_im1)
                if t_ant_leaves_ov is not None:
                    t_ant_leaves_ov["sig_im1"] = float(sig_im1)
        if n_mix >= 2:
            im2_sig = leaf_map.get("im2_sig")
            im2_im1 = leaf_map.get("im2_im1")
            if im2_sig is None or im2_im1 is None:
                missing_basis_reasons.append(
                    "brief_explicit noise_mode missing second-mixer image leaf temperature(s) (im2_sig, im2_im1)"
                )
            elif t_ant_leaves_ov is not None:
                t_ant_leaves_ov["im2_sig"] = float(im2_sig)
                t_ant_leaves_ov["im2_im1"] = float(im2_im1)
    elif source_noise_basis.noise_mode == "nominal_290k":
        t_ant_ov = float(T0_K)
        t_ant_im_ov = float(T0_K)
        t_ant_leaves_ov = {
            "sig_sig": float(T0_K),
            "sig_im1": float(T0_K),
            "im2_sig": float(T0_K),
            "im2_im1": float(T0_K),
        }
    elif source_noise_basis.noise_mode == "member_antenna" and chain.antenna is None:
        missing_basis_reasons.append("brief requires member_antenna noise, but chain has no antenna")

    if source_noise_basis.stimulus_mode == "brief_explicit":
        p_avail = float(source_noise_basis.p_avail_s_dbm)  # type: ignore[arg-type]
    elif source_noise_basis.stimulus_mode == "member_blocker_authorized":
        p_avail = float(def_obj.design.scenario.max_blocker_dbm)
    else:
        p_avail = -100.0

    resolved_inputs = {
        "rbw_hz": float(rbw_hz) if rbw_hz is not None else None,
        "rtbw_hz": float(rtbw_hz) if rtbw_hz is not None else None,
        "snr_min_db": float(snr_min_db) if snr_min_db is not None else None,
        "linearity_mode": linearity_mode,
        "rf_state_name": rf_state_name,
        "source_mode": source_noise_basis.source_mode,
        "noise_mode": source_noise_basis.noise_mode,
        "t_ant_leaves_k": t_ant_leaves_ov,
        "stimulus_mode": source_noise_basis.stimulus_mode,
        "p_avail_s_dbm": p_avail,
        "temp_corners_c": [float(t) for t in temp_corners_c],
        "measured_only": measured_only,
    }

    if missing_basis_reasons:
        reason_str = "; ".join(missing_basis_reasons)
        samples = {}
        for tc in temp_corners_c:
            for f in freqs_hz:
                for m in ("MDS", "SFDR3"):
                    samples[(float(f), float(tc), m)] = SamplePointEval(  # type: ignore[index]
                        freq_hz=float(f),
                        temp_c=float(tc),
                        metric=m,  # type: ignore[arg-type]
                        value=None,
                        status="open_missing_input",
                        reason=reason_str,
                    )
        return MemberEvalBundle(
            definition_id=def_obj.definition_id,
            rf_state_name=rf_state_name,
            resolved_inputs=resolved_inputs,
            member_eval_ids={},
            samples=samples,
            open_reason=reason_str,
        )

    if not freqs_hz or not temp_corners_c:
        return MemberEvalBundle(
            definition_id=def_obj.definition_id,
            rf_state_name=rf_state_name,
            resolved_inputs=resolved_inputs,
            member_eval_ids={},
            samples={},
            open_reason="No frequencies or temperature corners requested.",
        )

    freqs_arr = np.asarray([float(f) for f in freqs_hz], dtype=np.float64)
    has_estimated, has_synthetic, has_unverified_legacy_nf = _analyze_definition_origins(def_obj, chain)

    samples = {}
    member_eval_ids: dict[float, str] = {}
    all_warnings: list[AuditWarning] = []
    _, mixers, _ = split_domain_segments(chain)
    while freqs_arr.size:
        local = freqs_arr
        try:
            for previous_index, previous in enumerate(mixers):
                local, _ = map_single_mixer_freqs(
                    local, previous, allow_nonpositive_image=previous_index > 0,
                )
        except FrequencyPlanError as exc:
            for freq in freqs_arr[exc.invalid_mask]:
                warning = AuditWarning(
                    code="INVALID_MIXER_FREQUENCY_PLAN",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=exc.stage_id,
                    freq_hz=float(freq),
                    message=str(exc),
                )
                all_warnings.append(warning)
                for temp in temp_corners_c:
                    for metric in ("MDS", "SFDR3"):
                        samples[(float(freq), float(temp), metric)] = SamplePointEval(
                            freq_hz=float(freq), temp_c=float(temp), metric=metric,
                            value=None, status="invalid", reason=str(exc),
                            warnings=(warning.code,), stage_ids=(exc.stage_id,),
                        )
            freqs_arr = freqs_arr[~exc.invalid_mask]
        else:
            break
    omitted_bank_iip3_mask = detect_omitted_bank_nonlinearity(chain, freqs_arr)
    noise_source_diagnostics: list[dict[str, Any]] = []
    diagnostic_samples: dict[tuple[float, float, Literal["NF_IEEE", "G_T", "IMAGE_REJECTION"]], float | None] = {}
    frequency_plan_issues: list[dict[str, Any]] = []
    image_rej_by_freq: dict[float, float] = {}
    if freqs_arr.size > 0:
        from corede.engine.spurs import analyze_spurs, compute_frequency_plan_summary

        try:
            fp_summary = compute_frequency_plan_summary(
                chain,
                freqs_arr,
                rtbw_hz=float(rtbw_hz) if rtbw_hz is not None else float(chain.rtbw_hz),
            )
            for issue in fp_summary.get("issues", []):
                if isinstance(issue, dict):
                    frequency_plan_issues.append(dict(issue))
        except Exception:
            pass
        if any(isinstance(st, Mixer) and not st.bypassed for st in chain.stages):
            try:
                probe_idx = np.unique(np.linspace(0, freqs_arr.size - 1, min(11, freqs_arr.size), dtype=int))
                probe_freqs = freqs_arr[probe_idx]
                sp_res = analyze_spurs(chain, probe_freqs, p_rf_dbm=p_avail)
                for pf, im_val in zip(probe_freqs, sp_res.image_rejection_db):
                    if math.isfinite(float(im_val)):
                        image_rej_by_freq[float(pf)] = float(im_val)
                finite_im = sp_res.image_rejection_db[np.isfinite(sp_res.image_rejection_db)]
                if finite_im.size > 0:
                    min_im = float(np.min(finite_im))
                    if min_im < 40.0:
                        min_idx = int(np.nanargmin(sp_res.image_rejection_db))
                        f_worst_hz = float(probe_freqs[min_idx])
                        frequency_plan_issues.append(
                            {
                                "severity": "warning",
                                "code": "LOW_IMAGE_REJECTION",
                                "stage_id": next(
                                    (st.id for st in chain.stages if isinstance(st, Mixer) and not st.bypassed),
                                    None,
                                ),
                                "freq_hz": f_worst_hz,
                                "message": (
                                    f"Low image rejection ({min_im:.1f} dB at {f_worst_hz / 1e6:.1f} MHz); "
                                    "image falls inside preselector passband or exceeds mixer IRM."
                                ),
                            }
                        )
            except Exception:
                pass
    active_stages = [stage for stage in chain.stages if not stage.bypassed]
    preceding_stage = {stage.id: prev.name or prev.id for prev, stage in zip(active_stages, active_stages[1:])}
    stage_labels = {stage.id: stage.name or stage.id for stage in active_stages}

    for tc in temp_corners_c:
        if not freqs_arr.size:
            break
        tc_f = float(tc)
        res: CascadeResult = evaluate_cascade(
            chain,
            freqs_arr,
            p_avail_s_dbm=p_avail,
            t_ant_k=t_ant_ov,
            t_ant_im_k=t_ant_im_ov,
            t_ant_leaves_k=t_ant_leaves_ov,
            gamma_s=gamma_s_ov,
            linearity_mode=eff_lin_for_chain,
            temp_c=tc_f,
        )
        if not np.array_equal(res.freqs_rf_hz, freqs_arr):
            raise RuntimeError(
                f"Member cascade solver altered requested binary64 frequencies on '{def_obj.definition_id}'."
            )
        eid = res.eval_identity.full_fingerprint if res.eval_identity is not None else ""
        member_eval_ids[tc_f] = eid
        all_warnings.extend(res.warnings)
        for warning in res.warnings:
            comparison = warning.details.get("nf_source_comparison")
            if comparison is None:
                continue
            sample_index = comparison["sample_index"]
            diagnostic = {
                **{key: value for key, value in comparison.items() if key != "sample_index"},
                "stage_id": warning.stage_id,
                "stage_label": stage_labels.get(warning.stage_id, warning.stage_id),
                "preceding_stage": preceding_stage.get(warning.stage_id),
                "freq_hz": float(freqs_arr[sample_index]),
                "temp_c": tc_f,
            }
            if diagnostic not in noise_source_diagnostics:
                noise_source_diagnostics.append(diagnostic)

        gain_extrap = (
            np.asarray(res.gain_extrapolated_mask, dtype=bool)
            if res.gain_extrapolated_mask is not None
            else np.zeros(freqs_arr.shape, dtype=bool)
        )
        noise_extrap = (
            np.asarray(res.noise_extrapolated_mask, dtype=bool)
            if res.noise_extrapolated_mask is not None
            else np.zeros(freqs_arr.shape, dtype=bool)
        )
        iip3_extrap_mask = np.zeros(freqs_arr.shape, dtype=bool)
        for stage, local_freqs in zip(chain.stages, res.stage_freqs_hz, strict=True):
            if stage.id in res.iip3_extrapolated_stages:
                lo_e, hi_e = res.iip3_extrapolated_stages[stage.id]
                iip3_extrap_mask |= (local_freqs < lo_e) | (local_freqs > hi_e)

        ambig_mds = [w.message for w in res.warnings if _warning_scope_is_ambiguous(w, "MDS")]
        ambig_sfdr = [w.message for w in res.warnings if _warning_scope_is_ambiguous(w, "SFDR3")]

        for i, f_val in enumerate(freqs_arr):
            f_f = float(f_val)
            osc_bad = bool(res.oscillation_hazard_mask[i])
            raw_nf = float(res.nf_ieee_db[i]) if i < res.nf_ieee_db.size else float("nan")
            raw_gt = float(res.g_t_tot_db[i]) if i < res.g_t_tot_db.size else float("nan")
            diagnostic_samples[(f_f, tc_f, "NF_IEEE")] = raw_nf if (not osc_bad and math.isfinite(raw_nf)) else None
            diagnostic_samples[(f_f, tc_f, "G_T")] = raw_gt if (not osc_bad and math.isfinite(raw_gt)) else None
            if f_f in image_rej_by_freq:
                diagnostic_samples[(f_f, tc_f, "IMAGE_REJECTION")] = image_rej_by_freq[f_f]
            for metric, arr in (("MDS", res.mds_rbw_dbm), ("SFDR3", res.sfdr3_thermal_db)):
                raw_val = float(arr[i])
                val_finite = math.isfinite(raw_val)
                val_out: float | None = raw_val if val_finite else None

                # Determine status with strict validity & evidence gating
                missing_mds = [
                    x
                    for x, val in (("rbw_hz", rbw_hz), ("ref_snr_db", snr_min_db))
                    if val is None
                ]
                missing_sfdr = [
                    x
                    for x, val in (("rbw_hz", rbw_hz), ("linearity_mode", linearity_mode))
                    if val is None
                ]
                if metric == "MDS" and missing_mds:
                    status = "open_missing_input"
                    reason = f"Missing brief acquisition input(s) for MDS: {', '.join(missing_mds)}."
                    val_out = None
                elif metric == "SFDR3" and missing_sfdr:
                    status = "open_missing_input"
                    reason = f"Missing brief acquisition input(s) for SFDR3: {', '.join(missing_sfdr)}."
                    val_out = None
                elif osc_bad:
                    status = "invalid"
                    reason = "Oscillation hazard at evaluated termination."
                elif metric == "SFDR3" and res.iip3_missing_stages:
                    status = "open_missing_iip3"
                    reason = f"Missing IIP3 contributor(s): {', '.join(res.iip3_missing_stages)}."
                elif metric == "SFDR3" and omitted_bank_iip3_mask[i]:
                    status = "open_omitted_bank_iip3"
                    reason = "Selected SwitchedBank branch contains nonlinear stage(s) omitted from top-level linearity."
                elif not val_finite and any(w.code == "ACTIVE_BANK_NOISE_UNAVAILABLE" for w in res.warnings):
                    status = "open_unavailable"
                    reason = "Noise evidence is unavailable for the active switched-bank topology."
                elif not val_finite:
                    status = "invalid"
                    reason = "Non-finite physical result."
                elif metric == "MDS" and ambig_mds:
                    status = "open_ambiguous_warning"
                    reason = "; ".join(ambig_mds)
                elif metric == "SFDR3" and ambig_sfdr:
                    status = "open_ambiguous_warning"
                    reason = "; ".join(ambig_sfdr)
                elif metric == "MDS" and (gain_extrap[i] or noise_extrap[i]):
                    status = "open_extrapolated"
                    reason = "Out-of-band extrapolated S-parameters or noise evidence."
                elif metric == "SFDR3" and (gain_extrap[i] or noise_extrap[i] or iip3_extrap_mask[i]):
                    status = "open_extrapolated"
                    reason = "Out-of-band extrapolated S-parameters, noise, or IIP3 evidence."
                elif res.noise_source_unverified_stages:
                    status = "open_unverified_source"
                    reason = f"Unverified noise source condition on stage(s): {', '.join(res.noise_source_unverified_stages)}."
                elif has_synthetic:
                    status = "open_synthetic"
                    reason = "Synthetic data origin cannot close actual hardware obligation."
                elif has_unverified_legacy_nf:
                    status = "open_unverified_origin"
                    reason = "Bench NF evidence has unverified/unknown origin."
                elif measured_only:
                    status = "open_measured_method_unavailable"
                    reason = (
                        "Sampled adapter supplies modeled results; measured-only MDS/SFDR3 "
                        "requires a measured verification method."
                    )
                else:
                    status = "admissible"
                    reason = "Estimated model basis" if has_estimated else "Supported model basis"

                samples[(f_f, tc_f, metric)] = SamplePointEval(  # type: ignore[index]
                    freq_hz=f_f,
                    temp_c=tc_f,
                    metric=metric,  # type: ignore[arg-type]
                    value=val_out,
                    status=status,  # type: ignore[arg-type]
                    is_estimated=has_estimated,
                    reason=reason,
                    warnings=tuple(w.code for w in res.warnings),
                    stage_ids=tuple(res.noise_source_unverified_stages) if status == "open_unverified_source" else (),
                    member_eval_id=eid,
                )

    adc_warnings: list[AuditWarning] = []
    coherence_warnings: list[AuditWarning] = []
    adc_hr_hard_db: float | None = None
    adc_hr_stat_db: float | None = None
    adc_hr_ref_hz: float | None = None
    adc_hr_lim_temp_c: float | None = None
    adc_hr_avail = False
    adc_hr_p_avail: float | None = None
    if freqs_arr.size > 0:
        aux_chain = chain
        if aux_chain.antenna is not None and (
            source_noise_basis.source_mode == "nominal_50ohm"
            or source_noise_basis.noise_mode == "nominal_290k"
        ):
            ant_upd: dict[str, Any] = {}
            if source_noise_basis.source_mode == "nominal_50ohm":
                ant_upd["vswr"] = 1.0
                ant_upd["s1p_path"] = None
                ant_upd["s1p_inline"] = None
            if source_noise_basis.noise_mode == "nominal_290k":
                ant_upd["t_ant_mode"] = "ieee_290k"
            aux_chain = aux_chain.model_copy(
                update={"antenna": aux_chain.antenna.model_copy(update=ant_upd)}
            )
        if aux_chain.adc is not None:
            try:
                headroom_ref_f = float(freqs_arr[freqs_arr.size // 2])
                best_gt: float | None = None
                for f_val in freqs_arr:
                    f_f = float(f_val)
                    for tc in temp_corners_c:
                        gt_v = diagnostic_samples.get((f_f, float(tc), "G_T"))
                        if gt_v is not None and math.isfinite(gt_v) and (best_gt is None or gt_v > best_gt):
                            best_gt = gt_v
                            headroom_ref_f = f_f
                cw_blockers = [(headroom_ref_f, float(p_avail))]
                if len(temp_corners_c) > 1:
                    _, adc_res, lim_tc = evaluate_adc_headroom_corners(
                        aux_chain,
                        freqs_arr,
                        temp_corners_c=tuple(float(t) for t in temp_corners_c),
                        cw_blockers=cw_blockers,
                    )
                else:
                    lim_tc = float(temp_corners_c[0])
                    adc_res = evaluate_adc_interface(
                        aux_chain,
                        freqs_arr,
                        cw_blockers=cw_blockers,
                        temp_c=lim_tc,
                    )
                adc_hr_ref_hz = headroom_ref_f
                adc_hr_lim_temp_c = float(lim_tc)
                adc_hr_p_avail = float(p_avail)
                adc_hr_avail = bool(adc_res.headroom_available and math.isfinite(adc_res.clipping_margin_hard_db))
                if adc_hr_avail:
                    adc_hr_hard_db = float(adc_res.clipping_margin_hard_db)
                    if math.isfinite(adc_res.clipping_margin_stat_db):
                        adc_hr_stat_db = float(adc_res.clipping_margin_stat_db)
                for aw in adc_res.warnings:
                    if aw.severity in (WarningSeverity.WARNING, WarningSeverity.CRITICAL):
                        adc_warnings.append(aw)
            except Exception:
                pass
        if def_obj.design.coherence is not None:
            try:
                coh_setup = def_obj.design.coherence
                arr_obj = coh_setup.to_channel_array(aux_chain, array_id=f"{def_obj.design.design_id}_array")
                for tc in temp_corners_c:
                    coh_res = evaluate_coherence(
                        arr_obj,
                        freqs_arr,
                        signal_power_dbm=coh_setup.signal_power_dbm,
                        field_strength_uv_m=coh_setup.field_strength_uv_m,
                        blocker_power_dbm=coh_setup.blocker_power_dbm,
                        temp_c=float(tc),
                    )
                    for cw_c in coh_res.warnings:
                        if cw_c.severity in (WarningSeverity.WARNING, WarningSeverity.CRITICAL):
                            coherence_warnings.append(cw_c)
            except Exception:
                pass

    return MemberEvalBundle(
        definition_id=def_obj.definition_id,
        rf_state_name=rf_state_name,
        resolved_inputs=resolved_inputs,
        member_eval_ids=member_eval_ids,
        samples=samples,
        cascade_warnings=all_warnings,
        adc_warnings=adc_warnings,
        coherence_warnings=coherence_warnings,
        noise_source_diagnostics=noise_source_diagnostics,
        diagnostic_samples=diagnostic_samples,
        frequency_plan_issues=frequency_plan_issues,
        adc_headroom_hard_db=adc_hr_hard_db,
        adc_headroom_stat_db=adc_hr_stat_db,
        adc_headroom_ref_freq_hz=adc_hr_ref_hz,
        adc_headroom_limiting_temp_c=adc_hr_lim_temp_c,
        adc_headroom_available=adc_hr_avail,
        adc_headroom_p_avail_dbm=adc_hr_p_avail,
    )
