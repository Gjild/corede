"""ID-aligned A/B architecture diffing, 1D parametric sweeps, and override export.

Implements docs/SPEC.md §§7.3 and 9:
- Strict ``node.id`` alignment across structural mutations (insert, replace,
  bypass, remove, reorder) with Longest Increasing Subsequence (LIS) reorder
  detection and live inline metric deltas.
- 1D ``sweep()`` over arbitrary parameter paths using native Pydantic
  ``.model_copy(update=...)`` and ``replace_stage()``, inheriting the strict
  ``.s2p`` ``gain_delta_db`` override contract.
- Python ``.model_copy`` snippet generation and JSON sidecar export for zero-loss
  interactive NiceGUI tuning sessions.
"""

from __future__ import annotations

from enum import Enum
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.budget import SystemBudget
from corede.engine.cascade import (
    CascadeResult,
    _combine_worst_case_cascade,
    dbm_to_w,
    evaluate_adc_headroom_corners,
    evaluate_adc_interface,
    evaluate_cascade,
    w_to_dbm,
)
from corede.engine.identity import (
    EvaluationIdentity,
    build_chain_digest,
    build_evaluation_identity,
    canonical_digest,
    collect_chain_file_stamps,
)
from corede.engine.models import AuditWarning, Chain, ConservatismConfig, RequirementSpec, RFNode, replace_stage


# ---------------------------------------------------------------------------
# Diff & Sweep Schemas
# ---------------------------------------------------------------------------
class MetricDelta(BaseModel):
    """Single scalar metric comparison between Baseline A and Candidate B."""

    name: str
    unit: str
    value_a: float
    value_b: float
    delta: float
    improved: bool | None = None
    inline_text: str


class StageDiff(BaseModel):
    """ID-aligned per-stage comparison between Chain A and Chain B."""

    stage_id: str
    name: str
    kind: str
    status: Literal[
        "unchanged",
        "modified",
        "added",
        "removed",
        "bypassed",
        "unbypassed",
        "reordered",
    ]
    flags: list[str] = Field(default_factory=list)
    index_a: int | None = None
    index_b: int | None = None
    changed_params: dict[str, tuple[Any, Any]] = Field(default_factory=dict)
    g_a_db_a: float | None = None
    g_a_db_b: float | None = None
    g_a_db_delta: float | None = None
    cum_gt_db_a: float | None = None
    cum_gt_db_b: float | None = None
    cum_gt_db_delta: float | None = None
    cum_nf_db_a: float | None = None
    cum_nf_db_b: float | None = None
    cum_nf_db_delta: float | None = None
    cum_iip3_dbm_a: float | None = None
    cum_iip3_dbm_b: float | None = None
    cum_iip3_dbm_delta: float | None = None
    p_in_blocker_dbm_a: float | None = None
    p_in_blocker_dbm_b: float | None = None
    p_in_blocker_dbm_delta: float | None = None
    p1db_margin_db_a: float | None = None
    p1db_margin_db_b: float | None = None
    p1db_margin_db_delta: float | None = None
    nf_contrib_pct_a: float | None = None
    nf_contrib_pct_b: float | None = None
    nf_contrib_pct_delta: float | None = None
    t_sys_contrib_pct_a: float | None = None
    t_sys_contrib_pct_b: float | None = None
    t_sys_contrib_pct_delta: float | None = None
    iip3_contrib_pct_a: float | None = None
    iip3_contrib_pct_b: float | None = None
    iip3_contrib_pct_delta: float | None = None
    dc_power_w_a: float | None = None
    dc_power_w_b: float | None = None
    dc_power_w_delta: float | None = None


def _baseline_coverage(freqs_hz: np.ndarray, span_hz: tuple[float, float] | None) -> np.ndarray:
    if span_hz is None:
        return np.ones(np.shape(freqs_hz), dtype=bool)
    lo, hi = span_hz
    return (freqs_hz >= lo * (1.0 - 1e-6)) & (freqs_hz <= hi * (1.0 + 1e-6))


class ChainDiffResult(BaseModel):
    """Complete ID-aligned A/B architecture comparison result."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chain_a: Chain
    chain_b: Chain
    freqs_hz: np.ndarray
    ref_freq_idx: int
    max_blocker_dbm: float
    result_a: CascadeResult
    result_b: CascadeResult
    stage_diffs: list[StageDiff]
    summary_deltas: dict[str, MetricDelta]
    added_ids: list[str]
    removed_ids: list[str]
    bypassed_ids: list[str]
    unbypassed_ids: list[str]
    reordered_ids: list[str]
    modified_ids: list[str]
    baseline_supported_span_hz: tuple[float, float] | None = None
    common_freq_span_hz: tuple[float, float] | None = None
    ref_freq_baseline_in_scope: bool = True
    baseline_extrapolated_at_ref: bool = False

    def baseline_coverage(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Mask comparison frequencies outside the baseline's declared span."""
        return _baseline_coverage(freqs_hz, self.baseline_supported_span_hz)

    def can_compare_rf_at(self, freq_hz: float) -> bool:
        return bool(self.baseline_coverage(np.asarray(freq_hz)))


class Sweep1DResult(BaseModel):
    """Vectorized 1D parametric trade sweep result."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    param_path: str
    values: np.ndarray
    freqs_hz: np.ndarray
    results: list[CascadeResult]
    g_t_tot_db: np.ndarray
    g_a_tot_db: np.ndarray
    nf_ieee_db: np.ndarray
    t_sys_k: np.ndarray
    mds_rbw_dbm: np.ndarray
    iip3_dbm: np.ndarray
    iip2_dbm: np.ndarray
    sfdr3_thermal_db: np.ndarray
    sfdr2_thermal_db: np.ndarray
    min_p1db_margin_db: np.ndarray
    dc_power_w: np.ndarray
    feasible_mask: np.ndarray | None = None
    adc_headroom_db: np.ndarray | None = None
    constraint_margins_db: dict[str, np.ndarray] = Field(default_factory=dict)
    closest_infeasible_idx: int | None = None
    min_constraint_violation_summary: str | None = None
    evaluated_temp_corners_c: tuple[float, ...] = ()


class Sweep2DResult(BaseModel):
    """Vectorized 2D Pareto parametric trade-sweep result."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    param_path_x: str
    param_path_y: str
    values_x: np.ndarray
    values_y: np.ndarray
    freqs_hz: np.ndarray
    g_t_tot_db: np.ndarray
    g_a_tot_db: np.ndarray
    nf_ieee_db: np.ndarray
    t_sys_k: np.ndarray
    mds_rbw_dbm: np.ndarray
    iip3_dbm: np.ndarray
    iip2_dbm: np.ndarray
    sfdr3_thermal_db: np.ndarray
    sfdr2_thermal_db: np.ndarray
    min_p1db_margin_db: np.ndarray
    dc_power_w: np.ndarray
    feasible_mask: np.ndarray | None = None
    adc_headroom_db: np.ndarray | None = None
    constraint_margins_db: dict[str, np.ndarray] = Field(default_factory=dict)
    closest_infeasible_idx: int | None = None
    min_constraint_violation_summary: str | None = None
    pareto_mask: np.ndarray


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _chain_dc_power_w(chain: Chain, *, include_regulator_loss: bool = False) -> float:
    """Return rail-aware total chain DC power via Chain.total_dc_power_w()."""
    return chain.total_dc_power_w(include_regulator_loss=include_regulator_loss)


def _chain_cost_usd(chain: Chain) -> float:
    total = 0.0
    for st in chain.stages:
        if st.cost_usd is not None:
            total += float(st.cost_usd)
    if chain.antenna and chain.antenna.cost_usd is not None:
        total += float(chain.antenna.cost_usd)
    if chain.adc and chain.adc.cost_usd is not None:
        total += float(chain.adc.cost_usd)
    return total


def _make_metric_delta(
    name: str,
    unit: str,
    val_a: float,
    val_b: float,
    *,
    higher_is_better: bool | None,
) -> MetricDelta:
    delta = val_b - val_a
    if higher_is_better is None or not (np.isfinite(val_a) and np.isfinite(val_b)) or abs(delta) < 1e-12:
        improved = None
    elif higher_is_better:
        improved = bool(delta > 0.0)
    else:
        improved = bool(delta < 0.0)
    unit_suffix = f" {unit}" if unit else ""
    inline_text = f"{name}: {val_a:.2f} -> {val_b:.2f}{unit_suffix} ({delta:+.2f})"
    return MetricDelta(
        name=name,
        unit=unit,
        value_a=float(val_a),
        value_b=float(val_b),
        delta=float(delta),
        improved=improved,
        inline_text=inline_text,
    )


def _lis_indices(seq: list[int]) -> set[int]:
    """Return the set of values belonging to a Longest Increasing Subsequence."""
    if not seq:
        return set()
    n = len(seq)
    dp = [1] * n
    parent = [-1] * n
    for i in range(n):
        for j in range(i):
            if seq[j] < seq[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
                parent[i] = j
    end_idx = max(range(n), key=lambda k: dp[k])
    keep: set[int] = set()
    while end_idx != -1:
        keep.add(seq[end_idx])
        end_idx = parent[end_idx]
    return keep


def _node_changed_params(node_a: RFNode, node_b: RFNode) -> dict[str, tuple[Any, Any]]:
    """Diff scalar/serializable parameters between two nodes sharing an ID."""
    if type(node_a) is not type(node_b):
        return {"kind": (type(node_a).__name__, type(node_b).__name__)}
    diffs: dict[str, tuple[Any, Any]] = {}
    for field_name in type(node_a).model_fields:
        if field_name in ("s_params",):
            continue
        va = getattr(node_a, field_name)
        vb = getattr(node_b, field_name)
        if isinstance(va, (BaseModel, list, tuple, dict)) or isinstance(vb, (BaseModel, list, tuple, dict)):
            changed = canonical_digest(va) != canonical_digest(vb)
        else:
            changed = va != vb
        if changed:
            if isinstance(va, Path):
                va = str(va)
            if isinstance(vb, Path):
                vb = str(vb)
            if isinstance(va, complex):
                va = str(va)
            if isinstance(vb, complex):
                vb = str(vb)
            diffs[field_name] = (va, vb)
    return diffs


def _extract_stage_metrics(
    chain: Chain,
    res: CascadeResult,
    idx: int,
    f_idx: int,
    max_blocker_dbm: float,
) -> dict[str, float | None]:
    """Extract scalar stage-level metrics at ``f_idx`` for diffing/tables."""
    st = chain.stages[idx]
    n_stages = len(chain.stages)
    g_a_db = float(10.0 * np.log10(max(res.g_a_stage[idx, f_idx], 1e-30))) if np.isfinite(res.g_a_stage[idx, f_idx]) else None
    g_t_after = (
        res.g_t_cum_to_stage[idx + 1, f_idx]
        if idx + 1 < n_stages
        else res.g_t_tot[f_idx]
    )
    cum_gt_db = float(10.0 * np.log10(max(g_t_after, 1e-30))) if np.isfinite(g_t_after) else None
    cum_nf_db = float(res.cum_nf_db[idx, f_idx]) if np.isfinite(res.cum_nf_db[idx, f_idx]) else None
    cum_iip3_dbm = float(res.cum_iip3_dbm[idx, f_idx]) if np.isfinite(res.cum_iip3_dbm[idx, f_idx]) else None

    g_t_in_db = float(10.0 * np.log10(max(res.g_t_cum_to_stage[idx, f_idx], 1e-30)))
    if res.stage_p_in_blocker_dbm is not None and np.isfinite(res.stage_p_in_blocker_dbm[idx, f_idx]):
        p_in_blocker_dbm = float(res.stage_p_in_blocker_dbm[idx, f_idx])
    else:
        p_in_blocker_dbm = max_blocker_dbm + g_t_in_db

    p1db_margin_db: float | None = None
    if res.stage_p1db_margin_db is not None:
        raw_mgn = float(res.stage_p1db_margin_db[idx, f_idx])
        p1db_margin_db = raw_mgn if math.isfinite(raw_mgn) else None
    else:
        p1db_50 = getattr(st, "p1db_dbm", None)
        if p1db_50 is not None and not st.bypassed:
            mismatch_50 = max(1.0 - abs(res.s11_stage[idx, f_idx]) ** 2, 1e-30)
            p1db_del_dbm = float(w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50))
            p1db_margin_db = p1db_del_dbm - p_in_blocker_dbm

    nf_pct = float(res.nf_contrib_pct[idx, f_idx]) if np.isfinite(res.nf_contrib_pct[idx, f_idx]) else None
    tsys_pct = float(res.t_sys_contrib_pct[idx, f_idx]) if np.isfinite(res.t_sys_contrib_pct[idx, f_idx]) else None
    iip3_pct = float(res.iip3_contrib_pct[idx, f_idx]) if np.isfinite(res.iip3_contrib_pct[idx, f_idx]) else None
    dc_w = 0.0 if st.bypassed else float(st.effective_dc_power_w())

    return {
        "g_a_db": g_a_db,
        "cum_gt_db": cum_gt_db,
        "cum_nf_db": cum_nf_db,
        "cum_iip3_dbm": cum_iip3_dbm,
        "p_in_blocker_dbm": p_in_blocker_dbm,
        "p1db_margin_db": p1db_margin_db,
        "nf_contrib_pct": nf_pct,
        "t_sys_contrib_pct": tsys_pct,
        "iip3_contrib_pct": iip3_pct,
        "dc_power_w": dc_w,
    }


def _opt_delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(b - a)


# ---------------------------------------------------------------------------
# ID-Aligned A/B Architecture Diffing
# ---------------------------------------------------------------------------
def diff_chains(
    chain_a: Chain,
    chain_b: Chain,
    freqs_hz: np.ndarray,
    *,
    ref_freq_idx: int = 0,
    max_blocker_dbm: float = -30.0,
    linearity_mode: Literal["coherent", "incoherent"] = "coherent",
    temp_c: float | None = None,
    t_ant_k: float | np.ndarray | None = None,
    gamma_s: complex | np.ndarray | None = None,
    gamma_l: complex | np.ndarray = 0.0,
    pulse_width_s: float | None = None,
    pd: float = 0.9,
    pfa: float = 1e-6,
    n_pulses: int = 1,
    conservatism: ConservatismConfig | None = None,
    baseline_supported_span_hz: tuple[float, float] | None = None,
) -> ChainDiffResult:
    """Compare two RF receiver chains strictly by unique ``node.id`` (docs/SPEC.md §9.1).

    Correctly tracks stages across ``insert_stage``, ``replace_stage``,
    ``bypass_stage``, removal, and structural reordering (e.g. moving an LNA
    from shelter to mast-head before coax) without index misalignment.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    if not (0 <= ref_freq_idx < freqs.size):
        raise IndexError(f"ref_freq_idx={ref_freq_idx} out of range for {freqs.size} frequencies.")

    res_a = evaluate_cascade(
        chain_a,
        freqs,
        p_avail_s_dbm=max_blocker_dbm,
        t_ant_k=t_ant_k,
        gamma_s=gamma_s,
        gamma_l=gamma_l,
        linearity_mode=linearity_mode,
        temp_c=temp_c,
        pulse_width_s=pulse_width_s,
        pd=pd,
        pfa=pfa,
        n_pulses=n_pulses,
        conservatism=conservatism,
    )
    res_b = evaluate_cascade(
        chain_b,
        freqs,
        p_avail_s_dbm=max_blocker_dbm,
        t_ant_k=t_ant_k,
        gamma_s=gamma_s,
        gamma_l=gamma_l,
        linearity_mode=linearity_mode,
        temp_c=temp_c,
        pulse_width_s=pulse_width_s,
        pd=pd,
        pfa=pfa,
        n_pulses=n_pulses,
        conservatism=conservatism,
    )
    return _assemble_chain_diff(
        chain_a,
        chain_b,
        freqs,
        res_a,
        res_b,
        ref_freq_idx=ref_freq_idx,
        max_blocker_dbm=max_blocker_dbm,
        baseline_supported_span_hz=baseline_supported_span_hz,
    )


def reslice_chain_diff(diff: ChainDiffResult, ref_freq_idx: int) -> ChainDiffResult:
    """Re-slice an existing ChainDiffResult at a new frequency index with zero cascade calls."""
    if not (0 <= ref_freq_idx < diff.freqs_hz.size):
        raise IndexError(f"ref_freq_idx={ref_freq_idx} out of range for {diff.freqs_hz.size} frequencies.")
    return _assemble_chain_diff(
        diff.chain_a,
        diff.chain_b,
        diff.freqs_hz,
        diff.result_a,
        diff.result_b,
        ref_freq_idx=ref_freq_idx,
        max_blocker_dbm=diff.max_blocker_dbm,
        baseline_supported_span_hz=diff.baseline_supported_span_hz,
    )


def _assemble_chain_diff(
    chain_a: Chain,
    chain_b: Chain,
    freqs: np.ndarray,
    res_a: CascadeResult,
    res_b: CascadeResult,
    *,
    ref_freq_idx: int,
    max_blocker_dbm: float,
    baseline_supported_span_hz: tuple[float, float] | None = None,
) -> ChainDiffResult:

    map_a = {st.id: (i, st) for i, st in enumerate(chain_a.stages)}
    map_b = {st.id: (i, st) for i, st in enumerate(chain_b.stages)}

    shared_a_indices = [map_a[st.id][0] for st in chain_b.stages if st.id in map_a]
    lis_a_indices = _lis_indices(shared_a_indices)

    # Build merged order: interleave removed Chain-A stages cleanly at their relative anchor
    ordered_ids: list[str] = []
    emitted: set[str] = set()
    b_ids = [st.id for st in chain_b.stages]
    b_pos_by_id = {sid: idx for idx, sid in enumerate(b_ids)}

    # Anchor each removed A-stage before the next surviving A-stage that appears in B
    removed_before_b_idx: dict[int, list[str]] = {}
    trailing_removed: list[str] = []
    for i, st in enumerate(chain_a.stages):
        if st.id in map_b:
            continue
        next_b_idx: int | None = None
        for j in range(i + 1, len(chain_a.stages)):
            if chain_a.stages[j].id in b_pos_by_id:
                next_b_idx = b_pos_by_id[chain_a.stages[j].id]
                break
        if next_b_idx is not None:
            removed_before_b_idx.setdefault(next_b_idx, []).append(st.id)
        else:
            trailing_removed.append(st.id)

    for b_idx, st in enumerate(chain_b.stages):
        for rem_id in removed_before_b_idx.get(b_idx, []):
            if rem_id not in emitted:
                ordered_ids.append(rem_id)
                emitted.add(rem_id)
        if st.id not in emitted:
            ordered_ids.append(st.id)
            emitted.add(st.id)
    for rem_id in trailing_removed:
        if rem_id not in emitted:
            ordered_ids.append(rem_id)
            emitted.add(rem_id)

    stage_diffs: list[StageDiff] = []
    added_ids: list[str] = []
    removed_ids: list[str] = []
    bypassed_ids: list[str] = []
    unbypassed_ids: list[str] = []
    reordered_ids: list[str] = []
    modified_ids: list[str] = []

    for sid in ordered_ids:
        in_a = sid in map_a
        in_b = sid in map_b
        if in_a and not in_b:
            idx_a, node_a = map_a[sid]
            ma = _extract_stage_metrics(chain_a, res_a, idx_a, ref_freq_idx, max_blocker_dbm)
            removed_ids.append(sid)
            stage_diffs.append(
                StageDiff(
                    stage_id=sid,
                    name=node_a.name or sid,
                    kind=node_a.kind,
                    status="removed",
                    flags=["removed"],
                    index_a=idx_a,
                    index_b=None,
                    g_a_db_a=ma["g_a_db"],
                    cum_gt_db_a=ma["cum_gt_db"],
                    cum_nf_db_a=ma["cum_nf_db"],
                    cum_iip3_dbm_a=ma["cum_iip3_dbm"],
                    p_in_blocker_dbm_a=ma["p_in_blocker_dbm"],
                    p1db_margin_db_a=ma["p1db_margin_db"],
                    nf_contrib_pct_a=ma["nf_contrib_pct"],
                    t_sys_contrib_pct_a=ma["t_sys_contrib_pct"],
                    iip3_contrib_pct_a=ma["iip3_contrib_pct"],
                    dc_power_w_a=ma["dc_power_w"],
                )
            )
            continue

        if in_b and not in_a:
            idx_b, node_b = map_b[sid]
            mb = _extract_stage_metrics(chain_b, res_b, idx_b, ref_freq_idx, max_blocker_dbm)
            added_ids.append(sid)
            stage_diffs.append(
                StageDiff(
                    stage_id=sid,
                    name=node_b.name or sid,
                    kind=node_b.kind,
                    status="added",
                    flags=["added"],
                    index_a=None,
                    index_b=idx_b,
                    g_a_db_b=mb["g_a_db"],
                    cum_gt_db_b=mb["cum_gt_db"],
                    cum_nf_db_b=mb["cum_nf_db"],
                    cum_iip3_dbm_b=mb["cum_iip3_dbm"],
                    p_in_blocker_dbm_b=mb["p_in_blocker_dbm"],
                    p1db_margin_db_b=mb["p1db_margin_db"],
                    nf_contrib_pct_b=mb["nf_contrib_pct"],
                    t_sys_contrib_pct_b=mb["t_sys_contrib_pct"],
                    iip3_contrib_pct_b=mb["iip3_contrib_pct"],
                    dc_power_w_b=mb["dc_power_w"],
                )
            )
            continue

        idx_a, node_a = map_a[sid]
        idx_b, node_b = map_b[sid]
        ma = _extract_stage_metrics(chain_a, res_a, idx_a, ref_freq_idx, max_blocker_dbm)
        mb = _extract_stage_metrics(chain_b, res_b, idx_b, ref_freq_idx, max_blocker_dbm)
        changed = _node_changed_params(node_a, node_b)
        is_reordered = idx_a not in lis_a_indices

        flags: list[str] = []
        if is_reordered:
            flags.append("reordered")
            reordered_ids.append(sid)
        if not node_a.bypassed and node_b.bypassed:
            flags.append("bypassed")
            bypassed_ids.append(sid)
        elif node_a.bypassed and not node_b.bypassed:
            flags.append("unbypassed")
            unbypassed_ids.append(sid)
        if any(k != "bypassed" for k in changed):
            flags.append("modified")
            modified_ids.append(sid)

        if "bypassed" in flags:
            status: Literal[
                "unchanged", "modified", "added", "removed", "bypassed", "unbypassed", "reordered"
            ] = "bypassed"
        elif "unbypassed" in flags:
            status = "unbypassed"
        elif "reordered" in flags:
            status = "reordered"
        elif "modified" in flags:
            status = "modified"
        else:
            status = "unchanged"
            flags = ["unchanged"]

        stage_diffs.append(
            StageDiff(
                stage_id=sid,
                name=node_b.name or sid,
                kind=node_b.kind,
                status=status,
                flags=flags,
                index_a=idx_a,
                index_b=idx_b,
                changed_params=changed,
                g_a_db_a=ma["g_a_db"],
                g_a_db_b=mb["g_a_db"],
                g_a_db_delta=_opt_delta(ma["g_a_db"], mb["g_a_db"]),
                cum_gt_db_a=ma["cum_gt_db"],
                cum_gt_db_b=mb["cum_gt_db"],
                cum_gt_db_delta=_opt_delta(ma["cum_gt_db"], mb["cum_gt_db"]),
                cum_nf_db_a=ma["cum_nf_db"],
                cum_nf_db_b=mb["cum_nf_db"],
                cum_nf_db_delta=_opt_delta(ma["cum_nf_db"], mb["cum_nf_db"]),
                cum_iip3_dbm_a=ma["cum_iip3_dbm"],
                cum_iip3_dbm_b=mb["cum_iip3_dbm"],
                cum_iip3_dbm_delta=_opt_delta(ma["cum_iip3_dbm"], mb["cum_iip3_dbm"]),
                p_in_blocker_dbm_a=ma["p_in_blocker_dbm"],
                p_in_blocker_dbm_b=mb["p_in_blocker_dbm"],
                p_in_blocker_dbm_delta=_opt_delta(ma["p_in_blocker_dbm"], mb["p_in_blocker_dbm"]),
                p1db_margin_db_a=ma["p1db_margin_db"],
                p1db_margin_db_b=mb["p1db_margin_db"],
                p1db_margin_db_delta=_opt_delta(ma["p1db_margin_db"], mb["p1db_margin_db"]),
                nf_contrib_pct_a=ma["nf_contrib_pct"],
                nf_contrib_pct_b=mb["nf_contrib_pct"],
                nf_contrib_pct_delta=_opt_delta(ma["nf_contrib_pct"], mb["nf_contrib_pct"]),
                t_sys_contrib_pct_a=ma["t_sys_contrib_pct"],
                t_sys_contrib_pct_b=mb["t_sys_contrib_pct"],
                t_sys_contrib_pct_delta=_opt_delta(ma["t_sys_contrib_pct"], mb["t_sys_contrib_pct"]),
                iip3_contrib_pct_a=ma["iip3_contrib_pct"],
                iip3_contrib_pct_b=mb["iip3_contrib_pct"],
                iip3_contrib_pct_delta=_opt_delta(ma["iip3_contrib_pct"], mb["iip3_contrib_pct"]),
                dc_power_w_a=ma["dc_power_w"],
                dc_power_w_b=mb["dc_power_w"],
                dc_power_w_delta=_opt_delta(ma["dc_power_w"], mb["dc_power_w"]),
            )
        )

    f = ref_freq_idx
    f_ref = float(freqs[f])
    f_act_lo, f_act_hi = float(np.min(freqs)), float(np.max(freqs))
    common_span: tuple[float, float] | None = (f_act_lo, f_act_hi)
    ref_in_scope = True
    if baseline_supported_span_hz is not None:
        b_lo, b_hi = float(baseline_supported_span_hz[0]), float(baseline_supported_span_hz[1])
        ov_lo = max(f_act_lo, b_lo)
        ov_hi = min(f_act_hi, b_hi)
        common_span = (ov_lo, ov_hi) if ov_lo <= ov_hi * (1.0 + 1e-9) else None
        ref_in_scope = bool(_baseline_coverage(np.asarray(f_ref), baseline_supported_span_hz))
    baseline_extrap_ref = bool(
        res_a.extrapolated_mask is not None
        and f < res_a.extrapolated_mask.size
        and bool(res_a.extrapolated_mask[f])
    )

    rf_higher = (lambda flag: flag if ref_in_scope else None)
    summary_deltas = {
        "g_t_tot_db": _make_metric_delta("G_T", "dB", float(res_a.g_t_tot_db[f]), float(res_b.g_t_tot_db[f]), higher_is_better=None),
        "g_a_tot_db": _make_metric_delta("G_A", "dB", float(res_a.g_a_tot_db[f]), float(res_b.g_a_tot_db[f]), higher_is_better=None),
        "nf_ieee_db": _make_metric_delta("NF", "dB", float(res_a.nf_ieee_db[f]), float(res_b.nf_ieee_db[f]), higher_is_better=rf_higher(False)),
        "t_sys_k": _make_metric_delta("T_sys", "K", float(res_a.t_sys_k[f]), float(res_b.t_sys_k[f]), higher_is_better=rf_higher(False)),
        "mds_rbw_dbm": _make_metric_delta("MDS", "dBm", float(res_a.mds_rbw_dbm[f]), float(res_b.mds_rbw_dbm[f]), higher_is_better=rf_higher(False)),
        "iip3_dbm": _make_metric_delta("IIP3", "dBm", float(res_a.iip3_dbm[f]), float(res_b.iip3_dbm[f]), higher_is_better=rf_higher(True)),
        "iip2_dbm": _make_metric_delta("IIP2", "dBm", float(res_a.iip2_dbm[f]), float(res_b.iip2_dbm[f]), higher_is_better=rf_higher(True)),
        "sfdr3_thermal_db": _make_metric_delta("SFDR3", "dB", float(res_a.sfdr3_thermal_db[f]), float(res_b.sfdr3_thermal_db[f]), higher_is_better=rf_higher(True)),
        "sfdr2_thermal_db": _make_metric_delta("SFDR2", "dB", float(res_a.sfdr2_thermal_db[f]), float(res_b.sfdr2_thermal_db[f]), higher_is_better=rf_higher(True)),
        "dc_power_w": _make_metric_delta("DC Power", "W", _chain_dc_power_w(chain_a), _chain_dc_power_w(chain_b), higher_is_better=False),
        "cost_usd": _make_metric_delta("Cost", "USD", _chain_cost_usd(chain_a), _chain_cost_usd(chain_b), higher_is_better=False),
    }
    if res_a.mds_elint_dbm is not None and res_b.mds_elint_dbm is not None:
        summary_deltas["mds_elint_dbm"] = _make_metric_delta(
            "MDS (ELINT)",
            "dBm",
            float(res_a.mds_elint_dbm[f]),
            float(res_b.mds_elint_dbm[f]),
            higher_is_better=rf_higher(False),
        )

    return ChainDiffResult(
        chain_a=chain_a,
        chain_b=chain_b,
        freqs_hz=freqs,
        ref_freq_idx=ref_freq_idx,
        max_blocker_dbm=max_blocker_dbm,
        result_a=res_a,
        result_b=res_b,
        stage_diffs=stage_diffs,
        summary_deltas=summary_deltas,
        added_ids=added_ids,
        removed_ids=removed_ids,
        bypassed_ids=bypassed_ids,
        unbypassed_ids=unbypassed_ids,
        reordered_ids=reordered_ids,
        modified_ids=modified_ids,
        baseline_supported_span_hz=baseline_supported_span_hz,
        common_freq_span_hz=common_span,
        ref_freq_baseline_in_scope=ref_in_scope,
        baseline_extrapolated_at_ref=baseline_extrap_ref,
    )


# ---------------------------------------------------------------------------
# 1D Parametric Sweep (Native Pydantic .model_copy)
# ---------------------------------------------------------------------------
_SWEEP_FIELD_CATALOG: list[tuple[str, str, float, float, float]] = [
    ("gain_delta_db", "S2P Gain Delta (dB)", -10.0, 10.0, 0.5),
    ("gain_db", "Gain (dB)", 5.0, 30.0, 0.5),
    ("attenuation_db", "DSA Attenuation (dB)", 0.0, 20.0, 0.5),
    ("nf_db", "Noise Figure (dB)", 0.5, 10.0, 0.2),
    ("insertion_loss_db", "Insertion Loss (dB)", 0.2, 10.0, 0.2),
    ("conversion_gain_db", "Conversion Gain (dB)", -15.0, 5.0, 0.5),
    ("iip3_dbm", "IIP3 (dBm)", -10.0, 40.0, 1.0),
    ("iip2_dbm", "IIP2 (dBm)", 10.0, 80.0, 2.0),
    ("p1db_dbm", "IP1dB (dBm)", -15.0, 30.0, 1.0),
    ("length_m", "Cable Length (m)", 0.5, 30.0, 0.5),
    ("vswr", "VSWR", 1.0, 3.0, 0.05),
    ("r_irm_db", "Mixer IRM (dB)", 0.0, 45.0, 1.0),
    ("stopband_floor_db", "Stopband Floor (dB)", -80.0, -30.0, 2.0),
    ("switch_loss_db", "Switch Loss (dB)", 0.2, 5.0, 0.2),
]

_SPARAM_PROTECTED_SWEEP_FIELDS = frozenset({"gain_db", "insertion_loss_db", "conversion_gain_db"})


def eligible_sweep_fields(stage: RFNode) -> list[tuple[str, str, float, float, float]]:
    """Return valid tunable sweep fields & default (min, max, step) for a concrete stage node."""
    model_fields = type(stage).model_fields
    out: list[tuple[str, str, float, float, float]] = []
    for fname, label, def_lo, def_hi, step in _SWEEP_FIELD_CATALOG:
        if fname not in model_fields:
            continue
        if stage.is_sparam_backed and fname in _SPARAM_PROTECTED_SWEEP_FIELDS:
            continue
        if not stage.is_sparam_backed and fname == "gain_delta_db":
            continue
        curr = getattr(stage, fname, None)
        if curr is None and fname != "gain_delta_db":
            continue
        if curr is not None and isinstance(curr, (int, float)) and math.isfinite(float(curr)):
            c = float(curr)
            if fname == "attenuation_db":
                max_att = float(getattr(stage, "max_attenuation_db", 31.5))
                lo, hi = 0.0, min(max_att, max(20.0, c + 10.0))
            elif fname == "gain_delta_db":
                lo, hi = max(-25.0, c - 6.0), min(25.0, c + 6.0)
            elif fname == "vswr":
                lo, hi = 1.0, max(2.5, c + 1.0)
            elif fname == "length_m":
                lo, hi = max(0.0, c * 0.2), max(5.0, c * 2.0)
            elif fname == "stopband_floor_db":
                lo, hi = min(-70.0, c - 15.0), max(-30.0, c + 15.0)
            else:
                span = max(abs(def_hi - def_lo) * 0.4, 4.0)
                lo = max(def_lo, c - span) if fname in ("nf_db", "insertion_loss_db", "switch_loss_db", "r_irm_db") else c - span
                hi = c + span
            if hi <= lo:
                lo, hi = def_lo, def_hi
        else:
            lo, hi = def_lo, def_hi
        out.append((fname, label, round(float(lo), 2), round(float(hi), 2), float(step)))
    return out


def _apply_param_override(
    chain: Chain,
    param_path: str | tuple[str, str],
    value: float,
    temp_c: float | None,
) -> tuple[Chain, float | None]:
    """Apply a single parameter override via native Pydantic .model_copy(update=...)."""
    if isinstance(param_path, tuple):
        if len(param_path) != 2:
            raise ValueError("Tuple param_path must be (target_id, field_name).")
        target, field = param_path
    else:
        if param_path == "temp_c":
            return chain, float(value)
        if "." not in param_path:
            raise ValueError(
                f"param_path '{param_path}' must have form '<stage_id>.<field>' or 'temp_c'."
            )
        target, field = param_path.split(".", 1)

    if target == "chain":
        if field not in type(chain).model_fields:
            raise ValueError(f"Field '{field}' is not a valid parameter on Chain.")
        return chain.model_copy(update={field: value}), temp_c
    if target == "antenna":
        if chain.antenna is None:
            raise ValueError("Cannot sweep 'antenna.*' when Chain.antenna is None.")
        if field not in type(chain.antenna).model_fields:
            raise ValueError(f"Field '{field}' is not a valid parameter on Antenna '{chain.antenna.id}'.")
        return chain.model_copy(update={"antenna": chain.antenna.model_copy(update={field: value})}), temp_c
    if target == "adc":
        if chain.adc is None:
            raise ValueError("Cannot sweep 'adc.*' when Chain.adc is None.")
        if field not in type(chain.adc).model_fields:
            raise ValueError(f"Field '{field}' is not a valid parameter on ADC '{chain.adc.id}'.")
        return chain.model_copy(update={"adc": chain.adc.model_copy(update={field: value})}), temp_c

    stage = next((st for st in chain.stages if st.id == target), None)
    if stage is None:
        raise KeyError(f"Target stage '{target}' not found in Chain '{chain.name}'.")
    if field not in type(stage).model_fields:
        raise ValueError(
            f"Field '{field}' is not a valid parameter on stage '{target}' ({type(stage).__name__})."
        )
    updated_stage = stage.model_copy(update={field: value})
    return replace_stage(chain, target, updated_stage), temp_c


def _interp_strict_nan_at(f_val: float, xp: np.ndarray, fp: np.ndarray) -> float:
    """Linearly interpolate fp(xp) at f_val, preserving NaN on any non-finite bracketing knot."""
    if xp.size == 1:
        return float(fp[0]) if np.isfinite(fp[0]) else float("nan")
    if f_val <= float(xp[0]):
        return float(fp[0]) if np.isfinite(fp[0]) else float("nan")
    if f_val >= float(xp[-1]):
        return float(fp[-1]) if np.isfinite(fp[-1]) else float("nan")
    hi = int(np.searchsorted(xp, f_val, side="right"))
    hi = min(max(hi, 1), xp.size - 1)
    lo = hi - 1
    if abs(f_val - float(xp[lo])) <= 1e-9 * max(1.0, abs(f_val)):
        return float(fp[lo]) if np.isfinite(fp[lo]) else float("nan")
    if abs(f_val - float(xp[hi])) <= 1e-9 * max(1.0, abs(f_val)):
        return float(fp[hi]) if np.isfinite(fp[hi]) else float("nan")
    if not (np.isfinite(fp[lo]) and np.isfinite(fp[hi])):
        return float("nan")
    w = (f_val - float(xp[lo])) / max(float(xp[hi]) - float(xp[lo]), 1e-30)
    return float(fp[lo] * (1.0 - w) + fp[hi] * w)


class SweepConstraintFinding(BaseModel):
    """A feasibility check at a sweep point and frequency."""

    name: str
    freq_hz: float
    passed: bool
    margin: float | None = None
    unit: str = "dB"
    source: Literal["model_validity", "operating_constraint", "enabled_target", "budget_envelope"] = "operating_constraint"
    scope: str = "evaluated_band"
    evidence_status: str = "IN_COVERAGE"


class SweepConstraintSpec(BaseModel):
    """Summary of a constraint checked by a parametric sweep."""

    name: str
    source: Literal["model_validity", "operating_constraint", "enabled_target", "budget_envelope"]
    limit_text: str
    scope: str


def describe_sweep_constraints(
    spec: RequirementSpec | None,
    budget: SystemBudget | None = None,
    *,
    enabled_targets: set[str] | None = None,
    max_blocker_dbm: float = -30.0,
    freqs_hz: np.ndarray | Sequence[float] | None = None,
    target_freq_span_hz: tuple[float, float] | None = None,
) -> list[SweepConstraintSpec]:
    """List the exact constraints, sources, and scopes checked by a sweep."""
    eval_scope = (
        f"{float(freqs_hz[0]) / 1e6:g}–{float(freqs_hz[-1]) / 1e6:g} MHz"
        if freqs_hz is not None and len(freqs_hz) >= 2
        else "evaluated_band"
    )
    out: list[SweepConstraintSpec] = [
        SweepConstraintSpec(
            name="Valid cascade noise figure",
            source="model_validity",
            limit_text="finite NF_IEEE",
            scope=eval_scope,
        ),
        SweepConstraintSpec(
            name="Stage P1dB headroom",
            source="operating_constraint",
            limit_text=f">= 0 dB @ {max_blocker_dbm:g} dBm blocker",
            scope=eval_scope,
        ),
    ]
    if spec is not None:
        t_lo, t_hi = target_freq_span_hz or (float(spec.f_min_hz), float(spec.f_max_hz))
        t_scope = f"{t_lo / 1e6:g}–{t_hi / 1e6:g} MHz"
        if enabled_targets is None or "SFDR3" in enabled_targets:
            out.append(
                SweepConstraintSpec(
                    name="Thermal SFDR3",
                    source="enabled_target",
                    limit_text=f">= {spec.sfdr3_db:g} dB",
                    scope=t_scope,
                )
            )
        if enabled_targets is None or "SFDR2" in enabled_targets:
            out.append(
                SweepConstraintSpec(
                    name="Thermal SFDR2",
                    source="enabled_target",
                    limit_text=f">= {spec.sfdr2_db:g} dB",
                    scope=t_scope,
                )
            )
        if spec.target_mds_dbm is not None and (enabled_targets is None or "MDS" in enabled_targets):
            out.append(
                SweepConstraintSpec(
                    name="RBW sensitivity",
                    source="enabled_target",
                    limit_text=f"<= {spec.target_mds_dbm:g} dBm",
                    scope=t_scope,
                )
            )
        if spec.max_dc_power_w is not None and (enabled_targets is None or "MAX_DC_POWER" in enabled_targets):
            out.append(
                SweepConstraintSpec(
                    name="DC power",
                    source="enabled_target",
                    limit_text=f"<= {spec.max_dc_power_w:g} W",
                    scope="chain_total",
                )
            )
    if budget is not None and budget.bands:
        out.append(
            SweepConstraintSpec(
                name="Budget envelope (NF / IIP3 / Gain)",
                source="budget_envelope",
                limit_text="band-indexed SystemBudget",
                scope=eval_scope,
            )
        )
    return out


def _compute_feasible_mask(
    freqs: np.ndarray,
    nf_ieee_db: np.ndarray,
    iip3_dbm: np.ndarray,
    mds_rbw_dbm: np.ndarray,
    sfdr3_thermal_db: np.ndarray,
    sfdr2_thermal_db: np.ndarray,
    min_p1db_margin_db: np.ndarray,
    g_t_tot_db: np.ndarray,
    dc_power_w: np.ndarray,
    spec: RequirementSpec | None,
    budget: SystemBudget | None,
    *,
    band_id: str | None = None,
    findings: list[SweepConstraintFinding] | None = None,
    enabled_targets: set[str] | None = None,
    target_freq_span_hz: tuple[float, float] | None = None,
    iip3_missing_stages: Sequence[str] = (),
    per_point_iip3_missing: Sequence[Sequence[str]] | None = None,
    noise_extrapolated_mask: np.ndarray | None = None,
    noise_source_unverified_stages: Sequence[str] = (),
) -> np.ndarray | None:
    if spec is None and budget is None and enabled_targets is None:
        return None
    mask = np.ones_like(nf_ieee_db, dtype=bool)
    eval_scope_str = (
        f"{float(freqs[0]) / 1e6:g}–{float(freqs[-1]) / 1e6:g} MHz"
        if freqs.size >= 2
        else "evaluated_band"
    )

    def check(
        name: str,
        actual: np.ndarray,
        limit: float,
        *,
        upper: bool = False,
        f_idx: int | None = None,
        unit: str = "dB",
        source: Literal["model_validity", "operating_constraint", "enabled_target", "budget_envelope"] = "operating_constraint",
        scope: str = eval_scope_str,
        freq_mask: np.ndarray | None = None,
        evidence_status: str = "IN_COVERAGE",
    ) -> None:
        passed = actual <= limit if upper else actual >= limit
        if freq_mask is not None:
            passed = np.where(freq_mask, passed, True)
        if f_idx is None:
            mask[:] &= passed
        else:
            mask[..., f_idx] &= passed
        if findings is None:
            return
        # Findings are requested with the frequency series of one parameter point.
        margins = limit - actual if upper else actual - limit
        for idx in range(freqs.size) if f_idx is None else (f_idx,):
            if freq_mask is not None and not bool(freq_mask[idx]):
                continue
            margin = float(margins[idx] if f_idx is None else margins)
            findings.append(
                SweepConstraintFinding(
                    name=name,
                    freq_hz=float(freqs[idx]),
                    passed=bool(passed[idx] if f_idx is None else passed),
                    margin=margin if np.isfinite(margin) else None,
                    unit=unit,
                    source=source,
                    scope=scope,
                    evidence_status=evidence_status,
                )
            )

    mask &= np.isfinite(nf_ieee_db)
    if findings is not None:
        findings.extend(
            SweepConstraintFinding(
                name="Valid cascade noise figure",
                freq_hz=float(freqs[i]),
                passed=False,
                source="model_validity",
                scope=eval_scope_str,
                evidence_status="INVALID",
            )
            for i in np.flatnonzero(~np.isfinite(nf_ieee_db))
        )
    check(
        "Stage P1dB headroom",
        min_p1db_margin_db,
        0.0,
        source="operating_constraint",
        scope=eval_scope_str,
    )
    if spec is not None:
        t_lo, t_hi = target_freq_span_hz or (float(spec.f_min_hz), float(spec.f_max_hz))
        t_tol = 1e-6 * np.maximum(1.0, np.abs(freqs))
        in_target_scope = (freqs >= t_lo - t_tol) & (freqs <= t_hi + t_tol)
        target_scope_str = f"{t_lo / 1e6:g}–{t_hi / 1e6:g} MHz"
        noise_ev_status = (
            "EXTRAPOLATED"
            if (noise_extrapolated_mask is not None and bool(np.any(noise_extrapolated_mask)))
            else ("SOURCE_UNVERIFIED" if noise_source_unverified_stages else "IN_COVERAGE")
        )

        if enabled_targets is None or "SFDR3" in enabled_targets:
            if per_point_iip3_missing is not None:
                for p_idx, m_stages in enumerate(per_point_iip3_missing):
                    if m_stages:
                        mask[p_idx, ...] = False
            if iip3_missing_stages:
                mask[:] = False
                if findings is not None:
                    for idx_f, freq in enumerate(freqs):
                        if not bool(in_target_scope[idx_f]):
                            continue
                        findings.append(
                            SweepConstraintFinding(
                                name=f"Thermal SFDR3 (missing IIP3: {', '.join(iip3_missing_stages)})",
                                freq_hz=float(freq),
                                passed=False,
                                unit="dB",
                                source="enabled_target",
                                scope=target_scope_str,
                                evidence_status=f"MISSING_IIP3 ({', '.join(iip3_missing_stages)})",
                            )
                        )
            else:
                check(
                    "Thermal SFDR3",
                    sfdr3_thermal_db,
                    spec.sfdr3_db,
                    source="enabled_target",
                    scope=target_scope_str,
                    freq_mask=in_target_scope if enabled_targets is not None else None,
                    evidence_status=noise_ev_status,
                )
        if enabled_targets is None or "SFDR2" in enabled_targets:
            check(
                "Thermal SFDR2",
                sfdr2_thermal_db,
                spec.sfdr2_db,
                source="enabled_target",
                scope=target_scope_str,
                freq_mask=in_target_scope if enabled_targets is not None else None,
            )
        if spec.target_mds_dbm is not None and (enabled_targets is None or "MDS" in enabled_targets):
            check(
                "RBW sensitivity",
                mds_rbw_dbm,
                spec.target_mds_dbm,
                upper=True,
                source="enabled_target",
                scope=target_scope_str,
                freq_mask=in_target_scope if enabled_targets is not None else None,
                evidence_status=noise_ev_status,
            )
        if spec.max_dc_power_w is not None and (enabled_targets is None or "MAX_DC_POWER" in enabled_targets):
            dc = np.broadcast_to(np.asarray(dc_power_w)[..., None], nf_ieee_db.shape)
            check(
                "DC power",
                dc,
                spec.max_dc_power_w,
                upper=True,
                unit="W",
                source="enabled_target",
                scope="chain_total",
            )
    if budget is not None and budget.bands:
        if band_id is not None and band_id not in budget.bands:
            raise KeyError(f"Budget band_id '{band_id}' not found in SystemBudget bands {list(budget.bands.keys())}.")
        bands = [budget.bands[band_id]] if band_id is not None else list(budget.bands.values())
        for idx, freq in enumerate(freqs):
            tol = 1e-6 * max(1.0, abs(freq))
            covering = [band for band in bands if band.freqs_hz[0] - tol <= freq <= band.freqs_hz[-1] + tol]
            if not covering:
                mask[..., idx] = False
                if findings is not None:
                    findings.append(
                        SweepConstraintFinding(
                            name="Budget frequency coverage",
                            freq_hz=float(freq),
                            passed=False,
                            source="budget_envelope",
                            scope=eval_scope_str,
                        )
                    )
                continue
            for band in covering:
                def band_check(name: str, values: np.ndarray, limits: np.ndarray, *, upper: bool = False) -> None:
                    limit = _interp_strict_nan_at(freq, band.freqs_hz, limits)
                    check(
                        f"{name} ({band.band_id})",
                        values[..., idx],
                        limit,
                        upper=upper,
                        f_idx=idx,
                        source="budget_envelope",
                        scope=f"{band.freqs_hz[0] / 1e6:g}–{band.freqs_hz[-1] / 1e6:g} MHz",
                    )

                band_check("Maximum NF", nf_ieee_db, band.max_nf_db, upper=True)
                band_check("Minimum IIP3", iip3_dbm, band.min_iip3_dbm)
                if band.g_min_db is not None and band.g_max_db is not None:
                    band_check("Minimum gain", g_t_tot_db, band.g_min_db)
                    band_check("Maximum gain", g_t_tot_db, band.g_max_db, upper=True)
    return mask


def sweep_point_findings(
    result: Sweep1DResult | Sweep2DResult,
    point: tuple[int, ...],
    *,
    spec: RequirementSpec | None,
    budget: SystemBudget | None,
    band_id: str | None = None,
    enabled_targets: set[str] | None = None,
    target_freq_span_hz: tuple[float, float] | None = None,
    iip3_missing_stages: Sequence[str] = (),
) -> list[SweepConstraintFinding]:
    """Explain the same constraint mask used by the plots for one parameter setting."""
    eff_missing = list(iip3_missing_stages)
    noise_extrap: np.ndarray | None = None
    noise_unver: Sequence[str] = ()
    if isinstance(result, Sweep1DResult) and len(point) == 1 and 0 <= point[0] < len(result.results):
        pt_res = result.results[point[0]]
        if not eff_missing:
            eff_missing = list(pt_res.iip3_missing_stages)
        noise_extrap = pt_res.noise_extrapolated_mask
        noise_unver = pt_res.noise_source_unverified_stages
    findings: list[SweepConstraintFinding] = []
    _compute_feasible_mask(
        result.freqs_hz, result.nf_ieee_db[point], result.iip3_dbm[point], result.mds_rbw_dbm[point],
        result.sfdr3_thermal_db[point], result.sfdr2_thermal_db[point], result.min_p1db_margin_db[point],
        result.g_t_tot_db[point], result.dc_power_w[point], spec, budget, band_id=band_id, findings=findings,
        enabled_targets=enabled_targets,
        target_freq_span_hz=target_freq_span_hz,
        iip3_missing_stages=eff_missing,
        noise_extrapolated_mask=noise_extrap,
        noise_source_unverified_stages=noise_unver,
    )
    if (
        isinstance(result, Sweep1DResult)
        and result.adc_headroom_db is not None
        and len(point) == 1
        and 0 <= point[0] < result.adc_headroom_db.size
    ):
        hr_val = float(result.adc_headroom_db[point[0]])
        if not np.isfinite(hr_val) or hr_val < 0.0:
            ref_f = float(result.freqs_hz[0]) if result.freqs_hz.size else 0.0
            findings.append(
                SweepConstraintFinding(
                    name="ADC Clipping (< 0 dB)",
                    freq_hz=ref_f,
                    passed=False,
                    margin=hr_val if np.isfinite(hr_val) else None,
                    unit="dB",
                    source="operating_constraint",
                    scope="adc_die_pins",
                    evidence_status="INVALID" if not np.isfinite(hr_val) else "IN_COVERAGE",
                )
            )
    return findings


def _compute_pareto_mask(
    nf_ieee_db: np.ndarray,
    iip3_dbm: np.ndarray,
    feasible_mask: np.ndarray | None,
) -> np.ndarray:
    """Identify non-dominated points (min NF, max IIP3) at each frequency index."""
    nx, ny, n_freq = nf_ieee_db.shape
    pareto = np.zeros((nx, ny, n_freq), dtype=bool)
    for f in range(n_freq):
        nf_f = nf_ieee_db[:, :, f]
        iip3_f = iip3_dbm[:, :, f]
        elig = np.isfinite(nf_f) & np.isfinite(iip3_f)
        if feasible_mask is not None and np.any(feasible_mask[:, :, f]):
            elig &= feasible_mask[:, :, f]
        pts = np.argwhere(elig)
        for ix, iy in pts:
            nf_p = nf_f[ix, iy]
            i3_p = iip3_f[ix, iy]
            dominated = False
            for jx, jy in pts:
                if jx == ix and jy == iy:
                    continue
                if (nf_f[jx, jy] <= nf_p + 1e-12 and iip3_f[jx, jy] >= i3_p - 1e-12) and (
                    nf_f[jx, jy] < nf_p - 1e-12 or iip3_f[jx, jy] > i3_p + 1e-12
                ):
                    dominated = True
                    break
            if not dominated:
                pareto[ix, iy, f] = True
    return pareto


def sweep_2d(
    chain: Chain,
    param_path_x: str | tuple[str, str],
    values_x: Sequence[float] | np.ndarray,
    param_path_y: str | tuple[str, str],
    values_y: Sequence[float] | np.ndarray,
    freqs_hz: np.ndarray,
    *,
    max_blocker_dbm: float = -30.0,
    linearity_mode: Literal["coherent", "incoherent"] = "coherent",
    temp_c: float | None = None,
    temp_corners_c: Sequence[float] | None = None,
    spec: RequirementSpec | None = None,
    budget: SystemBudget | None = None,
    band_id: str | None = None,
    enabled_targets: set[str] | None = None,
    target_freq_span_hz: tuple[float, float] | None = None,
    min_adc_headroom_db: float | None = None,
    evaluate_adc_headroom: bool = False,
    **eval_kwargs: Any,
) -> Sweep2DResult:
    """Evaluate a 2D Pareto parametric grid using native Pydantic .model_copy(update=...)."""
    vx = np.asarray(values_x, dtype=float)
    vy = np.asarray(values_y, dtype=float)
    if vx.ndim != 1 or vx.size < 1 or vy.ndim != 1 or vy.size < 1:
        raise ValueError("sweep_2d() values_x and values_y must be non-empty 1D sequences.")
    freqs = np.asarray(freqs_hz, dtype=float)
    nx, ny, nf = vx.size, vy.size, freqs.size

    lbl_x = ".".join(param_path_x) if isinstance(param_path_x, tuple) else param_path_x
    lbl_y = ".".join(param_path_y) if isinstance(param_path_y, tuple) else param_path_y
    if lbl_x == lbl_y:
        raise ValueError(f"sweep_2d() X and Y axes cannot target the same parameter '{lbl_x}'.")

    shape3 = (nx, ny, nf)
    g_t_tot_db = np.empty(shape3, dtype=float)
    g_a_tot_db = np.empty(shape3, dtype=float)
    nf_ieee_db = np.empty(shape3, dtype=float)
    t_sys_k = np.empty(shape3, dtype=float)
    mds_rbw_dbm = np.empty(shape3, dtype=float)
    iip3_dbm = np.empty(shape3, dtype=float)
    iip2_dbm = np.empty(shape3, dtype=float)
    sfdr3_thermal_db = np.empty(shape3, dtype=float)
    sfdr2_thermal_db = np.empty(shape3, dtype=float)
    min_p1db_margin_db = np.empty(shape3, dtype=float)
    dc_power_w = np.empty((nx, ny), dtype=float)

    for ix, val_x in enumerate(vx):
        ch_x, t_x = _apply_param_override(chain, param_path_x, float(val_x), temp_c)
        for iy, val_y in enumerate(vy):
            ch_xy, t_xy = _apply_param_override(ch_x, param_path_y, float(val_y), t_x)
            res = evaluate_cascade(
                ch_xy,
                freqs,
                p_avail_s_dbm=max_blocker_dbm,
                linearity_mode=linearity_mode,
                temp_c=t_xy,
                **eval_kwargs,
            )
            g_t_tot_db[ix, iy] = res.g_t_tot_db
            g_a_tot_db[ix, iy] = res.g_a_tot_db
            nf_ieee_db[ix, iy] = res.nf_ieee_db
            t_sys_k[ix, iy] = res.t_sys_k
            mds_rbw_dbm[ix, iy] = res.mds_rbw_dbm
            iip3_dbm[ix, iy] = res.iip3_dbm
            iip2_dbm[ix, iy] = res.iip2_dbm
            sfdr3_thermal_db[ix, iy] = res.sfdr3_thermal_db
            sfdr2_thermal_db[ix, iy] = res.sfdr2_thermal_db
            dc_power_w[ix, iy] = _chain_dc_power_w(ch_xy)

            if res.stage_p1db_margin_db is not None and res.stage_p1db_margin_db.size > 0:
                finite_rows = [
                    res.stage_p1db_margin_db[k]
                    for k, st in enumerate(ch_xy.stages)
                    if getattr(st, "p1db_dbm", None) is not None and not st.bypassed
                ]
                min_p1db_margin_db[ix, iy] = (
                    np.min(np.stack(finite_rows, axis=0), axis=0) if finite_rows else np.inf
                )
            else:
                stage_margins = []
                for k, st in enumerate(ch_xy.stages):
                    p1db_50 = getattr(st, "p1db_dbm", None)
                    if p1db_50 is not None and not st.bypassed:
                        mismatch_50 = np.maximum(1.0 - np.abs(res.s11_stage[k]) ** 2, 1e-30)
                        p1db_del_dbm = w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50)
                        p_in_blk = max_blocker_dbm + 10.0 * np.log10(np.maximum(res.g_t_cum_to_stage[k], 1e-30))
                        stage_margins.append(p1db_del_dbm - p_in_blk)
                min_p1db_margin_db[ix, iy] = (
                    np.min(np.stack(stage_margins, axis=0), axis=0) if stage_margins else np.inf
                )

    feasible_mask = _compute_feasible_mask(
        freqs,
        nf_ieee_db,
        iip3_dbm,
        mds_rbw_dbm,
        sfdr3_thermal_db,
        sfdr2_thermal_db,
        min_p1db_margin_db,
        g_t_tot_db,
        dc_power_w,
        spec,
        budget,
        band_id=band_id,
        enabled_targets=enabled_targets,
        target_freq_span_hz=target_freq_span_hz,
    )
    pareto_mask = _compute_pareto_mask(nf_ieee_db, iip3_dbm, feasible_mask)

    return Sweep2DResult(
        param_path_x=lbl_x,
        param_path_y=lbl_y,
        values_x=vx,
        values_y=vy,
        freqs_hz=freqs,
        g_t_tot_db=g_t_tot_db,
        g_a_tot_db=g_a_tot_db,
        nf_ieee_db=nf_ieee_db,
        t_sys_k=t_sys_k,
        mds_rbw_dbm=mds_rbw_dbm,
        iip3_dbm=iip3_dbm,
        iip2_dbm=iip2_dbm,
        sfdr3_thermal_db=sfdr3_thermal_db,
        sfdr2_thermal_db=sfdr2_thermal_db,
        min_p1db_margin_db=min_p1db_margin_db,
        dc_power_w=dc_power_w,
        feasible_mask=feasible_mask,
        pareto_mask=pareto_mask,
    )


def sweep(
    chain: Chain,
    param_path: str | tuple[str, str],
    values: Sequence[float] | np.ndarray,
    freqs_hz: np.ndarray,
    *,
    param_path_2: str | tuple[str, str] | None = None,
    values_2: Sequence[float] | np.ndarray | None = None,
    max_blocker_dbm: float = -30.0,
    linearity_mode: Literal["coherent", "incoherent"] = "coherent",
    temp_c: float | None = None,
    temp_corners_c: Sequence[float] | None = None,
    spec: RequirementSpec | None = None,
    budget: SystemBudget | None = None,
    band_id: str | None = None,
    enabled_targets: set[str] | None = None,
    target_freq_span_hz: tuple[float, float] | None = None,
    min_adc_headroom_db: float | None = None,
    evaluate_adc_headroom: bool = False,
    headroom_ref_freq_hz: float | None = None,
    **eval_kwargs: Any,
) -> Sweep1DResult | Sweep2DResult:
    """Evaluate a 1D or 2D parametric trade sweep using native Pydantic .model_copy(update=...).

    Inherits ``RFNode.model_copy``'s typed ``.s2p`` guard: attempting to sweep scalar
    ``gain_db`` on an ``.s2p``-backed stage raises ``ValueError``, while sweeping
    ``gain_delta_db`` scales ``S21(f)`` cleanly.
    """
    if param_path_2 is not None or values_2 is not None:
        if param_path_2 is None or values_2 is None:
            raise ValueError("Both param_path_2 and values_2 must be provided for a 2D sweep.")
        return sweep_2d(
            chain,
            param_path,
            values,
            param_path_2,
            values_2,
            freqs_hz,
            max_blocker_dbm=max_blocker_dbm,
            linearity_mode=linearity_mode,
            temp_c=temp_c,
            spec=spec,
            budget=budget,
            band_id=band_id,
            enabled_targets=enabled_targets,
            target_freq_span_hz=target_freq_span_hz,
            **eval_kwargs,
        )

    vals = np.asarray(values, dtype=float)
    if vals.ndim != 1 or vals.size < 1:
        raise ValueError("sweep() values must be a non-empty 1D sequence.")
    freqs = np.asarray(freqs_hz, dtype=float)
    n_vals = vals.size
    n_freq = freqs.size

    path_label = ".".join(param_path) if isinstance(param_path, tuple) else param_path

    results: list[CascadeResult] = []
    g_t_tot_db = np.empty((n_vals, n_freq), dtype=float)
    g_a_tot_db = np.empty((n_vals, n_freq), dtype=float)
    nf_ieee_db = np.empty((n_vals, n_freq), dtype=float)
    t_sys_k = np.empty((n_vals, n_freq), dtype=float)
    mds_rbw_dbm = np.empty((n_vals, n_freq), dtype=float)
    iip3_dbm = np.empty((n_vals, n_freq), dtype=float)
    iip2_dbm = np.empty((n_vals, n_freq), dtype=float)
    sfdr3_thermal_db = np.empty((n_vals, n_freq), dtype=float)
    sfdr2_thermal_db = np.empty((n_vals, n_freq), dtype=float)
    min_p1db_margin_db = np.empty((n_vals, n_freq), dtype=float)
    dc_power_w = np.empty((n_vals,), dtype=float)
    want_hr = (
        chain.adc is not None
        and (
            evaluate_adc_headroom
            or min_adc_headroom_db is not None
            or (enabled_targets is not None and "ADC_CLIPPING_HEADROOM" in enabled_targets)
        )
    )
    adc_headroom_db = np.full((n_vals,), np.nan, dtype=float) if want_hr else None

    eff_corners: tuple[float, ...] = (
        tuple(float(t) for t in temp_corners_c)
        if (temp_corners_c is not None and len(temp_corners_c) > 0)
        else ((float(temp_c),) if temp_c is not None else ())
    )
    sweeping_temp = path_label == "temp_c" or (isinstance(param_path, tuple) and param_path == ("", "temp_c"))

    for idx, val in enumerate(vals):
        mutated_chain, eff_temp = _apply_param_override(chain, param_path, float(val), temp_c)
        if len(eff_corners) > 1 and not sweeping_temp:
            cfg_in = eval_kwargs.get("conservatism")
            corner_kwargs = dict(eval_kwargs)
            if isinstance(cfg_in, ConservatismConfig):
                corner_kwargs["conservatism"] = cfg_in.model_copy(update={"temp_corner": "nom"})
            c_list = [
                evaluate_cascade(
                    mutated_chain,
                    freqs,
                    p_avail_s_dbm=max_blocker_dbm,
                    linearity_mode=linearity_mode,
                    temp_c=tc,
                    **corner_kwargs,
                )
                for tc in eff_corners
            ]
            res = _combine_worst_case_cascade(c_list, corner_temps_c=eff_corners)
        else:
            t_run = eff_temp if sweeping_temp else (eff_corners[0] if len(eff_corners) == 1 else eff_temp)
            res = evaluate_cascade(
                mutated_chain,
                freqs,
                p_avail_s_dbm=max_blocker_dbm,
                linearity_mode=linearity_mode,
                temp_c=t_run,
                **eval_kwargs,
            )
        results.append(res)
        g_t_tot_db[idx] = res.g_t_tot_db
        g_a_tot_db[idx] = res.g_a_tot_db
        nf_ieee_db[idx] = res.nf_ieee_db
        t_sys_k[idx] = res.t_sys_k
        mds_rbw_dbm[idx] = res.mds_rbw_dbm
        iip3_dbm[idx] = res.iip3_dbm
        iip2_dbm[idx] = res.iip2_dbm
        sfdr3_thermal_db[idx] = res.sfdr3_thermal_db
        sfdr2_thermal_db[idx] = res.sfdr2_thermal_db
        dc_power_w[idx] = _chain_dc_power_w(mutated_chain)
        if adc_headroom_db is not None:
            f_ref_hr = (
                float(headroom_ref_freq_hz)
                if headroom_ref_freq_hz is not None
                else float(freqs[freqs.size // 2])
            )
            if len(eff_corners) > 1 and not sweeping_temp:
                _, adc_if, _ = evaluate_adc_headroom_corners(
                    mutated_chain,
                    freqs,
                    temp_corners_c=eff_corners,
                    cw_blockers=[(f_ref_hr, float(max_blocker_dbm))],
                    conservatism=eval_kwargs.get("conservatism"),
                )
            else:
                t_hr = eff_temp if sweeping_temp else (eff_corners[0] if len(eff_corners) == 1 else eff_temp)
                adc_if = evaluate_adc_interface(
                    mutated_chain,
                    freqs,
                    cw_blockers=[(f_ref_hr, float(max_blocker_dbm))],
                    temp_c=t_hr,
                    conservatism=eval_kwargs.get("conservatism"),
                )
            if adc_if.headroom_available and np.isfinite(adc_if.clipping_margin_hard_db):
                adc_headroom_db[idx] = float(adc_if.clipping_margin_hard_db)

        # Worst-case stage delivered P1dB margin across stages at each frequency
        if res.stage_p1db_margin_db is not None and res.stage_p1db_margin_db.size > 0:
            finite_rows = [
                res.stage_p1db_margin_db[k]
                for k, st in enumerate(mutated_chain.stages)
                if getattr(st, "p1db_dbm", None) is not None and not st.bypassed
            ]
            min_p1db_margin_db[idx] = (
                np.min(np.stack(finite_rows, axis=0), axis=0) if finite_rows else np.inf
            )
        else:
            stage_margins = []
            for k, st in enumerate(mutated_chain.stages):
                p1db_50 = getattr(st, "p1db_dbm", None)
                if p1db_50 is not None and not st.bypassed:
                    mismatch_50 = np.maximum(1.0 - np.abs(res.s11_stage[k]) ** 2, 1e-30)
                    p1db_del_dbm = w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50)
                    p_in_blk = max_blocker_dbm + 10.0 * np.log10(np.maximum(res.g_t_cum_to_stage[k], 1e-30))
                    stage_margins.append(p1db_del_dbm - p_in_blk)
            if stage_margins:
                min_p1db_margin_db[idx] = np.min(np.stack(stage_margins, axis=0), axis=0)
            else:
                min_p1db_margin_db[idx] = np.inf

    feasible_mask = _compute_feasible_mask(
        freqs,
        nf_ieee_db,
        iip3_dbm,
        mds_rbw_dbm,
        sfdr3_thermal_db,
        sfdr2_thermal_db,
        min_p1db_margin_db,
        g_t_tot_db,
        dc_power_w,
        spec,
        budget,
        band_id=band_id,
        enabled_targets=enabled_targets,
        target_freq_span_hz=target_freq_span_hz,
        per_point_iip3_missing=[r.iip3_missing_stages for r in results],
    )
    if feasible_mask is not None and adc_headroom_db is not None:
        eff_min_hr = max(0.0, float(min_adc_headroom_db)) if min_adc_headroom_db is not None else 0.0
        hr_ok = np.isfinite(adc_headroom_db) & (adc_headroom_db >= eff_min_hr)
        feasible_mask = feasible_mask & hr_ok[:, None]

    constraint_margins_db: dict[str, np.ndarray] = {}
    if spec is not None:
        active = set(enabled_targets) if enabled_targets is not None else None
        if spec.target_mds_dbm is not None and (active is None or "MDS" in active):
            constraint_margins_db["MDS"] = float(spec.target_mds_dbm) - np.max(mds_rbw_dbm, axis=1)
        if active is None or "SFDR3" in active:
            constraint_margins_db["SFDR3"] = np.min(sfdr3_thermal_db, axis=1) - float(spec.sfdr3_db)
        if active is None or "SFDR2" in active:
            constraint_margins_db["SFDR2"] = np.min(sfdr2_thermal_db, axis=1) - float(spec.sfdr2_db)
    if min_adc_headroom_db is not None and adc_headroom_db is not None:
        constraint_margins_db["ADC_CLIPPING_HEADROOM"] = adc_headroom_db - float(min_adc_headroom_db)

    closest_infeasible_idx: int | None = None
    min_constraint_violation_summary: str | None = None
    margin_vectors_for_knee = dict(constraint_margins_db)
    if (
        adc_headroom_db is not None
        and "ADC_CLIPPING_HEADROOM" not in margin_vectors_for_knee
        and np.any(~np.isfinite(adc_headroom_db) | (adc_headroom_db < 0.0))
    ):
        margin_vectors_for_knee["ADC Clipping"] = adc_headroom_db
    if feasible_mask is not None and not np.any(np.all(feasible_mask, axis=1)) and margin_vectors_for_knee:
        stacked = np.stack(list(margin_vectors_for_knee.values()), axis=0)
        valid_cols = np.any(np.isfinite(stacked), axis=0)
        if np.any(valid_cols):
            worst_margin_per_pt = np.full((n_vals,), -np.inf, dtype=float)
            worst_margin_per_pt[valid_cols] = np.nanmin(stacked[:, valid_cols], axis=0)
            k_idx = int(np.argmax(worst_margin_per_pt))
            closest_infeasible_idx = k_idx
            parts_s = [
                f"{cname} {float(arr[k_idx]):+.2f} dB"
                for cname, arr in margin_vectors_for_knee.items()
            ]
            min_constraint_violation_summary = (
                f"0/{n_vals} feasible. Closest knee at {path_label}={float(vals[k_idx]):.4g}: "
                + ", ".join(parts_s)
            )

    return Sweep1DResult(
        param_path=path_label,
        values=vals,
        freqs_hz=freqs,
        results=results,
        g_t_tot_db=g_t_tot_db,
        g_a_tot_db=g_a_tot_db,
        nf_ieee_db=nf_ieee_db,
        t_sys_k=t_sys_k,
        mds_rbw_dbm=mds_rbw_dbm,
        iip3_dbm=iip3_dbm,
        iip2_dbm=iip2_dbm,
        sfdr3_thermal_db=sfdr3_thermal_db,
        sfdr2_thermal_db=sfdr2_thermal_db,
        min_p1db_margin_db=min_p1db_margin_db,
        dc_power_w=dc_power_w,
        feasible_mask=feasible_mask,
        adc_headroom_db=adc_headroom_db,
        constraint_margins_db=constraint_margins_db,
        closest_infeasible_idx=closest_infeasible_idx,
        min_constraint_violation_summary=min_constraint_violation_summary,
        evaluated_temp_corners_c=tuple(results[0].evaluated_temp_corners_c) if (results and not sweeping_temp) else eff_corners,
    )


class EVBCompareRecord(BaseModel):
    """Metric comparison record for Before vs. After EVB diffing."""

    metric: str
    unit: str
    before_value: float
    after_value: float
    delta: float
    improved: bool | None = None


class FidelityUpgradeRecord(BaseModel):
    """Per-stage fidelity progression record across EVB characterization."""

    stage_id: str
    name: str
    before_fidelity: str
    after_fidelity: str
    evb_source_path: str | None = None
    thru_deembedded: bool = False


class EVBDiffResult(BaseModel):
    """Complete Before vs. After EVB overlay characterization delta (Phase 4)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    before_label: str
    after_label: str
    freqs_hz: np.ndarray
    before_result: CascadeResult
    after_result: CascadeResult
    chain_diff: ChainDiffResult
    metric_deltas: dict[str, EVBCompareRecord]
    fidelity_upgrades: list[FidelityUpgradeRecord]
    resolved_warnings: list[AuditWarning]
    new_warnings: list[AuditWarning]
    persistent_warnings: list[AuditWarning]
    spec_margin_deltas: dict[str, float] = Field(default_factory=dict)
    eval_identity: EvaluationIdentity | None = None


def diff_before_after_evb(
    before_chain: Chain,
    after_chain: Chain,
    freqs_hz: np.ndarray,
    *,
    before_label: str = "Datasheet Baseline",
    after_label: str = "EVB-Measured",
    conservatism: ConservatismConfig | None = None,
    temp_c: float | None = None,
    spec_limits: dict[str, float] | None = None,
    max_blocker_dbm: float = -30.0,
) -> EVBDiffResult:
    """Compare a baseline Chain against an EVB-overlaid Chain across band metrics and warnings."""
    freqs = np.asarray(freqs_hz, dtype=float)
    mode = conservatism.linearity_mode if conservatism is not None else "coherent"
    res_before = evaluate_cascade(
        before_chain,
        freqs,
        p_avail_s_dbm=max_blocker_dbm,
        linearity_mode=mode,
        temp_c=temp_c,
        conservatism=conservatism,
    )
    res_after = evaluate_cascade(
        after_chain,
        freqs,
        p_avail_s_dbm=max_blocker_dbm,
        linearity_mode=mode,
        temp_c=temp_c,
        conservatism=conservatism,
    )
    chain_diff = diff_chains(
        before_chain,
        after_chain,
        freqs,
        ref_freq_idx=min(freqs.size // 2, freqs.size - 1),
        max_blocker_dbm=max_blocker_dbm,
        linearity_mode=mode,
        temp_c=temp_c,
        conservatism=conservatism,
    )

    specs: list[tuple[str, str, float, float, bool]] = [
        ("G_T_min", "dB", float(np.nanmin(res_before.g_t_tot_db)), float(np.nanmin(res_after.g_t_tot_db)), True),
        ("NF_IEEE_max", "dB", float(np.nanmax(res_before.nf_ieee_db)), float(np.nanmax(res_after.nf_ieee_db)), False),
        ("T_sys_max", "K", float(np.nanmax(res_before.t_sys_k)), float(np.nanmax(res_after.t_sys_k)), False),
        ("MDS_max", "dBm", float(np.nanmax(res_before.mds_rbw_dbm)), float(np.nanmax(res_after.mds_rbw_dbm)), False),
        ("IIP3_min", "dBm", float(np.nanmin(res_before.iip3_dbm)), float(np.nanmin(res_after.iip3_dbm)), True),
        ("IIP2_min", "dBm", float(np.nanmin(res_before.iip2_dbm)), float(np.nanmin(res_after.iip2_dbm)), True),
        ("SFDR3_min", "dB", float(np.nanmin(res_before.sfdr3_thermal_db)), float(np.nanmin(res_after.sfdr3_thermal_db)), True),
        (
            "dc_power_w",
            "W",
            before_chain.total_dc_power_w(),
            after_chain.total_dc_power_w(),
            False,
        ),
    ]
    metric_deltas: dict[str, EVBCompareRecord] = {}
    for m_name, unit, vb, va, hib in specs:
        d = va - vb
        imp = (None if abs(d) < 1e-12 else (d > 0.0 if hib else d < 0.0)) if (np.isfinite(vb) and np.isfinite(va)) else None
        metric_deltas[m_name] = EVBCompareRecord(
            metric=m_name,
            unit=unit,
            before_value=vb,
            after_value=va,
            delta=d,
            improved=imp,
        )

    before_by_id = {st.id: st for st in before_chain.stages}
    upgrades: list[FidelityUpgradeRecord] = []
    for st in after_chain.stages:
        b_st = before_by_id.get(st.id)
        b_fid = b_st.fidelity.value if b_st is not None else "NONE"
        if b_fid != st.fidelity.value or st.evb_source_path is not None or st.evb_deembedded_thru is not None:
            upgrades.append(
                FidelityUpgradeRecord(
                    stage_id=st.id,
                    name=st.name or st.id,
                    before_fidelity=b_fid,
                    after_fidelity=st.fidelity.value,
                    evb_source_path=str(st.evb_source_path) if st.evb_source_path is not None else None,
                    thru_deembedded=st.evb_deembedded_thru is not None,
                )
            )

    def _wsig(w: AuditWarning) -> tuple[str, str | None]:
        return (w.code, w.stage_id)

    before_sigs = {_wsig(w): w for w in res_before.warnings}
    after_sigs = {_wsig(w): w for w in res_after.warnings}
    resolved_warnings = [w for sig, w in before_sigs.items() if sig not in after_sigs]
    new_warnings = [w for sig, w in after_sigs.items() if sig not in before_sigs]
    persistent_warnings = [w for sig, w in after_sigs.items() if sig in before_sigs]

    margin_deltas: dict[str, float] = {}
    if spec_limits:
        metric_map_before = {
            "NF_IEEE": float(np.nanmax(res_before.nf_ieee_db)),
            "G_T": float(np.nanmin(res_before.g_t_tot_db)),
            "T_sys": float(np.nanmax(res_before.t_sys_k)),
            "MDS": float(np.nanmax(res_before.mds_rbw_dbm)),
            "IIP3": float(np.nanmin(res_before.iip3_dbm)),
            "IIP2": float(np.nanmin(res_before.iip2_dbm)),
            "SFDR3": float(np.nanmin(res_before.sfdr3_thermal_db)),
        }
        metric_map_after = {
            "NF_IEEE": float(np.nanmax(res_after.nf_ieee_db)),
            "G_T": float(np.nanmin(res_after.g_t_tot_db)),
            "T_sys": float(np.nanmax(res_after.t_sys_k)),
            "MDS": float(np.nanmax(res_after.mds_rbw_dbm)),
            "IIP3": float(np.nanmin(res_after.iip3_dbm)),
            "IIP2": float(np.nanmin(res_after.iip2_dbm)),
            "SFDR3": float(np.nanmin(res_after.sfdr3_thermal_db)),
        }
        upper_bounded = {"NF_IEEE", "T_sys", "MDS"}
        for key, limit in spec_limits.items():
            if key not in metric_map_before:
                continue
            if key in upper_bounded:
                m_b = float(limit) - metric_map_before[key]
                m_a = float(limit) - metric_map_after[key]
            else:
                m_b = metric_map_before[key] - float(limit)
                m_a = metric_map_after[key] - float(limit)
            margin_deltas[key] = m_a - m_b

    evb_id = build_evaluation_identity(
        kind="evb_diff",
        chain=before_chain,
        freqs_hz=freqs,
        temp_c=temp_c,
        linearity_mode=mode,
        conservatism=conservatism,
        p_avail_s_dbm=max_blocker_dbm,
        scenario_label=f"{before_label} -> {after_label}",
        scenario_payload={"after_chain": after_chain.model_dump(mode="python")},
    )

    return EVBDiffResult(
        before_label=before_label,
        after_label=after_label,
        freqs_hz=freqs,
        before_result=res_before,
        after_result=res_after,
        chain_diff=chain_diff,
        metric_deltas=metric_deltas,
        fidelity_upgrades=upgrades,
        resolved_warnings=resolved_warnings,
        new_warnings=new_warnings,
        persistent_warnings=persistent_warnings,
        spec_margin_deltas=margin_deltas,
        eval_identity=evb_id,
    )


# ---------------------------------------------------------------------------
# Zero-Loss Session Export Helpers (docs/SPEC.md §9.3)
# ---------------------------------------------------------------------------
def _safe_py_ident(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


def _format_py_expr(obj: Any, *, engine_imports: set[str], extra_imports: set[str]) -> str:
    """Format a Python/Pydantic/NumPy/Enum/Path object as valid executable Python source."""
    if isinstance(obj, Enum):
        cls_name = type(obj).__name__
        engine_imports.add(cls_name)
        return f"{cls_name}.{obj.name}"
    if obj is None or isinstance(obj, (bool, int, str)):
        return repr(obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            return "float('nan')"
        if math.isinf(obj):
            return "float('inf')" if obj > 0 else "float('-inf')"
        return repr(obj)
    if isinstance(obj, complex):
        return repr(obj)
    if isinstance(obj, Path):
        extra_imports.add("from pathlib import Path")
        return f"Path({str(obj)!r})"
    if isinstance(obj, np.ndarray):
        extra_imports.add("import numpy as np")
        dtype_name = "np.complex128" if np.iscomplexobj(obj) else "float"
        return f"np.array({obj.tolist()!r}, dtype={dtype_name})"
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return _format_py_expr(obj.item(), engine_imports=engine_imports, extra_imports=extra_imports)
    if isinstance(obj, np.complexfloating):
        return repr(complex(obj))
    if isinstance(obj, BaseModel):
        cls_name = type(obj).__name__
        engine_imports.add(cls_name)
        defaults = type(obj).model_fields
        args: list[str] = []
        for fname, finfo in defaults.items():
            if fname == "kind":
                continue
            val = getattr(obj, fname)
            if val is None and finfo.default is None:
                continue
            if fname == "param_provenance" and not val:
                continue
            args.append(f"{fname}={_format_py_expr(val, engine_imports=engine_imports, extra_imports=extra_imports)}")
        return f"{cls_name}({', '.join(args)})"
    if isinstance(obj, dict):
        items = [
            f"{_format_py_expr(k, engine_imports=engine_imports, extra_imports=extra_imports)}: "
            f"{_format_py_expr(v, engine_imports=engine_imports, extra_imports=extra_imports)}"
            for k, v in obj.items()
        ]
        return "{" + ", ".join(items) + "}"
    if isinstance(obj, list):
        items = [_format_py_expr(v, engine_imports=engine_imports, extra_imports=extra_imports) for v in obj]
        return "[" + ", ".join(items) + "]"
    if isinstance(obj, tuple):
        items = [_format_py_expr(v, engine_imports=engine_imports, extra_imports=extra_imports) for v in obj]
        suffix = "," if len(items) == 1 else ""
        return "(" + ", ".join(items) + suffix + ")"
    return repr(obj)


def generate_override_snippet(
    baseline: Chain,
    current: Chain,
    *,
    chain_var: str = "chain",
    source_label: str | None = None,
) -> str:
    """Emit valid, compilable, executable Python reproducing ``current`` from ``baseline``."""
    engine_imports: set[str] = {"bypass_stage", "insert_stage", "replace_stage"}
    extra_imports: set[str] = set()
    base_digest, _ = build_chain_digest(baseline)
    ref_desc = source_label or baseline.name
    body_lines: list[str] = [
        f"# Native Python/Pydantic overrides relative to '{ref_desc}' (baseline digest={base_digest[:12]})",
    ]
    base_map = {st.id: st for st in baseline.stages}
    curr_ids = [st.id for st in current.stages]
    base_ids = [st.id for st in baseline.stages]

    # Removals
    removed = [sid for sid in base_ids if sid not in curr_ids]
    if removed:
        body_lines.append(
            f"{chain_var} = {chain_var}.model_copy(update={{\"stages\": "
            f"[s for s in {chain_var}.stages if s.id not in {removed!r}]}})"
        )

    # Additions (via insert_stage when anchored to a neighbor)
    for idx, st in enumerate(current.stages):
        if st.id in base_map:
            continue
        ctor = _format_py_expr(st, engine_imports=engine_imports, extra_imports=extra_imports)
        if idx + 1 < len(current.stages) and current.stages[idx + 1].id in base_map:
            anchor = current.stages[idx + 1].id
            body_lines.append(f"{chain_var} = insert_stage({chain_var}, {anchor!r}, {ctor})")
        elif idx > 0:
            anchor = current.stages[idx - 1].id
            body_lines.append(f"{chain_var} = insert_stage({chain_var}, {anchor!r}, {ctor}, after=True)")
        else:
            body_lines.append(
                f"{chain_var} = {chain_var}.model_copy(update={{\"stages\": [{ctor}, *{chain_var}.stages]}})"
            )

    # Reordering if shared order changed
    shared_base = [sid for sid in base_ids if sid in curr_ids]
    shared_curr = [sid for sid in curr_ids if sid in base_map]
    if shared_base != shared_curr:
        body_lines.append(f"_order = {curr_ids!r}")
        body_lines.append("_by_id = {s.id: s for s in " + chain_var + ".stages}")
        body_lines.append(
            f"{chain_var} = {chain_var}.model_copy(update={{\"stages\": [_by_id[i] for i in _order]}})"
        )

    # Parameter edits & bypass toggles on surviving stages
    for st in current.stages:
        if st.id not in base_map:
            continue
        base_st = base_map[st.id]
        if type(base_st) is not type(st):
            ctor = _format_py_expr(st, engine_imports=engine_imports, extra_imports=extra_imports)
            body_lines.append(f"{chain_var} = replace_stage({chain_var}, {st.id!r}, {ctor})")
            continue
        raw_updates: dict[str, Any] = {}
        for fname in type(st).model_fields:
            if fname == "kind":
                continue
            va = getattr(base_st, fname)
            vb = getattr(st, fname)
            if fname == "s_params":
                if (va is None) != (vb is None):
                    raw_updates[fname] = vb
                elif va is not None and vb is not None:
                    if not (
                        np.array_equal(va.freqs_hz, vb.freqs_hz)
                        and np.array_equal(va.s, vb.s)
                        and va.z0_ohm == vb.z0_ohm
                    ):
                        raw_updates[fname] = vb
                continue
            if va != vb:
                raw_updates[fname] = vb

        if "bypassed" in raw_updates:
            body_lines.append(f"{chain_var} = bypass_stage({chain_var}, {st.id!r}, bypassed={st.bypassed!r})")
        param_updates = {k: v for k, v in raw_updates.items() if k != "bypassed"}
        if param_updates:
            var_name = f"_s_{_safe_py_ident(st.id)}"
            if base_st.is_sparam_backed and not st.is_sparam_backed:
                # Explicitly detach S-parameter backing via .to_parametric(...) before scalar edits
                detached_ref = base_st.to_parametric()
                detach_overrides: dict[str, Any] = {}
                for fname in type(st).model_fields:
                    if fname in ("kind", "bypassed"):
                        continue
                    va_d = getattr(detached_ref, fname)
                    vb_d = getattr(st, fname)
                    if fname == "s_params":
                        if (va_d is None) != (vb_d is None):
                            detach_overrides[fname] = vb_d
                        continue
                    if va_d != vb_d:
                        detach_overrides[fname] = vb_d
                if detach_overrides:
                    kw_parts = [
                        f"{k}={_format_py_expr(v, engine_imports=engine_imports, extra_imports=extra_imports)}"
                        for k, v in detach_overrides.items()
                    ]
                    body_lines.append(
                        f"{var_name} = next(s for s in {chain_var}.stages if s.id == {st.id!r})"
                        f".to_parametric({', '.join(kw_parts)})"
                    )
                else:
                    body_lines.append(
                        f"{var_name} = next(s for s in {chain_var}.stages if s.id == {st.id!r}).to_parametric()"
                    )
            else:
                upd_expr = _format_py_expr(param_updates, engine_imports=engine_imports, extra_imports=extra_imports)
                body_lines.append(
                    f"{var_name} = next(s for s in {chain_var}.stages if s.id == {st.id!r})"
                    f".model_copy(update={upd_expr})"
                )
            body_lines.append(f"{chain_var} = replace_stage({chain_var}, {st.id!r}, {var_name})")

    # Chain-level / Antenna / ADC updates
    chain_updates: dict[str, Any] = {}
    for f_name in ("name", "rbw_hz", "rtbw_hz", "snr_min_db"):
        if getattr(baseline, f_name) != getattr(current, f_name):
            chain_updates[f_name] = getattr(current, f_name)
    if baseline.antenna != current.antenna:
        chain_updates["antenna"] = current.antenna
    if baseline.adc != current.adc:
        chain_updates["adc"] = current.adc
    if chain_updates:
        upd_expr = _format_py_expr(chain_updates, engine_imports=engine_imports, extra_imports=extra_imports)
        body_lines.append(f"{chain_var} = {chain_var}.model_copy(update={upd_expr})")

    if len(body_lines) == 1:
        body_lines.append("# No changes relative to baseline.")

    header_lines: list[str] = []
    for imp in sorted(extra_imports):
        header_lines.append(imp)
    header_lines.append(f"from corede.engine import {', '.join(sorted(engine_imports))}")
    header_lines.append("")
    return "\n".join([*header_lines, *body_lines])


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, np.complexfloating):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, complex):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, BaseModel):
        return _json_safe(obj.model_dump(mode="python"))
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _json_restore(obj: Any) -> Any:
    """Inverse of ``_json_safe`` restoring complex scalars and inline S-parameter arrays."""
    if isinstance(obj, dict):
        if set(obj.keys()) == {"real", "imag"} and isinstance(obj["real"], (int, float)) and isinstance(obj["imag"], (int, float)):
            return complex(float(obj["real"]), float(obj["imag"]))
        restored = {k: _json_restore(v) for k, v in obj.items()}
        # Restore InlineSParams / InlineS1P numpy array fields cleanly
        if "freqs_hz" in restored and "s" in restored and isinstance(restored["freqs_hz"], list):
            restored["freqs_hz"] = np.asarray(restored["freqs_hz"], dtype=float)
            restored["s"] = np.asarray(restored["s"], dtype=np.complex128)
        elif "freqs_hz" in restored and "s11" in restored and isinstance(restored["freqs_hz"], list):
            restored["freqs_hz"] = np.asarray(restored["freqs_hz"], dtype=float)
            restored["s11"] = np.asarray(restored["s11"], dtype=np.complex128)
        return restored
    if isinstance(obj, list):
        return [_json_restore(v) for v in obj]
    return obj


def export_chain_sidecar_json(
    chain: Chain,
    *,
    diff: ChainDiffResult | None = None,
    eval_conditions: dict[str, Any] | None = None,
) -> str:
    """Serialize a Chain (including inline complex S-params) and optional diff/conditions to JSON.

    This is the canonical lossless round-trip export format (paired with
    ``load_chain_sidecar_json``), preserving topology edits, inline complex S-parameters,
    tolerances, provenance, and chain-level RBW/RTBW/SNR settings.
    """
    stamps = collect_chain_file_stamps(chain)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "sidecar_kind": "chain_sidecar_with_external_references",
        "chain": _json_safe(chain.model_dump(mode="python")),
        "external_artifacts": [s.model_dump() for s in stamps],
    }
    if eval_conditions is not None:
        payload["eval_conditions"] = _json_safe(eval_conditions)
    if diff is not None:
        payload["diff_summary"] = {
            "ref_freq_hz": float(diff.freqs_hz[diff.ref_freq_idx]),
            "baseline_supported_span_hz": diff.baseline_supported_span_hz,
            "common_freq_span_hz": diff.common_freq_span_hz,
            "rf_comparison_available": diff.ref_freq_baseline_in_scope,
            "added_ids": diff.added_ids,
            "removed_ids": diff.removed_ids,
            "bypassed_ids": diff.bypassed_ids,
            "reordered_ids": diff.reordered_ids,
            "modified_ids": diff.modified_ids,
            "summary_deltas": _json_safe({
                k: v.model_dump() for k, v in diff.summary_deltas.items()
                if diff.ref_freq_baseline_in_scope or k in ("dc_power_w", "cost_usd")
            }),
        }
    return json.dumps(payload, indent=2, sort_keys=True)


def load_chain_sidecar_json(json_text: str | Path) -> tuple[Chain, dict[str, Any]]:
    """Deserialize a JSON sidecar created by ``export_chain_sidecar_json`` back into a ``Chain``.

    Restores inline complex S-parameters (``InlineSParams`` / ``InlineS1P``), nested
    ``SwitchedBank`` branches, tolerances, provenance, and chain-level settings losslessly.
    Returns ``(chain, metadata)`` where ``metadata`` holds ``schema_version``,
    ``eval_conditions``, and ``diff_summary`` when present.
    """
    raw_str = (
        json_text.read_text(encoding="utf-8")
        if isinstance(json_text, Path)
        else str(json_text)
    )
    parsed = json.loads(raw_str)
    if isinstance(parsed, dict):
        if "chain" in parsed:
            meta = {k: v for k, v in parsed.items() if k != "chain"}
            if meta.get("eval_conditions") is not None and not isinstance(meta["eval_conditions"], dict):
                raise ValueError("Sidecar eval_conditions must be a JSON object.")
            return Chain.model_validate(_json_restore(parsed["chain"])), meta
        if "name" in parsed and "stages" in parsed:
            return Chain.model_validate(_json_restore(parsed)), {}
    raise ValueError("Sidecar JSON must be a chain object or an object containing a 'chain' key.")
