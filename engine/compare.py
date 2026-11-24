"""ID-aligned A/B architecture diffing, 1D parametric sweeps, and override export.

Implements SPEC_v10 Section 3.7 (Phase 1):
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

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from engine.budget import SystemBudget
from engine.cascade import CascadeResult, dbm_to_w, evaluate_cascade, w_to_dbm
from engine.models import Chain, RequirementSpec, RFNode, replace_stage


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


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _chain_dc_power_w(chain: Chain) -> float:
    return float(
        sum(st.dc_power_w for st in chain.stages if not st.bypassed)
        + (chain.antenna.dc_power_w if chain.antenna else 0.0)
        + (chain.adc.dc_power_w if chain.adc else 0.0)
    )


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
        if va != vb:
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
    p_in_blocker_dbm = max_blocker_dbm + g_t_in_db

    p1db_margin_db: float | None = None
    p1db_50 = getattr(st, "p1db_dbm", None)
    if p1db_50 is not None and not st.bypassed:
        mismatch_50 = max(1.0 - abs(res.s11_stage[idx, f_idx]) ** 2, 1e-30)
        p1db_del_dbm = float(w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50))
        p1db_margin_db = p1db_del_dbm - p_in_blocker_dbm

    nf_pct = float(res.nf_contrib_pct[idx, f_idx]) if np.isfinite(res.nf_contrib_pct[idx, f_idx]) else None
    tsys_pct = float(res.t_sys_contrib_pct[idx, f_idx]) if np.isfinite(res.t_sys_contrib_pct[idx, f_idx]) else None
    iip3_pct = float(res.iip3_contrib_pct[idx, f_idx]) if np.isfinite(res.iip3_contrib_pct[idx, f_idx]) else None
    dc_w = 0.0 if st.bypassed else float(st.dc_power_w)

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
) -> ChainDiffResult:
    """Compare two RF receiver chains strictly by unique ``node.id`` (SPEC_v10 §3.7).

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
    )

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
    summary_deltas = {
        "g_t_tot_db": _make_metric_delta("G_T", "dB", float(res_a.g_t_tot_db[f]), float(res_b.g_t_tot_db[f]), higher_is_better=None),
        "g_a_tot_db": _make_metric_delta("G_A", "dB", float(res_a.g_a_tot_db[f]), float(res_b.g_a_tot_db[f]), higher_is_better=None),
        "nf_ieee_db": _make_metric_delta("NF", "dB", float(res_a.nf_ieee_db[f]), float(res_b.nf_ieee_db[f]), higher_is_better=False),
        "t_sys_k": _make_metric_delta("T_sys", "K", float(res_a.t_sys_k[f]), float(res_b.t_sys_k[f]), higher_is_better=False),
        "mds_rbw_dbm": _make_metric_delta("MDS", "dBm", float(res_a.mds_rbw_dbm[f]), float(res_b.mds_rbw_dbm[f]), higher_is_better=False),
        "iip3_dbm": _make_metric_delta("IIP3", "dBm", float(res_a.iip3_dbm[f]), float(res_b.iip3_dbm[f]), higher_is_better=True),
        "iip2_dbm": _make_metric_delta("IIP2", "dBm", float(res_a.iip2_dbm[f]), float(res_b.iip2_dbm[f]), higher_is_better=True),
        "sfdr3_thermal_db": _make_metric_delta("SFDR3", "dB", float(res_a.sfdr3_thermal_db[f]), float(res_b.sfdr3_thermal_db[f]), higher_is_better=True),
        "sfdr2_thermal_db": _make_metric_delta("SFDR2", "dB", float(res_a.sfdr2_thermal_db[f]), float(res_b.sfdr2_thermal_db[f]), higher_is_better=True),
        "dc_power_w": _make_metric_delta("DC Power", "W", _chain_dc_power_w(chain_a), _chain_dc_power_w(chain_b), higher_is_better=False),
        "cost_usd": _make_metric_delta("Cost", "USD", _chain_cost_usd(chain_a), _chain_cost_usd(chain_b), higher_is_better=False),
    }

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
    )


# ---------------------------------------------------------------------------
# 1D Parametric Sweep (Native Pydantic .model_copy)
# ---------------------------------------------------------------------------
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
        return chain.model_copy(update={field: value}), temp_c
    if target == "antenna":
        if chain.antenna is None:
            raise ValueError("Cannot sweep 'antenna.*' when Chain.antenna is None.")
        return chain.model_copy(update={"antenna": chain.antenna.model_copy(update={field: value})}), temp_c
    if target == "adc":
        if chain.adc is None:
            raise ValueError("Cannot sweep 'adc.*' when Chain.adc is None.")
        return chain.model_copy(update={"adc": chain.adc.model_copy(update={field: value})}), temp_c

    stage = next((st for st in chain.stages if st.id == target), None)
    if stage is None:
        raise KeyError(f"Target stage '{target}' not found in Chain '{chain.name}'.")
    updated_stage = stage.model_copy(update={field: value})
    return replace_stage(chain, target, updated_stage), temp_c


def sweep(
    chain: Chain,
    param_path: str | tuple[str, str],
    values: Sequence[float] | np.ndarray,
    freqs_hz: np.ndarray,
    *,
    max_blocker_dbm: float = -30.0,
    linearity_mode: Literal["coherent", "incoherent"] = "coherent",
    temp_c: float | None = None,
    spec: RequirementSpec | None = None,
    budget: SystemBudget | None = None,
    **eval_kwargs: Any,
) -> Sweep1DResult:
    """Evaluate a 1D parametric trade sweep using native Pydantic .model_copy(update=...).

    Inherits ``RFNode.model_copy``'s typed ``.s2p`` guard: attempting to sweep scalar
    ``gain_db`` on an ``.s2p``-backed stage raises ``ValueError``, while sweeping
    ``gain_delta_db`` scales ``S21(f)`` cleanly.
    """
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

    for idx, val in enumerate(vals):
        mutated_chain, eff_temp = _apply_param_override(chain, param_path, float(val), temp_c)
        res = evaluate_cascade(
            mutated_chain,
            freqs,
            p_avail_s_dbm=max_blocker_dbm,
            linearity_mode=linearity_mode,
            temp_c=eff_temp,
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

        # Worst-case stage delivered P1dB margin across stages at each frequency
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

    feasible_mask: np.ndarray | None = None
    if spec is not None or budget is not None:
        mask = np.isfinite(nf_ieee_db) & (min_p1db_margin_db >= 0.0)
        if spec is not None:
            mask &= sfdr3_thermal_db >= spec.sfdr3_db
            mask &= sfdr2_thermal_db >= spec.sfdr2_db
            if spec.target_mds_dbm is not None:
                mask &= mds_rbw_dbm <= spec.target_mds_dbm
            if spec.max_dc_power_w is not None:
                mask &= (dc_power_w[:, None] <= spec.max_dc_power_w)
        if budget is not None and len(budget.bands) > 0:
            # Interpolate first matching band budget onto sweep frequencies
            band = next(iter(budget.bands.values()))
            if np.any(np.isfinite(band.max_nf_db)):
                max_nf_interp = np.interp(freqs, band.freqs_hz, np.nan_to_num(band.max_nf_db, nan=100.0))
                mask &= nf_ieee_db <= max_nf_interp[None, :]
            min_iip3_interp = np.interp(freqs, band.freqs_hz, band.min_iip3_dbm)
            mask &= iip3_dbm >= min_iip3_interp[None, :]
            if band.g_min_db is not None and band.g_max_db is not None:
                g_min_interp = np.interp(freqs, band.freqs_hz, band.g_min_db)
                g_max_interp = np.interp(freqs, band.freqs_hz, band.g_max_db)
                mask &= (g_t_tot_db >= g_min_interp[None, :]) & (g_t_tot_db <= g_max_interp[None, :])
        feasible_mask = mask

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
    )


# ---------------------------------------------------------------------------
# Zero-Loss Session Export Helpers (SPEC_v10 §2 / §3.8)
# ---------------------------------------------------------------------------
def generate_override_snippet(
    baseline: Chain,
    current: Chain,
    *,
    chain_var: str = "chain",
) -> str:
    """Emit executable Python using native list helpers and Pydantic .model_copy(update=...)."""
    lines: list[str] = [
        "from engine import bypass_stage, insert_stage, replace_stage",
        "",
        f"# Native Python/Pydantic overrides relative to '{baseline.name}'",
    ]
    base_map = {st.id: st for st in baseline.stages}
    curr_ids = [st.id for st in current.stages]
    base_ids = [st.id for st in baseline.stages]

    # Removals
    removed = [sid for sid in base_ids if sid not in curr_ids]
    if removed:
        lines.append(
            f"{chain_var} = {chain_var}.model_copy(update={{\"stages\": "
            f"[s for s in {chain_var}.stages if s.id not in {removed!r}]}})"
        )

    # Additions (via insert_stage when anchored to a neighbor)
    for idx, st in enumerate(current.stages):
        if st.id in base_map:
            continue
        cls_name = type(st).__name__
        kwargs = st.model_dump(exclude={"s_params", "kind"})
        if kwargs.get("s2p_path") is not None:
            kwargs["s2p_path"] = str(kwargs["s2p_path"])
        arg_str = ", ".join(f"{k}={v!r}" for k, v in kwargs.items() if v is not None)
        ctor = f"{cls_name}({arg_str})"
        if idx + 1 < len(current.stages) and current.stages[idx + 1].id in base_map:
            anchor = current.stages[idx + 1].id
            lines.append(f"{chain_var} = insert_stage({chain_var}, {anchor!r}, {ctor})")
        elif idx > 0:
            anchor = current.stages[idx - 1].id
            lines.append(f"{chain_var} = insert_stage({chain_var}, {anchor!r}, {ctor}, after=True)")
        else:
            lines.append(
                f"{chain_var} = {chain_var}.model_copy(update={{\"stages\": [{ctor}, *{chain_var}.stages]}})"
            )

    # Reordering if shared order changed
    shared_base = [sid for sid in base_ids if sid in curr_ids]
    shared_curr = [sid for sid in curr_ids if sid in base_map]
    if shared_base != shared_curr:
        lines.append(f"_order = {curr_ids!r}")
        lines.append("_by_id = {s.id: s for s in " + chain_var + ".stages}")
        lines.append(f"{chain_var} = {chain_var}.model_copy(update={{\"stages\": [_by_id[i] for i in _order]}})")

    # Parameter edits & bypass toggles on surviving stages
    for st in current.stages:
        if st.id not in base_map:
            continue
        diffs = _node_changed_params(base_map[st.id], st)
        if "bypassed" in diffs:
            lines.append(f"{chain_var} = bypass_stage({chain_var}, {st.id!r}, bypassed={st.bypassed!r})")
        param_updates = {k: v[1] for k, v in diffs.items() if k != "bypassed"}
        if param_updates:
            lines.append(
                f"_s_{st.id} = next(s for s in {chain_var}.stages if s.id == {st.id!r})"
                f".model_copy(update={param_updates!r})"
            )
            lines.append(f"{chain_var} = replace_stage({chain_var}, {st.id!r}, _s_{st.id})")

    # Chain-level / Antenna / ADC updates
    chain_updates: dict[str, Any] = {}
    for f_name in ("rbw_hz", "rtbw_hz", "snr_min_db"):
        if getattr(baseline, f_name) != getattr(current, f_name):
            chain_updates[f_name] = getattr(current, f_name)
    if chain_updates:
        lines.append(f"{chain_var} = {chain_var}.model_copy(update={chain_updates!r})")

    if len(lines) == 3:
        lines.append("# No changes relative to baseline.")
    return "\n".join(lines)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, complex):
        return {"real": obj.real, "imag": obj.imag}
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def export_chain_sidecar_json(
    chain: Chain,
    *,
    diff: ChainDiffResult | None = None,
) -> str:
    """Serialize a Chain (and optional A/B summary deltas) to deterministic JSON."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "chain": _json_safe(chain.model_dump(mode="python")),
    }
    if diff is not None:
        payload["diff_summary"] = {
            "ref_freq_hz": float(diff.freqs_hz[diff.ref_freq_idx]),
            "added_ids": diff.added_ids,
            "removed_ids": diff.removed_ids,
            "bypassed_ids": diff.bypassed_ids,
            "reordered_ids": diff.reordered_ids,
            "modified_ids": diff.modified_ids,
            "summary_deltas": {k: v.model_dump() for k, v in diff.summary_deltas.items()},
        }
    return json.dumps(payload, indent=2, sort_keys=True)
