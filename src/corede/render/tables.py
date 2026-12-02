"""First-class Stage Power & Closed-Sum Bottleneck Table (Phase 1).

Implements docs/SPEC.md §§5–6 and 10.1:
- Per-stage Fidelity, P_in (MDS), P_in (Max Blocker), P_out (Max Blocker),
  P1dB Margin, P_max_CW Margin, V_peak / I_RMS Stress, closed-sum NF Contrib %
  (with Image-Band Folded Noise row), T_sys Contrib % (with External Antenna T_ant
  row), mode-consistent IIP3 Contrib %, Cum G_T, Cum NF, Cum IIP3, and DC Power.
- ID-aligned inline deltas when comparing against a baseline via ChainDiffResult.
- 100% UI-independent (zero nicegui imports).
"""

from __future__ import annotations

import html
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from corede.engine.budget import SupplyRailRollup
from corede.engine.cascade import CascadeResult, dbm_to_w, lin_to_db, w_to_dbm
from corede.engine.compare import ChainDiffResult, StageDiff
from corede.engine.models import Chain, Mixer
from corede.engine.sparam import stage_to_sparams


# ---------------------------------------------------------------------------
# Table Row & Container Models
# ---------------------------------------------------------------------------
class StageTableRow(BaseModel):
    """Structured row for Stage Power & Dual Bottleneck Tables."""

    row_kind: Literal["stage", "removed_stage", "antenna_noise", "image_noise", "adc", "total"]
    stage_id: str
    label: str
    kind: str
    fidelity: str
    diff_status: str | None = None
    g_a_db: float | None = None
    nf_db: float | None = None
    delta_gt_db: float | None = None
    is_reflective_stopband: bool = False
    oscillation_hazard: bool = False
    p_in_mds_dbm: float | None = None
    p_in_blocker_dbm: float | None = None
    p_out_blocker_dbm: float | None = None
    p1db_margin_db: float | None = None
    p_max_cw_margin_db: float | None = None
    p1db_corner_c: float | None = None
    pmax_corner_c: float | None = None
    vi_corner_c: float | None = None
    v_peak_v: float | None = None
    i_rms_a: float | None = None
    stress_text: str = "-"
    nf_contrib_pct: float | None = None
    t_sys_contrib_pct: float | None = None
    iip3_contrib_pct: float | None = None
    cum_gt_db: float | None = None
    cum_nf_db: float | None = None
    cum_iip3_dbm: float | None = None
    dc_power_w: float | None = None
    deltas: dict[str, float] = Field(default_factory=dict)
    delta_labels: dict[str, str] = Field(default_factory=dict)


class StageTableData(BaseModel):
    """Complete Stage Power & Closed-Sum Bottleneck Table payload."""

    freq_hz: float
    max_blocker_dbm: float
    linearity_mode: str
    has_diff: bool = False
    multi_corner: bool = False
    evaluated_temp_corners_c: tuple[float, ...] = (25.0,)
    columns: list[dict[str, Any]]
    rows: list[StageTableRow]
    total_nf_contrib_pct: float
    total_t_sys_contrib_pct: float
    total_iip3_contrib_pct: float

    def to_dict_rows(self) -> list[dict[str, Any]]:
        """Format rows as plain dictionaries suitable for NiceGUI QTable or CSV."""
        out: list[dict[str, Any]] = []
        show_corner = self.multi_corner
        for r in self.rows:
            is_rem = r.row_kind == "removed_stage"
            rem_sfx = " (A only)" if is_rem else ""

            def _fmt_rem(val: float | None, fmt: str, delta_lbl: str | None = None) -> str:
                if is_rem:
                    base = _fmt_num(val, fmt)
                    return f"{base}{rem_sfx}" if base != "-" else "-"
                return _fmt_with_delta(val, delta_lbl, fmt)

            def _fmt_mgn(val: float | None, corner_c: float | None) -> str:
                base = _fmt_num(val, "{:+.2f}")
                if base == "-":
                    return "OSC" if r.oscillation_hazard else "-"
                if show_corner and corner_c is not None and math.isfinite(corner_c):
                    return f"{base} @{corner_c:+.0f}C"
                return base

            stress_str = r.stress_text
            if show_corner and stress_str != "-" and r.vi_corner_c is not None and math.isfinite(r.vi_corner_c):
                stress_str = f"{stress_str} @{r.vi_corner_c:+.0f}C"

            out.append(
                {
                    "row_kind": r.row_kind,
                    "stage_id": r.stage_id,
                    "stage": r.label,
                    "kind": r.kind if r.row_kind in ("stage", "removed_stage", "adc") else "-",
                    "g_a": _fmt_num(r.g_a_db, "{:+.2f}"),
                    "nf": _fmt_num(r.nf_db, "{:.2f}"),
                    "diff_status": r.diff_status or "",
                    "fidelity": r.fidelity,
                    "p_in_mds": _fmt_num(r.p_in_mds_dbm, "{:.2f}"),
                    "p_in_blocker": _fmt_num(r.p_in_blocker_dbm, "{:.2f}"),
                    "p_out_blocker": _fmt_num(r.p_out_blocker_dbm, "{:.2f}"),
                    "p1db_margin": _fmt_mgn(r.p1db_margin_db, r.p1db_corner_c),
                    "p_max_cw_margin": _fmt_mgn(r.p_max_cw_margin_db, r.pmax_corner_c),
                    "vi_stress": stress_str,
                    "nf_contrib": _fmt_rem(r.nf_contrib_pct, "{:.1f}%", r.delta_labels.get("nf_contrib_pct")),
                    "t_sys_contrib": _fmt_rem(
                        r.t_sys_contrib_pct, "{:.1f}%", r.delta_labels.get("t_sys_contrib_pct")
                    ),
                    "iip3_contrib": _fmt_rem(
                        r.iip3_contrib_pct, "{:.1f}%", r.delta_labels.get("iip3_contrib_pct")
                    ),
                    "cum_gt": _fmt_rem(r.cum_gt_db, "{:+.2f}", r.delta_labels.get("cum_gt_db")),
                    "cum_nf": _fmt_rem(r.cum_nf_db, "{:.2f}", r.delta_labels.get("cum_nf_db")),
                    "cum_iip3": _fmt_rem(r.cum_iip3_dbm, "{:+.2f}", r.delta_labels.get("cum_iip3_dbm")),
                    "dc_power": (
                        f"{_fmt_num(r.dc_power_w, '{:.2f}')}{rem_sfx}"
                        if is_rem and _fmt_num(r.dc_power_w, "{:.2f}") != "-"
                        else _fmt_num(r.dc_power_w, "{:.2f}")
                    ),
                    # Numeric sort keys for tabular UIs
                    "_sort_nf_pct": r.nf_contrib_pct if (r.nf_contrib_pct is not None and not is_rem) else -1e9,
                    "_sort_tsys_pct": r.t_sys_contrib_pct if (r.t_sys_contrib_pct is not None and not is_rem) else -1e9,
                    "_sort_iip3_pct": r.iip3_contrib_pct if (r.iip3_contrib_pct is not None and not is_rem) else -1e9,
                    "_sort_p1db_mgn": r.p1db_margin_db if r.p1db_margin_db is not None else 1e9,
                }
            )
        return out


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def _fmt_num(val: float | None, fmt: str) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return fmt.format(val)


def _fmt_with_delta(val: float | None, delta_str: str | None, fmt: str) -> str:
    base = _fmt_num(val, fmt)
    if delta_str and base != "-":
        return f"{base} ({delta_str})"
    return base


def _fmt_stress(v_peak_v: float | None, i_rms_a: float | None) -> str:
    if v_peak_v is None or i_rms_a is None:
        return "-"
    if not (math.isfinite(v_peak_v) and math.isfinite(i_rms_a)):
        return "-"
    v_str = f"{v_peak_v:.3f} Vpk" if v_peak_v >= 0.05 else f"{v_peak_v * 1e3:.2f} mVpk"
    i_str = f"{i_rms_a * 1e3:.2f} mArms" if i_rms_a < 0.5 else f"{i_rms_a:.3f} A_rms"
    return f"{v_str} / {i_str}"


def _resolve_blocker_vi_scale(
    chain: Chain,
    result: CascadeResult,
    freq_idx: int,
    max_blocker_dbm: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return engine-owned (|V_port_stage|, I_RMS_stage, blocker_shift_db) at ``max_blocker_dbm``.

    Never invokes an unparameterized fallback cascade (which would drop temperature corners,
    conservatism, or source/load termination conditions).
    """
    n_stages = len(chain.stages)
    if n_stages == 0:
        return np.empty((0,), dtype=float), np.empty((0,), dtype=float), 0.0

    eval_p_dbm: float | None = (
        float(result.eval_identity.p_avail_s_dbm)
        if (result.eval_identity is not None and result.eval_identity.p_avail_s_dbm is not None)
        else None
    )
    if eval_p_dbm is None:
        if np.isfinite(result.g_t_tot[freq_idx]) and result.g_t_tot[freq_idx] > 1e-25:
            p_eval_w = float(result.p_del_load_w[freq_idx] / result.g_t_tot[freq_idx])
            if p_eval_w > 0.0 and math.isfinite(p_eval_w):
                eval_p_dbm = float(w_to_dbm(p_eval_w))
        else:
            for k in range(n_stages):
                gt_k = result.g_t_cum_to_stage[k, freq_idx]
                if np.isfinite(gt_k) and gt_k > 1e-25:
                    p_eval_w = float(result.p_del_stage_w[k, freq_idx] / gt_k)
                    if p_eval_w > 0.0 and math.isfinite(p_eval_w):
                        eval_p_dbm = float(w_to_dbm(p_eval_w))
                        break

    blocker_shift_db = (float(max_blocker_dbm) - eval_p_dbm) if eval_p_dbm is not None else 0.0
    scale = 10.0 ** (blocker_shift_db / 20.0)

    if result.stage_v_peak_v is not None and result.stage_i_rms_a is not None:
        v_peak = np.asarray(result.stage_v_peak_v[:, freq_idx], dtype=float) * scale
        i_rms = np.asarray(result.stage_i_rms_a[:, freq_idx], dtype=float) * scale
        return v_peak, i_rms, blocker_shift_db

    if eval_p_dbm is not None:
        v_peak = np.abs(result.v_port_stage[:, freq_idx]) * scale
        i_rms = (np.abs(result.i_port_stage[:, freq_idx]) * scale) / math.sqrt(2.0)
        return v_peak, i_rms, blocker_shift_db

    nan_arr = np.full((n_stages,), np.nan, dtype=float)
    return nan_arr, nan_arr.copy(), 0.0


# ---------------------------------------------------------------------------
# Table Builder
# ---------------------------------------------------------------------------
def build_stage_table(
    chain: Chain,
    result: CascadeResult,
    *,
    freq_idx: int = 0,
    max_blocker_dbm: float = -30.0,
    diff_result: ChainDiffResult | None = None,
) -> StageTableData:
    """Build the first-class Stage Power & Closed-Sum Bottleneck Table.

    docs/SPEC.md §§5–6 and 10.1:
    - ``P_in (MDS)`` and ``P_in (Max Blocker)`` use ``g_t_cum_to_stage[k]``.
    - ``P_out (Max Blocker)`` and ``Cum G_T`` use ``g_t_cum_to_stage[k+1]``
      (or ``g_t_tot`` for the final stage), preventing off-by-one shift.
    - Prepends ``External Antenna T_ant`` row so ``T_sys Contrib %`` closes to 100%.
    - Appends ``Image-Band Folded Noise`` row on Single-Superhets so ``NF Contrib %``
      and ``T_sys Contrib %`` both close to 100%.
    """
    n_freq = result.freqs_rf_hz.size
    if not (0 <= freq_idx < n_freq):
        raise IndexError(f"freq_idx={freq_idx} out of range for {n_freq} frequencies.")

    freq_hz = float(result.freqs_rf_hz[freq_idx])
    compare_rf = diff_result is not None and diff_result.can_compare_rf_at(freq_hz)
    n_stages = len(chain.stages)
    mds_in_dbm = float(result.mds_rbw_dbm[freq_idx])
    v_peak_arr, i_rms_arr, blocker_shift_db = _resolve_blocker_vi_scale(chain, result, freq_idx, max_blocker_dbm)
    osc_here = bool(result.oscillation_hazard_mask[freq_idx])
    multi_corner = len(result.evaluated_temp_corners_c) > 1

    diff_by_id: dict[str, StageDiff] = {}
    if diff_result is not None:
        diff_by_id = {sd.stage_id: sd for sd in diff_result.stage_diffs}

    columns = [
        {"name": "stage", "label": "Stage", "field": "stage", "align": "left", "sortable": True},
        {"name": "kind", "label": "Kind", "field": "kind", "align": "left", "sortable": True},
        {"name": "g_a", "label": "G_A (dB)", "field": "g_a", "align": "right"},
        {"name": "nf", "label": "NF (dB)", "field": "nf", "align": "right"},
        {"name": "fidelity", "label": "Fidelity", "field": "fidelity", "align": "center", "sortable": True},
        {"name": "p_in_mds", "label": "P_in MDS (dBm)", "field": "p_in_mds", "align": "right"},
        {"name": "p_in_blocker", "label": "P_in Blk (dBm)", "field": "p_in_blocker", "align": "right"},
        {"name": "p_out_blocker", "label": "P_out Blk (dBm)", "field": "p_out_blocker", "align": "right"},
        {"name": "p1db_margin", "label": "P1dB Mgn (dB)", "field": "p1db_margin", "align": "right"},
        {"name": "p_max_cw_margin", "label": "Pmax Mgn (dB)", "field": "p_max_cw_margin", "align": "right"},
        {"name": "vi_stress", "label": "Vpk / Irms Stress", "field": "vi_stress", "align": "right"},
        {"name": "nf_contrib", "label": "NF %", "field": "nf_contrib", "align": "right"},
        {"name": "t_sys_contrib", "label": "T_sys %", "field": "t_sys_contrib", "align": "right"},
        {"name": "iip3_contrib", "label": "IIP3 %", "field": "iip3_contrib", "align": "right"},
        {"name": "cum_gt", "label": "Cum G_T (dB)", "field": "cum_gt", "align": "right"},
        {"name": "cum_nf", "label": "Cum NF (dB)", "field": "cum_nf", "align": "right"},
        {"name": "cum_iip3", "label": "Cum IIP3 (dBm)", "field": "cum_iip3", "align": "right"},
        {"name": "dc_power", "label": "DC (W)", "field": "dc_power", "align": "right"},
    ]

    rows: list[StageTableRow] = []

    # 1. External Antenna T_ant row (closes T_sys Contrib % to 100%)
    ant_tsys_pct = (
        float(result.antenna_t_sys_contrib_pct[freq_idx])
        if np.isfinite(result.antenna_t_sys_contrib_pct[freq_idx])
        else 0.0
    )
    ant_deltas: dict[str, float] = {}
    ant_delta_labels: dict[str, str] = {}
    if compare_rf and diff_result is not None and np.isfinite(diff_result.result_a.antenna_t_sys_contrib_pct[freq_idx]):
        d_ant = ant_tsys_pct - float(diff_result.result_a.antenna_t_sys_contrib_pct[freq_idx])
        ant_deltas["t_sys_contrib_pct"] = d_ant
        ant_delta_labels["t_sys_contrib_pct"] = f"{d_ant:+.1f}%"

    rows.append(
        StageTableRow(
            row_kind="antenna_noise",
            stage_id="__antenna_noise__",
            label="External Antenna T_ant",
            kind="antenna",
            fidelity=chain.antenna.fidelity.value if chain.antenna else "IEEE_290K",
            t_sys_contrib_pct=ant_tsys_pct,
            deltas=ant_deltas,
            delta_labels=ant_delta_labels,
        )
    )

    total_nf_pct = 0.0
    total_tsys_pct = ant_tsys_pct
    total_iip3_pct = 0.0
    total_dc_w = (
        (chain.antenna.effective_dc_power_w() if chain.antenna else 0.0)
        + (chain.adc.effective_dc_power_w() if chain.adc else 0.0)
    )

    def _build_stage_row(k: int) -> StageTableRow:
        nonlocal total_nf_pct, total_tsys_pct, total_iip3_pct, total_dc_w
        st = chain.stages[k]
        if result.g_a_stage_db is not None:
            raw_ga = float(result.g_a_stage_db[k, freq_idx])
        else:
            raw_ga = float(lin_to_db(result.g_a_stage[k, freq_idx]))
        ga_db_val = raw_ga if math.isfinite(raw_ga) else None

        te_stage_val = (
            float(result.t_e_stage_k[k, freq_idx])
            if (result.t_e_stage_k is not None and k < result.t_e_stage_k.shape[0])
            else float("nan")
        )
        nf_db_val = (
            float(10.0 * math.log10(1.0 + te_stage_val / 290.0))
            if (math.isfinite(te_stage_val) and te_stage_val >= 0.0)
            else None
        )

        gt_in_lin = float(result.g_t_cum_to_stage[k, freq_idx])
        gt_in_db = float(lin_to_db(gt_in_lin)) if np.isfinite(gt_in_lin) and gt_in_lin > 0.0 else float("nan")
        gt_out_lin = (
            float(result.g_t_cum_to_stage[k + 1, freq_idx])
            if (k + 1) < n_stages
            else float(result.g_t_tot[freq_idx])
        )
        gt_out_db = float(lin_to_db(gt_out_lin)) if np.isfinite(gt_out_lin) and gt_out_lin > 0.0 else float("nan")

        p_in_mds = mds_in_dbm + gt_in_db if (math.isfinite(gt_in_db) and math.isfinite(mds_in_dbm)) else None
        if result.stage_p_in_blocker_dbm is not None:
            raw_pin = float(result.stage_p_in_blocker_dbm[k, freq_idx]) + blocker_shift_db
            p_in_blk = raw_pin if math.isfinite(raw_pin) else None
        else:
            p_in_blk = max_blocker_dbm + gt_in_db if math.isfinite(gt_in_db) else None

        if result.stage_p_out_blocker_dbm is not None:
            raw_pout = float(result.stage_p_out_blocker_dbm[k, freq_idx]) + blocker_shift_db
            p_out_blk = raw_pout if math.isfinite(raw_pout) else None
        else:
            p_out_blk = max_blocker_dbm + gt_out_db if math.isfinite(gt_out_db) else None

        p1db_margin: float | None = None
        if result.stage_p1db_margin_db is not None:
            raw_p1 = float(result.stage_p1db_margin_db[k, freq_idx]) - blocker_shift_db
            p1db_margin = raw_p1 if math.isfinite(raw_p1) else None
        else:
            p1db_50 = getattr(st, "p1db_dbm", None)
            if p1db_50 is not None and not st.bypassed and p_in_blk is not None:
                mismatch_50 = 1.0 - abs(result.s11_stage[k, freq_idx]) ** 2
                if math.isfinite(mismatch_50) and mismatch_50 > 0.0:
                    p1db_del_dbm = float(w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50))
                    p1db_margin = p1db_del_dbm - p_in_blk

        pmax_margin: float | None = None
        if result.stage_p_max_cw_margin_db is not None:
            raw_pm = float(result.stage_p_max_cw_margin_db[k, freq_idx]) - blocker_shift_db
            pmax_margin = raw_pm if math.isfinite(raw_pm) else None
        else:
            p_max_cw = getattr(st, "p_max_cw_dbm", None)
            if p_max_cw is not None and not st.bypassed and p_in_blk is not None:
                pmax_margin = float(p_max_cw) - p_in_blk

        p1db_corner_c = (
            float(result.stage_p1db_worst_corner_c[k, freq_idx])
            if (result.stage_p1db_worst_corner_c is not None and np.isfinite(result.stage_p1db_worst_corner_c[k, freq_idx]))
            else None
        )
        pmax_corner_c = (
            float(result.stage_pmax_worst_corner_c[k, freq_idx])
            if (result.stage_pmax_worst_corner_c is not None and np.isfinite(result.stage_pmax_worst_corner_c[k, freq_idx]))
            else None
        )
        vi_corner_c = (
            float(result.stage_vi_worst_corner_c[k, freq_idx])
            if (result.stage_vi_worst_corner_c is not None and np.isfinite(result.stage_vi_worst_corner_c[k, freq_idx]))
            else None
        )

        v_pk = float(v_peak_arr[k]) if math.isfinite(float(v_peak_arr[k])) else None
        i_rms = float(i_rms_arr[k]) if math.isfinite(float(i_rms_arr[k])) else None

        nf_pct = float(result.nf_contrib_pct[k, freq_idx]) if np.isfinite(result.nf_contrib_pct[k, freq_idx]) else None
        tsys_pct = (
            float(result.t_sys_contrib_pct[k, freq_idx])
            if np.isfinite(result.t_sys_contrib_pct[k, freq_idx])
            else None
        )
        iip3_pct = (
            float(result.iip3_contrib_pct[k, freq_idx])
            if np.isfinite(result.iip3_contrib_pct[k, freq_idx])
            else None
        )

        if nf_pct is not None:
            total_nf_pct += nf_pct
        if tsys_pct is not None:
            total_tsys_pct += tsys_pct
        if iip3_pct is not None:
            total_iip3_pct += iip3_pct

        dc_w = 0.0 if st.bypassed else float(st.effective_dc_power_w())
        total_dc_w += dc_w

        cum_gt_val = gt_out_db if math.isfinite(gt_out_db) else None
        delta_gt_val = (
            float(gt_out_db - gt_in_db)
            if (math.isfinite(gt_out_db) and math.isfinite(gt_in_db))
            else (
                float(p_out_blk - p_in_blk)
                if (p_out_blk is not None and p_in_blk is not None)
                else None
            )
        )
        is_reflective_stopband = False
        if not st.bypassed and st.is_passive and not isinstance(st, Mixer):
            f_local_hz = (
                float(result.stage_freqs_hz[k][freq_idx])
                if (k < len(result.stage_freqs_hz) and freq_idx < result.stage_freqs_hz[k].size)
                else float(result.freqs_rf_hz[freq_idx])
            )
            try:
                s_mat, _, _ = stage_to_sparams(st, np.array([f_local_hz], dtype=float))
                s21_mag = abs(complex(s_mat[0, 1, 0]))
                s21_db = 20.0 * math.log10(max(s21_mag, 1e-12))
                if s21_db < -6.0 and ga_db_val is not None and abs(s21_db - ga_db_val) > 6.0:
                    delta_gt_val = float(s21_db)
                    is_reflective_stopband = True
            except Exception:
                pass
        cum_nf_val = float(result.cum_nf_db[k, freq_idx]) if np.isfinite(result.cum_nf_db[k, freq_idx]) else None
        cum_iip3_val = float(result.cum_iip3_dbm[k, freq_idx]) if np.isfinite(result.cum_iip3_dbm[k, freq_idx]) else None

        sd = diff_by_id.get(st.id)
        diff_status: str | None = None
        deltas: dict[str, float] = {}
        delta_labels: dict[str, str] = {}
        if sd is not None:
            if sd.status != "unchanged":
                diff_status = "+".join(f.upper() for f in sd.flags)
        if sd is not None and compare_rf:
            for key, fmt in (
                ("nf_contrib_pct", "{:+.1f}%"),
                ("t_sys_contrib_pct", "{:+.1f}%"),
                ("iip3_contrib_pct", "{:+.1f}%"),
                ("cum_gt_db", "{:+.2f}"),
                ("cum_nf_db", "{:+.2f}"),
                ("cum_iip3_dbm", "{:+.2f}"),
                ("p1db_margin_db", "{:+.2f}"),
            ):
                d_val = getattr(sd, f"{key}_delta", None)
                if d_val is not None and math.isfinite(d_val):
                    deltas[key] = float(d_val)
                    delta_labels[key] = fmt.format(d_val)

        label = f"{st.id} [BYP]" if st.bypassed else st.id
        return StageTableRow(
            row_kind="stage",
            stage_id=st.id,
            label=label,
            kind=st.kind,
            fidelity=st.fidelity.value,
            diff_status=diff_status,
            g_a_db=ga_db_val,
            nf_db=nf_db_val,
            delta_gt_db=delta_gt_val,
            is_reflective_stopband=is_reflective_stopband,
            oscillation_hazard=osc_here,
            p_in_mds_dbm=p_in_mds,
            p_in_blocker_dbm=p_in_blk,
            p_out_blocker_dbm=p_out_blk,
            p1db_margin_db=p1db_margin,
            p_max_cw_margin_db=pmax_margin,
            p1db_corner_c=p1db_corner_c,
            pmax_corner_c=pmax_corner_c,
            vi_corner_c=vi_corner_c,
            v_peak_v=v_pk,
            i_rms_a=i_rms,
            stress_text=_fmt_stress(v_pk, i_rms),
            nf_contrib_pct=nf_pct,
            t_sys_contrib_pct=tsys_pct,
            iip3_contrib_pct=iip3_pct,
            cum_gt_db=cum_gt_val,
            cum_nf_db=cum_nf_val,
            cum_iip3_dbm=cum_iip3_val,
            dc_power_w=dc_w,
            deltas=deltas,
            delta_labels=delta_labels,
        )

    # 2. Stage rows (interleaving REMOVED baseline stages in ID-aligned diff order if diff_result provided)
    idx_by_id = {st.id: k for k, st in enumerate(chain.stages)}
    if diff_result is not None:
        for sd in diff_result.stage_diffs:
            if sd.status == "removed":
                rows.append(
                    StageTableRow(
                        row_kind="removed_stage",
                        stage_id=sd.stage_id,
                        label=f"{sd.stage_id} [REMOVED]",
                        kind=sd.kind,
                        fidelity="-",
                        diff_status="REMOVED",
                        nf_contrib_pct=sd.nf_contrib_pct_a if compare_rf else None,
                        t_sys_contrib_pct=sd.t_sys_contrib_pct_a if compare_rf else None,
                        iip3_contrib_pct=sd.iip3_contrib_pct_a if compare_rf else None,
                        cum_gt_db=sd.cum_gt_db_a if compare_rf else None,
                        cum_nf_db=sd.cum_nf_db_a if compare_rf else None,
                        cum_iip3_dbm=sd.cum_iip3_dbm_a if compare_rf else None,
                        dc_power_w=sd.dc_power_w_a,
                    )
                )
            elif sd.stage_id in idx_by_id:
                rows.append(_build_stage_row(idx_by_id[sd.stage_id]))
    else:
        for k in range(n_stages):
            rows.append(_build_stage_row(k))

    # 3. Image-Band Folded Noise row (Single-Superhet, closes NF % and T_sys % to 100%)
    if result.freqs_im_hz is not None:
        im_nf_pct = (
            float(result.image_nf_contrib_pct[freq_idx])
            if np.isfinite(result.image_nf_contrib_pct[freq_idx])
            else 0.0
        )
        im_tsys_pct = (
            float(result.image_t_sys_contrib_pct[freq_idx])
            if np.isfinite(result.image_t_sys_contrib_pct[freq_idx])
            else 0.0
        )
        total_nf_pct += im_nf_pct
        total_tsys_pct += im_tsys_pct
        rows.append(
            StageTableRow(
                row_kind="image_noise",
                stage_id="__image_noise__",
                label="Image-Band Folded Noise",
                kind="image",
                fidelity="DERIVED",
                nf_contrib_pct=im_nf_pct,
                t_sys_contrib_pct=im_tsys_pct,
            )
        )

    # 4. Total summary row
    tot_gt = float(result.g_t_tot_db[freq_idx]) if np.isfinite(result.g_t_tot_db[freq_idx]) else None
    tot_nf = float(result.nf_ieee_db[freq_idx]) if np.isfinite(result.nf_ieee_db[freq_idx]) else None
    tot_iip3 = float(result.iip3_dbm[freq_idx]) if np.isfinite(result.iip3_dbm[freq_idx]) else None
    tot_deltas: dict[str, float] = {}
    tot_delta_labels: dict[str, str] = {}
    if compare_rf and diff_result is not None:
        for res_key, sum_key in (
            ("cum_gt_db", "g_t_tot_db"),
            ("cum_nf_db", "nf_ieee_db"),
            ("cum_iip3_dbm", "iip3_dbm"),
        ):
            md = diff_result.summary_deltas[sum_key]
            if math.isfinite(md.delta):
                tot_deltas[res_key] = md.delta
                tot_delta_labels[res_key] = f"{md.delta:+.2f}"

    if chain.adc is not None and float(getattr(chain.adc, "dc_power_w", 0.0) or 0.0) > 0.0:
        adc_fid = getattr(chain.adc, "fidelity", "ESTIMATED")
        rows.append(
            StageTableRow(
                row_kind="adc",
                stage_id="__adc__",
                label=f"{chain.adc.name or chain.adc.id} (ADC)",
                kind="adc",
                fidelity=str(getattr(adc_fid, "value", adc_fid)),
                dc_power_w=float(chain.adc.dc_power_w),
            )
        )

    rows.append(
        StageTableRow(
            row_kind="total",
            stage_id="__total__",
            label="TOTAL CHAIN",
            kind="total",
            fidelity="-",
            p_in_mds_dbm=mds_in_dbm,
            p_in_blocker_dbm=max_blocker_dbm,
            p_out_blocker_dbm=float(max_blocker_dbm + tot_gt) if tot_gt is not None else None,
            nf_contrib_pct=total_nf_pct,
            t_sys_contrib_pct=total_tsys_pct,
            iip3_contrib_pct=total_iip3_pct,
            cum_gt_db=tot_gt,
            cum_nf_db=tot_nf,
            cum_iip3_dbm=tot_iip3,
            dc_power_w=total_dc_w,
            deltas=tot_deltas,
            delta_labels=tot_delta_labels,
        )
    )

    return StageTableData(
        freq_hz=freq_hz,
        max_blocker_dbm=max_blocker_dbm,
        linearity_mode=result.linearity_mode,
        has_diff=diff_result is not None,
        multi_corner=multi_corner,
        evaluated_temp_corners_c=tuple(float(t) for t in result.evaluated_temp_corners_c),
        columns=columns,
        rows=rows,
        total_nf_contrib_pct=total_nf_pct,
        total_t_sys_contrib_pct=total_tsys_pct,
        total_iip3_contrib_pct=total_iip3_pct,
    )


def format_stage_table_text(table: StageTableData) -> str:
    """Render StageTableData as an aligned plain-text engineering table."""
    dict_rows = table.to_dict_rows()
    headers = [c["label"] for c in table.columns]
    keys = [c["name"] for c in table.columns]
    widths = [max(len(h), *(len(str(r[k])) for r in dict_rows)) for h, k in zip(headers, keys)]

    def _fmt_line(vals: list[str]) -> str:
        return " | ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(vals, widths)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [
        f"Stage Power & Bottleneck Table @ {table.freq_hz / 1e6:.3f} MHz "
        f"(Blocker={table.max_blocker_dbm:.1f} dBm, IIP3 mode={table.linearity_mode})",
        _fmt_line(headers),
        sep,
    ]
    for r in dict_rows:
        lines.append(_fmt_line([str(r[k]) for k in keys]))
    return "\n".join(lines)


def format_stage_table_html(table: StageTableData) -> str:
    """Render StageTableData as a self-contained semantic HTML table."""
    dict_rows = table.to_dict_rows()
    th_cells = "".join(f"<th>{html.escape(c['label'])}</th>" for c in table.columns)
    body_rows: list[str] = []
    for r in dict_rows:
        row_cls = f"row-{r['row_kind']}"
        tds = "".join(f"<td>{html.escape(str(r[c['name']]))}</td>" for c in table.columns)
        body_rows.append(f'<tr class="{html.escape(row_cls)}">{tds}</tr>')
    return (
        '<table class="corede-stage-table">'
        f"<thead><tr>{th_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


# ---------------------------------------------------------------------------
# Phase 4 Per-Rail DC Supply & Regulator Loss Table
# ---------------------------------------------------------------------------
def build_supply_rail_table(rollup: SupplyRailRollup) -> list[dict[str, Any]]:
    """Convert ``SupplyRailRollup`` into plain tabular dictionaries for UI or text/HTML."""
    rows: list[dict[str, Any]] = []
    any_limit_checked = any(r.max_current_ma is not None for r in rollup.rails)
    for r in rollup.rails:
        if r.overcurrent:
            status_str = "OVERCURRENT"
        elif r.max_current_ma is None:
            status_str = "NO LIMIT"
        else:
            status_str = "OK"
        rows.append(
            {
                "rail_name": r.rail_name,
                "voltage": f"{r.voltage_v:.2f} V" if r.voltage_v is not None else "-",
                "current_ma": f"{r.total_current_ma:.1f}" if r.voltage_v is not None else "-",
                "load_power_w": f"{r.load_power_w:.3f}",
                "reg_loss_w": f"{r.regulator_loss_w:.3f}",
                "input_power_w": f"{r.input_power_w:.3f}",
                "limit_ma": f"{r.max_current_ma:.1f}" if r.max_current_ma is not None else "Unbounded",
                "margin_pct": f"{r.margin_pct:+.1f}%" if r.margin_pct is not None else "-",
                "status": status_str,
                "stages": ", ".join(r.stage_ids) or "-",
            }
        )
    tot_status = (
        "OVERCURRENT"
        if rollup.any_overcurrent
        else ("OK" if any_limit_checked else "NO LIMITS")
    )
    rows.append(
        {
            "rail_name": "TOTAL",
            "voltage": "-",
            "current_ma": "-",
            "load_power_w": f"{rollup.total_load_power_w:.3f}",
            "reg_loss_w": f"{rollup.total_regulator_loss_w:.3f}",
            "input_power_w": f"{rollup.total_input_power_w:.3f}",
            "limit_ma": "-",
            "margin_pct": "-",
            "status": tot_status,
            "stages": f"x{rollup.channel_multiplier} ch",
        }
    )
    return rows


def format_supply_rail_table_text(rollup: SupplyRailRollup) -> str:
    """Format a ``SupplyRailRollup`` as an aligned plain-text engineering table."""
    dict_rows = build_supply_rail_table(rollup)
    cols = [
        ("rail_name", "Rail"),
        ("voltage", "Voltage"),
        ("current_ma", "Current (mA)"),
        ("load_power_w", "Load (W)"),
        ("reg_loss_w", "Reg Loss (W)"),
        ("input_power_w", "Input (W)"),
        ("limit_ma", "Limit (mA)"),
        ("margin_pct", "Margin"),
        ("status", "Status"),
        ("stages", "Stages"),
    ]
    widths = [max(len(lbl), *(len(str(r[k])) for r in dict_rows)) for k, lbl in cols]

    def _fmt(vals: list[str]) -> str:
        return " | ".join(v.ljust(w) if i in (0, 8, 9) else v.rjust(w) for i, (v, w) in enumerate(zip(vals, widths)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [
        f"DC Supply-Rail Power Tree ({rollup.chain_name}, x{rollup.channel_multiplier} ch)",
        _fmt([lbl for _, lbl in cols]),
        sep,
    ]
    for r in dict_rows:
        lines.append(_fmt([str(r[k]) for k, _ in cols]))
    return "\n".join(lines)


def format_supply_rail_table_html(rollup: SupplyRailRollup) -> str:
    """Render ``SupplyRailRollup`` as a self-contained semantic HTML table."""
    dict_rows = build_supply_rail_table(rollup)
    cols = [
        ("rail_name", "Rail"),
        ("voltage", "Voltage"),
        ("current_ma", "Current (mA)"),
        ("load_power_w", "Load Power (W)"),
        ("reg_loss_w", "Reg Loss (W)"),
        ("input_power_w", "Input Power (W)"),
        ("limit_ma", "Limit (mA)"),
        ("margin_pct", "Margin"),
        ("status", "Status"),
        ("stages", "Stages"),
    ]
    th_cells = "".join(f"<th>{html.escape(lbl)}</th>" for _, lbl in cols)
    body_rows: list[str] = []
    for r in dict_rows:
        cls = "row-total" if r["rail_name"] == "TOTAL" else ("row-overcurrent" if r["status"] == "OVERCURRENT" else "row-rail")
        tds = "".join(f"<td>{html.escape(str(r[k]))}</td>" for k, _ in cols)
        body_rows.append(f'<tr class="{cls}">{tds}</tr>')
    return (
        '<table class="corede-rail-table">'
        f"<thead><tr>{th_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )
