"""First-class Stage Power & Closed-Sum Bottleneck Table (Phase 1).

Implements SPEC_v10 Section 3.3.2 & 3.8:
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

from engine.budget import SupplyRailRollup
from engine.cascade import CascadeResult, dbm_to_w, evaluate_cascade, lin_to_db, w_to_dbm
from engine.compare import ChainDiffResult, StageDiff
from engine.models import Chain


# ---------------------------------------------------------------------------
# Table Row & Container Models
# ---------------------------------------------------------------------------
class StageTableRow(BaseModel):
    """Structured row for Stage Power & Dual Bottleneck Tables."""

    row_kind: Literal["stage", "antenna_noise", "image_noise", "total"]
    stage_id: str
    label: str
    kind: str
    fidelity: str
    diff_status: str | None = None
    p_in_mds_dbm: float | None = None
    p_in_blocker_dbm: float | None = None
    p_out_blocker_dbm: float | None = None
    p1db_margin_db: float | None = None
    p_max_cw_margin_db: float | None = None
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
    columns: list[dict[str, Any]]
    rows: list[StageTableRow]
    total_nf_contrib_pct: float
    total_t_sys_contrib_pct: float
    total_iip3_contrib_pct: float

    def to_dict_rows(self) -> list[dict[str, Any]]:
        """Format rows as plain dictionaries suitable for NiceGUI QTable or CSV."""
        out: list[dict[str, Any]] = []
        for r in self.rows:
            out.append(
                {
                    "row_kind": r.row_kind,
                    "stage_id": r.stage_id,
                    "stage": r.label,
                    "diff_status": r.diff_status or "",
                    "fidelity": r.fidelity,
                    "p_in_mds": _fmt_num(r.p_in_mds_dbm, "{:.2f}"),
                    "p_in_blocker": _fmt_num(r.p_in_blocker_dbm, "{:.2f}"),
                    "p_out_blocker": _fmt_num(r.p_out_blocker_dbm, "{:.2f}"),
                    "p1db_margin": _fmt_num(r.p1db_margin_db, "{:+.2f}"),
                    "p_max_cw_margin": _fmt_num(r.p_max_cw_margin_db, "{:+.2f}"),
                    "vi_stress": r.stress_text,
                    "nf_contrib": _fmt_with_delta(r.nf_contrib_pct, r.delta_labels.get("nf_contrib_pct"), "{:.1f}%"),
                    "t_sys_contrib": _fmt_with_delta(
                        r.t_sys_contrib_pct, r.delta_labels.get("t_sys_contrib_pct"), "{:.1f}%"
                    ),
                    "iip3_contrib": _fmt_with_delta(
                        r.iip3_contrib_pct, r.delta_labels.get("iip3_contrib_pct"), "{:.1f}%"
                    ),
                    "cum_gt": _fmt_with_delta(r.cum_gt_db, r.delta_labels.get("cum_gt_db"), "{:+.2f}"),
                    "cum_nf": _fmt_with_delta(r.cum_nf_db, r.delta_labels.get("cum_nf_db"), "{:.2f}"),
                    "cum_iip3": _fmt_with_delta(r.cum_iip3_dbm, r.delta_labels.get("cum_iip3_dbm"), "{:+.2f}"),
                    "dc_power": _fmt_num(r.dc_power_w, "{:.2f}"),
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
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (|V_port_stage|, I_RMS_stage) scaled to ``max_blocker_dbm``."""
    n_stages = len(chain.stages)
    if n_stages == 0:
        return np.empty((0,), dtype=float), np.empty((0,), dtype=float)

    p_avail_target_w = float(dbm_to_w(max_blocker_dbm))
    p_avail_eval_w: float | None = None

    if np.isfinite(result.g_t_tot[freq_idx]) and result.g_t_tot[freq_idx] > 1e-25:
        p_avail_eval_w = float(result.p_del_load_w[freq_idx] / result.g_t_tot[freq_idx])
    else:
        for k in range(n_stages):
            gt_k = result.g_t_cum_to_stage[k, freq_idx]
            if np.isfinite(gt_k) and gt_k > 1e-25:
                p_avail_eval_w = float(result.p_del_stage_w[k, freq_idx] / gt_k)
                break

    if p_avail_eval_w is not None and p_avail_eval_w > 0.0 and np.isfinite(p_avail_eval_w):
        scale = math.sqrt(p_avail_target_w / p_avail_eval_w)
        v_peak = np.abs(result.v_port_stage[:, freq_idx]) * scale
        i_rms = (np.abs(result.i_port_stage[:, freq_idx]) * scale) / math.sqrt(2.0)
        return v_peak, i_rms

    # Exact fallback evaluation at the target blocker power when transmission is ~0
    spot_res = evaluate_cascade(
        chain,
        np.array([float(result.freqs_rf_hz[freq_idx])]),
        p_avail_s_dbm=max_blocker_dbm,
        linearity_mode=result.linearity_mode,
    )
    v_peak = np.abs(spot_res.v_port_stage[:, 0])
    i_rms = np.abs(spot_res.i_port_stage[:, 0]) / math.sqrt(2.0)
    return v_peak, i_rms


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

    SPEC_v10 Section 3.3.2 & 3.8:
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
    n_stages = len(chain.stages)
    mds_in_dbm = float(result.mds_rbw_dbm[freq_idx])
    v_peak_arr, i_rms_arr = _resolve_blocker_vi_scale(chain, result, freq_idx, max_blocker_dbm)

    diff_by_id: dict[str, StageDiff] = {}
    if diff_result is not None:
        diff_by_id = {sd.stage_id: sd for sd in diff_result.stage_diffs}

    columns = [
        {"name": "stage", "label": "Stage", "field": "stage", "align": "left"},
        {"name": "fidelity", "label": "Fidelity", "field": "fidelity", "align": "center"},
        {"name": "p_in_mds", "label": "P_in (MDS)", "field": "p_in_mds", "align": "right"},
        {"name": "p_in_blocker", "label": "P_in (Blk)", "field": "p_in_blocker", "align": "right"},
        {"name": "p_out_blocker", "label": "P_out (Blk)", "field": "p_out_blocker", "align": "right"},
        {"name": "p1db_margin", "label": "P1dB Mgn", "field": "p1db_margin", "align": "right"},
        {"name": "p_max_cw_margin", "label": "Pmax Mgn", "field": "p_max_cw_margin", "align": "right"},
        {"name": "vi_stress", "label": "Vpk / Irms Stress", "field": "vi_stress", "align": "right"},
        {"name": "nf_contrib", "label": "NF %", "field": "nf_contrib", "align": "right"},
        {"name": "t_sys_contrib", "label": "T_sys %", "field": "t_sys_contrib", "align": "right"},
        {"name": "iip3_contrib", "label": "IIP3 %", "field": "iip3_contrib", "align": "right"},
        {"name": "cum_gt", "label": "Cum G_T", "field": "cum_gt", "align": "right"},
        {"name": "cum_nf", "label": "Cum NF", "field": "cum_nf", "align": "right"},
        {"name": "cum_iip3", "label": "Cum IIP3", "field": "cum_iip3", "align": "right"},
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
    if diff_result is not None and np.isfinite(diff_result.result_a.antenna_t_sys_contrib_pct[freq_idx]):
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
        gt_in_lin = float(result.g_t_cum_to_stage[k, freq_idx])
        gt_in_db = float(lin_to_db(gt_in_lin)) if np.isfinite(gt_in_lin) and gt_in_lin > 0.0 else float("nan")
        gt_out_lin = (
            float(result.g_t_cum_to_stage[k + 1, freq_idx])
            if (k + 1) < n_stages
            else float(result.g_t_tot[freq_idx])
        )
        gt_out_db = float(lin_to_db(gt_out_lin)) if np.isfinite(gt_out_lin) and gt_out_lin > 0.0 else float("nan")

        p_in_mds = mds_in_dbm + gt_in_db if math.isfinite(gt_in_db) else None
        p_in_blk = max_blocker_dbm + gt_in_db if math.isfinite(gt_in_db) else None
        p_out_blk = max_blocker_dbm + gt_out_db if math.isfinite(gt_out_db) else None

        p1db_margin: float | None = None
        p1db_50 = getattr(st, "p1db_dbm", None)
        if p1db_50 is not None and not st.bypassed and p_in_blk is not None:
            mismatch_50 = max(1.0 - abs(result.s11_stage[k, freq_idx]) ** 2, 1e-30)
            p1db_del_dbm = float(w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50))
            p1db_margin = p1db_del_dbm - p_in_blk

        pmax_margin: float | None = None
        p_max_cw = getattr(st, "p_max_cw_dbm", None)
        if p_max_cw is not None and not st.bypassed and p_in_blk is not None:
            pmax_margin = float(p_max_cw) - p_in_blk

        v_pk = float(v_peak_arr[k])
        i_rms = float(i_rms_arr[k])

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
        cum_nf_val = float(result.cum_nf_db[k, freq_idx]) if np.isfinite(result.cum_nf_db[k, freq_idx]) else None
        cum_iip3_val = float(result.cum_iip3_dbm[k, freq_idx]) if np.isfinite(result.cum_iip3_dbm[k, freq_idx]) else None

        sd = diff_by_id.get(st.id)
        diff_status: str | None = None
        deltas: dict[str, float] = {}
        delta_labels: dict[str, str] = {}
        if sd is not None:
            if sd.status != "unchanged":
                diff_status = "+".join(f.upper() for f in sd.flags)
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
            p_in_mds_dbm=p_in_mds,
            p_in_blocker_dbm=p_in_blk,
            p_out_blocker_dbm=p_out_blk,
            p1db_margin_db=p1db_margin,
            p_max_cw_margin_db=pmax_margin,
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
                        row_kind="stage",
                        stage_id=sd.stage_id,
                        label=f"{sd.stage_id} [REMOVED]",
                        kind=sd.kind,
                        fidelity="-",
                        diff_status="REMOVED",
                        nf_contrib_pct=sd.nf_contrib_pct_a,
                        t_sys_contrib_pct=sd.t_sys_contrib_pct_a,
                        iip3_contrib_pct=sd.iip3_contrib_pct_a,
                        cum_gt_db=sd.cum_gt_db_a,
                        cum_nf_db=sd.cum_nf_db_a,
                        cum_iip3_dbm=sd.cum_iip3_dbm_a,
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
    if diff_result is not None:
        for res_key, sum_key in (
            ("cum_gt_db", "g_t_tot_db"),
            ("cum_nf_db", "nf_ieee_db"),
            ("cum_iip3_dbm", "iip3_dbm"),
        ):
            md = diff_result.summary_deltas[sum_key]
            if math.isfinite(md.delta):
                tot_deltas[res_key] = md.delta
                tot_delta_labels[res_key] = f"{md.delta:+.2f}"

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
    for r in rollup.rails:
        rows.append(
            {
                "rail_name": r.rail_name,
                "voltage": f"{r.voltage_v:.2f} V" if r.voltage_v is not None else "-",
                "current_ma": f"{r.total_current_ma:.1f}" if r.voltage_v is not None else "-",
                "load_power_w": f"{r.load_power_w:.3f}",
                "reg_loss_w": f"{r.regulator_loss_w:.3f}",
                "input_power_w": f"{r.input_power_w:.3f}",
                "limit_ma": f"{r.max_current_ma:.1f}" if r.max_current_ma is not None else "-",
                "margin_pct": f"{r.margin_pct:+.1f}%" if r.margin_pct is not None else "-",
                "status": "OVERCURRENT" if r.overcurrent else "OK",
                "stages": ", ".join(r.stage_ids) or "-",
            }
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
            "status": "OVERCURRENT" if rollup.any_overcurrent else "OK",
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
