"""Dedicated As-Evaluated and Common-Scenario Compare view for Milestone 2.

Zero RF physics math: delegates all comparison, delta computation, and plot rendering
strictly to ``WorkbenchSession``, ``corede.engine``, and ``corede.render``.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any, Literal

from nicegui import ui

from corede.engine import (
    ConservatismConfig,
    EvaluationScenario,
    RequirementSpec,
)
from corede.render import plot_comparison_traces, plot_empty_state, plot_level_ladder
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager


def build_compare_panel(
    session: WorkbenchSession,
    *,
    on_open_file_dialog: Callable[[], None],
    workspace_io: WorkspaceDirManager | None = None,
) -> Callable[[], None]:
    """Build the Compare tab UI and return a ``refresh()`` callback."""
    cmp_plot: ui.plotly | None = None
    stale_notice: ui.label | None = None

    def _show_comparison_freshness() -> None:
        if stale_notice is not None:
            stale_notice.set_visibility(session.comparison_is_stale())

    def _source_options() -> dict[str, str]:
        opts: dict[str, str] = {}
        for sid, sl in session.slots.items():
            opts[f"doc:{sid}"] = f"Design: {session.slot_display_label(sl)}"
        for eid, ent in session.imported_results.items():
            opts[f"res:{eid}"] = f"Result: {ent.label} [Result Only · Inspection]"
        return opts

    def _run_and_refresh() -> None:
        try:
            session.run_comparison()
        except Exception as exc:
            session.compare.last_error = str(exc)
            ui.notify(str(exc), type="negative")
        refresh_compare()

    @ui.refreshable
    def compare_body() -> None:
        nonlocal cmp_plot, stale_notice
        cmp_plot = None
        stale_notice = None
        opts = _source_options()
        if session.compare.source_a not in opts:
            session.compare.source_a = next(iter(opts), None)
        if session.compare.source_b not in opts:
            keys = list(opts.keys())
            session.compare.source_b = keys[1] if len(keys) >= 2 else (keys[0] if keys else None)

        with ui.row().classes("w-full items-end gap-2 flex-wrap mb-2"):
            ui.select(
                options=opts,
                value=session.compare.source_a,
                label="Candidate A",
                on_change=lambda e: (setattr(session.compare, "source_a", e.value), refresh_compare()),
            ).props("outlined dense").classes("w-72")
            ui.select(
                options=opts,
                value=session.compare.source_b,
                label="Candidate B",
                on_change=lambda e: (setattr(session.compare, "source_b", e.value), refresh_compare()),
            ).props("outlined dense").classes("w-72")
            ui.button("Swap A/B", icon="swap_horiz", on_click=_swap_ab).props("outline dense")
            ui.select(
                options={"as_evaluated": "As evaluated", "common_scenario": "Common scenario"},
                value=session.compare.mode,
                label="Comparison Mode",
                on_change=lambda e: (setattr(session.compare, "mode", e.value), _run_and_refresh()),
            ).props("outlined dense").classes("w-44")
            ui.button("Evaluate Comparison", icon="compare_arrows", on_click=_run_and_refresh).props(
                "unelevated color=primary dense"
            )
            ui.button("Open Design / Result", icon="folder_open", on_click=on_open_file_dialog).props(
                "outline dense"
            )
            ui.button(
                "Export Comparison JSON",
                icon="download",
                on_click=lambda: _export_comparison("json"),
            ).props("outline dense no-caps")
            ui.button(
                "Export Comparison CSV",
                icon="table_view",
                on_click=lambda: _export_comparison("csv"),
            ).props("outline dense no-caps")
            if workspace_io is not None:
                ui.button(
                    "Save to Workspace",
                    icon="save",
                    on_click=_save_comparison_to_ws,
                ).props("unelevated color=positive dense no-caps")

        if not opts and session.compare.last_comparison is None:
            ui.label("Create or open two designs (or saved results) to compare.").classes("text-sm text-slate-600")
            return

        src_a = session.compare.source_a or ""
        src_b = session.compare.source_b or ""
        any_result_only = src_a.startswith("res:") or src_b.startswith("res:")

        if session.compare.mode == "common_scenario":
            if any_result_only:
                ui.label(
                    "Common-scenario rerun requires design documents for both candidates. "
                    "At least one selected entry is a result-only export (inspection only) — "
                    "switch to 'As evaluated' to inspect it or open its .corede.json design file."
                ).classes("text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2")
            else:
                _render_common_scenario_controls()

        if session.compare.last_error:
            ui.label(session.compare.last_error).classes(
                "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mb-2"
            )

        cmp_rec = session.compare.last_comparison
        if cmp_rec is None:
            ui.label("Click 'Evaluate Comparison' to compute comparison metrics and target verdicts.").classes(
                "text-xs text-slate-500"
            )
            return

        stale_notice = ui.label("Comparison inputs changed. Evaluate again to update the results.").classes(
            "text-xs text-amber-900 bg-amber-50 border border-amber-300 rounded p-2 mb-2"
        )
        stale = session.comparison_is_stale()
        stale_notice.set_visibility(stale)
        if stale:
            return

        # Replay verification banner (when opened from a saved ComparisonRecord JSON)
        rep = session.compare.last_replay
        if rep is not None:
            banner_cls = (
                "bg-emerald-50 border-emerald-300 text-emerald-950"
                if rep.reconciled
                else "bg-red-50 border-red-300 text-red-950"
            )
            with ui.card().classes(f"w-full border p-2.5 mb-2 gap-1 {banner_cls}"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    ui.label(
                        "Snapshot Replay: "
                        + ("Reconciled & Decision Basis Reproduced" if rep.reconciled else "Discrepancy Detected")
                    ).classes("text-xs font-bold")
                    ui.button(
                        "Open Snapshots as Editable Designs",
                        icon="open_in_new",
                        on_click=lambda: (session.open_comparison_snapshots(cmp_rec), refresh_compare()),
                    ).props("outline dense size=sm no-caps")
                ui.label(
                    f"Solver: recorded={rep.original_solver_version}, replay={rep.replay_solver_version} "
                    f"(changed={rep.solver_version_changed}) | "
                    f"Snapshot A rev={cmp_rec.content_revision_a[:12]}, Snapshot B rev={cmp_rec.content_revision_b[:12]}"
                ).classes("text-[11px]")
                for disc in rep.discrepancies:
                    ui.label(f"• {disc}").classes("text-[11px] font-medium")
        elif cmp_rec.replay_capability == "inspection_only":
            ui.label(
                "Inspection-only comparison record (portable design snapshots absent; rerun from snapshots unavailable)."
            ).classes("text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded p-2 mb-2")

        # Identity & Mode Header
        with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2.5 mb-2 gap-1"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                ui.label(
                    f"A: {cmp_rec.design_a_name} ({cmp_rec.design_a_id[:10]} · rev {cmp_rec.content_revision_a[:8]} · "
                    f"eval {cmp_rec.full_evaluation_id_a[:10]})  vs.  "
                    f"B: {cmp_rec.design_b_name} ({cmp_rec.design_b_id[:10]} · rev {cmp_rec.content_revision_b[:8]} · "
                    f"eval {cmp_rec.full_evaluation_id_b[:10]})"
                ).classes("text-xs font-semibold text-slate-800")
                with ui.row().classes("gap-1"):
                    ui.badge(cmp_rec.mode.replace("_", " ").title(), color="primary").props("dense")
                    if cmp_rec.replay_capability == "inspection_only":
                        ui.badge("Inspection only", color="blue-grey").props("outline dense")

            if cmp_rec.condition_differences:
                with ui.row().classes("gap-1 flex-wrap mt-1"):
                    ui.label("Condition differences:").classes("text-[11px] font-semibold text-amber-900")
                    for diff_s in cmp_rec.condition_differences:
                        ui.badge(diff_s, color="warning").props("outline dense")
            if cmp_rec.mode == "common_scenario":
                sl_a = session.slots.get(src_a[4:]) if src_a.startswith("doc:") else None
                sl_b = session.slots.get(src_b[4:]) if src_b.startswith("doc:") else None
                a_shifted = bool(sl_a and sl_a.last_record and sl_a.last_record.full_evaluation_id != cmp_rec.full_evaluation_id_a)
                b_shifted = bool(sl_b and sl_b.last_record and sl_b.last_record.full_evaluation_id != cmp_rec.full_evaluation_id_b)
                if a_shifted or b_shifted:
                    ui.label(
                        "Note: Common Scenario evaluates both candidates on their merged frequency grid and shared scenario, "
                        "so comparison Eval IDs can differ from standalone slot Eval IDs."
                    ).classes("text-[11px] text-blue-900 bg-blue-50 border border-blue-200 rounded px-2 py-0.5 mt-1")

        # As-evaluated side-by-side conditions
        if cmp_rec.mode == "as_evaluated":
            with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
                for lbl, conds in (
                    (f"Candidate A Conditions ({cmp_rec.design_a_name})", cmp_rec.effective_conditions_a),
                    (f"Candidate B Conditions ({cmp_rec.design_b_name})", cmp_rec.effective_conditions_b),
                ):
                    with ui.card().classes("flex-1 min-w-[280px] p-2 border border-slate-200"):
                        ui.label(lbl).classes("text-xs font-bold text-slate-700")
                        ui.label(
                            f"RBW={float(conds.get('rbw_hz', 0))/1e3:g} kHz | RTBW={float(conds.get('rtbw_hz', 0))/1e6:g} MHz | "
                            f"SNR={conds.get('snr_min_db', '-')} dB | T_casc={conds.get('temp_corners_cascade_c')} °C | "
                            f"T_coh={conds.get('temp_corners_coherence_c')} °C | Blk={conds.get('max_blocker_dbm')} dBm"
                        ).classes("text-[11px] text-slate-600")

        # System Metric Comparison Table
        metric_rows: list[dict[str, Any]] = []
        for m_name, mc in cmp_rec.metrics.items():
            a_str = f"{mc.worst_a:.3g} {mc.units_value}" if mc.worst_a is not None else "Unavailable"
            b_str = f"{mc.worst_b:.3g} {mc.units_value}" if mc.worst_b is not None else "Unavailable"
            if mc.limiting_freq_a_hz is not None:
                t_a = f"@{mc.limiting_temp_a_c:+.0f}°C" if mc.limiting_temp_a_c is not None else ""
                a_str += f" ({mc.limiting_freq_a_hz/1e6:.1f} MHz{t_a})"
            if mc.limiting_freq_b_hz is not None:
                t_b = f"@{mc.limiting_temp_b_c:+.0f}°C" if mc.limiting_temp_b_c is not None else ""
                b_str += f" ({mc.limiting_freq_b_hz/1e6:.1f} MHz{t_b})"

            if mc.delta_available and mc.worst_delta is not None:
                d_str = f"{mc.worst_delta:+.3g} {mc.units_delta}"
                note_str = mc.delta_qualification
            else:
                d_str = "Unavailable"
                note_str = mc.delta_unavailable_reason or "Unavailable"

            if m_name == "ADC_CLIPPING_HEADROOM" and mc.metadata:
                aa = mc.metadata.get("adc_a") or {}
                ab = mc.metadata.get("adc_b") or {}
                if aa or ab:
                    note_str += (
                        f" | ADC A={aa.get('adc_id', '-')} (fs={float(aa.get('adc_fs_hz', 0))/1e9:.2g}G), "
                        f"B={ab.get('adc_id', '-')} (fs={float(ab.get('adc_fs_hz', 0))/1e9:.2g}G)"
                    )

            metric_rows.append(
                {
                    "metric": m_name,
                    "plane": mc.reference_plane,
                    "reduction": mc.reduction_kind,
                    "a": f"{a_str} [{mc.evidence_qual_a}]",
                    "b": f"{b_str} [{mc.evidence_qual_b}]",
                    "delta": d_str,
                    "note": note_str,
                }
            )
        metric_cols = [
            {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
            {"name": "plane", "label": "Plane", "field": "plane", "align": "left"},
            {"name": "reduction", "label": "Red.", "field": "reduction", "align": "center"},
            {"name": "a", "label": f"A ({cmp_rec.design_a_name})", "field": "a", "align": "right"},
            {"name": "b", "label": f"B ({cmp_rec.design_b_name})", "field": "b", "align": "right"},
            {"name": "delta", "label": "Delta (B − A)", "field": "delta", "align": "right"},
            {"name": "note", "label": "Qualification / Availability", "field": "note", "align": "left"},
        ]
        ui.label("System Metric Comparison").classes("text-sm font-bold text-slate-800 mt-1")
        with ui.element("div").classes("w-full overflow-x-auto mb-2"):
            ui.table(columns=metric_cols, rows=metric_rows, row_key="metric", pagination={"rowsPerPage": 0}).props(
                "flat bordered dense hide-bottom wrap-cells"
            ).classes("w-full")

        # Governing Target Verdicts
        if cmp_rec.target_rows_a or cmp_rec.target_rows_b:
            ui.label("Target Verdicts").classes("text-sm font-bold text-slate-800 mt-1")
            map_a = {r.metric: r for r in cmp_rec.target_rows_a}
            map_b = {r.metric: r for r in cmp_rec.target_rows_b}
            all_t_metrics = list(dict.fromkeys([*map_a.keys(), *map_b.keys()]))
            t_rows: list[dict[str, Any]] = []
            for m_k in all_t_metrics:
                ra = map_a.get(m_k)
                rb = map_b.get(m_k)
                ref_r = ra or rb
                lim_s = f"{ref_r.operator} {ref_r.limit:g} {ref_r.unit}" if (ref_r and ref_r.limit is not None) else "-"
                t_rows.append(
                    {
                        "metric": m_k,
                        "limit": lim_s,
                        "a_val": (
                            f"{ra.nominal_value:.2f} {ra.unit} ({ra.nominal_margin:+.2f}) [{ra.status.value} / {ra.evidence_qualification}]"
                            if (ra and ra.nominal_value is not None and ra.nominal_margin is not None)
                            else (f"{ra.status.value} [{ra.evidence_qualification}]" if ra else "—")
                        ),
                        "b_val": (
                            f"{rb.nominal_value:.2f} {rb.unit} ({rb.nominal_margin:+.2f}) [{rb.status.value} / {rb.evidence_qualification}]"
                            if (rb and rb.nominal_value is not None and rb.nominal_margin is not None)
                            else (f"{rb.status.value} [{rb.evidence_qualification}]" if rb else "—")
                        ),
                    }
                )
            t_cols = [
                {"name": "metric", "label": "Target", "field": "metric", "align": "left"},
                {"name": "limit", "label": "Limit", "field": "limit", "align": "right"},
                {"name": "a_val", "label": f"A ({cmp_rec.design_a_name})", "field": "a_val", "align": "left"},
                {"name": "b_val", "label": f"B ({cmp_rec.design_b_name})", "field": "b_val", "align": "left"},
            ]
            with ui.element("div").classes("w-full overflow-x-auto mb-2"):
                ui.table(columns=t_cols, rows=t_rows, row_key="metric", pagination={"rowsPerPage": 0}).props(
                    "flat bordered dense hide-bottom wrap-cells"
                ).classes("w-full")

        # Engineer Decision Note (outside numerical evaluation identity)
        _render_decision_note_panel(cmp_rec)

        # Interactive Comparison Trace Plot
        avail_metrics = list(cmp_rec.metrics.keys())
        if avail_metrics:
            if session.compare.selected_metric not in avail_metrics:
                session.compare.selected_metric = avail_metrics[0]
            with ui.row().classes("items-center gap-2 mt-1 mb-1"):
                ui.select(
                    options=avail_metrics,
                    value=session.compare.selected_metric,
                    label="Trace Metric",
                    on_change=lambda e: (setattr(session.compare, "selected_metric", str(e.value)), _update_cmp_plot()),
                ).props("outlined dense").classes("w-56")
            cmp_plot = ui.plotly(plot_comparison_traces(cmp_rec, session.compare.selected_metric)).classes("w-full")

        # Stage & Topology Comparison
        if cmp_rec.stage_diff_available and session.compare.last_chain_diff is not None and session.compare.last_details_b is not None:
            sd = session.compare.last_chain_diff
            det_b = session.compare.last_details_b
            ui.label("Same-Lineage ID-Aligned Stage Diff & Overlaid Level Ladder").classes(
                "text-sm font-bold text-slate-800 mt-2"
            )
            diff_rows = [
                {
                    "stage_id": s.stage_id,
                    "kind": s.kind,
                    "status": "+".join(s.flags).upper(),
                    "ga_delta": f"{s.g_a_db_delta:+.2f}" if s.g_a_db_delta is not None else "—",
                    "nf_delta": f"{s.cum_nf_db_delta:+.2f}" if s.cum_nf_db_delta is not None else "—",
                    "iip3_delta": f"{s.cum_iip3_dbm_delta:+.2f}" if s.cum_iip3_dbm_delta is not None else "—",
                    "changes": ", ".join(f"{k}: {v[0]}->{v[1]}" for k, v in s.changed_params.items()) or "-",
                }
                for s in sd.stage_diffs
            ]
            diff_cols = [
                {"name": "stage_id", "label": "Node ID", "field": "stage_id", "align": "left"},
                {"name": "kind", "label": "Kind", "field": "kind", "align": "left"},
                {"name": "status", "label": "Status", "field": "status", "align": "center"},
                {"name": "ga_delta", "label": "Δ G_A (dB)", "field": "ga_delta", "align": "right"},
                {"name": "nf_delta", "label": "Δ Cum NF", "field": "nf_delta", "align": "right"},
                {"name": "iip3_delta", "label": "Δ Cum IIP3", "field": "iip3_delta", "align": "right"},
                {"name": "changes", "label": "Param Diffs", "field": "changes", "align": "left"},
            ]
            ui.table(columns=diff_cols, rows=diff_rows, row_key="stage_id", pagination={"rowsPerPage": 0}).props(
                "flat bordered dense hide-bottom"
            ).classes("w-full mb-2")
            ui.plotly(
                plot_level_ladder(
                    sd.chain_b,
                    det_b[1],
                    freq_idx=sd.ref_freq_idx,
                    max_blocker_dbm=float(cmp_rec.common_scenario.max_blocker_dbm if cmp_rec.common_scenario else -30.0),
                    diff_result=sd,
                    show_baseline_overlay=True,
                    adc_interface=det_b[3],
                )
            ).classes("w-full")
        elif session.compare.last_details_a is not None and session.compare.last_details_b is not None:
            det_a = session.compare.last_details_a
            det_b = session.compare.last_details_b
            ui.label(
                "Independent topologies (distinct lineages) — comparing system metrics above and individual Level Ladders below."
            ).classes("text-xs text-slate-600 bg-slate-100 rounded px-2 py-1 mt-2")
            slot_a = session.slots[src_a[4:]]
            slot_b = session.slots[src_b[4:]]
            blk = float(cmp_rec.common_scenario.max_blocker_dbm if cmp_rec.common_scenario else -30.0)
            with ui.row().classes("w-full gap-2 flex-wrap mt-1"):
                ui.plotly(
                    plot_level_ladder(
                        slot_a.doc.chain,
                        det_a[1],
                        freq_idx=det_a[1].freqs_rf_hz.size // 2,
                        max_blocker_dbm=blk,
                        adc_interface=det_a[3],
                    )
                ).classes("flex-1 min-w-[420px]")
                ui.plotly(
                    plot_level_ladder(
                        slot_b.doc.chain,
                        det_b[1],
                        freq_idx=det_b[1].freqs_rf_hz.size // 2,
                        max_blocker_dbm=blk,
                        adc_interface=det_b[3],
                    )
                ).classes("flex-1 min-w-[420px]")

    def _export_comparison(fmt: Literal["json", "csv"]) -> None:
        try:
            j_txt, c_txt, base = session.export_active_comparison()
            if fmt == "json":
                ui.download(j_txt.encode("utf-8"), filename=f"{base}.comparison.json")
            else:
                ui.download(c_txt.encode("utf-8"), filename=f"{base}.comparison.csv")
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _save_comparison_to_ws() -> None:
        if workspace_io is None:
            return
        try:
            out_p = session.save_comparison_to_workspace(workspace_io)
            ui.notify(f"Saved comparison to {out_p.name}", type="positive")
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _render_decision_note_panel(cmp_rec: Any) -> None:
        dn = cmp_rec.decision_note
        note_box: dict[str, Any] = {
            "decision": dn.decision if dn is not None else "defer",
            "decisive_metric": (dn.decisive_metric if dn is not None else None) or "RF_DELAY_PHASE",
            "limitations": ", ".join(dn.coverage_limitations) if dn is not None else "",
            "rationale": dn.rationale if dn is not None else "",
        }
        with ui.card().classes("w-full border border-slate-200 bg-slate-50/70 p-2.5 mb-2 gap-1.5"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Engineer Decision Note (Annotation Outside Numerical Identity)").classes(
                    "text-xs font-bold text-slate-800"
                )
                if dn is not None and dn.recorded_at_iso:
                    ui.badge(f"Recorded {dn.recorded_at_iso}", color="positive").props("outline dense")
            with ui.row().classes("w-full gap-2 flex-wrap"):
                ui.select(
                    options={
                        "select_a": f"Carry Forward A ({cmp_rec.design_a_name})",
                        "select_b": f"Carry Forward B ({cmp_rec.design_b_name})",
                        "defer": "Defer Decision",
                    },
                    value=note_box["decision"],
                    label="Decision",
                    on_change=lambda e: note_box.__setitem__("decision", str(e.value)),
                ).props("outlined dense").classes("w-64")
                ui.select(
                    options=list(cmp_rec.metrics.keys()) or ["MDS", "RF_DELAY_PHASE"],
                    value=note_box["decisive_metric"] if note_box["decisive_metric"] in cmp_rec.metrics else (next(iter(cmp_rec.metrics), "MDS")),
                    label="Decisive Metric",
                    on_change=lambda e: note_box.__setitem__("decisive_metric", str(e.value)),
                ).props("outlined dense").classes("w-52")
                ui.input(
                    "Coverage Limitations (comma-separated)",
                    value=note_box["limitations"],
                    on_change=lambda e: note_box.__setitem__("limitations", str(e.value or "")),
                ).props("outlined dense").classes("flex-1 min-w-[220px]")
            ui.textarea(
                "Rationale (citing decisive margin, value, conditions, or coverage limitation)",
                value=note_box["rationale"],
                on_change=lambda e: note_box.__setitem__("rationale", str(e.value or "")),
            ).props("outlined dense rows=2").classes("w-full")

            def _save_note() -> None:
                try:
                    lims = [s.strip() for s in str(note_box["limitations"]).split(",") if s.strip()]
                    session.set_decision_note(
                        note_box["decision"],
                        str(note_box["rationale"]),
                        decisive_metric=str(note_box["decisive_metric"] or ""),
                        coverage_limitations=lims,
                    )
                    ui.notify("Decision note saved to comparison record.", type="positive")
                    refresh_compare()
                except Exception as exc:
                    ui.notify(str(exc), type="negative")

            with ui.row().classes("w-full justify-end"):
                ui.button("Save Decision Note", icon="save", on_click=_save_note).props(
                    "unelevated color=primary dense size=sm no-caps"
                )

    def _swap_ab() -> None:
        session.compare.source_a, session.compare.source_b = session.compare.source_b, session.compare.source_a
        _run_and_refresh()

    def _update_cmp_plot() -> None:
        if cmp_plot is not None and getattr(cmp_plot, "visible", True) and session.compare.last_comparison is not None:
            cmp_plot.update_figure(plot_comparison_traces(session.compare.last_comparison, session.compare.selected_metric))

    def _render_common_scenario_controls() -> None:
        src_a = session.compare.source_a or ""
        src_b = session.compare.source_b or ""
        slot_a = session.slots.get(src_a[4:]) if src_a.startswith("doc:") else None
        slot_b = session.slots.get(src_b[4:]) if src_b.startswith("doc:") else None
        if slot_a is None or slot_b is None:
            return
        scen, gov = session.prepare_common_comparison(slot_a, slot_b)
        f_lo_mhz = float((scen.f_min_hz or (scen.freqs_hz or [2.1e9])[0]) / 1e6)
        f_hi_mhz = float((scen.f_max_hz or (scen.freqs_hz or [2.3e9])[-1]) / 1e6)

        def _upd_scen(**kw: Any) -> None:
            assert session.compare.common_scenario is not None
            session.compare.common_scenario = session.compare.common_scenario.model_copy(update=kw)
            session.compare.common_scenario_customized = True
            _show_comparison_freshness()

        def _upd_freq_bound(field: str, value_mhz: float | None) -> None:
            if value_mhz is None:
                return
            current = session.compare.common_scenario
            assert current is not None
            bounds = {
                "f_min_hz": current.f_min_hz or f_lo_mhz * 1e6,
                "f_max_hz": current.f_max_hz or f_hi_mhz * 1e6,
            }
            bounds[field] = value_mhz * 1e6
            _upd_scen(freqs_hz=None, **bounds)

        def _upd_temperature(value: float | None) -> None:
            if value is not None:
                _upd_scen(temp_c=value, headroom_temp_c=value)

        def _upd_blocker(value: float | None) -> None:
            if value is not None:
                _upd_scen(max_blocker_dbm=value, p_avail_s_dbm=value)

        with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
            with ui.card().classes("flex-1 min-w-[340px] p-2.5 border border-slate-200"):
                with ui.row().classes("w-full items-center justify-between mb-1"):
                    ui.label("Common Operating Scenario (Comparison Only)").classes("text-xs font-bold text-slate-800")
                    with ui.row().classes("gap-1"):
                        ui.button("Seed from A", on_click=lambda: (session.seed_common_scenario_from("a"), _run_and_refresh())).props("flat dense size=sm no-caps")
                        ui.button("Seed from B", on_click=lambda: (session.seed_common_scenario_from("b"), _run_and_refresh())).props("flat dense size=sm no-caps")
                with ui.row().classes("w-full gap-1.5 flex-wrap"):
                    ui.number("f_min (MHz)", value=f_lo_mhz, min=0.1, on_change=lambda e: _upd_freq_bound("f_min_hz", e.value)).props("outlined dense").classes("w-28")
                    ui.number("f_max (MHz)", value=f_hi_mhz, min=0.2, on_change=lambda e: _upd_freq_bound("f_max_hz", e.value)).props("outlined dense").classes("w-28")
                    ui.number("RBW (kHz)", value=float(scen.rbw_hz) / 1e3, min=0.001, on_change=lambda e: _upd_scen(rbw_hz=float(e.value or 1.0) * 1e3)).props("outlined dense").classes("w-24")
                    ui.number("RTBW (MHz)", value=float(scen.rtbw_hz) / 1e6, min=0.001, on_change=lambda e: _upd_scen(rtbw_hz=float(e.value or 10.0) * 1e6)).props("outlined dense").classes("w-24")
                    ui.number("Temp (°C)", value=scen.temp_c, on_change=lambda e: _upd_temperature(e.value)).props("outlined dense").classes("w-24")
                    ui.number("Blk (dBm)", value=scen.max_blocker_dbm, on_change=lambda e: _upd_blocker(e.value)).props("outlined dense").classes("w-24")
                    ui.select({"incoherent": "Incoherent", "coherent": "Coherent"}, value=scen.linearity_mode or scen.conservatism.linearity_mode, label="IIP3", on_change=lambda e: _upd_scen(linearity_mode=e.value, conservatism=scen.conservatism.model_copy(update={"linearity_mode": e.value}))).props("outlined dense").classes("w-28")

            with ui.card().classes("flex-1 min-w-[340px] p-2.5 border border-slate-200"):
                with ui.row().classes("w-full items-center justify-between mb-1"):
                    ui.label("Governing Target Set (Distinct from Scenario)").classes("text-xs font-bold text-slate-800")
                    ui.select(
                        options={"a": "Use A's Targets", "b": "Use B's Targets", "custom": "Custom"},
                        value=session.compare.governing_source,
                        on_change=lambda e: _set_gov_source(str(e.value)),
                    ).props("outlined dense").classes("w-40")
                enabled_txt = ", ".join(gov.enabled_targets) if gov.enabled_targets else "None"
                ui.label(f"Enabled: {enabled_txt}").classes("text-[11px] text-slate-600")
                if "MDS" in gov.enabled_targets and gov.spec.target_mds_dbm is not None:
                    ui.number(
                        "Governing MDS Limit (dBm)",
                        value=float(gov.spec.target_mds_dbm),
                        on_change=lambda e: _upd_gov_mds(float(e.value)) if e.value is not None else None,
                    ).props("outlined dense").classes("w-44 mt-1")
                if "RF_DELAY_PHASE" in gov.enabled_targets and gov.max_rf_delay_phase_deg is not None:
                    ui.number(
                        "Governing RF Delay Limit (deg)",
                        value=float(gov.max_rf_delay_phase_deg),
                        on_change=lambda e: _upd_gov_rf_delay(float(e.value)) if e.value is not None else None,
                    ).props("outlined dense").classes("w-48 mt-1")

    def _set_gov_source(src: str) -> None:
        session.compare.governing_source = src  # type: ignore[assignment]
        _run_and_refresh()

    def _upd_gov_mds(val: float) -> None:
        if session.compare.governing_targets is None:
            return
        session.compare.governing_source = "custom"
        g = session.compare.governing_targets
        session.compare.governing_targets = g.model_copy(
            update={"spec": g.spec.model_copy(update={"target_mds_dbm": float(val)})}
        )
        _show_comparison_freshness()

    def _upd_gov_rf_delay(val: float) -> None:
        if session.compare.governing_targets is None:
            return
        session.compare.governing_source = "custom"
        g = session.compare.governing_targets
        session.compare.governing_targets = g.model_copy(update={"max_rf_delay_phase_deg": float(val)})
        _show_comparison_freshness()

    def refresh_compare() -> None:
        compare_body.refresh()

    compare_body()
    return refresh_compare
