"""corede command-line interface (``corede ui`` / ``corede eval`` / ``corede import-s2p``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys

import numpy as np


def _print_shared_summary(record, *, verbose: bool = False) -> None:
    """Print canonical resolved evaluation summary from a SharedEvaluationRecord."""
    def _extrema_str(metric: str, mode: str, unit: str) -> str:
        m = record.metrics.get(metric)
        if m is None:
            return "n/a"
        vals = [v for v in m.values if v is not None]
        if not vals:
            return f"n/a ({m.unavailable_reason or m.evidence_status})"
        val = max(vals) if mode == "max" else min(vals)
        return f"{val:.2f} {unit}"

    freqs = record.evaluated_grid_hz
    print(f"Design: {record.design_name} ({record.design_id}) | Full Eval ID: {record.full_short_id}")
    print(
        f"Span: {freqs[0]/1e6:.1f}-{freqs[-1]/1e6:.1f} MHz | "
        f"Worst NF: {_extrema_str('NF_IEEE', 'max', 'dB')} | "
        f"Min G_T: {_extrema_str('G_T', 'min', 'dB')} | "
        f"Worst MDS: {_extrema_str('MDS', 'max', 'dBm')} | "
        f"Min SFDR3: {_extrema_str('SFDR3', 'min', 'dB')} | "
        f"ADC Headroom: {_extrema_str('ADC_CLIPPING_HEADROOM', 'min', 'dB')} | "
        f"Compliance: {record.overall_status.value}"
    )
    if verbose:
        conds = record.effective_conditions
        print(
            "Effective Corners: "
            f"T_casc={conds.get('temp_corners_cascade_c')} | "
            f"T_hr={conds.get('temp_corners_headroom_c')} | "
            f"T_coh={conds.get('temp_corners_coherence_c')} | "
            f"blocker_eval_mode={conds.get('blocker_eval_mode', 'same_state')}"
        )
        if conds.get("blocker_eval_mode") == "agc_mitigated":
            print(
                f"AGC States: sens={conds.get('sensitivity_state_name')} | "
                f"blocker={conds.get('blocker_state_name')}"
            )
        if record.target_rows:
            print("Governing Targets:")
            for r in record.target_rows:
                val_s = f"{r.nominal_value:.3g} {r.unit}" if r.nominal_value is not None else "n/a"
                lim_s = f"{r.limit:.3g}" if r.limit is not None else "n/a"
                mgn_s = f"{r.nominal_margin:+.2f}" if r.nominal_margin is not None else "n/a"
                print(f"  [{r.status.value}] {r.metric}: {val_s} (limit {lim_s}, margin {mgn_s})")
        if record.diagnostic_rows:
            print("Diagnostic Metrics:")
            for r in record.diagnostic_rows:
                val_s = f"{r.nominal_value:.3g} {r.unit}" if r.nominal_value is not None else "n/a"
                print(f"  [{r.status.value}] {r.metric}: {val_s}")
        print("Metric Evidence Qualifications:")
        for m_name, m_rec in record.metrics.items():
            print(f"  {m_name}: {m_rec.evidence_qualification} ({m_rec.evidence_status})")
        if record.warnings:
            print(f"Audit Warnings ({len(record.warnings)}):")
            for w in record.warnings:
                print(f"  [{w.severity.value}] {w.code}: {w.message}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI dispatcher for launching the NiceGUI workbench, headless eval, or s2p import."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "import-s2p":
        from corede.tools.import_s2p import main as import_main

        try:
            return import_main(argv[1:], prog="corede import-s2p")
        except (ValueError, OSError, EOFError) as exc:
            print(f"Error importing Touchstone data: {exc}", file=sys.stderr)
            return 2

    parser = argparse.ArgumentParser(
        prog="corede",
        description=(
            "Coherent RF Receiver Chain Designer (RF-as-Code workbench & headless CLI). "
            "Running `corede` with no command launches the NiceGUI workbench."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    p_ui = sub.add_parser("ui", help="Launch the NiceGUI interactive RF workbench.")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_ui.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    p_ui.add_argument("--no-show", action="store_true", help="Do not open a browser window automatically.")
    p_ui.add_argument(
        "--workspace-dir",
        type=Path,
        default=None,
        help="Optional local workspace directory for atomic RF-as-Code saves.",
    )

    p_eval = sub.add_parser("eval", help="Run a headless evaluation on a design file, suite, preset, or JSON sidecar.")
    p_eval.add_argument(
        "--preset",
        default=None,
        help="Built-in preset name (default: 'Direct-RF Shelter LNA (L/S-Band)').",
    )
    p_eval.add_argument("--design", type=Path, default=None, help="Path to a .corede.json DesignDocument.")
    p_eval.add_argument("--suite", type=Path, default=None, help="Path to a .corede-suite.json SystemSuite.")
    p_eval.add_argument("--sidecar", type=Path, default=None, help="Path to a legacy chain or workspace JSON sidecar.")
    p_eval.add_argument("--results", type=Path, default=None, help="Optional path to write machine-readable JSON results.")
    p_eval.add_argument("--csv", type=Path, default=None, help="Optional path to write tabular CSV results.")
    p_eval.add_argument("--verbose", action="store_true", help="Print corners, compliance tables, evidence, and warnings.")
    p_eval.add_argument("--list-presets", action="store_true", help="List available preset names and exit.")

    p_cmp = sub.add_parser("compare", help="Compare two .corede.json designs.")
    p_cmp.add_argument("--a", type=Path, required=True, help="Path to Design A (.corede.json).")
    p_cmp.add_argument("--b", type=Path, required=True, help="Path to Design B (.corede.json).")
    p_cmp.add_argument(
        "--mode",
        choices=("common_scenario", "as_evaluated"),
        default="common_scenario",
        help="Comparison mode (default: common_scenario).",
    )
    p_cmp.add_argument("--scenario-from", choices=("a", "b"), default="a", help="Scenario source for common_scenario.")
    p_cmp.add_argument("--targets-from", choices=("a", "b"), default="a", help="Targets source for common_scenario.")
    p_cmp.add_argument("--out", type=Path, default=None, help="Optional path to write .comparison.json.")
    p_cmp.add_argument("--csv", type=Path, default=None, help="Optional path to write comparison CSV.")
    p_cmp.add_argument("--decision", choices=("select_a", "select_b", "defer"), default=None, help="Optional DecisionNote decision.")
    p_cmp.add_argument("--rationale", default=None, help="Decision rationale (required if --decision is set).")
    p_cmp.add_argument("--decisive-metric", default=None, help="Decisive metric name for DecisionNote.")
    p_cmp.add_argument(
        "--coverage-limitation",
        action="append",
        default=[],
        help="Repeatable coverage limitation note for DecisionNote.",
    )

    p_rep = sub.add_parser("replay", help="Replay and verify a .comparison.json or .suite-replay.json artifact.")
    p_rep.add_argument("file", type=Path, help="Path to .comparison.json or .suite-replay.json artifact.")
    p_rep.add_argument("--strict", action="store_true", help="Require 100% reconciliation with zero discrepancies.")

    p_rpt = sub.add_parser("report", help="Generate a standalone PDR/CDR HTML report for a design or SystemSuite.")
    p_rpt_src = p_rpt.add_mutually_exclusive_group(required=True)
    p_rpt_src.add_argument("--design", type=Path, default=None, help="Path to .corede.json DesignDocument.")
    p_rpt_src.add_argument("--suite", type=Path, default=None, help="Path to .corede-suite.json SystemSuite.")
    p_rpt_src.add_argument("--suite-result", type=Path, default=None, help="Path to .suite-result.json SuiteEvaluationRecord.")
    p_rpt.add_argument("--out", type=Path, required=True, help="Output HTML file path.")
    p_rpt.add_argument("--include-audits", action="store_true", help="Run spurs, AGC, LPI, and Monte Carlo audits.")

    p_cs = sub.add_parser("compare-suite", help="Compare two .corede-suite.json SystemSuites against a frozen brief.")
    p_cs.add_argument("--a", type=Path, required=True, help="Path to Suite A (.corede-suite.json).")
    p_cs.add_argument("--b", type=Path, required=True, help="Path to Suite B (.corede-suite.json).")
    p_cs.add_argument("--brief-from", choices=("a", "b"), default="a", help="Brief source (default: a).")
    p_cs.add_argument("--out", type=Path, default=None, help="Optional path to write .suite-comparison.json.")
    p_cs.add_argument("--replay-bundle", type=Path, default=None, help="Optional path to write .suite-replay.json.")
    p_cs.add_argument("--decision", choices=("select_a", "select_b", "defer"), default=None, help="Optional decision.")
    p_cs.add_argument("--rationale", default=None, help="Decision rationale (required if --decision is set).")
    p_cs.add_argument("--decisive-metric", default=None, help="Decisive requirement/metric name.")
    p_cs.add_argument("--coverage-limitation", action="append", default=[], help="Repeatable coverage limitation note.")

    sub.add_parser("import-s2p", help="Run the Touchstone .s2p COTS YAML importer.")

    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["ui"])

    if args.command == "ui":
        from corede.ui.app import main as ui_main

        ui_main(host=args.host, port=args.port, show=not args.no_show, workspace_dir=args.workspace_dir)
        return 0

    if args.command == "eval":
        from corede.designs.presets.elint_dual_superhet import get_elint_presets
        from corede.designs.presets.sub6_baseline import get_presets
        from corede.engine import (
            DesignDocument,
            DesignRequirements,
            EvaluationScenario,
            evaluate_cascade,
            evaluate_compliance,
            evaluate_design,
            export_evaluation_csv,
            export_evaluation_json,
            import_legacy_chain_sidecar,
            import_legacy_workspace,
            load_design_document,
        )

        presets = {**get_presets(), **get_elint_presets()}
        if args.list_presets:
            for name in presets:
                print(name)
            return 0

        try:
            explicit_sources = sum(
                1 for x in (args.design, args.suite, args.sidecar, args.preset) if x is not None
            ) + (1 if args.list_presets else 0)
            if explicit_sources > 1:
                print("eval source flags (--suite, --design, --sidecar, --preset, --list-presets) are mutually exclusive.", file=sys.stderr)
                return 2

            if args.suite is not None:
                from corede.engine import evaluate_suite, export_suite_result_json, load_system_suite

                suite = load_system_suite(args.suite)
                s_rec = evaluate_suite(suite)
                print(
                    f"SystemSuite: {s_rec.suite_name} ({s_rec.suite_id}) | "
                    f"Run ID: {s_rec.suite_run_id[:12]} | Verdict: {s_rec.overall_status.value}"
                )
                for r in s_rec.governing_rows:
                    if args.verbose or r.status.value != "PASS":
                        val_s = f"{r.value:.4g} {r.unit or ''}".strip() if r.value is not None else "n/a"
                        print(f"  [{r.status.value}] {r.row_id} ({r.method}): {val_s} — {r.reason}")
                if args.results is not None:
                    export_suite_result_json(s_rec, args.results)
                return 0

            if args.preset is None:
                args.preset = "Direct-RF Shelter LNA (L/S-Band)"

            if args.design is not None:
                doc = load_design_document(args.design)
                record = evaluate_design(doc, mode="guided")
                _print_shared_summary(record, verbose=args.verbose)
                if args.results is not None:
                    export_evaluation_json(record, args.results)
                if args.csv is not None:
                    export_evaluation_csv(record, args.csv)
                return 0

            if args.sidecar is not None:
                raw_text = args.sidecar.read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError("Legacy sidecar must be a JSON object.")
                ec = parsed.get("eval_conditions") or {}
                if isinstance(ec, dict) and ec.get("workspace") is not None:
                    conv = import_legacy_workspace(args.sidecar)
                    if conv.unresolved_assets:
                        raise FileNotFoundError(
                            f"Missing required external evidence file(s): {', '.join(conv.unresolved_assets)}"
                        )
                    record = evaluate_design(conv.active, mode="legacy")
                    _print_shared_summary(record, verbose=args.verbose)
                    if args.results is not None:
                        export_evaluation_json(record, args.results)
                    if args.csv is not None:
                        export_evaluation_csv(record, args.csv)
                    return 0

                doc, missing_fields = import_legacy_chain_sidecar(args.sidecar)
                if missing_fields:
                    print(
                        f"Legacy chain-only sidecar missing scenario/requirement fields: {', '.join(missing_fields)}; "
                        f"using defaults (T={doc.scenario.temp_c} C, blocker={doc.scenario.max_blocker_dbm} dBm).",
                        file=sys.stderr,
                    )
                record = evaluate_design(doc, mode="legacy")
                _print_shared_summary(record, verbose=args.verbose)
                if args.results is not None:
                    export_evaluation_json(record, args.results)
                if args.csv is not None:
                    export_evaluation_csv(record, args.csv)
                return 0

            if args.preset not in presets:
                print(f"Unknown preset '{args.preset}'. Use `corede eval --list-presets`.", file=sys.stderr)
                return 2
            chain, spec, freqs = presets[args.preset]
            if args.results is not None or args.csv is not None:
                doc = DesignDocument(
                    name=chain.name,
                    chain=chain,
                    requirements=DesignRequirements(spec=spec),
                    scenario=EvaluationScenario(
                        freqs_hz=[float(f) for f in freqs],
                        grid_mode="fixed",
                        f_min_hz=float(freqs[0]),
                        f_max_hz=float(freqs[-1]),
                        rbw_hz=float(chain.rbw_hz),
                        rtbw_hz=float(chain.rtbw_hz),
                        snr_min_db=float(chain.snr_min_db),
                    ),
                )
                record = evaluate_design(doc, mode="legacy")
                _print_shared_summary(record, verbose=args.verbose)
                if args.results is not None:
                    export_evaluation_json(record, args.results)
                if args.csv is not None:
                    export_evaluation_csv(record, args.csv)
                return 0

            casc = evaluate_cascade(chain, freqs)
            comp = evaluate_compliance(chain, freqs, spec=spec, cascade_result=casc)
            print(f"Chain: {chain.name} | Eval ID: {casc.eval_identity.short_id if casc.eval_identity else 'n/a'}")
            print(
                f"Span: {freqs[0]/1e6:.1f}-{freqs[-1]/1e6:.1f} MHz | "
                f"Worst NF: {float(np.nanmax(casc.nf_ieee_db)):.2f} dB | "
                f"Min G_T: {float(np.nanmin(casc.g_t_tot_db)):.2f} dB | "
                f"Worst MDS: {float(np.nanmax(casc.mds_rbw_dbm)):.2f} dBm | "
                f"Min IIP3: {float(np.nanmin(casc.iip3_dbm)):.2f} dBm | "
                f"Compliance: {comp.overall_status.value}"
            )
            return 0
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            print(f"Error evaluating design: {exc}", file=sys.stderr)
            return 2

    if args.command == "compare":
        from corede.engine import (
            DecisionNote,
            compare_as_evaluated,
            compare_common_scenario_with_details,
            evaluate_design,
            export_comparison_csv,
            export_comparison_json,
            load_design_document,
        )

        try:
            doc_a = load_design_document(args.a)
            doc_b = load_design_document(args.b)
            decision_note: DecisionNote | None = None
            if args.decision is not None:
                if not args.rationale:
                    print("--rationale is required when --decision is specified.", file=sys.stderr)
                    return 2
                decision_note = DecisionNote(
                    decision=args.decision,
                    rationale=args.rationale,
                    decisive_metric=args.decisive_metric,
                    coverage_limitations=list(args.coverage_limitation),
                )
            if args.mode == "common_scenario":
                common_scen = doc_a.scenario if args.scenario_from == "a" else doc_b.scenario
                gov_targets = doc_a.requirements if args.targets_from == "a" else doc_b.requirements
                cmp_rec, *_ = compare_common_scenario_with_details(
                    doc_a,
                    doc_b,
                    common_scenario=common_scen,
                    governing_targets=gov_targets,
                    decision_note=decision_note,
                    embed_snapshots=True,
                )
            else:
                rec_a = evaluate_design(doc_a, mode="guided")
                rec_b = evaluate_design(doc_b, mode="guided")
                cmp_rec = compare_as_evaluated(rec_a, rec_b, decision_note=decision_note)

            print(
                f"Compare [{cmp_rec.mode}] | A={cmp_rec.design_a_name} ({cmp_rec.full_evaluation_id_a[:12]}) "
                f"vs B={cmp_rec.design_b_name} ({cmp_rec.full_evaluation_id_b[:12]}) | "
                f"Replay={cmp_rec.replay_capability}"
            )
            for m_name, mc in cmp_rec.metrics.items():
                if mc.delta_available and mc.worst_delta is not None:
                    print(
                        f"  {m_name}: A={mc.worst_a:.2f} {mc.units_value} | "
                        f"B={mc.worst_b:.2f} {mc.units_value} | Delta(B-A)={mc.worst_delta:+.2f} {mc.units_delta}"
                    )
                else:
                    reason = mc.delta_unavailable_reason or "no comparable values"
                    print(f"  {m_name}: Delta unavailable ({reason})")
            if args.out is not None:
                export_comparison_json(cmp_rec, args.out)
            if args.csv is not None:
                export_comparison_csv(cmp_rec, args.csv)
            return 0
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            print(f"Error comparing designs: {exc}", file=sys.stderr)
            return 2

    if args.command == "compare-suite":
        from corede.engine import (
            SuiteDecisionNote,
            compare_suites,
            create_suite_replay_bundle,
            export_suite_comparison_json,
            export_suite_replay_json,
            load_system_suite,
        )

        try:
            sa = load_system_suite(args.a)
            sb = load_system_suite(args.b)
            note: SuiteDecisionNote | None = None
            if args.decision is not None:
                if not args.rationale:
                    print("--rationale is required when --decision is specified.", file=sys.stderr)
                    return 2
                note = SuiteDecisionNote(
                    decision=args.decision,
                    rationale=args.rationale,
                    decisive_requirement=args.decisive_metric,
                    coverage_limitations=list(args.coverage_limitation),
                )
            cmp_rec = compare_suites(sa, sb, brief_from=args.brief_from, decision_note=note)
            print(
                f"Compare-Suite [brief={cmp_rec.brief_from}] | "
                f"A={cmp_rec.suite_a_name} ({cmp_rec.run_id_a[:12]}, {cmp_rec.record_a.overall_status.value}) vs "
                f"B={cmp_rec.suite_b_name} ({cmp_rec.run_id_b[:12]}, {cmp_rec.record_b.overall_status.value})"
            )
            if args.out is not None:
                export_suite_comparison_json(cmp_rec, args.out)
            if args.replay_bundle is not None:
                bundle = create_suite_replay_bundle(cmp_rec, sa, sb)
                export_suite_replay_json(bundle, args.replay_bundle)
            return 0
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            print(f"Error comparing suites: {exc}", file=sys.stderr)
            return 2

    if args.command == "replay":
        from corede.engine import (
            load_comparison_json,
            load_suite_replay_json,
            parse_strict_json,
            replay_comparison,
            replay_suite_bundle,
        )

        try:
            raw_parsed = parse_strict_json(args.file.read_text(encoding="utf-8"))
            if isinstance(raw_parsed, dict) and raw_parsed.get("format") == "corede.suite_replay":
                bundle = load_suite_replay_json(args.file)
                s_res = replay_suite_bundle(bundle)
                print(
                    f"Suite Replay Reconciled={s_res.reconciled} | SolverMatch={not s_res.solver_version_changed} | "
                    f"Discrepancies={len(s_res.discrepancies)}"
                )
                for d in s_res.discrepancies:
                    print(f"  - {d}")
                if not s_res.reconciled or (args.strict and s_res.discrepancies):
                    return 1
                return 0

            cmp_rec = load_comparison_json(args.file)
            if cmp_rec.replay_capability == "inspection_only" or cmp_rec.snapshot_a is None or cmp_rec.snapshot_b is None:
                print(
                    f"Comparison '{args.file}' is inspection_only or missing embedded snapshots.",
                    file=sys.stderr,
                )
                return 2
            res = replay_comparison(cmp_rec)
            print(
                f"Replay Reconciled={res.reconciled} | SolverMatch={not res.solver_version_changed} | "
                f"Discrepancies={len(res.discrepancies)}"
            )
            for d in res.discrepancies:
                print(f"  - {d}")
            if not res.reconciled or (args.strict and res.discrepancies):
                return 1
            return 0
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            print(f"Error replaying comparison: {exc}", file=sys.stderr)
            return 2

    if args.command == "report":
        from corede.engine import (
            AGCState,
            ArtifactMaterializer,
            DSA,
            analyze_spurs,
            compute_supply_rail_rollup,
            evaluate_compliance,
            evaluate_design_with_details,
            evaluate_lpi_audit,
            load_design_document,
            resolve_mc_spec_limits,
            run_monte_carlo,
        )
        from corede.render.report import generate_pdr_cdr_report

        try:
            if args.suite is not None or args.suite_result is not None:
                from corede.engine import evaluate_suite, load_suite_result_json, load_system_suite
                from corede.render import generate_suite_report

                if args.suite is not None:
                    s_rec = evaluate_suite(load_system_suite(args.suite))
                else:
                    s_rec = load_suite_result_json(args.suite_result)
                generate_suite_report(s_rec, output_path=args.out)
                print(f"Wrote SystemSuite HTML report: {args.out} (Run ID: {s_rec.suite_run_id[:12]})")
                return 0

            doc = load_design_document(args.design)
            record, casc, coh, adc_res, comp = evaluate_design_with_details(doc, mode="guided")
            freqs = np.asarray(record.evaluated_grid_hz, dtype=float)
            eff_chain = ArtifactMaterializer().resolve_chain_artifacts(
                doc.chain, doc.artifacts, doc.evidence_bindings
            ).model_copy(
                update={
                    "rbw_hz": float(doc.scenario.rbw_hz),
                    "rtbw_hz": float(doc.scenario.rtbw_hz),
                    "snr_min_db": float(doc.scenario.snr_min_db),
                }
            )
            report_chain = eff_chain
            if doc.scenario.blocker_eval_mode == "agc_mitigated" and doc.agc_states:
                from corede.engine import apply_agc_state

                s_name = doc.sensitivity_state_name or doc.agc_states[0].name
                s_obj = next(st for st in doc.agc_states if st.name == s_name)
                report_chain = apply_agc_state(eff_chain, s_obj)
            spur_res = None
            lpi_res = None
            mc_res = None
            cfg = doc.scenario.conservatism.model_copy(
                update={"linearity_mode": doc.scenario.linearity_mode or doc.scenario.conservatism.linearity_mode}
            )
            rollup = compute_supply_rail_rollup(report_chain, channel_multiplier=doc.coherence.n_channels)
            if args.include_audits:
                audit = doc.effective_audit_settings
                spur_res = analyze_spurs(
                    report_chain,
                    freqs,
                    p_rf_dbm=float(
                        doc.requirements.spec.mixer_spur_input_dbm
                        if doc.requirements.spec.mixer_spur_input_dbm is not None else doc.scenario.max_blocker_dbm
                    ),
                    temp_c=float(casc.evaluated_temp_corners_c[0]),
                    blocker_tone=audit.mixer_spur_blocker,
                    conservatism=cfg,
                )
                dsa_ids = [s.id for s in eff_chain.stages if isinstance(s, DSA) and not s.bypassed]
                agc_states = list(doc.agc_states) or [
                    AGCState(name="high_gain", dsa_attenuations_db={sid: 0.0 for sid in dsa_ids}),
                    AGCState(name="mid_atten", dsa_attenuations_db={sid: 12.0 for sid in dsa_ids}),
                    AGCState(name="high_atten", dsa_attenuations_db={sid: 24.0 for sid in dsa_ids}),
                ]
                lpi_res = evaluate_lpi_audit(
                    eff_chain,
                    agc_states=agc_states,
                    pcb_isolation_floor_db=float(doc.requirements.spec.lpi_pcb_isolation_floor_db),
                    max_lpi_dbm=float(doc.requirements.spec.max_lpi_dbm),
                    freqs_rf_hz=freqs,
                    temp_c=float(casc.evaluated_temp_corners_c[0]),
                    conservatism=doc.scenario.conservatism,
                )
                mc_res = run_monte_carlo(
                    report_chain,
                    freqs,
                    n_trials=int(audit.mc_trials),
                    conservatism=cfg,
                    temp_corners=tuple(casc.evaluated_temp_corners_c),
                    spec_limits=resolve_mc_spec_limits(doc.requirements.spec),
                    include_samples=True,
                    max_blocker_dbm=float(doc.scenario.max_blocker_dbm),
                )
                reqs = doc.requirements
                comp = evaluate_compliance(
                    report_chain,
                    freqs,
                    spec=reqs.spec,
                    cascade_result=casc,
                    mc_result=mc_res,
                    rail_rollup=rollup,
                    spur_result=spur_res,
                    lpi_result=lpi_res,
                    conservatism=cfg,
                    max_blocker_dbm=float(doc.scenario.max_blocker_dbm),
                    enabled_targets=set(reqs.enabled_targets),
                    target_temp_scopes_c=reqs.target_temp_scopes_c or None,
                    coherence_result=coh,
                    rf_delay_phase_limit_deg=reqs.max_rf_delay_phase_deg,
                    rf_delay_rtbw_hz=reqs.rf_delay_rtbw_hz,
                    adc_interface=adc_res,
                    min_adc_headroom_db=reqs.min_adc_headroom_db,
                    require_evidenced_for_unqualified_pass=True,
                    include_diagnostics=True,
                )
            generate_pdr_cdr_report(
                report_chain,
                freqs,
                title=f"PDR / CDR RF Receiver Proof Package — {doc.name}",
                spec=doc.requirements.spec,
                conservatism=cfg,
                temp_corners_c=tuple(casc.evaluated_temp_corners_c),
                linearity_mode=cfg.linearity_mode,
                p_avail_s_dbm=float(doc.scenario.effective_p_avail_s_dbm),
                cascade_result=casc,
                spur_result=spur_res,
                lpi_result=lpi_res,
                mc_result=mc_res,
                rail_rollup=rollup,
                coherence_result=coh,
                channel_array=doc.coherence.to_channel_array(report_chain, array_id=f"{doc.design_id}_array"),
                adc_interface=adc_res,
                max_blocker_dbm=float(doc.scenario.max_blocker_dbm),
                output_path=args.out,
                shared_record=record,
                enabled_targets=set(doc.requirements.enabled_targets),
                compliance_result=comp,
            )
            print(f"Wrote PDR/CDR HTML report: {args.out} (Eval ID: {record.full_short_id})")
            return 0
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            print(f"Error generating report: {exc}", file=sys.stderr)
            return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
