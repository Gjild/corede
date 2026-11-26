"""corede command-line interface (``corede ui`` / ``corede eval`` / ``corede import-s2p``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys

import numpy as np


def _print_shared_summary(record) -> None:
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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI dispatcher for launching the NiceGUI workbench, headless eval, or s2p import."""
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

    p_eval = sub.add_parser("eval", help="Run a headless evaluation on a design file, preset, or JSON sidecar.")
    p_eval.add_argument(
        "--preset",
        default="Direct-RF Shelter LNA (L/S-Band)",
        help="Built-in preset name (default: 'Direct-RF Shelter LNA (L/S-Band)').",
    )
    p_eval.add_argument("--design", type=Path, default=None, help="Path to a .corede.json DesignDocument.")
    p_eval.add_argument("--sidecar", type=Path, default=None, help="Path to a legacy chain or workspace JSON sidecar.")
    p_eval.add_argument("--results", type=Path, default=None, help="Optional path to write machine-readable JSON results.")
    p_eval.add_argument("--csv", type=Path, default=None, help="Optional path to write tabular CSV results.")
    p_eval.add_argument("--list-presets", action="store_true", help="List available preset names and exit.")

    p_imp = sub.add_parser("import-s2p", help="Run the Touchstone .s2p COTS YAML importer.")
    p_imp.add_argument("import_args", nargs=argparse.REMAINDER, help="Arguments forwarded to corede.tools.import_s2p.")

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
            if args.design is not None:
                doc = load_design_document(args.design)
                record = evaluate_design(doc, mode="guided")
                _print_shared_summary(record)
                if args.results is not None:
                    export_evaluation_json(record, args.results)
                if args.csv is not None:
                    export_evaluation_csv(record, args.csv)
                return 0

            if args.sidecar is not None:
                raw_text = args.sidecar.read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
                ec = parsed.get("eval_conditions") or {}
                if isinstance(ec, dict) and ec.get("workspace") is not None:
                    conv = import_legacy_workspace(args.sidecar)
                    if conv.unresolved_assets:
                        raise FileNotFoundError(
                            f"Missing required external evidence file(s): {', '.join(conv.unresolved_assets)}"
                        )
                    record = evaluate_design(conv.active, mode="legacy")
                    _print_shared_summary(record)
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
                _print_shared_summary(record)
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
                _print_shared_summary(record)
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

    if args.command == "import-s2p":
        from corede.tools.import_s2p import main as import_main

        return int(import_main(args.import_args))

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
