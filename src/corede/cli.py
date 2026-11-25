"""corede command-line interface (``corede ui`` / ``corede eval`` / ``corede import-s2p``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np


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

    p_eval = sub.add_parser("eval", help="Run a headless cascade + compliance summary on a preset or JSON sidecar.")
    p_eval.add_argument(
        "--preset",
        default="Direct-RF Shelter LNA (L/S-Band)",
        help="Built-in preset name (default: 'Direct-RF Shelter LNA (L/S-Band)').",
    )
    p_eval.add_argument("--sidecar", type=Path, default=None, help="Path to a chain JSON sidecar file.")
    p_eval.add_argument("--list-presets", action="store_true", help="List available preset names and exit.")

    p_imp = sub.add_parser("import-s2p", help="Run the Touchstone .s2p COTS YAML importer.")
    p_imp.add_argument("import_args", nargs=argparse.REMAINDER, help="Arguments forwarded to corede.tools.import_s2p.")

    args = parser.parse_args(argv)
    if args.command is None:
        # Bare `corede` (e.g. `uv run corede`) launches the workbench with default `ui` options.
        args = parser.parse_args(["ui"])

    if args.command == "ui":
        from corede.ui.app import main as ui_main

        ui_main(host=args.host, port=args.port, show=not args.no_show)
        return 0

    if args.command == "eval":
        from corede.designs.presets.elint_dual_superhet import get_elint_presets
        from corede.designs.presets.sub6_baseline import get_presets
        from corede.engine import evaluate_cascade, evaluate_compliance, load_chain_sidecar_json

        presets = {**get_presets(), **get_elint_presets()}
        if args.list_presets:
            for name in presets:
                print(name)
            return 0

        if args.sidecar is not None:
            chain, meta = load_chain_sidecar_json(args.sidecar)
            ec = meta.get("eval_conditions") or {}
            freqs = np.asarray(ec.get("freqs_hz", [1.0e9, 2.0e9]), dtype=float)
            spec = None
        else:
            if args.preset not in presets:
                raise SystemExit(f"Unknown preset '{args.preset}'. Use `corede eval --list-presets`.")
            chain, spec, freqs = presets[args.preset]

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

    if args.command == "import-s2p":
        from corede.tools.import_s2p import main as import_main

        return int(import_main(args.import_args))

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
