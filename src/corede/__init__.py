"""corede — Coherent RF Receiver Chain Designer.

Package layout (src layout):

- ``corede.engine``  — generic RF physics, budgeter, and comparison library.
- ``corede.render``  — Plotly plots, tables, SVG diagrams, and reports (UI-independent).
- ``corede.ui``      — thin NiceGUI web workbench.
- ``corede.designs`` — domain presets (``corede.designs.presets``).
- ``corede.tools``   — COTS onboarding tooling (Touchstone importer).
- ``corede/parts/``  — bundled human-verified COTS / EVB YAML + Touchstone data.
- ``corede.cli``     — ``corede`` command-line entry point.
"""

from __future__ import annotations

from collections.abc import Sequence

__version__ = "0.1.0"

__all__ = ["__version__", "main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``corede`` CLI (lazy import keeps ``import corede.engine`` lightweight)."""
    from corede.cli import main as _cli_main

    return _cli_main(argv)
