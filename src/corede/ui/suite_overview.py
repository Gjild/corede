"""Backward-compatible wrapper delegating SystemSuite Overview to ``suite_evaluate``."""

from __future__ import annotations

from corede.ui.suite_evaluate import build_suite_evaluate_workspace
from corede.ui.toolbar import WorkbenchUIContext


def build_suite_workspace(ctx: WorkbenchUIContext):
    """Render the SystemSuite Evaluate/Overview workspace and return its refresh callable."""
    refresh = build_suite_evaluate_workspace(ctx)
    ctx.workspace_refreshers["suite"] = refresh
    ctx.workspace_refreshers["suite_evaluate"] = refresh
    return refresh
