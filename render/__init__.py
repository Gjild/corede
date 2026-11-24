"""Pure-Python rendering helpers for corede (zero NiceGUI dependencies)."""

from render.diagram import render_chain_svg
from render.plots import (
    plot_bottleneck_breakdown,
    plot_frequency_response,
    plot_level_ladder,
    plot_sfdr_waterfall,
    plot_sweep_1d,
)
from render.tables import (
    StageTableData,
    StageTableRow,
    build_stage_table,
    format_stage_table_html,
    format_stage_table_text,
)

__all__ = [
    "StageTableData",
    "StageTableRow",
    "build_stage_table",
    "format_stage_table_html",
    "format_stage_table_text",
    "plot_bottleneck_breakdown",
    "plot_frequency_response",
    "plot_level_ladder",
    "plot_sfdr_waterfall",
    "plot_sweep_1d",
    "render_chain_svg",
]
