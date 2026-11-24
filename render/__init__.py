"""Pure-Python rendering helpers for corede (zero NiceGUI dependencies)."""

from render.diagram import render_chain_svg
from render.plots import (
    plot_agc_sweep,
    plot_bottleneck_breakdown,
    plot_frequency_response,
    plot_level_ladder,
    plot_lpi_spectrum,
    plot_sfdr_waterfall,
    plot_spur_map,
    plot_sweep_1d,
    plot_sweep_2d,
)
from render.system_diagram import render_system_svg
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
    "plot_agc_sweep",
    "plot_bottleneck_breakdown",
    "plot_frequency_response",
    "plot_level_ladder",
    "plot_lpi_spectrum",
    "plot_sfdr_waterfall",
    "plot_spur_map",
    "plot_sweep_1d",
    "plot_sweep_2d",
    "render_chain_svg",
    "render_system_svg",
]
