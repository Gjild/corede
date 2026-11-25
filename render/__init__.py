"""Pure-Python rendering helpers for corede (zero NiceGUI dependencies)."""

from render.diagram import render_chain_svg
from render.plots import (
    extract_level_ladder_traces,
    plot_agc_sweep,
    plot_aoa_tdoa_breakdown,
    plot_bottleneck_breakdown,
    plot_cosite_desense_breakdown,
    plot_frequency_response,
    plot_level_ladder,
    plot_lpi_spectrum,
    plot_monte_carlo_distributions,
    plot_pll_phase_noise_mask,
    plot_sfdr_waterfall,
    plot_spur_map,
    plot_sweep_1d,
    plot_sweep_2d,
    plot_tornado_risk,
)
from render.report import generate_pdr_cdr_report, resolve_report_spec_limits
from render.system_diagram import render_multichannel_system_svg, render_system_svg
from render.tables import (
    StageTableData,
    StageTableRow,
    build_stage_table,
    build_supply_rail_table,
    format_stage_table_html,
    format_stage_table_text,
    format_supply_rail_table_html,
    format_supply_rail_table_text,
)

__all__ = [
    "StageTableData",
    "StageTableRow",
    "build_stage_table",
    "build_supply_rail_table",
    "extract_level_ladder_traces",
    "format_stage_table_html",
    "format_stage_table_text",
    "format_supply_rail_table_html",
    "format_supply_rail_table_text",
    "generate_pdr_cdr_report",
    "plot_agc_sweep",
    "plot_aoa_tdoa_breakdown",
    "plot_bottleneck_breakdown",
    "plot_cosite_desense_breakdown",
    "plot_frequency_response",
    "plot_level_ladder",
    "plot_lpi_spectrum",
    "plot_monte_carlo_distributions",
    "plot_pll_phase_noise_mask",
    "plot_sfdr_waterfall",
    "plot_spur_map",
    "plot_sweep_1d",
    "plot_sweep_2d",
    "plot_tornado_risk",
    "render_chain_svg",
    "render_multichannel_system_svg",
    "render_system_svg",
    "resolve_report_spec_limits",
]
