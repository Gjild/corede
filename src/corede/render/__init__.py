"""Pure-Python rendering helpers for corede (zero NiceGUI dependencies)."""

from corede.render.diagram import render_chain_svg
from corede.render.plots import (
    extract_level_ladder_traces,
    plot_agc_sweep,
    plot_aoa_tdoa_breakdown,
    plot_bottleneck_breakdown,
    plot_coherence_phase_mechanisms,
    plot_comparison_traces,
    plot_cosite_desense_breakdown,
    plot_empty_state,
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
from corede.render.report import generate_pdr_cdr_report, resolve_report_spec_limits
from corede.render.suite_diagram import render_suite_svg
from corede.render.suite_plots import (
    plot_suite_chassis_power,
    plot_suite_comparison_metric,
    plot_suite_coverage_layers,
    plot_suite_sampled_metric,
)
from corede.render.suite_report import generate_suite_report
from corede.render.system_diagram import render_multichannel_system_svg, render_system_svg
from corede.render.tables import (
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
    "generate_suite_report",
    "plot_agc_sweep",
    "plot_aoa_tdoa_breakdown",
    "plot_bottleneck_breakdown",
    "plot_coherence_phase_mechanisms",
    "plot_comparison_traces",
    "plot_cosite_desense_breakdown",
    "plot_empty_state",
    "plot_frequency_response",
    "plot_level_ladder",
    "plot_lpi_spectrum",
    "plot_monte_carlo_distributions",
    "plot_pll_phase_noise_mask",
    "plot_sfdr_waterfall",
    "plot_spur_map",
    "plot_suite_chassis_power",
    "plot_suite_comparison_metric",
    "plot_suite_coverage_layers",
    "plot_suite_sampled_metric",
    "plot_sweep_1d",
    "plot_sweep_2d",
    "plot_tornado_risk",
    "render_chain_svg",
    "render_multichannel_system_svg",
    "render_suite_svg",
    "render_system_svg",
    "resolve_report_spec_limits",
]
