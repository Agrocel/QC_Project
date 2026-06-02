"""Industrial AI Control Center — Streamlit utility modules."""
from .data_loader import (
    load_dashboard_data, load_runtime_stats,
    load_rootcause_data, load_recommendations,
    load_stability_data, load_executive_summary,
    load_temporal_dataset, load_validation_summary,
)
from .chart_builder import (
    kpi_card, risk_donut, risk_timeline, recovery_trend,
    monthly_performance, stability_timeline, gauge_chart,
    anomaly_timeline, driver_bar, waterfall_drivers, season_boxplot,
    monthly_heatmap, actual_vs_predicted,
    # EDA dashboard chart functions
    eda_monthly_trend_line, eda_stage_bar_comparison, eda_stage_yearly_line_comparison,
    eda_rainfall_correlation, eda_seasonal_recovery_comparison,
    eda_risk_distribution_pie, eda_risk_drivers_bar,
    eda_monthly_risk_trend, eda_consistency_histogram,
    eda_monthly_consistency_trend,
    # Process topology constants (INPUT / WASTE / PRODUCT)
    STAGE_ROLES, PARAMETER_BEHAVIOR, PROCESS_FLOW_SEQUENCE,
)

from .risk_utils import (
    classify_risk, risk_color, compute_alert_summary, RISK_PALETTE,
)
from .recommendation_utils import (
    categorize_recommendations, filter_recommendations,
    priority_mapping, PRIORITY_PALETTE,
)
from .human_language import (
    driver_to_plain, drivers_to_reasons, categorize_driver,
    get_playbook, summarize_alerts, build_alert_card,
    DRIVER_PLAIN_LANGUAGE, DRIVER_CATEGORY, ISSUE_PLAYBOOK,
)
from .validation_engine import (
    ValidationEngine, ValidationReport, CheckResult,
    validate, get_engine,
    STATUS_VERIFIED, STATUS_WARNING, STATUS_FAILED,
)
from .ui import (
    ensure_validated_data, render_health_bar, render_date_warning,
    validated_panel,
)
from .state import (
    init_global_state, invalidate_global_state, render_global_filter_sidebar,
    get_master_df, get_filtered_df, get_temporal_df, get_filtered_temporal_df,
    get_validation_report, get_filters,
    CANONICAL_SEASONS,
)
from .metrics import (
    compute_dashboard_metrics,
    batch_count, batch_count_where,
    risk_level_counts, at_risk_count,
    fco_pass_fail, fco_subset, fco_fail_mask,
    average_recovery_index, average_failure_prob,
    at_risk_with_drivers, one_row_per_batch,
    RISK_LEVELS, AT_RISK_LEVELS, FCO_STAGE, FCO_LIMITS, DRIVER_SKIPLIST,
)