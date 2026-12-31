"""Exploratory Data Analysis (EDA) package for LUMS PRECON dataset."""

from .dataset_inspection import (
    load_house_csv,
    inspect_dataset_structure,
    inspect_secondary_households,
)
from .data_quality import (
    analyze_data_quality,
    analyze_aggregate_consistency,
)
from .statistical_analysis import (
    compute_descriptive_statistics,
    compute_energy_and_activity_metrics,
    compare_resampling_resolutions,
)
from .time_analysis import (
    compute_time_patterns,
    compute_correlation_matrix,
)
from .visualization import generate_all_eda_figures

__all__ = [
    "load_house_csv",
    "inspect_dataset_structure",
    "inspect_secondary_households",
    "analyze_data_quality",
    "analyze_aggregate_consistency",
    "compute_descriptive_statistics",
    "compute_energy_and_activity_metrics",
    "compare_resampling_resolutions",
    "compute_time_patterns",
    "compute_correlation_matrix",
    "generate_all_eda_figures",
]
