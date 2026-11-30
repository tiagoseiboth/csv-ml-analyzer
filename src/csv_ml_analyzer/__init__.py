"""CSV statistical analysis, visualization, and machine learning prediction package."""

from .analysis import (
    CategoricalColumnStats,
    CorrelationMatrixResult,
    DatasetSummary,
    HypothesisTestResult,
    LinearRegressionStats,
    NumericColumnStats,
    OutlierColumnResult,
    TargetCorrelation,
    analyze_dataframe,
    compute_correlation_matrix,
    compute_linear_regression,
    detect_outliers,
    generate_sample_dataset,
    load_csv,
    run_anova_test,
    run_chi_square_test,
    run_two_sample_test,
    summarize_categorical,
)
from .modeling import TrainingResult, predict_dataframe, train_and_evaluate
from .plotting import generate_all_plots

__all__ = [
    "CategoricalColumnStats",
    "CorrelationMatrixResult",
    "DatasetSummary",
    "HypothesisTestResult",
    "LinearRegressionStats",
    "NumericColumnStats",
    "OutlierColumnResult",
    "TargetCorrelation",
    "TrainingResult",
    "analyze_dataframe",
    "compute_correlation_matrix",
    "compute_linear_regression",
    "detect_outliers",
    "generate_all_plots",
    "generate_sample_dataset",
    "load_csv",
    "predict_dataframe",
    "run_anova_test",
    "run_chi_square_test",
    "run_two_sample_test",
    "summarize_categorical",
    "train_and_evaluate",
]
