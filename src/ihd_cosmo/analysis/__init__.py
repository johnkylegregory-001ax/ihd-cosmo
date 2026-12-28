"""Statistical likelihood, N-D profile fitter, contours, and correlation diagnostics."""

from ihd_cosmo.analysis.correlations import (
    binned_covariance_residuals,
    cross_probe_tension,
    data_correlation_matrix,
    floor_by_epoch,
)
from ihd_cosmo.analysis.fitter import (
    BBN_OMEGA_B_MEAN,
    BBN_OMEGA_B_SIGMA,
    BranchFitSummary,
    FitResult,
    MatchSpec,
    ScaleAnchorError,
    augment_dataset_for_spec,
    fit_dataset,
    profile_contour_2d,
)
from ihd_cosmo.analysis.likelihood import LikelihoodEvaluation, evaluate_likelihood

__all__ = [
    "BBN_OMEGA_B_MEAN",
    "BBN_OMEGA_B_SIGMA",
    "BranchFitSummary",
    "FitResult",
    "LikelihoodEvaluation",
    "MatchSpec",
    "ScaleAnchorError",
    "augment_dataset_for_spec",
    "binned_covariance_residuals",
    "cross_probe_tension",
    "data_correlation_matrix",
    "evaluate_likelihood",
    "fit_dataset",
    "floor_by_epoch",
    "profile_contour_2d",
]
