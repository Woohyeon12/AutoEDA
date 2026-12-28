"""Numerical summaries and statistical analysis independent of Streamlit."""

from .descriptive import describe
from .outlier import multivariate_mask, outlier_mask

__all__ = ["describe", "multivariate_mask", "outlier_mask"]
