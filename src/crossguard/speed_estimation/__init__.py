"""Calibrated, timestamp-based vehicle motion estimates."""

from .estimator import SpeedEstimate, SpeedEstimator, SpeedUnavailableReason, TrajectoryPoint

__all__ = ["SpeedEstimate", "SpeedEstimator", "SpeedUnavailableReason", "TrajectoryPoint"]
