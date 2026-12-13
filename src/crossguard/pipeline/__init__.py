"""Recorded-video detection and tracking orchestration."""

from .video import VideoPipeline, VideoPipelineConfig, VideoProcessingError, VideoSummary

__all__ = ["VideoPipeline", "VideoPipelineConfig", "VideoProcessingError", "VideoSummary"]
