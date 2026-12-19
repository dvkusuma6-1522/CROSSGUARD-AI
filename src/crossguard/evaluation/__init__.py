"""Annotation-backed evaluation with explicit denominators and provenance."""
from .metrics import MetricResult, EvaluationReport, evaluate_annotations
__all__=["MetricResult","EvaluationReport","evaluate_annotations"]
