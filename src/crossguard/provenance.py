"""Typed provenance shared by estimates, decisions, events, and evaluation."""
from enum import Enum


class EvidenceProvenance(str, Enum):
    OBSERVED = "observed"
    SIMULATED = "simulated"


def normalize_provenance(value) -> EvidenceProvenance | None:
    """Normalize enum/string labels; unknown or absent labels remain unavailable."""
    if isinstance(value, EvidenceProvenance):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"measured", "approximate", "real", "ground_truth"}:
            return EvidenceProvenance.OBSERVED
        for provenance in EvidenceProvenance:
            if normalized == provenance.value:
                return provenance
    return None
