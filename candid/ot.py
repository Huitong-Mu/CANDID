"""Optimal-transport routines used by CANDID."""

from .model import estimate_treatment_effects, weighted_quantile

__all__ = ["estimate_treatment_effects", "weighted_quantile"]
