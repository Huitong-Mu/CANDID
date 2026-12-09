"""CANDID public API."""

__version__ = "1.0.0"

from .model import (
    configure_runtime,
    estimate_treatment_effects,
    learn_background_space,
    make_ari_representation,
    set_seed,
    weighted_quantile,
)
from .ot import (
    matching_cost, relaxed_control_transport, soft_sampling_probabilities, solve_transport,
)

__all__ = [
    "__version__",
    "configure_runtime",
    "estimate_treatment_effects",
    "learn_background_space",
    "make_ari_representation",
    "matching_cost",
    "relaxed_control_transport",
    "soft_sampling_probabilities",
    "solve_transport",
    "set_seed",
    "weighted_quantile",
]
