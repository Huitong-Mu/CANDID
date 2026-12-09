"""Optimal transport for CANDID representation and pairing workflows."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances

from .sinkhorn_knopp import SinkhornKnopp


def matching_cost(perturbed, control, metric="sqeuclidean"):
    """Return pairwise distances divided by the median distance."""
    distances = pairwise_distances(perturbed, control, metric=metric)
    median = float(np.median(distances))
    return distances / (median if np.isfinite(median) and median > 0 else 1e-5)


def _marginals(shape, source_groups, target_groups):
    n_source, n_target = shape
    source = np.full(n_source, 1.0 / n_source)
    target = np.full(n_target, 1.0 / n_target)
    if source_groups is None and target_groups is None:
        return source, target
    source_groups, target_groups = np.asarray(source_groups), np.asarray(target_groups)
    if source_groups.shape != (n_source,) or target_groups.shape != (n_target,):
        raise ValueError("Group labels must be supplied for both sides of the cost matrix.")
    for group in np.unique(source_groups):
        mask = source_groups == group
        source[mask] = np.count_nonzero(target_groups == group) / np.count_nonzero(mask)
    total = source.sum()
    if total == 0:
        raise ValueError("No shared categories were found for stratified preweighting.")
    return source / total, target


def solve_transport(
    cost, *, method="affinity", smoothness=1e-4, epsilon=0.1,
    source_groups=None, target_groups=None, mask_cross_group=False,
    max_iterations=None, tolerance=1e-9,
):
    """Return a coupling from a median-scaled cost (perturbed rows, control columns).

    The simulation method uses the historical affinity and underflow rule.
    The log-domain methods use POT with a cross-group penalty or exact blocks.
    """
    cost = np.asarray(cost)
    if cost.ndim != 2 or not min(cost.shape) or not np.isfinite(cost).all():
        raise ValueError("cost must be a finite, nonempty two-dimensional matrix.")
    if not np.isfinite(smoothness) or smoothness <= 0:
        raise ValueError("smoothness must be positive.")
    if method not in {"affinity", "simulation", "log", "log_block"}:
        raise ValueError(f"Unknown transport method {method!r}.")
    source, target = _marginals(cost.shape, source_groups, target_groups)
    if method in {"affinity", "simulation"}:
        affinity = np.exp(-cost / smoothness)
        if method == "simulation":
            while np.all(affinity < 1e-10) and smoothness < 1.0:
                smoothness *= 10
                affinity = np.exp(-cost / smoothness)
            affinity += 1e-20
            if affinity.max() < 1e-15:
                affinity += 1e-15
        else:
            if np.all(affinity < 1e-12):
                affinity = np.exp(-cost)
            affinity = np.maximum(affinity, 1e-20)
        if mask_cross_group and source_groups is not None:
            affinity[np.not_equal.outer(source_groups, target_groups)] = 1e-20
        solver = SinkhornKnopp(
            max_iter=1000 if max_iterations is None else max_iterations,
            setr=source[:, None], setc=target[:, None], epsilon=epsilon,
        )
        return np.asarray(solver.fit(affinity), dtype=np.float64)

    from ot.bregman import sinkhorn

    options = dict(
        reg=smoothness, method="sinkhorn_log",
        numItermax=200 if max_iterations is None else max_iterations, stopThr=tolerance,
    )
    if method == "log_block":
        if source_groups is None:
            raise ValueError("log_block requires group labels for perturbed and control cells.")
        result = np.zeros(cost.shape, dtype=np.float64)
        for group in np.intersect1d(source_groups, target_groups):
            rows = np.flatnonzero(np.asarray(source_groups) == group)
            cols = np.flatnonzero(np.asarray(target_groups) == group)
            block = np.ix_(rows, cols)
            result[block] = target[cols].sum() * sinkhorn(
                np.full(rows.size, 1.0 / rows.size),
                np.full(cols.size, 1.0 / cols.size),
                cost[block], **options,
            )
        return result
    if source_groups is not None:
        cost = cost.copy()
        cost[np.not_equal.outer(source_groups, target_groups)] += max(float(cost.max()), 1.0) * 1e4
    # POT works in log space, so marginal entries of zero are handled by
    # excluding those rows and inserting zero transport after the solve.
    rows = source > 0
    if rows.all():
        return sinkhorn(source, target, cost, **options)
    result = np.zeros(cost.shape, dtype=np.float64)
    result[rows] = sinkhorn(source[rows], target, cost[rows], **options)
    return result


def relaxed_control_transport(perturbed, control, *, penalty):
    """Keep treated-cell masses uniform and relax the control marginal (Figure 7)."""
    from ot.unbalanced import sinkhorn_unbalanced

    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("The control marginal penalty must be finite and positive.")
    cost = pairwise_distances(
        np.asarray(perturbed, dtype=np.float64), np.asarray(control, dtype=np.float64),
        metric="sqeuclidean",
    )
    median = np.median(cost)
    cost /= median if median > 0 else 1.0
    cost -= cost.min(axis=1, keepdims=True)
    source, target = _marginals(cost.shape, None, None)
    plan, log = sinkhorn_unbalanced(
        source, target, cost, reg=0.05, reg_m=(np.inf, penalty), reg_type="kl",
        numItermax=2000, stopThr=1e-9, log=True,
    )
    if not np.isfinite(plan).all() or not np.allclose(
        plan.sum(axis=1), source, rtol=1e-7, atol=1e-12
    ):
        raise RuntimeError("Relaxed OT did not preserve uniform treated-cell masses.")
    if not log["err"] or log["err"][-1] > 1e-8:
        raise RuntimeError("Relaxed OT did not converge.")
    return plan


def soft_sampling_probabilities(cost, *, tolerance=1e-6, max_iterations=10000):
    """Balance the Figure 8 kernel to uniform marginals and normalize its rows."""
    cost = np.asarray(cost)
    if cost.ndim != 2 or not min(cost.shape) or not np.isfinite(cost).all():
        raise ValueError("cost must be a finite, nonempty two-dimensional matrix.")
    kernel = np.exp(-cost / 0.05)
    if np.all(kernel < 1e-12):
        kernel = np.exp(-cost)
    np.maximum(kernel, 1e-20, out=kernel)
    n_rows, n_columns = kernel.shape
    left, right = np.ones(n_rows), np.ones(n_columns)
    for iteration in range(1, max_iterations + 1):
        right = (1.0 / n_columns) / (kernel.T @ left)
        left = (1.0 / n_rows) / (kernel @ right)
        if iteration % 5 == 0 or iteration == max_iterations:
            column_error = np.max(np.abs(n_columns * right * (kernel.T @ left) - 1.0))
            if column_error <= tolerance:
                break
    else:
        raise RuntimeError(f"Balanced transport failed to converge in {max_iterations} iterations.")
    joint = left[:, None] * kernel * right[None, :]
    return joint / joint.sum(axis=1, keepdims=True)


def __getattr__(name):
    # Keep the two historical imports from candid.ot available without
    # creating a cycle when candid.model imports the transport functions.
    if name in {"estimate_treatment_effects", "weighted_quantile"}:
        from . import model

        return getattr(model, name)
    raise AttributeError(name)


__all__ = [
    "estimate_treatment_effects", "matching_cost", "relaxed_control_transport",
    "soft_sampling_probabilities",
    "solve_transport", "weighted_quantile",
]
