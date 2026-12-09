"""Recompute balanced couplings once and save full row probabilities."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__import__("os").environ["CANDID_SCGPT_WORKSPACE"]).resolve()
OUT = ROOT / "step8"
TOLERANCE = 1e-6
INITIAL_ITERATIONS = 1000
MAX_ITERATIONS = 10000
SEED = 42


def write_json(path, contents):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def coupling(cost):
    median = float(np.median(cost))
    median = median if np.isfinite(median) and median > 0 else 1e-5
    kernel = np.exp(-(cost / median) / .05)
    if np.all(kernel < 1e-12):
        kernel = np.exp(-cost / median)
    np.maximum(kernel, 1e-20, out=kernel)
    n, m = kernel.shape
    left, right = np.ones(n), np.ones(m)
    budget = INITIAL_ITERATIONS
    for iteration in range(1, MAX_ITERATIONS + 1):
        right = (1 / m) / (kernel.T @ left)
        left = (1 / n) / (kernel @ right)
        # Relative residuals impose a stronger test than an absolute 1e-6.
        if iteration % 5 == 0:
            col_error = np.max(np.abs(m * right * (kernel.T @ left) - 1))
            if col_error <= TOLERANCE:
                break
        if iteration == budget:
            budget = min(2 * budget, MAX_ITERATIONS)
    else:
        raise RuntimeError(f"Sinkhorn did not converge within {MAX_ITERATIONS}: {col_error:g}")

    joint = left[:, None] * kernel * right[None, :]
    row_sum = joint.sum(1)
    col_sum = joint.sum(0)
    residuals = {
        "iterations": iteration,
        "iteration_budget": budget,
        "row_max_abs": float(np.max(np.abs(row_sum - 1 / n))),
        "col_max_abs": float(np.max(np.abs(col_sum - 1 / m))),
        "row_max_relative": float(np.max(np.abs(n * row_sum - 1))),
        "col_max_relative": float(np.max(np.abs(m * col_sum - 1))),
    }
    assert max(residuals["row_max_relative"], residuals["col_max_relative"]) <= TOLERANCE
    joint /= row_sum[:, None]
    residuals["row_normalized_col_l1"] = float(np.abs(joint.mean(0) - 1 / m).sum())
    return joint, residuals


def draw_controls(probability, rng):
    """Inverse CDF sampling with a separately seeded draw for each target row."""
    cumulative = np.cumsum(probability, axis=1)
    thresholds = rng.random(len(cumulative)) * cumulative[:, -1]
    return np.count_nonzero(cumulative <= thresholds[:, None], axis=1)


def main():
    pilot_only = sys.argv[1:] == ["--pilot"]
    order = pd.read_csv(ROOT / "step5/full/training_cell_order.tsv", sep="\t")
    cf = np.load(ROOT / "step5/full/background.npy")
    assert order.cell_id.is_unique and cf.shape == (112441, 20) and np.isfinite(cf).all()
    control = order.index[order.condition.eq("ctrl")].to_numpy()
    groups = {
        label: rows.to_numpy()
        for label, rows in order.groupby("condition", sort=True).groups.items()
        if label != "ctrl"
    }
    assert len(control) == 10691 and len(groups) == 737
    by_size = sorted(groups, key=lambda label: (len(groups[label]), label))
    pilot = [by_size[i] for i in (0, len(by_size) // 2, -1)]
    coupling_dir = OUT / "couplings"
    coupling_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    records = {}
    global_mass = np.zeros(len(control))
    global_sampled = np.zeros(len(control))
    reference_hash = hashlib.sha256(cf.tobytes()).hexdigest()
    order_hash = hashlib.sha256((ROOT / "step5/full/training_cell_order.tsv").read_bytes()).hexdigest()
    for label in (sorted(pilot) if pilot_only else groups):
        rows = groups[label]
        stem = hashlib.sha256(label.encode()).hexdigest()[:20]
        path = coupling_dir / f"{stem}.npy"
        meta = path.with_suffix(".json")
        distance = cdist(cf[rows], cf[control], "sqeuclidean")
        if meta.exists():
            record = json.loads(meta.read_text())
            assert record["condition"] == label and record["cf_sha256"] == reference_hash
            assert record["order_sha256"] == order_hash
            assert record["tolerance"] == TOLERANCE
            probabilities = np.load(path, mmap_mode="r")
        else:
            probabilities, record = coupling(distance)
            record.update(condition=label, n_targets=len(rows), file=path.name,
                          cf_sha256=reference_hash, order_sha256=order_hash, tolerance=TOLERANCE)
            temporary = path.with_suffix(".pending")
            with temporary.open("wb") as handle:
                np.save(handle, probabilities)
            temporary.replace(path)
            write_json(meta, record)
        assert probabilities.shape == distance.shape and np.isfinite(probabilities).all()
        assert np.max(np.abs(probabilities.sum(1) - 1)) < 1e-12
        assert np.max(np.abs(probabilities.mean(0) * len(control) - 1)) <= TOLERANCE
        chosen = draw_controls(probabilities, rng)
        weights = probabilities.sum(0)
        sampled_mass = np.bincount(chosen, minlength=len(control))
        global_mass += weights
        global_sampled += sampled_mass
        records[label] = {
            **record,
            "expected_sq_cf_distance": float(np.einsum("ij,ij->", probabilities, distance) / len(rows)),
            "sampled_sq_cf_distance": float(distance[np.arange(len(rows)), chosen].mean()),
            "effective_controls_expected": float(weights.sum() ** 2 / (weights @ weights)),
            "effective_controls_sampled": float(len(rows) ** 2 / (sampled_mass @ sampled_mass)),
        }

    stage = "pilot" if pilot_only else "full"
    pd.DataFrame(records.values()).to_csv(OUT / f"ot_{stage}_by_perturbation.csv", index=False)
    write_json(OUT / f"ot_{stage}.json", {
        "stage": stage,
        "conditions": len(records),
        "targets": int(global_mass.sum().round()),
        "control_pool": len(control),
        "max_row_absolute_residual": max(r["row_max_abs"] for r in records.values()),
        "max_column_absolute_residual": max(r["col_max_abs"] for r in records.values()),
        "max_column_relative_residual": max(r["col_max_relative"] for r in records.values()),
        "max_iterations_used": max(r["iterations"] for r in records.values()),
        "tolerance_relative": TOLERANCE,
        "expected_effective_controls": float(global_mass.sum() ** 2 / (global_mass @ global_mass)),
        "example_epoch_effective_controls": float(global_sampled.sum() ** 2 / (global_sampled @ global_sampled)),
        "example_epoch_control_coverage": float((global_sampled > 0).mean()),
        "conditions_by_label": records,
    })
    print(json.dumps({"stage": f"ot_{stage}_complete", "conditions": len(records),
                      "worst_column_relative_residual": max(r["col_max_relative"] for r in records.values())}),
          flush=True)


if __name__ == "__main__":
    main()
