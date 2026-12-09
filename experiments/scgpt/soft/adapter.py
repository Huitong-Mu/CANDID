"""Bind the coupling rows to the original GEARS targets without changing their labels."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from transport import OUT, ROOT, SEED, draw_controls, write_json


class SoftSampling:
    def __init__(self, perturbation_data, graphs):
        self.order = pd.read_csv(ROOT / "step5/full/training_cell_order.tsv", sep="\t")
        source = json.loads((OUT / "ot_full.json").read_text())
        assert source["conditions"] == 737 and source["targets"] == 101750
        self.couplings = source["conditions_by_label"]
        self.control = self.order.index[self.order.condition.eq("ctrl")].to_numpy()
        obs = perturbation_data.adata.obs
        assert obs.index.is_unique and self.order.cell_id.is_unique
        positions = obs.index.get_indexer(self.order.cell_id)
        assert (positions >= 0).all()
        assert np.array_equal(obs.condition.astype(str).to_numpy()[positions], self.order.condition)
        gene_id = np.load(ROOT / "step6/row_metadata.npz")["gene_id"]
        assert np.array_equal(gene_id, perturbation_data.adata.var_names.astype(str))
        expression = perturbation_data.adata.X
        self.controls = torch.from_numpy(expression[positions[self.control]].toarray().astype(np.float32))
        assert self.controls.shape == (10691, 5000) and torch.isfinite(self.controls).all()
        train_labels = set(perturbation_data.set2conditions["train"])
        assert train_labels == set(self.couplings) | {"ctrl"}
        assert not train_labels.intersection(perturbation_data.set2conditions["val"])
        assert not train_labels.intersection(perturbation_data.set2conditions["test"])
        self.targets = {}
        for label, group in self.order.groupby("condition", sort=True):
            indexes = group.index.to_numpy()
            label_graphs = graphs[label]
            assert len(indexes) == len(label_graphs)
            for block in range(0, len(indexes), 256):
                selected = indexes[block:block + 256]
                target_expression = expression[positions[selected]].toarray().astype(np.float32)
                for item, expected in zip(label_graphs[block:block + 256], target_expression):
                    assert set(item.keys()) == {"x", "y", "pert", "de_idx"}
                    assert tuple(item.x.shape) == (5000, 2) and str(item.pert) == label
                    assert np.array_equal(item.y.numpy().reshape(-1), expected)
            if label != "ctrl":
                self.targets[label] = indexes, label_graphs
        assert sum(len(rows) for rows, _ in self.targets.values()) == 101750

    def sample(self, epoch):
        # This independent stream never advances the training or validation RNG.
        rng = np.random.default_rng(np.random.SeedSequence([SEED, epoch]))
        assignments = np.full(len(self.order), -1, dtype=np.int32)
        for label, (rows, _) in self.targets.items():
            path = OUT / "couplings" / self.couplings[label]["file"]
            weights = np.load(path, mmap_mode="r")
            assert weights.shape == (len(rows), len(self.control))
            assignments[rows] = draw_controls(weights, rng)
        selected = assignments[assignments >= 0]
        assert len(selected) == 101750 and selected.max() < len(self.controls)
        return assignments

    def apply(self, assignments, verify=False):
        for rows, graphs in self.targets.values():
            replacements = self.controls[assignments[rows]]
            for graph, values in zip(graphs, replacements):
                if verify:
                    flags, target, de, label = graph.x[:, 1].clone(), graph.y.clone(), list(graph.de_idx), graph.pert
                graph.x[:, 0].copy_(values)
                if verify:
                    assert torch.equal(graph.x[:, 0], values) and torch.equal(graph.x[:, 1], flags)
                    assert torch.equal(graph.y, target) and list(graph.de_idx) == de and graph.pert == label

    def assign_epoch(self, epoch):
        selected = self.sample(epoch)
        path = OUT / "epoch_pairs" / f"epoch_{epoch:02d}.npy"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            assert np.array_equal(np.load(path), selected), "Epoch sampling changed on resume"
        else:
            pending = path.with_suffix(".pending")
            with pending.open("wb") as handle:
                np.save(handle, selected)
            pending.replace(path)
        self.apply(selected)
        return hashlib.sha256(selected.tobytes()).hexdigest()

    def audit(self, pert_data, graphs):
        # Do the complete target checks on startup, then verify every mutated field on a dry draw.
        original = [item.x[:, 0].clone() for label in self.targets for item in graphs[label]]
        first = self.sample(1)
        assert np.array_equal(first, self.sample(1))
        second = self.sample(2)
        changed_between = np.sum((first >= 0) & (first != second))
        assert changed_between > 0
        self.apply(first, verify=True)
        for item, values in zip(
            (item for label in self.targets for item in graphs[label]), original
        ):
            item.x[:, 0].copy_(values)
        count = np.bincount(first[first >= 0], minlength=len(self.control))
        write_json(OUT / "loader_alignment.json", {
            "target_rows_verified": len(self.order),
            "training_perturbation_rows_replaced": int(count.sum()),
            "training_control_rows_unchanged": len(self.control),
            "unchanged_fields": ["y", "pert", "de_idx", "x[:,1]", "x.shape"],
            "validation_test_disjoint_and_untouched": True,
            "repeat_draw_for_epoch_1_exact": True,
            "target_assignments_differing_epoch_1_vs_2": int(changed_between),
            "epoch_1_effective_controls": float(count.sum() ** 2 / (count @ count)),
            "epoch_1_distinct_controls": int(np.count_nonzero(count)),
        })
