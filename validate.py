"""Reload saved artifacts and check that assignments match the map."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import CACHE_PATH, Preprocessor, load_raw
from som import SelfOrganizingMap

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
FIGURES = [
    "correlation_heatmap.png",
    "pca_2d.png",
    "umatrix.png",
    "component_planes.png",
    "hit_map.png",
    "cluster_map.png",
    "radar_charts.png",
    "boxplots_by_segment.png",
    "quantization_error.png",
    "pca_3d.png",
]


def main():
    raw = load_raw(CACHE_PATH)
    assignments = pd.read_csv(OUTPUT / "customer_assignments.csv")
    weights = np.load(OUTPUT / "som_weights.npy")
    neuron_clusters = np.load(OUTPUT / "neuron_clusters.npy")
    train_index = np.load(OUTPUT / "train_indices.npy")
    eval_index = np.load(OUTPUT / "eval_indices.npy")
    config = json.loads((OUTPUT / "config.json").read_text(encoding="utf-8"))
    preprocessor = Preprocessor.from_dict(json.loads((OUTPUT / "preprocessor.json").read_text(encoding="utf-8")))
    if len(assignments) != len(raw):
        raise SystemExit(f"assignment rows {len(assignments)} != raw rows {len(raw)}")
    if assignments["CUST_ID"].nunique() != len(assignments):
        raise SystemExit("customer ids are not unique")
    if set(train_index).intersection(eval_index):
        raise SystemExit("train and eval indices overlap")
    if sorted(np.concatenate([train_index, eval_index])) != list(range(len(raw))):
        raise SystemExit("train and eval indices do not cover every row")
    ordered = pd.concat([raw.iloc[train_index], raw.iloc[eval_index]], axis=0)
    if not ordered["CUST_ID"].reset_index(drop=True).equals(assignments["CUST_ID"]):
        raise SystemExit("assignment order does not match the saved split")
    scaled = preprocessor.transform(ordered)
    model = SelfOrganizingMap(config["grid"][0], config["grid"][1], scaled.shape[1], config["seed"])
    model.weights = weights
    rows, cols, _ = model.bmu_batch(scaled)
    if not np.array_equal(rows, assignments["bmu_row"].to_numpy()):
        raise SystemExit("BMU rows do not match the assignment file")
    if not np.array_equal(cols, assignments["bmu_col"].to_numpy()):
        raise SystemExit("BMU columns do not match the assignment file")
    inherited = neuron_clusters[rows, cols]
    if not np.array_equal(inherited, assignments["som_segment"].to_numpy()):
        raise SystemExit("customer segment is not the cluster of the BMU")
    for name in FIGURES:
        path = OUTPUT / "figures" / name
        if not path.is_file() or path.stat().st_size < 1000:
            raise SystemExit(f"missing or empty figure: {path}")
    preprocessed = pd.read_csv(OUTPUT / "preprocessed_with_clusters.csv")
    if len(preprocessed) != len(assignments):
        raise SystemExit("preprocessed row count does not match assignments")
    if not preprocessed["CUST_ID"].equals(assignments["CUST_ID"]):
        raise SystemExit("preprocessed ids do not match assignments")
    if not np.array_equal(preprocessed["som_segment"].to_numpy(), assignments["som_segment"].to_numpy()):
        raise SystemExit("preprocessed labels do not match assignments")
    if weights.shape != (config["grid"][0], config["grid"][1], len(preprocessor.feature_names_)):
        raise SystemExit(f"unexpected weight shape {weights.shape}")
    print(
        json.dumps(
            {
                "rows": int(len(assignments)),
                "bmu_match": True,
                "segment_match": True,
                "figures": len(FIGURES),
                "weight_shape": list(weights.shape),
            }
        )
    )


if __name__ == "__main__":
    main()
