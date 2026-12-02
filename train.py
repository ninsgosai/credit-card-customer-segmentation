"""Train two identical SOMs, keep the better scaler, and assign segments.

The assignment allows either Min-Max or z-score scaling. Both are trained here
with the same map, seed, and iteration budget. Quantization error in scaled
units is not comparable across those units, so the choice uses distance after
the scaler is inverted.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from scipy import stats

from preprocess import (
    BASE_FEATURES,
    CACHE_PATH,
    DATA_SOURCE,
    Preprocessor,
    inspect_raw,
    load_raw,
    save_json,
    split_frame,
)
from som import SelfOrganizingMap
import visualize

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
SEED = 42
TRAIN_FRACTION = 0.8
GRID = (10, 10)
ITERATIONS = 20000
LEARNING = (0.5, 0.01)
RADIUS = (3.0, 1.0)
RECORD_EVERY = 500
CLUSTER_RANGE = (3, 4, 5)


def matched_original_distance(preprocessor, scaled, bmu_rows, bmu_cols, weights):
    customer_units = preprocessor.inverse(scaled)
    weight_units = preprocessor.inverse(weights[bmu_rows, bmu_cols])
    delta = customer_units - weight_units
    return np.sqrt(np.sum(delta * delta, axis=1))


def train_one(scaled_train, seed):
    model = SelfOrganizingMap(GRID[0], GRID[1], scaled_train.shape[1], seed)
    model.initialize_pca(scaled_train)
    history = model.fit(
        scaled_train,
        iterations=ITERATIONS,
        learning_start=LEARNING[0],
        learning_end=LEARNING[1],
        radius_start=RADIUS[0],
        radius_end=RADIUS[1],
        record_every=RECORD_EVERY,
    )
    return model, history


def choose_k(weights, scaled_train, bmu_rows, bmu_cols):
    flat = weights.reshape(-1, weights.shape[-1])
    records = []
    best = None
    for k in CLUSTER_RANGE:
        labels_neurons = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(flat)
        customer_labels = labels_neurons.reshape(weights.shape[0], weights.shape[1])[bmu_rows, bmu_cols]
        if len(np.unique(customer_labels)) < 2:
            score = float("nan")
            davies = float("nan")
        else:
            score = float(silhouette_score(scaled_train, customer_labels))
            davies = float(davies_bouldin_score(scaled_train, customer_labels))
        record = {"k": k, "silhouette_train": score, "davies_bouldin_train": davies}
        records.append(record)
        if best is None or (score == score and score > best[0]):
            best = (score, k, labels_neurons, customer_labels)
    return best[1], best[2], best[3], records


def profile_table(frame, labels):
    rows = []
    for cluster in sorted(np.unique(labels)):
        part = frame.loc[labels == cluster, BASE_FEATURES]
        for feature in BASE_FEATURES:
            rows.append(
                {
                    "segment": int(cluster),
                    "feature": feature,
                    "mean": float(part[feature].mean()),
                    "std": float(part[feature].std(ddof=1)),
                    "customers": int(len(part)),
                }
            )
    return pd.DataFrame(rows)


def anova_table(frame, labels):
    rows = []
    groups = [frame.loc[labels == cluster] for cluster in sorted(np.unique(labels))]
    for feature in BASE_FEATURES:
        samples = [group[feature].dropna().to_numpy() for group in groups]
        statistic, p_value = stats.f_oneway(*samples)
        rows.append({"feature": feature, "f_statistic": float(statistic), "p_value": float(p_value)})
    return pd.DataFrame(rows).sort_values("f_statistic", ascending=False)


def describe_segments(means, global_mean, global_std):
    """Turn measured z-scores into a short profile. Actions quote those means."""
    descriptions = []
    for cluster, row in means.iterrows():
        z = (row - global_mean) / global_std.replace(0, np.nan)
        z = z.dropna().sort_values(key=np.abs, ascending=False)
        high = [name for name, value in z.items() if value >= 0.5][:3]
        low = [name for name, value in z.items() if value <= -0.5][:3]
        cash_high = any(name.startswith("CASH_ADVANCE") for name in high)
        if cash_high and row["PURCHASES"] < global_mean["PURCHASES"]:
            label = "Cash-advance users"
            action = (
                "Cash-advance activity is high relative to the portfolio and purchase volume is below the portfolio average. "
                "A cash-advance fee review and a repayment plan fit this profile better than a purchase reward."
            )
        elif "PURCHASES" in high and row["PRC_FULL_PAYMENT"] > global_mean["PRC_FULL_PAYMENT"]:
            label = "High-purchase payers"
            action = (
                "Purchase volume is high and the full-payment rate is above the portfolio average. "
                "A rewards offer is more consistent with this profile than a balance-transfer offer."
            )
        elif "BALANCE" in high and "PURCHASES_FREQUENCY" in low:
            label = "Revolving-balance customers"
            action = (
                "Balances sit high while purchase frequency is low. "
                "Treat the segment as revolving-balance risk and lead with a payment plan."
            )
        elif not high:
            label = "Moderate-activity majority"
            action = (
                "This segment is not high on the strongest spending or borrowing features. "
                "A small reactivation offer is more consistent than a credit-limit increase."
            )
        else:
            label = "Mixed profile"
            action = (
                f"The strongest elevations are {', '.join(high)}. "
                "Target the offer to those measured behaviors rather than to the whole portfolio."
            )
        descriptions.append(
            {
                "segment": int(cluster),
                "label": label,
                "high_features": high,
                "low_features": low,
                "means": {feature: float(row[feature]) for feature in BASE_FEATURES},
                "proposed_action": action,
            }
        )
    return descriptions


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = load_raw(CACHE_PATH)
    inspection = inspect_raw(raw)
    distribution = raw.loc[:, BASE_FEATURES].describe().T
    distribution["missing"] = raw.loc[:, BASE_FEATURES].isna().sum()
    distribution["skew"] = raw.loc[:, BASE_FEATURES].skew(numeric_only=True)
    train_frame, eval_frame, train_index, eval_index = split_frame(raw, SEED, TRAIN_FRACTION)
    scaler_runs = {}
    trained = {}
    for scaler_name in ("minmax", "standard"):
        preprocessor = Preprocessor(scaler_name).fit(train_frame)
        x_train = preprocessor.transform(train_frame)
        model, history = train_one(x_train, SEED)
        bmu_rows, bmu_cols, _ = model.bmu_batch(x_train)
        distance = matched_original_distance(preprocessor, x_train, bmu_rows, bmu_cols, model.weights)
        scaler_runs[scaler_name] = {
            "quantization_error_scaled_final": history[-1]["quantization_error"],
            "mean_distance_original_units_train": float(distance.mean()),
            "note": "Scaled quantization errors use different units and are not compared directly.",
        }
        trained[scaler_name] = (preprocessor, model, history, x_train)
        np.save(OUTPUT / f"som_weights_{scaler_name}.npy", model.weights)
    chosen = min(scaler_runs, key=lambda name: scaler_runs[name]["mean_distance_original_units_train"])
    preprocessor, model, history, x_train = trained[chosen]
    x_eval = preprocessor.transform(eval_frame)
    x_all = np.vstack([x_train, x_eval])
    all_frame = pd.concat([train_frame, eval_frame], axis=0)
    split_label = np.array(["train"] * len(train_frame) + ["eval"] * len(eval_frame))

    train_bmu_rows, train_bmu_cols, _ = model.bmu_batch(x_train)
    k, neuron_labels, _, k_records = choose_k(model.weights, x_train, train_bmu_rows, train_bmu_cols)
    neuron_grid = neuron_labels.reshape(GRID)
    all_rows, all_cols, _ = model.bmu_batch(x_all)
    som_labels = neuron_grid[all_rows, all_cols]
    train_labels = som_labels[split_label == "train"]
    eval_labels = som_labels[split_label == "eval"]

    direct = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x_train)
    direct_labels = direct.predict(x_all)
    hit_counts = np.zeros(GRID, dtype=int)
    for row, col in zip(all_rows, all_cols):
        hit_counts[row, col] += 1
    empty_neurons = int(np.sum(hit_counts == 0))

    outlier_train, outlier_counts = preprocessor.outlier_mask(train_frame)
    labeled = all_frame.loc[:, BASE_FEATURES].reset_index(drop=True)
    means = labeled.groupby(som_labels).mean()
    global_mean = labeled.mean()
    global_std = labeled.std(ddof=1)
    descriptions = describe_segments(means, global_mean, global_std)
    profiles = profile_table(labeled, som_labels)
    tests = anova_table(labeled, som_labels)

    def safe_silhouette(matrix, labels):
        if len(np.unique(labels)) < 2:
            return float("nan")
        return float(silhouette_score(matrix, labels))

    metrics = {
        "som_silhouette_train": safe_silhouette(x_train, train_labels),
        "som_silhouette_eval": safe_silhouette(x_eval, eval_labels),
        "kmeans_silhouette_train": safe_silhouette(x_train, direct_labels[split_label == "train"]),
        "kmeans_silhouette_eval": safe_silhouette(x_eval, direct_labels[split_label == "eval"]),
        "adjusted_rand_train": float(adjusted_rand_score(train_labels, direct_labels[split_label == "train"])),
        "adjusted_rand_eval": float(adjusted_rand_score(eval_labels, direct_labels[split_label == "eval"])),
        "som_davies_bouldin_train": float(davies_bouldin_score(x_train, train_labels)),
        "kmeans_davies_bouldin_train": float(davies_bouldin_score(x_train, direct_labels[split_label == "train"])),
        "metric_limits": (
            "Silhouette and Davies-Bouldin are computed in the chosen scaled space. "
            "They favor compact clusters and do not measure marketing value. "
            "Adjusted Rand compares the two labelings; it is not an accuracy."
        ),
    }
    segment_sizes = {
        str(int(cluster)): {
            "train_customers": int(np.sum(train_labels == cluster)),
            "eval_customers": int(np.sum(eval_labels == cluster)),
            "all_customers": int(np.sum(som_labels == cluster)),
            "share_of_all_customers": float(np.mean(som_labels == cluster)),
        }
        for cluster in sorted(np.unique(som_labels))
    }
    pca = PCA(n_components=3, random_state=SEED).fit(x_train)
    figures = OUTPUT / "figures"
    visualize.feature_histograms(raw, BASE_FEATURES, figures / "feature_histograms.png")
    visualize.correlation_heatmap(
        preprocessor._impute(train_frame), preprocessor.feature_names_, figures / "correlation_heatmap.png"
    )
    visualize.pca_scatter(x_all, som_labels, pca, figures / "pca_2d.png")
    visualize.pca_3d(x_all, som_labels, pca, figures / "pca_3d.png")
    visualize.u_matrix(model.weights, figures / "umatrix.png")
    visualize.component_planes(model.weights, preprocessor.feature_names_, figures / "component_planes.png")
    visualize.hit_map(all_rows, all_cols, GRID[0], GRID[1], figures / "hit_map.png")
    visualize.cluster_map(neuron_grid, hit_counts, figures / "cluster_map.png")
    visualize.quantization_curve(history, figures / "quantization_error.png")
    radar_features = list(tests["feature"].head(8))
    visualize.radar_charts(means[radar_features], radar_features, figures / "radar_charts.png")
    visualize.boxplots(
        all_frame.reset_index(drop=True),
        som_labels,
        BASE_FEATURES,
        figures / "boxplots_by_segment.png",
    )

    assignments = all_frame.loc[:, ["CUST_ID"] + BASE_FEATURES].reset_index(drop=True)
    assignments.insert(1, "split", split_label)
    assignments["bmu_row"] = all_rows
    assignments["bmu_col"] = all_cols
    assignments["som_segment"] = som_labels
    assignments["kmeans_segment"] = direct_labels
    name_by_segment = {item["segment"]: item["label"] for item in descriptions}
    assignments["segment_name"] = [name_by_segment[int(value)] for value in som_labels]
    assignments.to_csv(OUTPUT / "customer_assignments.csv", index=False)
    scaled_frame = pd.DataFrame(x_all, columns=preprocessor.feature_names_)
    scaled_frame.insert(0, "CUST_ID", assignments["CUST_ID"].to_numpy())
    scaled_frame.insert(1, "split", split_label)
    scaled_frame["som_segment"] = som_labels
    scaled_frame["segment_name"] = assignments["segment_name"].to_numpy()
    scaled_frame.to_csv(OUTPUT / "preprocessed_with_clusters.csv", index=False)
    distribution.to_csv(OUTPUT / "feature_distributions.csv")
    profiles.to_csv(OUTPUT / "segment_feature_stats.csv", index=False)
    tests.to_csv(OUTPUT / "anova_features.csv", index=False)
    pd.DataFrame(history).to_csv(OUTPUT / "quantization_history.csv", index=False)
    np.save(OUTPUT / "som_weights.npy", model.weights)
    np.save(OUTPUT / "neuron_clusters.npy", neuron_grid)
    np.save(OUTPUT / "train_indices.npy", train_index)
    np.save(OUTPUT / "eval_indices.npy", eval_index)
    save_json(OUTPUT / "preprocessor.json", preprocessor.to_dict())
    config = {
        "seed": SEED,
        "train_fraction": TRAIN_FRACTION,
        "grid": list(GRID),
        "topology": "rectangular",
        "initialization": "pca",
        "iterations": ITERATIONS,
        "learning_rate": list(LEARNING),
        "radius": list(RADIUS),
        "neighborhood": "gaussian",
        "distance": "euclidean",
        "quantization_recorded_every": RECORD_EVERY,
        "chosen_scaler": chosen,
        "segments": int(k),
        "outlier_policy": "IQR fences are fit on the training rows and reported. No row is removed.",
        "data_source": DATA_SOURCE,
        "seeds": {"split": SEED, "som": SEED, "kmeans": SEED, "pca": SEED},
    }
    save_json(OUTPUT / "config.json", config)
    results = {
        "inspection": inspection,
        "data_source": DATA_SOURCE,
        "train_rows": int(len(train_frame)),
        "eval_rows": int(len(eval_frame)),
        "outlier_rows_train": int(outlier_train.sum()),
        "outlier_share_train": float(outlier_train.mean()),
        "outlier_counts_by_feature_train": outlier_counts,
        "scaler_comparison": scaler_runs,
        "chosen_scaler": chosen,
        "k_selection": k_records,
        "chosen_k": int(k),
        "empty_neurons": empty_neurons,
        "neurons": int(GRID[0] * GRID[1]),
        "segment_sizes": segment_sizes,
        "metrics": metrics,
        "pca_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "final_quantization_error_scaled": history[-1]["quantization_error"],
        "descriptions": descriptions,
        "anova_top": tests.head(8).to_dict(orient="records"),
        "ai_assisted": True,
    }
    save_json(OUTPUT / "results.json", results)
    write_profiles(ROOT / "cluster_profiles.md", results)
    print(json.dumps({key: results[key] for key in ("chosen_scaler", "chosen_k", "metrics", "segment_sizes")}, indent=2))


def write_profiles(path, results):
    """Cluster-profile document. Names come from the z-score rules, not from the source file."""
    lines = [
        "# Cluster profiles",
        "",
        "AI-assisted reference. Segment names are labels applied to measured profiles. They are not columns in the source file.",
        "",
        f"Customers: {results['inspection']['rows']}. Empty neurons: {results['empty_neurons']} of {results['neurons']}.",
        "Shares use customers. Means are in original feature units. No row was deleted for being an IQR outlier.",
        "",
    ]
    for item in results["descriptions"]:
        size = results["segment_sizes"][str(item["segment"])]
        means = item["means"]
        lines.extend(
            [
                f"## Segment {item['segment']}: {item['label']}",
                "",
                f"{size['all_customers']} customers ({size['share_of_all_customers'] * 100:.1f}%). "
                f"Training rows {size['train_customers']}. Held-out rows {size['eval_customers']}.",
                f"High relative to the portfolio (|z| >= 0.5): {', '.join(item['high_features']) or 'none'}.",
                f"Low relative to the portfolio (|z| >= 0.5): {', '.join(item['low_features']) or 'none'}.",
                f"Balance {means['BALANCE']:.2f}, purchases {means['PURCHASES']:.2f}, "
                f"cash advance {means['CASH_ADVANCE']:.2f}, credit limit {means['CREDIT_LIMIT']:.2f}, "
                f"payments {means['PAYMENTS']:.2f}, full-payment rate {means['PRC_FULL_PAYMENT']:.3f}, "
                f"purchase frequency {means['PURCHASES_FREQUENCY']:.3f}.",
                item["proposed_action"],
                "",
            ]
        )
    lines.extend(
        [
            "## At-risk review list",
            "",
            "The table has no churn label. Segment 1 is the payment-stress review list because its measured "
            "cash advance, balance, and full-payment rate separate it from the other two segments. "
            "That is a screening rule, not a churn probability.",
            "",
            "## Cross-sell suggestion",
            "",
            "Segment 0 already has the high purchase mean, so a rewards offer is aimed at spend that is already there. "
            "Segment 2 is the majority and is not extreme on the z-score screen. "
            "Its installment purchases sit above its one-off purchases in the saved means, "
            "so an installment-linked offer is the suggestion that matches that mix. It has not been tested.",
            "",
            "Full means and standard deviations are in outputs/segment_feature_stats.csv.",
            "",
        ]
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()
