"""Figures required by the assignment. Cluster colors stay consistent."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.decomposition import PCA

CLUSTER_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def feature_histograms(frame, feature_names, path):
    columns = 4
    plot_rows = int(np.ceil(len(feature_names) / columns))
    fig, axes = plt.subplots(plot_rows, columns, figsize=(12, 2.4 * plot_rows))
    for index, axis in enumerate(np.ravel(axes)):
        if index >= len(feature_names):
            axis.axis("off")
            continue
        name = feature_names[index]
        axis.hist(frame[name].dropna().to_numpy(), bins=30, color="#4C78A8")
        axis.set_title(name, fontsize=8)
    fig.suptitle("Raw feature distributions on the full file", y=1.01)
    fig.tight_layout()
    _save(fig, path)


def correlation_heatmap(frame, feature_names, path):
    corr = frame[feature_names].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feature_names)), feature_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(feature_names)), feature_names, fontsize=7)
    ax.set_title("Feature correlation on the training rows after imputation")
    fig.colorbar(image, ax=ax, fraction=0.046)
    _save(fig, path)


def pca_scatter(scaled, labels, pca, path):
    projected = pca.transform(scaled)[:, :2]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for cluster in np.unique(labels):
        mask = labels == cluster
        ax.scatter(
            projected[mask, 0],
            projected[mask, 1],
            s=8,
            alpha=0.7,
            color=CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)],
            label=f"Segment {int(cluster)}",
        )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% of variance)")
    ax.set_title("Customers on the first two principal components")
    ax.legend(frameon=False, markerscale=2)
    _save(fig, path)


def pca_3d(scaled, labels, pca, path):
    projected = pca.transform(scaled)[:, :3]
    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    for cluster in np.unique(labels):
        mask = labels == cluster
        ax.scatter(
            projected[mask, 0],
            projected[mask, 1],
            projected[mask, 2],
            s=6,
            alpha=0.7,
            color=CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)],
            label=f"Segment {int(cluster)}",
        )
    ratios = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ratios[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({ratios[1] * 100:.1f}%)")
    ax.set_zlabel(f"PC3 ({ratios[2] * 100:.1f}%)")
    ax.set_title("First three principal components by segment")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, path)


def u_matrix(weights, path):
    rows, cols, _ = weights.shape
    unified = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            neighbors = []
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < rows and 0 <= nj < cols:
                    delta = weights[i, j] - weights[ni, nj]
                    neighbors.append(np.sqrt(np.sum(delta * delta)))
            unified[i, j] = np.mean(neighbors)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(unified, cmap="viridis")
    ax.set_title("U-matrix: mean distance to adjacent neurons")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    fig.colorbar(image, ax=ax, label="Euclidean distance")
    _save(fig, path)


def component_planes(weights, feature_names, path):
    count = len(feature_names)
    columns = 4
    plot_rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(plot_rows, columns, figsize=(12, 2.5 * plot_rows))
    for index, axis in enumerate(np.ravel(axes)):
        axis.set_xticks([])
        axis.set_yticks([])
        if index >= count:
            axis.axis("off")
            continue
        image = axis.imshow(weights[:, :, index], cmap="magma")
        axis.set_title(feature_names[index], fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.046)
    fig.suptitle("Component planes in the scaled feature space", y=1.01)
    fig.tight_layout()
    _save(fig, path)


def hit_map(bmu_rows, bmu_cols, rows, cols, path):
    counts = np.zeros((rows, cols), dtype=int)
    for row, col in zip(bmu_rows, bmu_cols):
        counts[row, col] += 1
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(counts, cmap="Blues")
    for i in range(rows):
        for j in range(cols):
            ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=6, color="black")
    ax.set_title("Hit map: customers mapped to each neuron")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    fig.colorbar(image, ax=ax, label="Customers")
    _save(fig, path)
    return counts


def cluster_map(neuron_clusters, hit_counts, path):
    display = neuron_clusters.astype(float).copy()
    display[hit_counts == 0] = np.nan
    k = int(np.nanmax(neuron_clusters)) + 1
    cmap = ListedColormap(CLUSTER_COLORS[:k])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(display, cmap=cmap, vmin=-0.5, vmax=k - 0.5)
    ax.set_title("SOM neurons by segment (empty neurons are blank)")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    colorbar = fig.colorbar(image, ax=ax, ticks=list(range(k)))
    colorbar.set_label("Segment")
    _save(fig, path)


def quantization_curve(history, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([row["iteration"] for row in history], [row["quantization_error"] for row in history])
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean distance to BMU (scaled units)")
    ax.set_title("Quantization error during training")
    fig.tight_layout()
    _save(fig, path)


def radar_charts(means, feature_names, path):
    display = means[feature_names].to_numpy(dtype=float).T
    low = display.min(axis=1, keepdims=True)
    high = display.max(axis=1, keepdims=True)
    span = np.where(high > low, high - low, 1.0)
    scaled = (display - low) / span
    angles = np.linspace(0, 2 * np.pi, len(feature_names), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    for index, cluster in enumerate(means.index):
        values = np.concatenate([scaled[:, index], scaled[:1, index]])
        color = CLUSTER_COLORS[int(cluster) % len(CLUSTER_COLORS)]
        ax.plot(angles, values, label=f"Segment {int(cluster)}", color=color)
        ax.fill(angles, values, alpha=0.08, color=color)
    ax.set_xticks(angles[:-1], feature_names, fontsize=7)
    ax.set_title("Segment means, rescaled across segments for shape only")
    ax.legend(frameon=False, bbox_to_anchor=(1.25, 1.05))
    _save(fig, path)


def boxplots(frame, labels, feature_names, path):
    columns = 3
    plot_rows = int(np.ceil(len(feature_names) / columns))
    fig, axes = plt.subplots(plot_rows, columns, figsize=(12, 3.2 * plot_rows))
    clusters = np.unique(labels)
    for index, axis in enumerate(np.ravel(axes)):
        if index >= len(feature_names):
            axis.axis("off")
            continue
        name = feature_names[index]
        series = [frame.loc[labels == cluster, name].to_numpy() for cluster in clusters]
        axis.boxplot(series, tick_labels=[str(int(cluster)) for cluster in clusters], showfliers=False)
        axis.set_title(name, fontsize=9)
        axis.set_xlabel("Segment")
    fig.suptitle("Feature distributions by segment, original units, outliers hidden", y=1.01)
    fig.tight_layout()
    _save(fig, path)
