"""Rectangular self-organizing map implemented with NumPy.

The brief allows a 10x10 or 15x15 grid and either random or PCA initialization.
This project uses a 10x10 rectangle and PCA initialization. Both choices are
recorded in the saved configuration.
"""

import numpy as np


def _decay(start, end, step, steps):
    if steps <= 1:
        return float(end)
    return float(start) * (float(end) / float(start)) ** (step / (steps - 1))


class SelfOrganizingMap:
    def __init__(self, rows, cols, n_features, seed):
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_features = int(n_features)
        self.seed = int(seed)
        self.weights = None
        self.history = []

    def initialize_pca(self, data):
        """Place neurons on a grid in the first two principal components."""
        centered = data - data.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        basis = vt[:2].T
        scores = centered @ basis
        x_axis = np.linspace(scores[:, 0].min(), scores[:, 0].max(), self.rows)
        y_axis = np.linspace(scores[:, 1].min(), scores[:, 1].max(), self.cols)
        grid_x, grid_y = np.meshgrid(x_axis, y_axis, indexing="ij")
        plane = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        flat = data.mean(axis=0) + plane @ basis.T
        self.weights = flat.reshape(self.rows, self.cols, self.n_features)

    def initialize_random(self, data):
        rng = np.random.default_rng(self.seed)
        low = data.min(axis=0)
        high = data.max(axis=0)
        span = np.where(high > low, high - low, 1.0)
        draw = rng.random((self.rows, self.cols, self.n_features))
        self.weights = low + draw * span

    def distances(self, sample):
        delta = self.weights - sample
        return np.sqrt(np.sum(delta * delta, axis=2))

    def bmu(self, sample):
        dist = self.distances(sample)
        flat_index = int(np.argmin(dist))
        return divmod(flat_index, self.cols), float(dist.ravel()[flat_index])

    def bmu_batch(self, data):
        flat = self.weights.reshape(-1, self.n_features)
        delta = data[:, None, :] - flat[None, :, :]
        dist = np.sqrt(np.sum(delta * delta, axis=2))
        winners = np.argmin(dist, axis=1)
        rows, cols = np.divmod(winners, self.cols)
        return rows.astype(int), cols.astype(int), dist[np.arange(len(data)), winners]

    def quantization_error(self, data):
        _, _, matched = self.bmu_batch(data)
        return float(np.mean(matched))

    def fit(
        self,
        data,
        iterations,
        learning_start,
        learning_end,
        radius_start,
        radius_end,
        record_every,
    ):
        if self.weights is None:
            raise RuntimeError("Initialize the map before training.")
        rng = np.random.default_rng(self.seed)
        order = rng.integers(0, len(data), size=iterations)
        row_index = np.arange(self.rows)[:, None]
        col_index = np.arange(self.cols)[None, :]
        self.history = []
        for step in range(iterations):
            sample = data[order[step]]
            (bmu_row, bmu_col), _ = self.bmu(sample)
            rate = _decay(learning_start, learning_end, step, iterations)
            radius = _decay(radius_start, radius_end, step, iterations)
            squared = (row_index - bmu_row) ** 2 + (col_index - bmu_col) ** 2
            influence = np.exp(-squared / (2.0 * radius * radius))
            self.weights += rate * influence[:, :, None] * (sample - self.weights)
            if step % record_every == 0 or step == iterations - 1:
                self.history.append(
                    {
                        "iteration": int(step + 1),
                        "learning_rate": rate,
                        "radius": radius,
                        "quantization_error": self.quantization_error(data),
                    }
                )
        return self.history
