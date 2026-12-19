"""Tugas 1 - fast anomaly detection with divide and conquer + greedy search (CPU only).

Baseline (PAA/main.py): compare every test point with all N = 337,500 bank points  -> O(M * N * d)
This file:              walk each test point down a binary tree of K groups         -> O(M * d * log K)

1. Whiten  : rescale the features with the bank covariance, so that a plain Euclidean
             distance afterwards is a Mahalanobis distance.
2. Divide  : split the bank in half at the median of its widest direction, and repeat on
             both halves until there are K groups. T(N) = 2 T(N/2) + O(N d)  ->  O(N d log K)
3. Conquer : summarise every group (leaf) by its mean.
4. Greedy  : at each tree node a test point takes the side it falls on and never goes back.
             Its anomaly score is the distance to the mean of the leaf it reaches.

The labels are never used here, only in evaluate().

Run:  python3 solution.py
"""

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "PAA"
RESULTS = HERE / "results"
H, W = 1000, 900

# PatchCore's published default, not tuned on our labels.
SMOOTHING_SIGMA = 4


class TreeDetector:
    def __init__(self, depth=None, split_sample=4000):
        self.depth = depth                # K = 2**depth groups
        self.split_sample = split_sample  # points used to estimate a split direction

    def fit(self, bank):
        n, d = bank.shape
        if self.depth is None:
            # Rule of thumb K ~ sqrt(N), which needs no labels. N = 337,500 gives K = 512.
            self.depth = round(np.log2(np.sqrt(n)))
        self.n_nodes = 2 ** self.depth - 1

        variance, axes = np.linalg.eigh(np.cov(bank.T, dtype=np.float64))
        self.mean = bank.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.whiten = (axes / np.sqrt(variance)).astype(np.float32)

        self.direction = np.zeros((self.n_nodes, d), np.float32)
        self.threshold = np.zeros(self.n_nodes, np.float32)
        self.leaf_mean = np.zeros((2 ** self.depth, d), np.float32)

        points = (bank - self.mean) @ self.whiten
        self._divide(points, np.arange(n), node=0)
        return self

    def _divide(self, points, members, node):
        """The children of `node` are stored at 2*node+1 and 2*node+2, as in a heap."""
        group = points[members]
        if node >= self.n_nodes:
            self.leaf_mean[node - self.n_nodes] = group.mean(axis=0)
            return

        step = max(1, len(group) // self.split_sample)
        widest = np.linalg.eigh(np.cov(group[::step].T))[1][:, -1].astype(np.float32)
        position = group @ widest
        half = len(members) // 2
        order = np.argpartition(position, half)  # O(N) median split, no full sort

        self.direction[node] = widest
        self.threshold[node] = position[order[half]]
        self._divide(points, members[order[:half]], 2 * node + 1)
        self._divide(points, members[order[half:]], 2 * node + 2)

    def score(self, test, chunk=4096):
        """Anomaly score per test point. Chunks only keep the work inside the CPU cache."""
        scores = np.empty(len(test), np.float32)
        for start in range(0, len(test), chunk):
            x = (test[start:start + chunk] - self.mean) @ self.whiten
            node = np.zeros(len(x), np.int64)
            for _ in range(self.depth):
                position = np.einsum("ij,ij->i", x, self.direction[node])
                node = 2 * node + 1 + (position >= self.threshold[node])
            diff = x - self.leaf_mean[node - self.n_nodes]
            scores[start:start + chunk] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        return scores


def smooth(scores, sigma=SMOOTHING_SIGMA):
    """Average each pixel with its neighbours: real anomalies are regions, not single pixels."""
    return gaussian_filter(scores.reshape(H, W), sigma).ravel()


def evaluate(scores, labels, tnr=0.95):
    """Same metrics as PAA/main.py. Returns (dict of metrics, predicted mask)."""
    labels = labels.ravel()
    precision, recall, _ = precision_recall_curve(labels, scores)
    fpr, _, thresholds = roc_curve(labels, scores)
    pred = scores >= thresholds[np.where(fpr <= 1 - tnr)[0][-1]]
    tp = np.sum(pred & (labels == 1))
    fp = np.sum(pred & (labels == 0))
    fn = np.sum(~pred & (labels == 1))
    metrics = {
        "roc_auc": roc_auc_score(labels, scores),
        "pr_auc": auc(recall, precision),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "accuracy": np.mean(pred == labels),
    }
    return metrics, pred.reshape(H, W)


def load_data():
    return (np.load(DATA / "our_AgriFood_memory_bank.npy"),
            np.load(DATA / "our_AgriFoodall_features.npy"),
            np.load(DATA / "AgriFood_labels.npy"))


def run(bank, test, depth=None, repeats=3):
    """Fit and score on ONE thread, like the baseline loop. Returns scores and median times."""
    fit_times, score_times = [], []
    with threadpool_limits(1):
        for _ in range(repeats):
            start = perf_counter()
            model = TreeDetector(depth).fit(bank)
            fitted = perf_counter()
            scores = model.score(test)
            fit_times.append(fitted - start)
            score_times.append(perf_counter() - fitted)
    return scores, float(np.median(fit_times)), float(np.median(score_times))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bank, test, labels = load_data()
    scores, fit_time, score_time = run(bank, test)
    start = perf_counter()
    smoothed = smooth(scores)
    smooth_time = perf_counter() - start

    print(f"build tree {fit_time:.2f}s | score {len(test):,} points {score_time:.2f}s "
          f"| smoothing {smooth_time:.2f}s")
    for name, s in (("tree", scores), ("tree + smoothing", smoothed)):
        metrics, mask = evaluate(s, labels)
        print(f"{name:17s}", "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    RESULTS.mkdir(exist_ok=True)
    plt.imsave(RESULTS / "mask.png", mask)
    print("saved", RESULTS / "mask.png")


if __name__ == "__main__":
    main()
