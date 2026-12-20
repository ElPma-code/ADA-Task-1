"""Tugas 1 - other ways to avoid comparing every test point with all N bank points (CPU only).

Elyne's tree (../Elyne's/solution.py) walks each test point down ONE path of a binary tree.
These are three other ideas, all fitted on the memory bank only (labels are never used here):

1. Nearest centroid (divide into clusters)
       Divide  : k-means groups the bank into K clusters (k-means++ start, then Lloyd).
       Score   : distance from the test point to the closest cluster centre.  O(M K d)
2. IVF, clustered k-NN (divide + greedy)
       Divide  : the same K clusters, the bank stored cluster by cluster.
       Greedy  : a test point picks only its `nprobe` closest clusters and never looks
                 at the others; inside those it finds the exact nearest bank point.
       Score   : that distance, an approximation of the baseline k-NN.  O(M nprobe N/K d)
3. Greedy coreset (k-center greedy, as in PatchCore)
       Greedy  : repeatedly add the bank point that is farthest from everything chosen
                 so far, until m points are chosen. Every bank point then lies within a
                 known radius of the coreset (a 2-approximation of the best m centres).
       Score   : exact nearest-neighbour distance, but to m points instead of N.  O(M m d)

Every method can work in two spaces:
   euclidean   : the raw features (only centred), the same distance as the baseline k-NN.
   mahalanobis : features whitened with the bank covariance, as in Elyne's tree.
"""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ELYNE = HERE.parent / "Elyne's"
sys.path.append(str(ELYNE))  # after this folder, so our files win

# Shared with Elyne so that both folders report exactly the same metrics on the same data.
from solution import H, W, evaluate, load_data, smooth  # noqa: E402

DEFAULT_K = 512          # ~ sqrt(N) for N = 337,500, the same rule Elyne used
DEFAULT_NPROBE = 8       # fixed before looking at any result
DEFAULT_FRACTION = 0.01  # PatchCore's 1% coreset
MAX_BLOCK = 1 << 22      # floats in one distance block (16 MB), keeps the work in cache


# --------------------------------------------------------------------------- helpers

class Space:
    """Centre the features and, for Mahalanobis, whiten them with the bank covariance.

    Centring does not change Euclidean distances, but the raw features are ~1 with a spread
    of ~0.001, so without it ||x||^2 - 2 x.y + ||y||^2 would lose most digits in float32.
    """

    def __init__(self, metric):
        assert metric in ("euclidean", "mahalanobis")
        self.metric = metric

    def fit(self, bank):
        self.mean = bank.mean(axis=0, dtype=np.float64).astype(np.float32)
        if self.metric == "mahalanobis":
            variance, axes = np.linalg.eigh(np.cov(bank.T, dtype=np.float64))
            self.matrix = (axes / np.sqrt(variance)).astype(np.float32)
        else:
            self.matrix = None
        return self

    def __call__(self, x):
        x = x - self.mean
        return x if self.matrix is None else x @ self.matrix


def sq_norms(x):
    return np.einsum("ij,ij->i", x, x)


def nearest(x, points, points_sq=None):
    """Index and squared distance of the closest row of `points` for every row of `x`."""
    if points_sq is None:
        points_sq = sq_norms(points)
    rows = max(1, MAX_BLOCK // len(points))
    index = np.empty(len(x), np.int64)
    for start in range(0, len(x), rows):
        part = x[start:start + rows]
        d2 = points_sq - 2 * (part @ points.T)          # ||x||^2 is the same for every column
        index[start:start + rows] = d2.argmin(axis=1)
    diff = x - points[index]                          # exact distance to the winner
    return index, sq_norms(diff)


def kmeans(x, k, per_cluster=100, max_iter=15, tol=1e-4, seed=0):
    """k-means++ start, then Lloyd iterations. Returns the K centres.

    Trained on a random sample of `per_cluster` points per centre (as FAISS does): the
    centres barely move with more points, and training costs O(sample * K * d) per step.
    """
    rng = np.random.default_rng(seed)
    full = x
    if len(x) > per_cluster * k:
        x = x[rng.choice(len(x), per_cluster * k, replace=False)]
    n = len(x)
    x_sq = sq_norms(x)

    # k-means++: each new centre is drawn with probability ~ squared distance to the
    # closest centre so far, so the centres start spread over the whole bank.
    centres = np.empty((k, x.shape[1]), np.float32)
    centres[0] = x[rng.integers(n)]
    closest = np.maximum(x_sq - 2 * (x @ centres[0]) + centres[0] @ centres[0], 0)
    for c in range(1, k):
        centres[c] = x[rng.choice(n, p=closest / closest.sum())]
        d2 = np.maximum(x_sq - 2 * (x @ centres[c]) + centres[c] @ centres[c], 0)
        np.minimum(closest, d2, out=closest)

    def update(points):
        """One Lloyd step: assign to the closest centre, move each centre to its mean."""
        labels, d2 = nearest(points, centres)
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([np.bincount(labels, points[:, j], k)
                         for j in range(points.shape[1])], axis=1)
        filled = counts > 0                           # an empty cluster keeps its centre
        centres[filled] = (sums[filled] / counts[filled, None]).astype(np.float32)
        return float(d2.sum())

    previous = np.inf
    for _ in range(max_iter):
        inertia = update(x)
        if previous - inertia <= tol * inertia:
            break
        previous = inertia
    if full is not x:
        update(full)                                  # last step on the whole bank
    return centres


# --------------------------------------------------------------------------- methods

class NearestCentroid:
    """Score = distance to the closest of K k-means centres. K = 1 is the distance to the mean."""

    def __init__(self, k=DEFAULT_K, metric="mahalanobis"):
        self.k, self.metric = k, metric

    def fit(self, bank):
        self.space = Space(self.metric).fit(bank)
        self.centres = kmeans(self.space(bank), self.k)
        return self

    def score(self, test, chunk=65536):
        scores = np.empty(len(test), np.float32)
        centres_sq = sq_norms(self.centres)
        for start in range(0, len(test), chunk):
            x = self.space(test[start:start + chunk])
            scores[start:start + chunk] = np.sqrt(nearest(x, self.centres, centres_sq)[1])
        return scores


class IVF:
    """Clustered k-NN: search only the `nprobe` clusters whose centres are closest."""

    def __init__(self, k=DEFAULT_K, nprobe=DEFAULT_NPROBE, metric="euclidean"):
        self.k, self.nprobe, self.metric = k, nprobe, metric

    def fit(self, bank):
        self.space = Space(self.metric).fit(bank)
        points = self.space(bank)
        self.centres = kmeans(points, self.k)
        labels, _ = nearest(points, self.centres)     # every bank point to its cluster
        order = np.argsort(labels, kind="stable")     # bank stored cluster by cluster
        self.points = points[order]
        self.points_sq = sq_norms(self.points)
        self.start = np.searchsorted(labels[order], np.arange(self.k + 1))
        return self

    def probes(self, x):
        """The nprobe closest centres of every row (greedy: the rest is never visited)."""
        d2 = sq_norms(self.centres) - 2 * (x @ self.centres.T)
        if self.nprobe >= self.k:
            return np.broadcast_to(np.arange(self.k), (len(x), self.k))
        return np.argpartition(d2, self.nprobe - 1, axis=1)[:, :self.nprobe]

    def score(self, test, chunk=131072):
        scores = np.empty(len(test), np.float32)
        for start in range(0, len(test), chunk):
            x = self.space(test[start:start + chunk])
            scores[start:start + chunk] = np.sqrt(self._search(x))
        return scores

    def _search(self, x):
        probes = self.probes(x)
        nprobe = probes.shape[1]
        # Every (test point, cluster) pair, sorted by cluster: one pass over the clusters.
        cluster = probes.ravel()
        query = np.repeat(np.arange(len(x)), nprobe)
        order = np.argsort(cluster, kind="stable")
        cluster, query = cluster[order], query[order]
        bounds = np.searchsorted(cluster, np.arange(self.k + 1))

        best = np.full(len(x), np.inf, np.float32)
        for c in range(self.k):
            members = slice(self.start[c], self.start[c + 1])
            if members.start == members.stop:
                continue
            bank_c, bank_sq = self.points[members], self.points_sq[members]
            rows = max(1, MAX_BLOCK // len(bank_sq))
            asked = query[bounds[c]:bounds[c + 1]]    # each test point at most once per cluster
            for s in range(0, len(asked), rows):
                q = asked[s:s + rows]
                d2 = (bank_sq - 2 * (x[q] @ bank_c.T)).min(axis=1)
                np.minimum(best[q], d2, out=d2)
                best[q] = d2
        return np.maximum(best + sq_norms(x), 0)


class GreedyCoreset:
    """k-center greedy coreset of the bank, then exact 1-NN against the coreset."""

    def __init__(self, fraction=DEFAULT_FRACTION, metric="euclidean", seed=0):
        self.fraction, self.metric, self.seed = fraction, metric, seed

    def fit(self, bank, checkpoints=()):
        """`checkpoints`: coreset sizes at which to record the elapsed time (for the sweep).

        Greedy selection is incremental, so the first m' chosen points ARE the coreset of
        size m' < m: one run gives every smaller coreset too.
        """
        start = perf_counter()
        self.space = Space(self.metric).fit(bank)
        x = self.space(bank)
        x_sq = sq_norms(x)
        m = max(1, round(self.fraction * len(x)))
        chosen = np.empty(m, np.int64)
        chosen[0] = np.random.default_rng(self.seed).integers(len(x))
        # gap[i] = squared distance from bank point i to its closest chosen point
        gap = np.maximum(x_sq - 2 * (x @ x[chosen[0]]) + x_sq[chosen[0]], 0)
        self.times, self.radii = {}, {}
        wanted = set(checkpoints)
        for t in range(1, m):
            chosen[t] = gap.argmax()                  # greedy: the worst-covered point
            if t in wanted:                           # coreset of size t is complete here
                self.times[t] = perf_counter() - start
                self.radii[t] = float(np.sqrt(max(gap[chosen[t]], 0)))
            d2 = x @ x[chosen[t]]                     # in place: this loop runs m times
            d2 *= -2
            d2 += x_sq
            d2 += x_sq[chosen[t]]
            np.minimum(gap, d2, out=gap)
        self.times[m] = perf_counter() - start
        self.coreset = x[chosen]
        # Covering radius: every bank point lies at most this far from the coreset.
        self.radius = self.radii[m] = float(np.sqrt(max(gap.max(), 0)))
        return self

    def score(self, test, size=None, chunk=65536):
        coreset = self.coreset[:size]
        coreset_sq = sq_norms(coreset)
        scores = np.empty(len(test), np.float32)
        for start in range(0, len(test), chunk):
            x = self.space(test[start:start + chunk])
            scores[start:start + chunk] = np.sqrt(nearest(x, coreset, coreset_sq)[1])
        return scores


# --------------------------------------------------------------------------- timing

def timed(model, bank, test, repeats=1):
    """Fit and score on ONE thread, like the baseline loop. Returns (scores, fit s, score s)."""
    fit_times, score_times = [], []
    with threadpool_limits(1):
        for _ in range(repeats):
            start = perf_counter()
            model.fit(bank)
            fitted = perf_counter()
            scores = model.score(test)
            fit_times.append(fitted - start)
            score_times.append(perf_counter() - fitted)
    return scores, float(np.median(fit_times)), float(np.median(score_times))


def main():
    bank, test, labels = load_data()
    models = {
        "nearest centroid, Mahalanobis, K=512": NearestCentroid(),
        "IVF k-NN, Euclidean, K=512, nprobe=8": IVF(),
        "greedy coreset 1%, Euclidean": GreedyCoreset(),
    }
    for name, model in models.items():
        scores, fit_s, score_s = timed(model, bank, test)
        print(f"{name}: fit {fit_s:.2f}s, score {score_s:.2f}s")
        for label, s in (("  raw     ", scores), ("  smoothed", smooth(scores))):
            metrics, _ = evaluate(s, labels)
            print(label, "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
