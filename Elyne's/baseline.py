"""The lecturer's k-NN loop (PAA/main.py), made measurable without waiting for hours.

main.py computes   np.linalg.norm(memory_bank - features_test[i], axis=0)
The bank is (337500, 32), so axis=0 returns 32 per-feature values instead of 337,500
distances. A real nearest-neighbour distance needs axis=1. Both versions are kept here:
"as given" is what main.py really runs, "corrected" is the k-NN it was meant to be.

Run:  python3 baseline.py     (computes and caches the exact k-NN scores, about 3 minutes)
"""

from time import perf_counter

import numpy as np

from solution import RESULTS, load_data

EXACT_CACHE = RESULTS / "exact_1nn.npz"


def loop(bank, test, axis):
    """Same loop as inference_deep_knn in main.py, without the print for every point."""
    scores = []
    for i in range(len(test)):
        distances = np.linalg.norm(bank - test[i], axis=axis)
        scores.append(np.min(distances))
    return np.array(scores)


def time_loop(bank, test, axis, n=1000):
    """Seconds for the whole test set, extrapolated from n random points.

    Every point costs the same (it always visits the whole bank), so this is linear.
    """
    sample = test[np.random.default_rng(0).choice(len(test), n, replace=False)]
    start = perf_counter()
    loop(bank, sample, axis)
    return (perf_counter() - start) / n * len(test)


def as_given_scores(bank, test, chunk=100_000):
    """Scores of main.py for all points at once: sum (b - x)^2 = sum b^2 - 2x sum b + N x^2."""
    bank = bank.astype(np.float64)
    total, squares = bank.sum(axis=0), (bank ** 2).sum(axis=0)
    parts = []
    for start in range(0, len(test), chunk):
        x = test[start:start + chunk].astype(np.float64)
        parts.append((squares - 2 * x * total + len(bank) * x ** 2).min(axis=1))
    return np.sqrt(np.maximum(np.concatenate(parts), 0))


def exact_scores(bank, test):
    """Exact 1-NN scores, identical to the corrected loop. Returns (scores, seconds).

    Uses a k-d tree on all cores, because the loop itself would need hours.
    """
    if EXACT_CACHE.exists():
        saved = np.load(EXACT_CACHE)
        return saved["scores"], float(saved["seconds"])

    from scipy.spatial import cKDTree
    print("computing exact 1-NN once, about 3 minutes ...", flush=True)
    start = perf_counter()
    scores = cKDTree(bank).query(test, workers=-1)[0]
    seconds = perf_counter() - start
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(EXACT_CACHE, scores=scores.astype(np.float32), seconds=seconds)
    return scores, seconds


if __name__ == "__main__":
    bank, test, _ = load_data()
    sample = np.random.default_rng(1).choice(len(test), 50, replace=False)
    assert np.allclose(loop(bank, test[sample], 0), as_given_scores(bank, test[sample]), rtol=1e-3)
    scores, seconds = exact_scores(bank, test)
    assert np.allclose(loop(bank, test[sample], 1), scores[sample], rtol=1e-3)
    print(f"exact 1-NN with a k-d tree: {seconds:.0f}s; both shortcuts match the loop")
