"""Compare k-NN, tree + Mahalanobis and greedy coreset. Writes results/best_three.png.

Every number is measured when the script runs: one machine, one CPU thread, and the same
smoothing for all three methods. The k-NN time is estimated from 1,000 test points.

Run:  python3 plot_best_three.py     (about 40 seconds)
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from threadpoolctl import threadpool_limits

from baseline import exact_scores, time_loop
from solution import HERE, RESULTS, evaluate, load_data, run, smooth

sys.path.append(str(HERE.parent / "Arfy's"))
from methods import GreedyCoreset, timed  # noqa: E402

BACKGROUND, FOUND, FALSE_ALARM, MISSED = "#efefef", "#257de0", "#f47230", "#00b894"
BASELINE, PROPOSED = "#666666", "#6a4ce2"
GRID, MUTED = "#e6e6e6", "#666666"


def measure():
    """Returns the labels and, per method, (name, seconds, metrics, predicted mask)."""
    bank, test, labels = load_data()

    print("k-NN ...", flush=True)
    knn, _ = exact_scores(bank, test)
    with threadpool_limits(1):
        knn_time = time_loop(bank, test, axis=1)

    print("tree + Mahalanobis ...", flush=True)
    tree, tree_fit, tree_score = run(bank, test)

    print("greedy coreset ...", flush=True)
    coreset, coreset_fit, coreset_score = timed(GreedyCoreset(metric="euclidean"), bank, test)

    results = [("k-NN", knn_time, *evaluate(smooth(knn), labels)),
               ("Tree + Mahalanobis", tree_fit + tree_score, *evaluate(smooth(tree), labels)),
               ("Greedy coreset", coreset_fit + coreset_score, *evaluate(smooth(coreset), labels))]
    return labels.astype(bool), results


def duration(seconds):
    return f"{seconds / 3600:.1f} h*" if seconds >= 3600 else f"{seconds:.1f} s"


def draw_map(ax, name, predicted, actual):
    """0 = normal, 1 = anomaly found, 2 = false alarm, 3 = anomaly missed."""
    outcome = np.select([predicted & actual, predicted & ~actual, ~predicted & actual], [1, 2, 3])
    ax.imshow(outcome, cmap=ListedColormap([BACKGROUND, FOUND, FALSE_ALARM, MISSED]),
              vmin=0, vmax=3, interpolation="nearest")
    ax.set_title(name, fontsize=13, fontweight="bold")
    ax.axis("off")


def draw_bars(ax, title, ylabel, names, values, labels):
    ax.bar(range(len(values)), values, width=0.55, color=[BASELINE, PROPOSED, PROPOSED])
    for x, (value, text) in enumerate(zip(values, labels)):
        ax.annotate(text, (x, value), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=11)
    ax.set_xticks(range(len(names)), [n.replace(" ", "\n", 1) for n in names], fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    actual, results = measure()
    names = [name for name, *_ in results]

    fig = plt.figure(figsize=(15, 11.5))
    maps, graphs = fig.subfigures(2, 1, height_ratios=[1.45, 1])

    for ax, (name, _, _, mask) in zip(maps.subplots(1, 3), results):
        draw_map(ax, name, mask, actual)
    maps.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.02, wspace=0.05)
    maps.suptitle("Anomaly detection: k-NN vs tree + Mahalanobis vs greedy coreset",
                  fontsize=17, fontweight="bold", y=0.985)
    maps.legend(handles=[Patch(color=FOUND, label="anomaly found"),
                         Patch(color=MISSED, label="anomaly missed"),
                         Patch(color=FALSE_ALARM, label="false alarm")],
                loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False, fontsize=12)

    axes = graphs.subplots(1, 4)
    seconds = [s for _, s, _, _ in results]
    draw_bars(axes[0], "Time (lower is better)", "seconds, log scale", names, seconds,
              [duration(s) for s in seconds])
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.1, 100_000)
    for ax, key, title in zip(axes[1:], ("pr_auc", "f1", "accuracy"), ("PR-AUC", "F1", "Accuracy")):
        values = [metrics[key] for _, _, metrics, _ in results]
        draw_bars(ax, f"{title} (higher is better)", "score", names, values,
                  [f"{v:.3f}" for v in values])
        ax.set_ylim(0, 1.08)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
    graphs.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.22, wspace=0.32)
    graphs.text(0.03, 0.03, "One CPU thread on the same machine, same smoothing for all three. "
                "k-NN is the corrected version (axis=1).   * estimated from 1,000 test points",
                fontsize=10.5, color=MUTED)

    fig.savefig(RESULTS / "best_three.png", dpi=110)
    for name, s, metrics, _ in results:
        print(f"{name:19s} {duration(s):>7s}", "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
    print("saved", RESULTS / "best_three.png")


if __name__ == "__main__":
    main()
