"""Compare the other methods with the baseline k-NN and Elyne's tree, all on THIS machine.

Writes results/results.md, results/comparison.png and results/speed_vs_quality.png.

Run:  python compare.py     (about 15 minutes; needs ../PAA/our_AgriFoodall_features.npy
                             and Elyne's cached exact k-NN scores, ../Elyne's/results/exact_1nn.npz)
"""

from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from methods import (IVF, RESULTS, GreedyCoreset, NearestCentroid, evaluate, load_data,
                     smooth, timed)
from baseline import as_given_scores, exact_scores, time_loop   # Elyne's, same data path
from solution import run as tree_run                            # Elyne's tree

METRICS = ("roc_auc", "pr_auc", "f1", "accuracy")
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def duration(seconds):
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} h"
    return f"{seconds:.2f} s" if seconds < 100 else f"{seconds:.0f} s"


def metric_cells(scores, labels):
    m, mask = evaluate(scores, labels)
    return " | ".join(f"{m[k]:.4f}" for k in METRICS), m, mask


def agreement(scores, exact):
    """How close an approximate 1-NN score is to the exact one (no labels involved).

    Returns (share of points with the exact score, mean relative over-estimate).
    """
    same = np.mean(np.isclose(scores, exact, rtol=1e-3))
    error = np.mean(scores / np.maximum(exact, 1e-12) - 1)
    return same, error


def main():
    features = Path(__file__).resolve().parent.parent / "PAA" / "our_AgriFoodall_features.npy"
    if not features.exists():
        raise SystemExit(f"Missing {features}\n(it is in .gitignore: copy it there first)")
    bank, test, labels = load_data()
    exact, _ = exact_scores(bank, test)

    print("timing the baseline loops on 1,000 points each ...", flush=True)
    given_time = time_loop(bank, test, axis=0)
    loop_time = time_loop(bank, test, axis=1)

    # name, scores, fit s, score s, estimated?
    rows = [
        ("k-NN loop as given (axis=0)", as_given_scores(bank, test), 0.0, given_time, True),
        ("k-NN loop corrected (axis=1)", exact, 0.0, loop_time, True),
    ]
    print("Elyne's tree ...", flush=True)
    s, f, t = tree_run(bank, test)
    rows.append(("Elyne: tree, Mahalanobis, K=512", s, f, t, False))

    mine = [
        ("Nearest centroid, Euclidean, K=512", NearestCentroid(metric="euclidean")),
        ("Nearest centroid, Mahalanobis, K=512", NearestCentroid(metric="mahalanobis")),
        ("IVF k-NN, Euclidean, K=512, nprobe=8", IVF()),
        ("Greedy coreset 1%, Euclidean", GreedyCoreset(metric="euclidean")),
        ("Greedy coreset 1%, Mahalanobis", GreedyCoreset(metric="mahalanobis")),
    ]
    for name, model in mine:
        print(name, "...", flush=True)
        s, f, t = timed(model, bank, test)
        rows.append((f"**{name}**", s, f, t, False))

    # ------------------------------------------------------------------ main tables
    lines = [
        "# Results", "",
        "All methods on the same machine, CPU, one thread (like the baseline loop).",
        "Fit = one-time work on the memory bank; Score = labelling all 900,000 test points.", "",
        "## Without smoothing", "",
        "| Method | Fit | Score | Total | Speed-up vs corrected loop "
        "| ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    smoothed_lines = [
        "", "## With smoothing (Gaussian, sigma = 4, as Elyne)", "",
        "| Method | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |", "|---|---|---|---|---|",
    ]
    masks, points = {"labels": labels}, []
    for name, scores, fit_s, score_s, estimated in rows:
        total = fit_s + score_s
        star = " *" if estimated else ""
        cells, _, _ = metric_cells(scores, labels)
        lines.append(f"| {name} | {duration(fit_s) if fit_s else '-'} | "
                     f"{duration(score_s)}{star} | {duration(total)}{star} | "
                     f"{loop_time / total:,.0f}x | {cells} |")
        cells, m, mask = metric_cells(smooth(scores), labels)
        smoothed_lines.append(f"| {name} | {cells} |")
        plain = name.replace("*", "")
        masks[plain] = mask
        points.append((plain, total, m["pr_auc"], estimated))
    lines += smoothed_lines
    lines += ["", "\\* Estimated from 1,000 random test points; every point costs the same.",
              "Single run per method, so times can move by roughly 10-20% between runs."]

    lines += [
        "", "## How close to the exact k-NN (Euclidean methods only)", "",
        "Same = share of test points whose score equals the exact nearest-neighbour distance;",
        "Mean error = average relative over-estimate. Computed without labels.", "",
        "| Method | Same as exact | Mean error |", "|---|---|---|",
    ]
    for name, scores, *_ in rows:
        if "Euclidean" in name or "corrected" in name:
            same, error = agreement(scores, exact)
            lines.append(f"| {name} | {same:.1%} | {error:+.2%} |")

    # ------------------------------------------------------------------ sweeps
    print("sweep: nearest centroid K ...", flush=True)
    lines += [
        "", "## Sweep 1 - nearest centroid, number of clusters K", "",
        "K = 512 (~sqrt N) was fixed beforehand; the other rows only show the sensitivity.", "",
        "| Distance | K | Fit | Score | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for metric in ("euclidean", "mahalanobis"):
        for k in (1, 16, 64, 256, 512, 1024):
            s, f, t = timed(NearestCentroid(k, metric), bank, test)
            cells, _, _ = metric_cells(s, labels)
            lines.append(f"| {metric} | {k} | {duration(f)} | {duration(t)} | {cells} |")

    print("sweep: IVF nprobe ...", flush=True)
    lines += [
        "", "## Sweep 2 - IVF k-NN, clusters searched per test point (nprobe)", "",
        "One k-means fit (K = 512) shared by all rows.", "",
        "| nprobe | Score | Same as exact | Mean error | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    ivf = IVF()
    with threadpool_limits(1):
        ivf.fit(bank)
        for nprobe in (1, 2, 4, 8, 16):
            ivf.nprobe = nprobe
            start = perf_counter()
            s = ivf.score(test)
            t = perf_counter() - start
            cells, _, _ = metric_cells(s, labels)
            same, error = agreement(s, exact)
            lines.append(f"| {nprobe} | {duration(t)} | {same:.1%} | {error:+.2%} | {cells} |")

    print("sweep: coreset size ...", flush=True)
    lines += [
        "", "## Sweep 3 - greedy coreset size (Euclidean)", "",
        "Greedy selection is incremental, so one run gives every smaller coreset as a prefix.",
        "Radius = covering radius: every bank point lies within it of some coreset point.", "",
        "| Size | Points | Fit (time to select) | Score | Radius | Same as exact | ROC-AUC "
        "| PR-AUC | F1 @ TNR 95% | Accuracy |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    sizes = {f"{p:g}%": round(p / 100 * len(bank)) for p in (0.1, 0.25, 0.5, 1)}
    coreset = GreedyCoreset(metric="euclidean")
    with threadpool_limits(1):
        coreset.fit(bank, checkpoints=sizes.values())
        for label, size in sizes.items():
            start = perf_counter()
            s = coreset.score(test, size)
            t = perf_counter() - start
            cells, _, _ = metric_cells(s, labels)
            lines.append(f"| {label} | {size:,} | {duration(coreset.times[size])} | "
                         f"{duration(t)} | {coreset.radii[size]:.4f} | "
                         f"{agreement(s, exact)[0]:.1%} | {cells} |")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ------------------------------------------------------------------ figures
    shown = ["labels", "k-NN loop corrected (axis=1)", "Elyne: tree, Mahalanobis, K=512",
             "Nearest centroid, Mahalanobis, K=512", "IVF k-NN, Euclidean, K=512, nprobe=8",
             "Greedy coreset 1%, Euclidean"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 11))
    for ax, name in zip(axes.ravel(), shown):
        ax.imshow(masks[name], interpolation="nearest")
        ax.set_title(name if name == "labels" else f"{name}\n+ smoothing", fontsize=11)
        ax.axis("off")
    fig.tight_layout(h_pad=3)
    fig.savefig(RESULTS / "comparison.png", dpi=120)

    # Two measures, two charts, one row per method (time is on a log scale).
    names = [n + (" *" if est else "") for n, _, _, est in points][::-1]
    totals = [t for _, t, _, _ in points][::-1]
    pr_aucs = [p for _, _, p, _ in points][::-1]
    colours = [MUTED if est else BLUE for *_, est in points][::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 0.45 * len(points) + 1.6),
                                      sharey=True, gridspec_kw={"wspace": 0.08})
    rows_y = np.arange(len(points))
    left.barh(rows_y, totals, height=0.55, color=colours)
    left.set_xscale("log")
    left.set_xlim(right=max(totals) * 40)
    left.set_title("Total time, seconds, one CPU thread (log scale)", loc="left",
                   color=INK, fontsize=10)
    right.barh(rows_y, pr_aucs, height=0.55, color=colours)
    right.set_xlim(0, 1)
    right.set_title("PR-AUC after smoothing (higher is better)", loc="left",
                    color=INK, fontsize=10)
    for y, t, p in zip(rows_y, totals, pr_aucs):
        left.text(t * 1.15, y, duration(t), va="center", fontsize=8, color=INK)
        right.text(p + 0.01, y, f"{p:.3f}", va="center", fontsize=8, color=INK)
    left.set_yticks(rows_y, names, fontsize=9, color=INK)
    for ax in (left, right):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
    fig.text(0.01, 0.01, "* grey: baseline loop, time estimated from 1,000 points",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(RESULTS / "speed_vs_quality.png", dpi=150, bbox_inches="tight")
    print("saved", RESULTS)


if __name__ == "__main__":
    main()
