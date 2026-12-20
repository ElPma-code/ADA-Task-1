"""Compare the tree with the baseline on time and accuracy. Writes results/results.md and .png.

Run:  python3 compare.py     (about 1 minute once baseline.py has cached the exact scores)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline import as_given_scores, exact_scores, time_loop
from solution import RESULTS, evaluate, load_data, run, smooth


def duration(seconds):
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} h"
    return f"{seconds:.2f} s" if seconds < 100 else f"{seconds:.0f} s"


def main():
    bank, test, labels = load_data()

    given, given_time = as_given_scores(bank, test), time_loop(bank, test, axis=0)
    exact, kdtree_time = exact_scores(bank, test)
    exact_time = time_loop(bank, test, axis=1)
    tree, fit_time, score_time = run(bank, test)
    tree_time = fit_time + score_time

    rows = [
        ("k-NN loop as given (axis=0)", given, f"{duration(given_time)} *", given_time),
        ("k-NN loop corrected (axis=1)", exact, f"{duration(exact_time)} *", exact_time),
        ("Exact k-NN with k-d tree, all cores", exact, duration(kdtree_time), kdtree_time),
        ("**Tree (ours)**", tree, duration(tree_time), tree_time),
        ("Corrected k-NN + smoothing", smooth(exact), f"{duration(exact_time)} *", exact_time),
        ("**Tree (ours) + smoothing**", smooth(tree), duration(tree_time), tree_time),
    ]

    lines = [
        "# Results", "",
        "| Method | Time | Speed-up vs corrected loop | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    masks = {"labels": labels}
    for name, scores, shown, seconds in rows:
        m, mask = evaluate(scores, labels)
        masks[name.replace("*", "")] = mask
        lines.append(f"| {name} | {shown} | {exact_time / seconds:,.0f}x | {m['roc_auc']:.4f} "
                     f"| {m['pr_auc']:.4f} | {m['f1']:.4f} | {m['accuracy']:.4f} |")

    lines += [
        "", "\\* Estimated from 1,000 random test points; every point costs the same.", "",
        f"The tree runs on one thread: {fit_time:.2f} s to build, {score_time:.2f} s to score "
        f"{len(test):,} points (median of 3 runs). Smoothing adds a few hundredths of a second.", "",
        "## Number of groups K", "",
        "K = 512 follows the sqrt(N) rule. The other rows only show how sensitive that choice is;",
        "they were not used to pick it.", "",
        "| K | Build | Score | ROC-AUC | PR-AUC | F1 @ TNR 95% |", "|---|---|---|---|---|---|",
    ]
    for depth in (0, 4, 6, 8, 9, 10, 12):
        scores, fit_s, score_s = run(bank, test, depth, repeats=1)
        m, _ = evaluate(scores, labels)
        lines.append(f"| {2 ** depth} | {fit_s:.2f} s | {score_s:.2f} s | {m['roc_auc']:.4f} "
                     f"| {m['pr_auc']:.4f} | {m['f1']:.4f} |")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    del masks["Exact k-NN with k-d tree, all cores"]  # same mask as the corrected loop
    fig, axes = plt.subplots(2, 3, figsize=(13, 10))
    for ax, (name, mask) in zip(axes.ravel(), masks.items()):
        ax.imshow(mask, interpolation="nearest")
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=120)


if __name__ == "__main__":
    main()
