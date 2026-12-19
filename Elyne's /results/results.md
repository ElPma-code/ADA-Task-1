# Results

| Method | Time | Speed-up vs corrected loop | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |
|---|---|---|---|---|---|---|
| k-NN loop as given (axis=0) | 2.84 h * | 1x | 0.7186 | 0.2382 | 0.3241 | 0.9051 |
| k-NN loop corrected (axis=1) | 3.18 h * | 1x | 0.8413 | 0.5426 | 0.5221 | 0.9239 |
| Exact k-NN with k-d tree, all cores | 222 s | 52x | 0.8413 | 0.5426 | 0.5221 | 0.9239 |
| **Tree (ours)** | 0.57 s | 19,962x | 0.8429 | 0.5735 | 0.5395 | 0.9258 |
| Corrected k-NN + smoothing | 3.18 h * | 1x | 0.9454 | 0.7190 | 0.6611 | 0.9404 |
| **Tree (ours) + smoothing** | 0.57 s | 19,962x | 0.9524 | 0.7468 | 0.6704 | 0.9417 |

\* Estimated from 1,000 random test points; every point costs the same.

The tree runs on one thread: 0.39 s to build, 0.19 s to score 900,000 points (median of 3 runs). Smoothing adds a few hundredths of a second.

## Number of groups K

K = 512 follows the sqrt(N) rule. The other rows only show how sensitive that choice is;
they were not used to pick it.

| K | Build | Score | ROC-AUC | PR-AUC | F1 @ TNR 95% |
|---|---|---|---|---|---|
| 1 | 0.08 s | 0.07 s | 0.8442 | 0.5821 | 0.5435 |
| 16 | 0.16 s | 0.11 s | 0.8453 | 0.5783 | 0.5442 |
| 64 | 0.24 s | 0.13 s | 0.8448 | 0.5735 | 0.5434 |
| 256 | 0.31 s | 0.16 s | 0.8432 | 0.5710 | 0.5396 |
| 512 | 0.36 s | 0.16 s | 0.8429 | 0.5735 | 0.5395 |
| 1024 | 0.45 s | 0.17 s | 0.8412 | 0.5687 | 0.5364 |
| 4096 | 0.75 s | 0.21 s | 0.8370 | 0.5413 | 0.5231 |
