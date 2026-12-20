# Results

All methods on the same machine, CPU, one thread (like the baseline loop).
Fit = one-time work on the memory bank; Score = labelling all 900,000 test points.

## Without smoothing

| Method | Fit | Score | Total | Speed-up vs corrected loop | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |
|---|---|---|---|---|---|---|---|---|
| k-NN loop as given (axis=0) | - | 12.32 h * | 12.32 h * | 1x | 0.7186 | 0.2382 | 0.3241 | 0.9051 |
| k-NN loop corrected (axis=1) | - | 9.56 h * | 9.56 h * | 1x | 0.8413 | 0.5426 | 0.5221 | 0.9239 |
| Elyne: tree, Mahalanobis, K=512 | 0.45 s | 0.19 s | 0.64 s | 53,982x | 0.8395 | 0.5716 | 0.5400 | 0.9259 |
| **Nearest centroid, Euclidean, K=512** | 2.48 s | 1.97 s | 4.45 s | 7,738x | 0.8347 | 0.5303 | 0.5254 | 0.9243 |
| **Nearest centroid, Mahalanobis, K=512** | 2.89 s | 1.77 s | 4.66 s | 7,380x | 0.8378 | 0.5434 | 0.5254 | 0.9243 |
| **IVF k-NN, Euclidean, K=512, nprobe=8** | 3.27 s | 44.25 s | 47.52 s | 724x | 0.8413 | 0.5429 | 0.5221 | 0.9239 |
| **Greedy coreset 1%, Euclidean** | 18.16 s | 16.72 s | 34.88 s | 987x | 0.7995 | 0.5186 | 0.4942 | 0.9210 |
| **Greedy coreset 1%, Mahalanobis** | 18.49 s | 16.72 s | 35.21 s | 978x | 0.8022 | 0.5127 | 0.4941 | 0.9209 |

## With smoothing (Gaussian, sigma = 4, as Elyne)

| Method | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |
|---|---|---|---|---|
| k-NN loop as given (axis=0) | 0.9372 | 0.6864 | 0.6486 | 0.9388 |
| k-NN loop corrected (axis=1) | 0.9454 | 0.7190 | 0.6611 | 0.9404 |
| Elyne: tree, Mahalanobis, K=512 | 0.9507 | 0.7432 | 0.6671 | 0.9412 |
| **Nearest centroid, Euclidean, K=512** | 0.9447 | 0.6985 | 0.6597 | 0.9403 |
| **Nearest centroid, Mahalanobis, K=512** | 0.9436 | 0.7079 | 0.6590 | 0.9402 |
| **IVF k-NN, Euclidean, K=512, nprobe=8** | 0.9455 | 0.7197 | 0.6612 | 0.9404 |
| **Greedy coreset 1%, Euclidean** | 0.9471 | 0.7363 | 0.6707 | 0.9417 |
| **Greedy coreset 1%, Mahalanobis** | 0.9455 | 0.7255 | 0.6643 | 0.9409 |

\* Estimated from 1,000 random test points; every point costs the same.
Single run per method, so times can move by roughly 10-20% between runs.

## How close to the exact k-NN (Euclidean methods only)

Same = share of test points whose score equals the exact nearest-neighbour distance;
Mean error = average relative over-estimate. Computed without labels.

| Method | Same as exact | Mean error |
|---|---|---|
| k-NN loop corrected (axis=1) | 100.0% | +0.00% |
| **Nearest centroid, Euclidean, K=512** | 0.0% | +30.24% |
| **IVF k-NN, Euclidean, K=512, nprobe=8** | 99.0% | +0.04% |
| **Greedy coreset 1%, Euclidean** | 1.1% | +78.37% |

## Sweep 1 - nearest centroid, number of clusters K

K = 512 (~sqrt N) was fixed beforehand; the other rows only show the sensitivity.

| Distance | K | Fit | Score | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |
|---|---|---|---|---|---|---|---|
| euclidean | 1 | 0.26 s | 0.20 s | 0.4946 | 0.0680 | 0.0423 | 0.8849 |
| euclidean | 16 | 0.26 s | 0.26 s | 0.8279 | 0.4468 | 0.4950 | 0.9210 |
| euclidean | 64 | 0.39 s | 0.60 s | 0.8366 | 0.5113 | 0.5304 | 0.9248 |
| euclidean | 256 | 1.50 s | 1.56 s | 0.8385 | 0.5348 | 0.5320 | 0.9250 |
| euclidean | 512 | 3.93 s | 2.91 s | 0.8347 | 0.5303 | 0.5254 | 0.9243 |
| euclidean | 1024 | 13.05 s | 5.35 s | 0.8357 | 0.5369 | 0.5269 | 0.9244 |
| mahalanobis | 1 | 0.35 s | 0.26 s | 0.8442 | 0.5821 | 0.5435 | 0.9263 |
| mahalanobis | 16 | 0.36 s | 0.34 s | 0.8484 | 0.6024 | 0.5539 | 0.9274 |
| mahalanobis | 64 | 0.52 s | 0.57 s | 0.8430 | 0.5732 | 0.5405 | 0.9259 |
| mahalanobis | 256 | 1.55 s | 1.60 s | 0.8394 | 0.5648 | 0.5300 | 0.9248 |
| mahalanobis | 512 | 4.07 s | 2.88 s | 0.8378 | 0.5434 | 0.5254 | 0.9243 |
| mahalanobis | 1024 | 12.94 s | 5.38 s | 0.8402 | 0.5496 | 0.5274 | 0.9245 |

## Sweep 2 - IVF k-NN, clusters searched per test point (nprobe)

One k-means fit (K = 512) shared by all rows.

| nprobe | Score | Same as exact | Mean error | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |
|---|---|---|---|---|---|---|---|
| 1 | 12.31 s | 59.6% | +3.05% | 0.8398 | 0.5379 | 0.5201 | 0.9237 |
| 2 | 14.66 s | 79.8% | +1.17% | 0.8408 | 0.5428 | 0.5220 | 0.9239 |
| 4 | 23.26 s | 93.7% | +0.29% | 0.8412 | 0.5432 | 0.5222 | 0.9239 |
| 8 | 44.15 s | 99.0% | +0.04% | 0.8413 | 0.5429 | 0.5221 | 0.9239 |
| 16 | 91.86 s | 99.9% | +0.00% | 0.8413 | 0.5426 | 0.5222 | 0.9239 |

## Sweep 3 - greedy coreset size (Euclidean)

Greedy selection is incremental, so one run gives every smaller coreset as a prefix.
Radius = covering radius: every bank point lies within it of some coreset point.

| Size | Points | Fit (time to select) | Score | Radius | Same as exact | ROC-AUC | PR-AUC | F1 @ TNR 95% | Accuracy |
|---|---|---|---|---|---|---|---|---|---|
| 0.1% | 338 | 1.93 s | 1.92 s | 0.0028 | 0.1% | 0.7165 | 0.4268 | 0.4178 | 0.9134 |
| 0.25% | 844 | 4.64 s | 4.35 s | 0.0023 | 0.3% | 0.7704 | 0.4812 | 0.4682 | 0.9183 |
| 0.5% | 1,688 | 8.96 s | 8.31 s | 0.0020 | 0.6% | 0.7791 | 0.4903 | 0.4727 | 0.9188 |
| 1% | 3,375 | 17.98 s | 16.13 s | 0.0017 | 1.1% | 0.7995 | 0.5186 | 0.4942 | 0.9210 |
