# Arfy's part: other methods

Elyne's tree (`../Elyne's`) sends every test point down a single path of a binary tree. This
folder tries three other ways to avoid comparing each of the M = 900,000 test points with all
N = 337,500 bank points (d = 32 features). All of them run on the CPU on one thread, like the
baseline loop, and are fitted on the memory bank only. The labels are used only for evaluation.

| | Idea | Paradigm | Fit | Score per test point |
|---|---|---|---|---|
| Baseline k-NN | compare with every bank point | brute force | - | O(N d) |
| **Nearest centroid** | k-means groups the bank into K clusters; score = distance to the closest centre | divide | O(I · s K d) | O(K d) |
| **IVF k-NN** | same clusters; search only the `nprobe` closest clusters, exactly | divide + greedy | O(I · s K d + N K d) | O((K + nprobe · N/K) d) |
| **Greedy coreset** | keep the m bank points chosen by k-center greedy; exact k-NN against them | greedy | O(m N d) | O(m d) |

(I = Lloyd iterations, at most 15; s = 100 sampled points per cluster for training k-means.)

## Design

**Space.** The raw features are around 1, with a spread of only about 0.001. Every method
therefore centres them first. This leaves Euclidean distances unchanged but keeps float32
precise. The `mahalanobis` option also whitens them with the bank covariance, as Elyne's tree does.
The `euclidean` option uses the same distance as the baseline k-NN.

**k-means** (`kmeans`). k-means++ picks the starting centres: each new centre is drawn with
probability proportional to its squared distance from the centres chosen so far. Lloyd
iterations then run on a sample of 100 points per cluster, and one last update runs on the
whole bank. With K = 1, the centre is exactly the bank mean.

**Nearest centroid.** This is the first idea in the assignment sheet: a test point is compared
only with the K cluster centres. K = 512 ≈ √N, the same label-free rule Elyne used.

**IVF k-NN.** This is the inverted-file index used by search libraries. The bank is stored
cluster by cluster. Each test point greedily picks its `nprobe` = 8 closest centres and never
looks at the other clusters. Inside those clusters it finds the exact nearest bank point. The
result is an approximation of the baseline k-NN: it can only over-estimate the distance, and
with nprobe = K it is exact (verified in testing). The work is grouped by cluster, so each
cluster is a single matrix product.

**Greedy coreset.** This is PatchCore's memory-bank reduction. Starting from one random point,
it repeatedly adds the bank point farthest from everything chosen so far. This k-center greedy
rule is a 2-approximation of the best possible set of m centres, and it records a covering
radius: every bank point lies within that radius of the coreset. Scoring is then an exact k-NN
against m = 1% of the bank. The selection is incremental, so the first m' points chosen are
also the coreset of size m'. One run therefore gives the whole size sweep.

**Same evaluation as Elyne.** `evaluate`, `smooth` (Gaussian, σ = 4), `load_data` and the
baseline timing are imported from Elyne's code, so the two folders report identical metrics.
The baseline loop is re-timed on this machine, because times are only comparable on the same
hardware.

## Files

- `methods.py`: the three methods and the shared helpers. `python methods.py` gives a quick run.
- `compare.py`: everything against the baseline and Elyne's tree, plus three sweeps (K,
  nprobe, coreset size). It writes `results/results.md`, `results/comparison.png` (masks) and
  `results/speed_vs_quality.png`. It takes about 15 minutes.

Before running, copy `our_AgriFoodall_features.npy` into `../PAA/`. It is in `.gitignore`, so
it is not in the repository. Elyne's cached exact k-NN scores (`../Elyne's/results/exact_1nn.npz`)
are reused.

```
cd "Arfy's"
python compare.py
```

## Results

All the numbers are in `results/results.md`. Every method ran on the same laptop, on one CPU
thread. On this laptop the corrected baseline loop takes **9.56 h** (estimated from 1,000
points); on Elyne's machine it took 3.18 h. Speed-ups are therefore only comparable within one
table.

| Method | Total time | Speed-up | PR-AUC | PR-AUC smoothed | F1 smoothed |
|---|---|---|---|---|---|
| k-NN loop corrected (baseline) | 9.56 h | 1x | 0.543 | 0.719 | 0.661 |
| Elyne: tree, Mahalanobis | 0.64 s | 53,982x | 0.572 | **0.743** | 0.667 |
| Nearest centroid, Euclidean | 4.45 s | 7,738x | 0.530 | 0.698 | 0.660 |
| Nearest centroid, Mahalanobis | 4.66 s | 7,380x | 0.543 | 0.708 | 0.659 |
| IVF k-NN, nprobe = 8 | 47.5 s | 724x | 0.543 | 0.720 | 0.661 |
| Greedy coreset 1%, Euclidean | 34.9 s | 987x | 0.519 | 0.736 | **0.671** |

![time and quality](results/speed_vs_quality.png)

## Conclusions

1. **All three methods turn hours into seconds.** They are 720x to 7,700x faster than the
   baseline loop, with nearly the same detection quality. Elyne's tree is still the fastest
   (0.64 s) and has the best PR-AUC after smoothing.

2. **IVF reproduces the baseline k-NN almost exactly.** For 99.0% of the test points it finds
   exactly the same nearest-neighbour distance, and all four metrics equal the baseline to four
   decimals, 724x faster. Even with nprobe = 1, where only 60% of the distances are exact, the
   metrics barely change: PR-AUC is 0.538 vs 0.543, and the run is about 2,200x faster in total.
   An anomaly is far from every cluster anyway, so anomaly detection does not need the exact
   nearest neighbour, only the right ranking of the scores.

3. **Nearest centroid is the fastest of the three (about 4.5 s), at a small cost in quality.**
   Its distance is on average 30% larger than the true nearest-neighbour distance, but the
   ranking is mostly preserved. PR-AUC after smoothing is 0.70-0.71, against 0.72 for k-NN.

4. **The greedy coreset is the weakest before smoothing and the best of the three after it.**
   With only 1% of the bank, the distance of a normal point is over-estimated by 78% on average.
   Farthest-first selection covers the edges of the normal data first and leaves the dense
   middle thin, so ROC-AUC drops to 0.80. After smoothing it reaches PR-AUC 0.736 and the
   highest F1 of every row (0.671), because averaging neighbouring pixels cancels that noise. A
   larger coreset helps steadily: going from 0.1% to 1%, the covering radius shrinks from 0.0028
   to 0.0017 and PR-AUC rises from 0.43 to 0.52. Time grows linearly with the size.

5. **The distance matters more than the number of clusters.** With a single centre (K = 1),
   the Euclidean distance is no better than chance (ROC-AUC 0.49), but the Mahalanobis distance
   reaches 0.84. The raw features have very different spreads, so an unweighted distance to the
   mean says nothing until the features are whitened. After whitening, 1-16 clusters work as well
   as 512 or better: the normal data behaves like one blob, and more clusters only cost time.
   (The K sweep is shown for sensitivity only; K = 512 was fixed beforehand.)

6. **Smoothing is worth more than the choice of method.** It raises PR-AUC by 0.17-0.22 for
   every method, which is more than the gap between any two methods. Real anomalies are regions,
   not single pixels.

**Which method to pick:** Elyne's tree, or the Mahalanobis distance to the mean, when speed
matters most. IVF when the result has to match the baseline k-NN. The greedy coreset when a small
memory bank is wanted and smoothing is applied.

*Note:* Elyne's tree scores slightly differently here than in her own `results.md` (ROC-AUC
0.8395 vs 0.8429). Small numeric differences in the eigenvector step between machines move a
few tree splits.
