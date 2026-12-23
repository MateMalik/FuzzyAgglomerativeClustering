[README.md](https://github.com/user-attachments/files/36760864/README.md)
# Fuzzy Agglomerative Clustering

This Python project compares four ways to combine pairwise similarities when merging clusters. It uses the Mall Customers dataset to explore how the choice of triangular norm (t-norm) changes the number and composition of clusters, with Ward linkage as a baseline.

The similarity scores are fuzzy. The final partition is crisp, so each observation belongs to exactly one cluster.

## Quick start

Clone the repository and create a Python 3 virtual environment.

```bash
git clone https://github.com/MateMalik/FuzzyAgglomerativeClustering.git
cd FuzzyAgglomerativeClustering
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the dependencies.

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib openpyxl
```

### Try four observations

Run this Python example from the repository root. It skips the plots, cached results and bootstrap simulations.

```python
import numpy as np
from main import fuzzy_agglomerative

X = np.array([[0.0], [0.1], [3.0], [3.2]])
clusters, history = fuzzy_agglomerative(
    X, alpha=0.8, p=1.0, tnorm_name="product"
)

print(sorted(sorted(group) for group in clusters))
# [[0, 1], [2, 3]]
print(len(history))
# 2
```

The first two points have similarity about 0.909 and the last two about 0.833. Both pairs clear the 0.8 threshold. The similarity between the resulting clusters falls below it, so the algorithm stops.

Each cluster is a set of zero-based row indices. Each entry in `history` contains the two sets before the merge, their external similarity and the internal similarity of their union.

## How merging works

For observations $x$ and $y$, [METRICS.py](METRICS.py) converts Euclidean distance to similarity using

$$
E_p(x,y)=\frac{1}{1+p\lVert x-y\rVert_2}.
$$

With positive $p$, identical observations score 1. Increasing $p$ reduces the similarity of distinct observations. Standardise features first when their units or scales differ.

1. Start with one cluster per observation.
2. For each pair of clusters, compute $E_p$ for every cross-cluster pair of observations. Combine those scores with the selected t-norm to obtain external similarity.
3. Merge the pair with the highest external similarity if it reaches or exceeds `alpha`. Otherwise, stop.
4. Record the merged cluster’s internal similarity using all distinct unordered pairs within it. Repeat from step 2.

Only external similarity determines which clusters merge. Internal similarity describes cohesion after the merge.

| `tnorm_name` | Rule for scores $s_1,\ldots,s_m$ | Result for 0.8 and 0.9 |
| --- | --- | ---: |
| `product` | $\prod_i s_i$ | 0.720 |
| `godel` | $\min_i s_i$ | 0.800 |
| `lukasiewicz` | $\max(0,\sum_i s_i-m+1)$ | 0.700 |
| `hamacher` | Combine two scores at a time using $ab/(a+b-ab)$, with zero for a zero denominator | 0.735 |

At `alpha=0.75`, only Gödel accepts the example merge. It uses the weakest pairwise similarity, while the other rules can accumulate penalties as the number of pairs grows.

To compare all four methods on the same numeric array, use explicit parameters. The default `p` is 0.5 in `fuzzy_agglomerative` and 1.0 in `run_all_tnorms`.

```python
from main import run_all_tnorms

partitions, histories = run_all_tnorms(X, alpha=0.8, p=1.0)
for method, groups in partitions.items():
    print(method, len(groups))
```

## Run the Mall Customers experiment

[main.py](main.py) reads `DATASETS/MallCustomers.csv`, selects annual income and spending score by column position, and standardises both features. The script sets `alpha=0.27` and `p=1.0`.

**Before running**, review the bootstrap scoring note below. The full script runs 100 simulations after the plots. For a shorter trial, change `n_sims=100` in the call under `# 6. Simulations` to a smaller positive number.

```bash
python main.py
```

Run from the repository root so relative paths resolve. Close each plot window to continue if execution pauses.

| Output | Contents |
| --- | --- |
| Figures | Merge similarities, cluster scatter plots, radar profiles and radar areas |
| Console | Quality metrics by method and progress during fresh clustering runs |
| `simulations_result.xlsx` | Individual results by simulation and method |
| `simulations_summary.xlsx` | Means and standard deviations by method for the five quality metrics |

Higher Silhouette, Calinski–Harabasz and Dunn scores generally indicate better separation or cohesion. Lower Davies–Bouldin and Xie–Beni scores are preferable. Here, Dunn uses minimum centroid separation divided by maximum cluster diameter, and Xie–Beni uses crisp assignments.

## Reproducing and interpreting results

- **Cached partitions.** The script loads `MallCustomers_all_clusters_027.sav` and `MallCustomers_histories_027.sav` using pickle. Only load trusted files. The suffix is fixed. Move both files aside before changing the data, row order, features, `alpha` or `p` so the script recomputes the partition and history.
- **Bootstrap scoring.** In `run_simulations`, the current code clusters resampled rows in `X_sim` but evaluates them against the original `X_scaled`. Row indices can refer to different observations. Before interpreting the workbooks, replace the metric call inside that loop with `_, sim_results = compute_all_metrics(X_sim, all_clusters, histories, alpha)` and rerun the simulations.
- **Ward comparison.** The script uses the same numeric `alpha` as a minimum fuzzy similarity and a Ward linkage distance cutoff. These thresholds have different units and can yield different cluster counts. Compare the counts alongside the scores.
- **Metric limits.** Silhouette scoring requires at least two clusters and fewer clusters than observations. If every point remains separate, lower the fuzzy threshold. If all observations merge, raise it.
