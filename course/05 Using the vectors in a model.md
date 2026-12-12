# 5. Using the vectors in a model

**Goal:** score your vectors the way `src/evaluate.py` does, then use a similarity matrix as the prior covariance of industry effects in a small simulation. **Time:** 30 minutes. No GPU. **File:** `course/workbench/05.py`. **Uses:** `flat.npy` (lesson 2), `tuned.npy` (lesson 4), and the project's `out/granite/hier` (see [[00 Start here]]).

## Step 1: R-precision

"Nearest is a sibling" looks at one neighbour. **R-precision** looks at as many as a code has relatives: if a code has R relatives at some level (say, codes in its 4-digit group), what share of its R nearest neighbours are relatives? 1 means all relatives come before any outsider.

```python
import sys

import numpy as np

sys.path.insert(0, "src")
import common
import evaluate   # the project's src/evaluate.py

df, tree = common.load_data()
six = tree.codes_at(common.SIX_DIGIT)
idx = [tree.index[c] for c in six]
lca = evaluate.lca_matrix(six, tree)   # same as your lesson-3 matrix, faster

def r_precision(S, depth):
    related = lca >= depth             # e.g. depth 3: same 4-digit group
    np.fill_diagonal(related, False)
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    scores = []
    for i in range(len(S)):
        R = related[i].sum()
        if R > 0:
            top = np.argsort(-S[i])[:R]          # the R nearest neighbours
            scores.append(related[i, top].mean())
    return np.mean(scores)

versions = {"your flat": np.load("course/workbench/flat.npy"),
            "your tuned + blend": common.blend_with_ancestors(np.load("course/workbench/tuned.npy"), tree, 0.5),
            "project hier": np.load("out/granite/hier/embeddings.npy")}
for name, V in versions.items():
    S = V[idx] @ V[idx].T
    print(f"{name:20s} 4-digit {r_precision(S, 3):.3f}   sector {r_precision(S, 1):.3f}")
```

**You should see**

```
your flat            4-digit 0.505   sector 0.632
your tuned + blend   4-digit 0.857   sector 0.779
project hier         4-digit 0.927   sector 0.883
```

Your small fine-tune gets close to the project at the bottom of the tree; the project's extra pair types (cousins, same-sector codes) help at the top. Check your function against the project's: `np.nanmean(evaluate.r_precision(S, lca, 3))` gives the same 0.927 for the last `S`.

## Step 2: the kernel as a prior covariance

The model the project was built for gives each industry an effect α, correlated by similarity:

α ~ N(0, τ² K), with K the similarity matrix (the **kernel**)

so similar industries get similar effects, and an industry with little or no data borrows strength from similar ones (**partial pooling**). To see it work, simulate a world where you know the true α: draw it from N(0, τ² K_hier), give each industry a few noisy observations (many get 0 or 1), and compare estimates.

```python
H = versions["project hier"][idx].astype(np.float64)
F = versions["your flat"][idx].astype(np.float64)
K_hier, K_flat = H @ H.T, F @ F.T
n = len(six)

rng = np.random.default_rng(1)
tau, sigma = 0.5, 1.0
TRUTH = K_hier
L = np.linalg.cholesky(TRUTH + 1e-6 * np.eye(n))   # K = L L'; tiny jitter since K is singular
alpha = tau * L @ rng.standard_normal(n)
alpha -= alpha.mean()

counts = rng.poisson(1.5, size=n)
y = [alpha[i] + sigma * rng.standard_normal(counts[i]) for i in range(n)]
seen = counts > 0
ybar = np.array([v.mean() if len(v) else 0.0 for v in y])

def kernel_estimate(K):   # posterior mean of alpha, tau and sigma known
    A = tau ** 2 * K[np.ix_(seen, seen)] + np.diag(sigma ** 2 / counts[seen])
    return tau ** 2 * K[:, seen] @ np.linalg.solve(A, ybar[seen])

estimates = {"no pooling (own mean)": np.where(seen, ybar, 0.0),
             "complete pooling": np.full(n, ybar[seen].mean()),
             "kernel, flat K": kernel_estimate(K_flat),
             "kernel, hier K": kernel_estimate(K_hier)}
print(f"{(~seen).sum()} of {n} industries have no data")
for name, est in estimates.items():
    rmse = lambda m: np.sqrt(((est - alpha)[m] ** 2).mean())
    print(f"{name:22s} RMSE {rmse(np.ones(n, bool)):.3f}   industries with no data {rmse(~seen):.3f}")
```

`K[np.ix_(seen, seen)]` takes the rows and columns of the industries with data. `np.linalg.solve(A, b)` computes A⁻¹b. K has at most 768 non-zero eigenvalues (one per vector dimension), so it is singular; the 1e-6 on the diagonal lets the Cholesky factor exist.

**You should see**

```
247 of 1012 industries have no data
no pooling (own mean)  RMSE 0.700   industries with no data 0.276
complete pooling       RMSE 0.284   industries with no data 0.281
kernel, flat K         RMSE 0.190   industries with no data 0.198
kernel, hier K         RMSE 0.169   industries with no data 0.171
```

The kernel estimates win, including for the 247 industries with no data at all, estimated from their neighbours. But the true α was drawn with K_hier, so this world favours the hierarchical kernel. The exercise turns the tables.

In a real analysis you would also estimate τ and σ, and give each industry an independent "own" part as well, since K is singular. GUIDE section 6 sketches that model, and how to use principal components of the vectors as predictors instead.

## Your turn

Set `TRUTH = K_flat` and rerun. Which kernel wins now?

> [!success]- Solution
> Flat wins narrowly (RMSE 0.192 against 0.198 for hier), and both still beat no pooling and complete pooling by a wide margin. The kernel that matches how effects really vary wins; with real data, compare them on held-out data or with LOO/WAIC, or mix them: λ K_hier + (1 − λ) K_flat is also a valid covariance (GUIDE section 6).

**Optional, in R.** Save the kernel and the data from Python, then do the estimate in R (set `TRUTH` back to `K_hier` first):

```python
import pandas as pd
pd.DataFrame(K_hier, index=six, columns=six).to_csv("course/workbench/K_hier.csv")
pd.DataFrame({"code": six, "n": counts, "ybar": ybar, "alpha": alpha}).to_csv("course/workbench/sim.csv", index=False)
```

> [!success]- R version
> Save as `course/workbench/05.R`, run `Rscript course/workbench/05.R` from the repo folder:
> ```r
> K <- as.matrix(read.csv("course/workbench/K_hier.csv", row.names = 1, check.names = FALSE))
> d <- read.csv("course/workbench/sim.csv", colClasses = c(code = "character"))
> tau <- 0.5; sigma <- 1
> seen <- d$n > 0
> A <- tau^2 * K[seen, seen] + diag(sigma^2 / d$n[seen])
> alpha_hat <- tau^2 * K[, seen] %*% solve(A, d$ybar[seen])
> cat("RMSE, kernel with hier K:", round(sqrt(mean((alpha_hat - d$alpha)^2)), 3), "\n")
> ```
> Output: `RMSE, kernel with hier K: 0.169`, as in Python.

That's the course: you've built every piece of the project in miniature. To run the real thing, see GUIDE section 8; to read the project's code, GUIDE section 9.
