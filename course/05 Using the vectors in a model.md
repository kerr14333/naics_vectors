# 5. Using the vectors in a model

**Goal:** use a similarity matrix as the covariance of industry effects in a mixed model, and see in a simulation when it helps. **Time:** 30 minutes. Runs on the CPU. **File:** `course/workbench/05.py`. **Uses:** `flat.npy` (lesson 2) and the project's `out/granite/hier` (see [[00 Start here]]).

## Step 1: the kernel as a covariance

The model the project was built for gives each industry an effect α, correlated by similarity:

α ~ N(0, τ² K), with K the similarity matrix (the **kernel**)

so similar industries get similar effects, and an industry with little or no data borrows strength from similar ones (**partial pooling**). It is the familiar random-intercept model, except that the industry intercepts are correlated, with correlation matrix K. To see it work, simulate a world where you know the true α: draw it from N(0, τ² K_hier), give each industry a few noisy observations (many get 0 or 1), and compare estimates.

First, the kernels, and how small their entries get:

```python
import sys

import numpy as np

sys.path.insert(0, "src")
import common

df, tree = common.load_data()
six = tree.codes_at(common.SIX_DIGIT)
idx = [tree.index[c] for c in six]
H = np.load("out/granite/hier/embeddings.npy")[idx].astype(np.float64)
F = np.load("course/workbench/flat.npy")[idx].astype(np.float64)
K_hier, K_flat = H @ H.T, F @ F.T
n = len(six)
print("smallest entry of K: hier", round(K_hier.min(), 3), "  flat", round(K_flat.min(), 3))
```

`.astype(np.float64)` switches to full-precision numbers (the files store 32-bit ones), which the matrix algebra below needs.

**You should see**

```
smallest entry of K: hier 0.589   flat 0.624
```

In lessons 1 to 4 only the ranking of similarities mattered. Here the levels matter too, because K is read as a correlation matrix: a floor of 0.589 (hier) or 0.624 (flat) says that the effects of any two industries, however unrelated, are correlated at least that much. That floor acts like an effect shared by all industries, a random overall level. GUIDE section 7, "The shared floor", explains what to do about it in a real model; in the simulation below, we subtract the mean from the true α (**demean** it), which removes that shared level the way an intercept would, so the methods are compared on how industries differ from each other.

## Step 2: one simulated world

```python
tau, sigma = 0.5, 1.0

def simulate(TRUTH, seed):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(TRUTH + 1e-6 * np.eye(n))   # K = L L'; tiny jitter since K is singular
    alpha = tau * L @ rng.standard_normal(n)
    alpha -= alpha.mean()                              # demean
    counts = rng.poisson(1.5, size=n)                  # observations per industry
    ybar = np.array([(alpha[i] + sigma * rng.standard_normal(counts[i])).mean() if counts[i] else 0.0
                     for i in range(n)])               # each industry's mean, 0 if it has no data
    return alpha, counts, ybar

def kernel_estimate(K, counts, ybar):   # the BLUP of alpha, tau and sigma known
    seen = counts > 0
    A = tau ** 2 * K[np.ix_(seen, seen)] + np.diag(sigma ** 2 / counts[seen])
    return tau ** 2 * K[:, seen] @ np.linalg.solve(A, ybar[seen])

def estimates(counts, ybar):
    seen = counts > 0
    return {"no pooling (own mean)": np.where(seen, ybar, 0.0),
            "complete pooling": np.full(n, ybar[seen].mean()),
            "kernel, flat K": kernel_estimate(K_flat, counts, ybar),
            "kernel, hier K": kernel_estimate(K_hier, counts, ybar)}

def rmse(est, alpha, which):
    return np.sqrt(((est - alpha)[which] ** 2).mean())

alpha, counts, ybar = simulate(K_hier, seed=1)
seen = counts > 0
everyone = np.ones(n, bool)
print(f"{(~seen).sum()} of {n} industries have no data")
for name, est in estimates(counts, ybar).items():
    print(f"{name:22s} RMSE {rmse(est, alpha, everyone):.3f}   industries with no data {rmse(est, alpha, ~seen):.3f}")
```

Reading it:

- `kernel_estimate` is the **BLUP** (best linear unbiased predictor) of the random effects in the mixed model ȳᵢ = αᵢ + errorᵢ, with α ~ N(0, τ²K) and errorᵢ ~ N(0, σ²/nᵢ), when τ and σ are known: E[α | ȳ] = τ² K[, s] (τ² K[s, s] + diag(σ²/nᵢ))⁻¹ ȳ[s], in R notation, with s the industries that have data. It is the same kind of prediction `ranef()` returns for a random intercept in `lme4`, except that the intercepts are correlated. In the language of GUIDE section 7 it is the posterior mean of a Gaussian process (kriging, to a spatial statistician). Industries with no data get an estimate too, through their row of K.
- **No pooling** uses each industry's own mean. An industry with no data has no mean, so it gets 0, the prior mean (α was demeaned, so 0 is the average industry). Its RMSE on those industries is just the spread of α.
- **Complete pooling** gives every industry the overall mean.
- `K[np.ix_(seen, seen)]` takes the rows and columns of the industries with data, like `K[seen, seen]` in R. `np.linalg.solve(A, b)` computes A⁻¹b. `np.ones(n, bool)` is n copies of `True` (every industry), and `~seen` flips each one. K has at most 768 non-zero eigenvalues (one per vector dimension), so it is singular; the 1e-6 on the diagonal lets the Cholesky factor exist.

**You should see**

```
247 of 1012 industries have no data
no pooling (own mean)  RMSE 0.700   industries with no data 0.276
complete pooling       RMSE 0.284   industries with no data 0.281
kernel, flat K         RMSE 0.190   industries with no data 0.198
kernel, hier K         RMSE 0.169   industries with no data 0.171
```

The kernel estimates win, including for the 247 industries with no data at all, estimated from their neighbours. But that is one random world.

## Step 3: twenty worlds

Repeat the simulation with 20 seeds and report each method's RMSE as its mean and standard deviation (SD) over the runs:

```python
def compare(TRUTH, seeds=range(20)):
    results = {}
    for seed in seeds:
        alpha, counts, ybar = simulate(TRUTH, seed)
        for name, est in estimates(counts, ybar).items():
            results.setdefault(name, []).append(rmse(est, alpha, everyone))
    for name, r in results.items():
        print(f"{name:22s} RMSE {np.mean(r):.3f} (SD {np.std(r):.3f})")
    wins = np.less(results["kernel, hier K"], results["kernel, flat K"]).sum()
    print(f"hier K beats flat K in {wins} of {len(seeds)} worlds")

compare(K_hier)
```

`results.setdefault(name, [])` returns the list stored under `name`, creating an empty one the first time; `.append` adds one RMSE to it. `np.less(a, b)` compares two lists element by element.

**You should see** (a few seconds)

```
no pooling (own mean)  RMSE 0.731 (SD 0.020)
complete pooling       RMSE 0.270 (SD 0.032)
kernel, flat K         RMSE 0.199 (SD 0.010)
kernel, hier K         RMSE 0.182 (SD 0.011)
hier K beats flat K in 20 of 20 worlds
```

The ranking from step 2 holds on average. The two kernels' SDs overlap, but that spread is mostly the worlds themselves (some are harder for every method); compared world by world, the hierarchical kernel wins all 20. The step-2 world was a slightly easy one for the kernels (0.169 against an average of 0.182).

In a real analysis you would also estimate τ and σ, and give each industry an independent "own" part as well, since K is singular. GUIDE section 7 sketches that model, and how to use principal components of the vectors as predictors instead.

## Your turn

The true α above was drawn with K_hier, so these worlds favour the hierarchical kernel. Turn the tables: draw the truth with K_flat. Which kernel wins now?

> [!success]- Solution
> ```python
> compare(K_flat)
> ```
> ```
> no pooling (own mean)  RMSE 0.730 (SD 0.020)
> complete pooling       RMSE 0.251 (SD 0.017)
> kernel, flat K         RMSE 0.197 (SD 0.009)
> kernel, hier K         RMSE 0.209 (SD 0.010)
> hier K beats flat K in 0 of 20 worlds
> ```
> Now flat wins, in every world, and both kernels still beat no pooling and complete pooling by a wide margin. The kernel that matches how effects really vary wins. With real data you don't know which that is: compare them on held-out data or with LOO/WAIC, or mix them, since λ K_hier + (1 − λ) K_flat is also a valid covariance (GUIDE section 7).

**Optional, in R.** Save the kernel and the step-2 world from Python, then do the estimate in R:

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
> Output: `RMSE, kernel with hier K: 0.169`, as in step 2.

## Which vectors exist, and how to pick one

The project keeps every set of embeddings it has made under `out/<model>/<version>/`. To see them all in one place, with how each was made and its scores, run:

```
uv run python src/catalog.py
```

and open `out/CATALOG.md`. Its summary table has the scores you computed in lessons 3 and 4 (tree agreement, R-precision, semantic retention) for every set. That file is also the one to give a colleague who asks what the vectors are. The large models run on the Linux work server, not on this PC (GUIDE section 8, "Step by step on the work server"): there, `run_all.sh` makes every version and packs the results into one file. Copy that file home and run `uv run python src/compare_machines.py report <file>` to compare them with these (GUIDE section 8, step 7).

That's the course: you've built every piece of the project in miniature. To run the real thing, see GUIDE section 8; to read the project's code, GUIDE section 9.
