# Lesson 5: see course/05 Using the vectors in a model.md
# Run from the repo folder: uv run python course/solutions/05.py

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

import pandas as pd
pd.DataFrame(K_hier, index=six, columns=six).to_csv("course/workbench/K_hier.csv")
pd.DataFrame({"code": six, "n": counts, "ybar": ybar, "alpha": alpha}).to_csv("course/workbench/sim.csv", index=False)

# ---- Your turn
compare(K_flat)
