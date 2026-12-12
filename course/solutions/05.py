# Lesson 5: see course/05 Using the vectors in a model.md
# Run from the repo folder: uv run python course/solutions/05.py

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

import pandas as pd
pd.DataFrame(K_hier, index=six, columns=six).to_csv("course/workbench/K_hier.csv")
pd.DataFrame({"code": six, "n": counts, "ybar": ybar, "alpha": alpha}).to_csv("course/workbench/sim.csv", index=False)
