# Lesson 3: see course/03 Adding the tree.md
# Run from the repo folder: uv run python course/solutions/03.py

import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
import common
import evaluate   # the project's src/evaluate.py, which computes its scores

df, tree = common.load_data()
print(tree.lineage("311111"), "depth", tree.depth["311111"])

def lca_depth(a, b):
    n = 0
    for x, y in zip(tree.lineage(a), tree.lineage(b)):  # walk down both lineages together
        if x != y:
            break
        n += 1
    return n

print(lca_depth("311111", "311119"), lca_depth("311111", "325110"), lca_depth("311111", "722511"))

six = tree.codes_at(common.SIX_DIGIT)
idx = [tree.index[c] for c in six]
lca = np.array([[lca_depth(a, b) for b in six] for a in six])  # about a million pairs: ~10 seconds
upper = np.triu_indices(len(six), 1)   # each pair once (above the diagonal)
cross = lca[upper] == 0                # pairs in different sectors
print(lca[:5, :5])
depths, counts = np.unique(lca[upper], return_counts=True)
print("pairs at each depth:", dict(zip(depths.tolist(), counts.tolist())))
F = np.load("course/workbench/flat.npy")

def score(V):
    S = V[idx] @ V[idx].T
    agreement = spearmanr(S[upper], lca[upper]).statistic
    retention = spearmanr(S[upper][cross], (F[idx] @ F[idx].T)[upper][cross]).statistic
    np.fill_diagonal(S, -1)            # a code is not its own neighbour
    nearest_depth = lca[np.arange(len(six)), S.argmax(axis=1)]
    has_sibling = (lca == 4).any(axis=1)
    sibling = (nearest_depth == 4)[has_sibling].mean()
    return f"tree agreement {agreement:.3f}   nearest is sibling {sibling:.3f}   retention {retention:.3f}"

print("flat          ", score(F))

paths = common.path_texts(df, tree)
print(paths[tree.index["311111"]][:150])
if os.path.exists("course/workbench/path.npy"):
    P = np.load("course/workbench/path.npy")
else:
    model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
    P = model.encode(paths, batch_size=8, normalize_embeddings=True)
    np.save("course/workbench/path.npy", P)
print("path          ", score(P))

def blend(V, weight=0.5):
    out = np.zeros_like(V)
    for code in sorted(tree.codes, key=lambda c: tree.depth[c]):  # parents before children
        i = tree.index[code]
        v = V[i].copy()
        if tree.parent[code]:                                      # sectors have no parent
            v += weight * out[tree.index[tree.parent[code]]]
        out[i] = v / np.linalg.norm(v)
    return out

print("flat + blend  ", score(blend(F)))
print("path + blend  ", score(blend(P)))
print("same as the project:", np.allclose(blend(P), common.blend_with_ancestors(P, tree, 0.5), atol=1e-6))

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

H = np.load("out/granite/hier/embeddings.npy")   # the project's hier: all three layers
for name, V in {"flat": F, "path + blend": blend(P), "project hier": H}.items():
    S = V[idx] @ V[idx].T
    print(f"{name:14s} 4-digit {r_precision(S, 3):.3f}   sector {r_precision(S, 1):.3f}")
print("same as the project:", round(float(np.nanmean(evaluate.r_precision(S, lca, 3))), 3))

# ---- Your turn
for w in [0.25, 1.0, 2.0]:
    print(f"path + blend {w}", score(blend(P, w)))
