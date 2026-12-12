# Lesson 3: see course/03 Adding the tree.md
# Run from the repo folder: uv run python course/solutions/03.py

import sys

import numpy as np
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
import common

df, tree = common.load_data()
print(tree.lineage("311111"))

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

model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
P = model.encode(common.path_texts(df, tree), batch_size=8, normalize_embeddings=True)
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

# ---- Your turn
for w in [0.25, 1.0, 2.0]:
    print(f"path + blend {w}", score(blend(P, w)))
