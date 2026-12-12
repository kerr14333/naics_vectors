# 3. Adding the tree

**Goal:** measure how well the flat vectors follow the NAICS tree, then add the tree in the two ways that need no training: path text and blending (GUIDE section 4, layers 1 and 3). **Time:** 30 minutes. **File:** `course/workbench/03.py`. **Uses:** `flat.npy` from lesson 2.

## Step 1: the tree, and how deep two codes agree

`common.load_data()` reads the file and builds a `tree` from the `parent_code` column. `tree.lineage(code)` follows parents up to the sector. Two codes' **common-ancestor depth** is how many levels of their lineages match: 4 for six-digit siblings (same 5-digit parent), 0 for different sectors.

```python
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
```

**You should see**

```
['31-33', '311', '3111', '31111', '311111']
4 1 0
```

311111 and 325110 share sector `31-33` (Manufacturing spans prefixes 31, 32 and 33), so their depth is 1, not 0.

## Step 2: three scores

For the 1,012 six-digit codes, one function computes three numbers:

- **tree agreement**: the **Spearman** (rank) correlation between similarity and common-ancestor depth, over all pairs. Does similarity rise as codes get closer in the tree?
- **nearest is sibling**: the share of codes whose most similar six-digit code is a sibling.
- **semantic retention**: the Spearman correlation with the flat similarities over pairs in *different sectors*. Does the version still know, for example, that food manufacturing is closer to food retail than to mining? Flat scores 1 by definition.

```python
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
```

`S[upper]` picks the above-diagonal entries as one long list. `S.argmax(axis=1)` finds each row's most similar code; `lca[np.arange(n), ...]` looks up the depth to it.

**You should see**

```
flat           tree agreement 0.483   nearest is sibling 0.588   retention 1.000
```

For 41% of codes, the most similar code is not a sibling. Time to add the tree.

## Step 3: path text (layer 1)

Put the ancestors' titles in front of each text, so the model reads where a code sits: "Manufacturing > Food Manufacturing > Animal Food Manufacturing > Dog and Cat Food Manufacturing. Manufacturing dog and cat food...". `common.path_texts` builds these from your lesson-2 text.

```python
model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
P = model.encode(common.path_texts(df, tree), batch_size=8, normalize_embeddings=True)
np.save("course/workbench/path.npy", P)
print("path          ", score(P))
```

## Step 4: blending (layer 3)

Going from the sectors down, add half of the parent's already-blended vector to each code's vector, and rescale to length 1. Because the parent already carries the grandparent, each code ends up carrying its whole lineage, fading with distance.

```python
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
```

`lambda c: tree.depth[c]` is a one-line function: "sort codes by their depth".

**You should see** (with the lines from steps 3 and 4)

```
path           tree agreement 0.513   nearest is sibling 0.778   retention 0.925
flat + blend   tree agreement 0.534   nearest is sibling 0.951   retention 0.896
path + blend   tree agreement 0.558   nearest is sibling 0.988   retention 0.850
same as the project: True
```

Each layer moves the vectors toward the tree and away from pure meaning. That trade-off runs through the whole project (GUIDE section 5a).

## Your turn

Try blend weights 0.25, 1 and 2 on `P`. Where does retention fall to 0.7, the bar the project uses?

> [!success]- Solution
> ```python
> for w in [0.25, 1.0, 2.0]:
>     print(f"path + blend {w}", score(blend(P, w)))
> ```
> Retention is 0.89, 0.80 and 0.70; the sibling share is already 0.96 at 0.25 and barely moves after 1. Past about 0.5 you pay meaning for little gain, which is why the project uses 0.5.

Next: [[04 Fine-tuning]].
