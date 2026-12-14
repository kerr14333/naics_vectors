# 3. Adding the tree

**Goal:** measure how well the flat vectors follow the NAICS tree, then add the tree in the two ways that need no training. **Time:** 30 minutes. **File:** `course/workbench/03.py`. **Uses:** `flat.npy` from lesson 2, and the project's `out/granite/hier` (see [[00 Start here]]).

The project's hierarchical version, `hier`, adds the tree in three layers (GUIDE section 4): (1) the ancestors' titles go into each code's text, the **path text**; (2) the model is trained on pairs of codes, **fine-tuning**; (3) each finished vector is mixed with its parent's, **blending**. This lesson does layers 1 and 3, which need no training. Lesson 4 does layer 2.

## Step 1: the tree, and how deep two codes agree

`common.load_data()` reads the file and builds a `tree` from the `parent_code` column. You'll use these parts of it in lessons 3 to 5 (all defined in `src/common.py`):

| you write | you get |
|---|---|
| `tree.codes` | all 2,125 codes, as a list, in CSV row order |
| `tree.index[code]` | the code's row number |
| `tree.title[code]`, `tree.parent[code]` | its title; its parent (`""` for a sector) |
| `tree.children[code]` | the codes directly below it (six-digit codes have no entry) |
| `tree.depth[code]` | its level: 1 for a sector, 2 for 3 digits, and so on to 5 for 6 digits |
| `tree.codes_at(d)` | all codes at depth `d`; `common.SIX_DIGIT` is 5 |
| `tree.lineage(code)` | the codes from its sector down to itself |
| `tree.sector(code)` | its sector |
| `tree.lca_depth(a, b)` | how many levels two lineages share (below) |
| `tree.wu_palmer(a, b)` | a tree similarity from 0 to 1 (lesson 4) |
| `tree.has_siblings(code)` | whether its parent has another child (lesson 4) |

Square brackets look something up in a table (a Python **dictionary**, like a named list in R); round brackets call a function. Depth 0 is an imaginary root above the sectors. Row *i* of every saved vector file is row *i* of the CSV, so `V[tree.index[code]]` is that code's vector, and `tree.codes[i]` names row *i*.

Two codes' **common-ancestor depth** is how many levels of their lineages match: 4 for six-digit siblings (same 5-digit parent), 0 for different sectors. Write it yourself:

```python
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
```

**You should see**

```
['31-33', '311', '3111', '31111', '311111'] depth 5
4 1 0
```

311111 and 325110 share sector `31-33` (Manufacturing spans prefixes 31, 32 and 33), so their depth is 1, not 0. `tree.lca_depth` is the project's copy of your function.

## Step 2: three scores

For the 1,012 six-digit codes, one function computes three numbers:

- **tree agreement**: the **Spearman** (rank) correlation between similarity and common-ancestor depth, over all pairs. Does similarity rise as codes get closer in the tree?
- **nearest is sibling**: the share of codes whose most similar six-digit code is a sibling (among codes that have one).
- **semantic retention**: the Spearman correlation with the flat similarities over pairs in *different sectors*. Does the version still know, for example, that food manufacturing is closer to food retail than to mining? Flat scores 1 by definition.

```python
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
```

`np.triu_indices(n, 1)` gives the row and column numbers of every entry above the diagonal, and `S[upper]` picks those entries as one long list. `np.unique(..., return_counts=True)` is R's `table()`. `S.argmax(axis=1)` finds each row's most similar code; `lca[np.arange(n), ...]` looks up the depth to it.

**You should see**

```
[[5 3 3 3 3]
 [3 5 3 3 3]
 [3 3 5 3 3]
 [3 3 3 5 3]
 [3 3 3 3 5]]
pairs at each depth: {0: 437525, 1: 64408, 2: 7709, 3: 1315, 4: 609}
flat           tree agreement 0.483   nearest is sibling 0.588   retention 1.000
```

The 5s on the diagonal are each code with itself. The first five six-digit codes (soybean, other oilseed, dry pea and bean, wheat and corn farming) each sit alone under their own 5-digit code, so they first meet in industry group 1111, Oilseed and Grain Farming: depth 3. Of the 511,566 pairs, 437,525 are in different sectors (depth 0), the pairs semantic retention uses, and only 609 are siblings. For 41% of codes, the most similar code is not a sibling. Time to add the tree.

## Step 3: path text (layer 1)

Put the ancestors' titles in front of each text, so the model reads where a code sits. `common.path_texts` builds these from your lesson-2 text. Encoding takes about 20 seconds on a GPU, so, as in lesson 2, save the vectors and load them on later runs:

```python
paths = common.path_texts(df, tree)
print(paths[tree.index["311111"]][:150])
if os.path.exists("course/workbench/path.npy"):
    P = np.load("course/workbench/path.npy")
else:
    model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
    P = model.encode(paths, batch_size=8, normalize_embeddings=True)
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

`lambda c: tree.depth[c]` is a function written in one line, with no name, like `function(c) depth[c]` in R: `sorted` uses it to sort the codes by depth. `v += x` is short for `v = v + x`.

**You should see** (with the lines from steps 3 and 4; the path text is cut at 150 characters)

```
Manufacturing > Food Manufacturing > Animal Food Manufacturing > Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ingredients, such
path           tree agreement 0.513   nearest is sibling 0.778   retention 0.925
flat + blend   tree agreement 0.534   nearest is sibling 0.951   retention 0.896
path + blend   tree agreement 0.558   nearest is sibling 0.988   retention 0.850
same as the project: True
```

Blending lifts "nearest is sibling" the most, to 0.95 even from the flat vectors. Siblings all receive the same thing, their parent's blended vector, so each is pulled toward the same point and they end up closer to each other than to anything else. Retention falls because cross-sector pairs are pulled toward their (different) sectors. Each layer moves the vectors toward the tree and away from pure meaning (retention falls). That trade-off runs through the whole project (GUIDE section 5, "The trade-off").

## Step 5: R-precision

"Nearest is a sibling" looks at one neighbour. **R-precision** looks at as many as a code has relatives: if a code has R relatives at some level (say, codes in its 4-digit group), what share of its R nearest neighbours are relatives? 1 means all relatives come before any outsider. It is the project's main measure of tree fit (GUIDE section 5).

```python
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
```

`{"flat": F, ...}` is a dictionary; `.items()` gives its name and value pairs, so the loop runs once per version. The last line runs the project's own function on the last `S` (project hier).

**You should see**

```
flat           4-digit 0.505   sector 0.632
path + blend   4-digit 0.848   sector 0.779
project hier   4-digit 0.927   sector 0.883
same as the project: 0.927
```

Path text and blending, with no training, take the 4-digit score from 0.505 to 0.848, most of the way to the project's 0.927. At sector level the gap is wider (0.779 against 0.883). Lesson 4 adds the missing layer, fine-tuning. Your function and the project's give the same 0.927.

## Your turn

Try blend weights 0.25, 1 and 2 on `P`. Where does retention fall to 0.7, the bar the project uses?

> [!success]- Solution
> ```python
> for w in [0.25, 1.0, 2.0]:
>     print(f"path + blend {w}", score(blend(P, w)))
> ```
> ```
> path + blend 0.25 tree agreement 0.541   nearest is sibling 0.955   retention 0.888
> path + blend 1.0 tree agreement 0.584   nearest is sibling 0.994   retention 0.796
> path + blend 2.0 tree agreement 0.606   nearest is sibling 0.998   retention 0.704
> ```
> Retention falls to 0.70 at weight 2. The sibling share is already 0.955 at 0.25 and barely moves after 1, while retention keeps falling. No weight is right in itself: it trades tree fit against meaning. The project picked 0.5 as a middle point, where the sibling share is near its ceiling (0.988) and retention (0.850) is well above the 0.70 bar.

Next: [[04 Fine-tuning]].
