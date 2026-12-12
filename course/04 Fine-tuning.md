# 4. Fine-tuning

**Goal:** train the model a little so its similarities follow the tree (GUIDE section 4, layer 2), and test it on codes it never saw. **Time:** 30 minutes, including about 2 minutes of training on an RTX 4070. Needs a GPU. **File:** `course/workbench/04.py`. **Uses:** `flat.npy` (lesson 2), `path.npy` and the `score` idea (lesson 3).

## The idea

**Fine-tuning** continues training an existing model on your own examples. Here an example is a pair of codes plus a **target**, the similarity the pair should have. Training shows the model 32 pairs at a time (a **batch**), measures how badly its similarities are ordered compared with the targets (the **loss**), and nudges its weights to do better. One pass through all pairs is an **epoch**.

The recipe has five steps: hold out some codes, make pairs, set targets, train, test. The project's `src/finetune.py` follows the same steps with more pair types.

## Steps 1 to 3: hold-out, pairs, targets

```python
import random
import sys

import numpy as np
from datasets import Dataset
from scipy.stats import spearmanr
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)

sys.path.insert(0, "src")
import common

df, tree = common.load_data()
texts = dict(zip(tree.codes, common.path_texts(df, tree)))
F = np.load("course/workbench/flat.npy")
rng = random.Random(42)   # fixed seed: same random choices every run

# 1. Keep 101 six-digit codes (10%) out of training, to test on later. Only codes with
#    siblings qualify: a code without siblings has the same text as its parent.
six = tree.codes_at(common.SIX_DIGIT)
holdout = set(rng.sample([c for c in six if tree.has_siblings(c)], round(0.10 * len(six))))
train = [c for c in tree.codes if c not in holdout]

# 2. Pair each training code with its parent, one sibling and two random codes.
pairs = []
for c in train:
    p = tree.parent[c]
    if p:
        pairs.append((c, p))
        sibs = [s for s in tree.children[p] if s != c and s not in holdout]
        if sibs:
            pairs.append((c, rng.choice(sibs)))
    for other in rng.sample(train, 2):
        if other != c:
            pairs.append((c, other))
rng.shuffle(pairs)

# 3. Target: 75% tree score, 25% meaning score.
tree_score = np.array([tree.wu_palmer(a, b) for a, b in pairs])
cos = np.array([F[tree.index[a]] @ F[tree.index[b]] for a, b in pairs])
meaning = (cos - cos.min()) / (cos.max() - cos.min())
target = 0.75 * tree_score + 0.25 * meaning
print(len(holdout), "held out,", len(pairs), "pairs")
for (a, b), y in list(zip(pairs, target))[:3]:
    print(f"{a:>6} {b:>6}  target {y:.2f}")
```

The two scores:

- **tree score** (Wu–Palmer): 2 × common-ancestor depth ÷ (depth of a + depth of b). Six-digit siblings get 2×4/(5+5) = 0.8; different sectors get 0.
- **meaning score**: the pair's flat cosine, rescaled so the least similar pair gets 0 and the most similar 1.

Why mix in meaning? With the tree score alone, every cross-sector pair has target 0, and the model forgets that some sectors are related.

**You should see**

```
101 held out, 7329 pairs
 45993   8133  target 0.04
311821    333  target 0.33
333415 333413  target 0.78
```

## Step 4: train

```python
model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
model.max_seq_length = 256  # train on the first 256 tokens: faster, less memory
data = Dataset.from_dict({"sentence1": [texts[a] for a, _ in pairs],
                          "sentence2": [texts[b] for _, b in pairs],
                          "score": target.tolist()})
args = SentenceTransformerTrainingArguments(
    output_dir="course/workbench/trainer", num_train_epochs=1, per_device_train_batch_size=32,
    learning_rate=2e-5, warmup_steps=0.1, bf16=True, seed=42, save_strategy="no",
    logging_steps=50, report_to="none")
SentenceTransformerTrainer(model=model, args=args, train_dataset=data,
                           loss=losses.CoSENTLoss(model)).train()
model.max_seq_length = 8192
```

In plain words: one epoch, 32 pairs per step, **learning rate** (step size) 0.00002, ramp the step size up over the first 10% of steps, compute in 16-bit numbers (`bf16=True`; on a GPU older than about 2020 use `fp16=True`), save nothing along the way, print the loss every 50 steps. `CoSENTLoss` penalizes any pair with a higher target but a lower cosine than another pair: it cares about order, not exact values.

The printed loss stays near 5 and falls only a little. Don't judge by it; the test is next.

## Step 5: test

```python
T = model.encode([texts[c] for c in tree.codes], batch_size=8, normalize_embeddings=True)
np.save("course/workbench/tuned.npy", T)

idx = [tree.index[c] for c in six]
lca = np.array([[tree.lca_depth(a, b) for b in six] for a in six])
held = np.array([c in holdout for c in six])
has_sibling = (lca == 4).any(axis=1)

def sibling_share(V):
    S = V[idx] @ V[idx].T
    np.fill_diagonal(S, -1)
    hit = lca[np.arange(len(six)), S.argmax(axis=1)] == 4
    return f"nearest is sibling: trained {hit[has_sibling & ~held].mean():.3f}   held-out {hit[held].mean():.3f}"

P = np.load("course/workbench/path.npy")
print("path            ", sibling_share(P))
print("path + tune     ", sibling_share(T))
print("path + tune + blend", sibling_share(common.blend_with_ancestors(T, tree, 0.5)))
```

`has_sibling & ~held` means "has siblings and is not held out" (`~` is "not"). `tree.lca_depth` is the project's version of your lesson-3 function.

**You should see**

```
path             nearest is sibling: trained 0.789   held-out 0.733
path + tune      nearest is sibling: trained 0.820   held-out 0.762
path + tune + blend nearest is sibling: trained 0.987   held-out 1.000
```

The held-out codes improve as much as the trained ones: the model learned something general about the tree, not just the pairs it saw. With blending on top, this is the full hierarchical version, in miniature.

## Your turn

Train on the tree score alone (`target = tree_score`) and compare semantic retention with the 25% version. Use lesson 3's retention idea, or just trust the result below.

> [!success]- Solution
> With lesson 3's `score` function (copy it in, with its `lca`, `upper` and `cross` lines), the blended tree-only version scores retention 0.80 against 0.87 with the meaning mixed in: the tree-only model forgets more of how sectors relate. The project saw the same with gemma: 0.52 against 0.77 (GUIDE section 5a).

Next: [[05 Using the vectors in a model]].
