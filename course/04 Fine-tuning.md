# 4. Fine-tuning

**Goal:** train the model a little so its similarities follow the tree (layer 2 of the three in lesson 3; GUIDE section 4), and test it on codes it never saw. **Time:** 30 minutes, including about 2.5 minutes of training on an RTX 4070. Needs a GPU. **File:** `course/workbench/04.py`. **Uses:** `flat.npy` (lesson 2), `path.npy`, R-precision and the `score` idea (lesson 3).

## The idea

**Fine-tuning** continues training an existing model on your own examples. A model is a long chain of arithmetic controlled by millions of adjustable numbers, its **weights**. Here an example is a pair of codes plus a **target**, the similarity the pair should have. Training shows the model 32 pairs at a time (a **batch**), measures how badly its similarities are ordered compared with the targets (the **loss**), works out for every weight which small change would lower the loss (the **gradient**; computing it is the **backward pass**), and moves every weight a small step that way. One pass through all pairs is an **epoch**. GUIDE section 4, "Layer 2: fine-tuning", has the full story.

The recipe has five steps: hold out some codes, make pairs, set targets, train, test. The project's `src/finetune.py` follows the same steps with more pair types.

## Steps 1 to 3: hold-out, pairs, targets

```python
import os
import random
import sys

import numpy as np
from datasets import Dataset
from scipy.stats import spearmanr
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)

sys.path.insert(0, "src")
import common
import evaluate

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

`dict(zip(keys, values))` builds a dictionary from two lists, so `texts["311111"]` is that code's path text. `set(...)` makes a collection for fast "is it in there?" tests (`c in holdout`). `f"{a:>6}"` right-aligns `a` in 6 characters, and `{y:.2f}` prints 2 decimals.

Why must a held-out code have siblings? A six-digit code with no siblings is its parent's only child and, as you saw in lesson 2, has the same text as its parent. The parent is in training, so the model would in effect have seen the "held-out" code.

The two scores:

- **tree score** (Wu–Palmer): 2 × common-ancestor depth ÷ (depth of a + depth of b). Six-digit siblings get 2×4/(5+5) = 0.8; different sectors get 0.
- **meaning score**: the pair's flat cosine, rescaled so the least similar pair gets 0 and the most similar 1.

Why mix in meaning, and why 75/25? With the tree score alone, every cross-sector pair has target 0, and the model forgets that some sectors are related (food manufacturing and food retail, say). Weighting the tree three times as much as meaning keeps the tree in charge (siblings still score far above strangers) while giving cross-sector pairs targets in order of meaning. The project tested 0, 0.25 and 0.5 for the meaning share with `gemma`, and 0.25 kept most of the meaning for a small cost in tree fit (GUIDE section 6, "Choosing the semantic weight"). You'll test the tree-only version yourself at the end.

**You should see**

```
101 held out, 7329 pairs
 45993   8133  target 0.04
311821    333  target 0.33
333415 333413  target 0.78
```

## Step 4: train

Training takes about 2.5 minutes, so the code wraps it in a function, `fine_tune`, that returns the new vectors, and, as in lessons 2 and 3, saves them so later runs load the file instead of retraining.

```python
import time
import torch

def fine_tune(target):
    model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
    model.max_seq_length = 256  # train on the first 256 tokens: faster, less memory
    data = Dataset.from_dict({"sentence1": [texts[a] for a, _ in pairs],
                              "sentence2": [texts[b] for _, b in pairs],
                              "score": target.tolist()})
    args = SentenceTransformerTrainingArguments(
        output_dir="course/workbench/trainer", num_train_epochs=1, per_device_train_batch_size=32,
        learning_rate=2e-5, warmup_steps=0.1, bf16=True, gradient_checkpointing=True, seed=42,
        save_strategy="no", logging_steps=50, report_to="none")
    torch.cuda.reset_peak_memory_stats()   # start counting GPU memory from here
    start = time.time()
    SentenceTransformerTrainer(model=model, args=args, train_dataset=data,
                               loss=losses.CoSENTLoss(model)).train()
    print(f"training took {time.time() - start:.0f} s, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    model.max_seq_length = 8192   # the finished model reads whole texts again
    return model.encode([texts[c] for c in tree.codes], batch_size=8, normalize_embeddings=True)

if os.path.exists("course/workbench/tuned.npy"):
    T = np.load("course/workbench/tuned.npy")
else:
    T = fine_tune(target)
    np.save("course/workbench/tuned.npy", T)
```

In plain words: one epoch, 32 pairs per step, **learning rate** (step size) 0.00002, compute in 16-bit numbers (`bf16=True`; on a GPU older than about 2020 use `fp16=True`), save nothing along the way, print the loss every 50 steps. `warmup_steps=0.1` ramps the step size up from 0 over the first 10% of steps: a value below 1 means a share of all steps, a whole number would mean a count. `CoSENTLoss` penalizes any pair with a higher target but a lower cosine than another pair: it cares about order, not exact values. To retrain, delete `tuned.npy`.

**You should see** about

```
training took 154 s, peak GPU memory 2.4 GB
```

on an RTX 4070 (the seconds vary with what else is using the card), after four lines of the form `{'loss': '5.042', ...}` and a summary line; you can ignore the transformers library's warnings. The loss starts near 5 and falls only a little, unevenly (5.04, 4.98, 4.98, 4.94). Its size comes from CoSENT's formula (GUIDE section 4): it adds a term for each of the up to 496 comparisons between two pairs in a batch, and if all cosines were equal every term would be 1, giving log(1 + 496) ≈ 6.2. So only its fall means anything, and each value comes from one batch of 32 pairs, so it is noisy. Don't judge the model by it; the test is next.

**Why so little memory, and why the texts are cut.** Training needs the working numbers of every layer, for every token of every text in the batch, kept until the backward pass has used them. So memory grows with pairs × tokens, and that's why `max_seq_length` is cut to 256 here (512 in the project) while the final vectors use the whole text. `gradient_checkpointing=True` keeps only some of those working numbers and recomputes the rest when the backward pass needs them: a little more time for far less memory. The project always has it on. GUIDE section 8, "GPU memory and training length", has the measurements.

> [!example]- Try it: turn gradient checkpointing off
> Delete `tuned.npy`, set `gradient_checkpointing=False` and run again. On an RTX 4070 the last line reads `training took 146 s, peak GPU memory 11.2 GB`, nearly all of the card's 12 GB, for a model whose weights take well under 1 GB; the test results in step 5 are exactly the same. Turn it back on afterwards.

## Step 5: test

```python
idx = [tree.index[c] for c in six]
lca = evaluate.lca_matrix(six, tree)   # the same matrix as in lesson 3, computed faster
held = np.array([c in holdout for c in six])
has_sibling = (lca == 4).any(axis=1)

def sibling_share(V):
    S = V[idx] @ V[idx].T
    np.fill_diagonal(S, -1)
    hit = lca[np.arange(len(six)), S.argmax(axis=1)] == 4
    return f"nearest is sibling: trained {hit[has_sibling & ~held].mean():.3f}   held-out {hit[held].mean():.3f}"

P = np.load("course/workbench/path.npy")
TB = common.blend_with_ancestors(T, tree, 0.5)
print("path            ", sibling_share(P))
print("path + tune     ", sibling_share(T))
print("path + tune + blend", sibling_share(TB))
S = TB[idx] @ TB[idx].T
print("R-precision, path + tune + blend: 4-digit", round(float(np.nanmean(evaluate.r_precision(S, lca, 3))), 3),
      "  sector", round(float(np.nanmean(evaluate.r_precision(S, lca, 1))), 3))
```

`has_sibling & ~held` means "has siblings and is not held out" (`&` is "and", `~` is "not"). `common.blend_with_ancestors` is the project's version of your lesson-3 `blend`, and `evaluate.r_precision` of your `r_precision` (it returns one value per code; `np.nanmean` averages them, skipping codes without relatives).

**You should see**

```
path             nearest is sibling: trained 0.789   held-out 0.733
path + tune      nearest is sibling: trained 0.820   held-out 0.762
path + tune + blend nearest is sibling: trained 0.987   held-out 1.000
R-precision, path + tune + blend: 4-digit 0.857   sector 0.779
```

**Reading the held-out column honestly.** The held-out codes gain about as much from training as the trained ones (0.733 to 0.762, against 0.789 to 0.820). That's what you'd hope to see if the model learned something general about the tree rather than the pairs it saw. But be careful with the levels:

- Each held-out share is over only 101 codes, so its standard error is about √(0.75 × 0.25 / 101) ≈ 0.04. A single run can't separate gains of this size from chance; the project's own check uses more metrics (GUIDE section 5, "Held-out and trained comparable").
- The held-out codes already scored lower before any training (0.733 against 0.789 with path text alone), so compare gains, not levels.
- The 1.000 after blending isn't a clean out-of-sample result. Blending adds each code's parent vector, and the parent was in training: the trained model knows where the family sits even though it never saw this child.

With blending, this is the full hierarchical version, in miniature. On R-precision at 4 digits it scores 0.857, up from 0.848 for path + blend in lesson 3 and still below the project's 0.927; at sector level it gains nothing (0.779 both). The project's fine-tuning uses more pair types (two siblings, a cousin, a same-sector code) and longer texts, and those help most toward the top of the tree.

## Your turn

Train on the tree score alone (`target = tree_score`, no meaning) and compare semantic retention, blended, with the 75/25 version. Use lesson 3's retention: the Spearman correlation with the flat similarities over pairs in different sectors. The second training run takes another 2.5 minutes.

> [!success]- Solution
> ```python
> upper = np.triu_indices(len(six), 1)
> cross = lca[upper] == 0
> S_flat = F[idx] @ F[idx].T
>
> def retention(V):
>     S = V[idx] @ V[idx].T
>     return spearmanr(S[upper][cross], S_flat[upper][cross]).statistic
>
> if os.path.exists("course/workbench/tuned_tree.npy"):
>     T_tree = np.load("course/workbench/tuned_tree.npy")
> else:
>     T_tree = fine_tune(tree_score)
>     np.save("course/workbench/tuned_tree.npy", T_tree)
>
> for name, V in {"75% tree + 25% meaning": T, "tree only": T_tree}.items():
>     B = common.blend_with_ancestors(V, tree, 0.5)
>     S = B[idx] @ B[idx].T
>     print(f"{name:22s} + blend: retention {retention(B):.3f}   4-digit R-precision {np.nanmean(evaluate.r_precision(S, lca, 3)):.3f}")
> ```
> ```
> 75% tree + 25% meaning + blend: retention 0.869   4-digit R-precision 0.857
> tree only              + blend: retention 0.795   4-digit R-precision 0.917
> ```
> (plus the second run's training lines). Training on the tree alone fits the tree better (0.917 against 0.857) but keeps less of the meaning (0.795 against 0.869): the tree-only model forgets more of how sectors relate. The project saw the same with `gemma`: 0.52 against 0.77 (GUIDE section 6).
>
> Note that the 75/25 version keeps more meaning (0.869) than lesson 3's untrained path + blend (0.850). Fine-tuning moved the vectors toward the tree, yet retention went up: the 25% meaning part of the target is the flat cosine itself, so training pushes the cross-sector order back toward the flat order, which is exactly what retention measures.

Next: [[05 Using the vectors in a model]].
