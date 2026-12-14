# Lesson 4: see course/04 Fine-tuning.md
# Run from the repo folder: uv run python course/solutions/04.py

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

# ---- Your turn
upper = np.triu_indices(len(six), 1)
cross = lca[upper] == 0
S_flat = F[idx] @ F[idx].T

def retention(V):
    S = V[idx] @ V[idx].T
    return spearmanr(S[upper][cross], S_flat[upper][cross]).statistic

if os.path.exists("course/workbench/tuned_tree.npy"):
    T_tree = np.load("course/workbench/tuned_tree.npy")
else:
    T_tree = fine_tune(tree_score)
    np.save("course/workbench/tuned_tree.npy", T_tree)

for name, V in {"75% tree + 25% meaning": T, "tree only": T_tree}.items():
    B = common.blend_with_ancestors(V, tree, 0.5)
    S = B[idx] @ B[idx].T
    print(f"{name:22s} + blend: retention {retention(B):.3f}   4-digit R-precision {np.nanmean(evaluate.r_precision(S, lca, 3)):.3f}")
