"""Layer 2 of the hierarchical version: fine-tune the model so that cosine similarity
follows the NAICS tree (GUIDE section 4 explains each step).

The steps, in the order finetune() runs them:

1. choose_holdout: set aside 10% of the 6-digit codes. They appear in no training
   pair, so evaluate.py can check that the model learned the tree in general rather
   than memorizing the codes it was trained on.
2. build_pairs: for every other code, pick related and unrelated codes to pair it with
   (its parent, siblings, a cousin, a code from the same sector, random codes).
3. target_scores: give each pair a target, the similarity we want the model to learn:
       target = (1 - s) * tree similarity + s * meaning similarity
   Tree similarity is Wu-Palmer (0.8 for two 6-digit siblings, 0 for different
   sectors). Meaning similarity is the flat version's cosine similarity, rescaled to
   0..1. s is FINETUNE["semantic_weight"]. Without the meaning part every pair from
   different sectors would have target 0, and the model would forget that, say, food
   manufacturing and food retail are related.
4. Train with CoSENTLoss, which penalizes the model whenever a pair with a higher target
   gets a lower cosine similarity than a pair with a lower target. Only the order of
   the targets matters, not their exact values.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np

import common
import config
from common import SIX_DIGIT, SECTOR


def choose_holdout(tree: common.Tree, settings: dict) -> set[str]:
    """Pick the 6-digit codes to keep out of training.

    The number held out is a share of all 6-digit codes, but they are drawn only from
    codes that have siblings (see Tree.has_siblings): a code without siblings has the
    same text as its parent, so the model would effectively see it in training anyway.
    """
    rng = random.Random(config.SEED)
    six = tree.codes_at(SIX_DIGIT)
    eligible = sorted(c for c in six if tree.has_siblings(c))
    n = min(round(settings["holdout"] * len(six)), len(eligible))
    return set(rng.sample(eligible, n))


def build_pairs(tree: common.Tree, holdout: set[str], settings: dict) -> list[tuple[str, str]]:
    """Return (code_a, code_b) pairs for training. No pair contains a held-out code, and
    no pair appears twice (in either order)."""
    rng = random.Random(config.SEED)
    want = settings["pairs"]  # how many pairs of each kind per code (see config.py)
    train = [c for c in tree.codes if c not in holdout]
    train_set = set(train)
    by_sector: dict[str, list[str]] = {}
    for c in train:
        by_sector.setdefault(tree.sector(c), []).append(c)

    def pick(pool: list[str], k: int) -> list[str]:
        """Up to k random codes from pool, skipping held-out codes."""
        pool = [x for x in pool if x in train_set]
        return rng.sample(pool, min(k, len(pool)))

    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[str, str]] = []

    def add(a: str, b: str) -> None:
        key = tuple(sorted((a, b)))  # (a, b) and (b, a) count as the same pair
        if a != b and key not in seen:
            seen.add(key)
            pairs.append((a, b))

    for code in train:
        parent = tree.parent[code]  # "" for sectors
        if parent and want["parent"]:
            add(code, parent)
        if parent:
            siblings = [s for s in tree.children[parent] if s != code]
            for s in pick(siblings, want["sibling"]):
                add(code, s)
            grandparent = tree.parent[parent]
            if grandparent:
                # Cousins: children of the parent's siblings.
                cousins = []
                for aunt in tree.children[grandparent]:
                    if aunt != parent:
                        cousins.extend(tree.children.get(aunt, []))
                for s in pick(cousins, want["cousin"]):
                    add(code, s)
        # Same sector, different subsector: the lowest common ancestor is the sector.
        same_sector = [k for k in by_sector[tree.sector(code)] if tree.lca_depth(code, k) == SECTOR]
        for s in pick(same_sector, want["same_sector"]):
            add(code, s)
        for s in pick(train, want["random"]):
            add(code, s)
    rng.shuffle(pairs)
    return pairs


def target_scores(pairs: list[tuple[str, str]], tree: common.Tree, settings: dict,
                  flat_vecs: np.ndarray | None = None) -> list[float]:
    """The similarity each pair should have after training (step 3 in the module docstring).

    flat_vecs: the flat version's vectors, rows in tree.codes order. If None, or if the
    semantic weight is 0, the target is the tree similarity alone.
    """
    tree_sim = [tree.wu_palmer(a, b) for a, b in pairs]
    s = settings["semantic_weight"]
    if not s or flat_vecs is None:
        return tree_sim
    cos = [float(flat_vecs[tree.index[a]] @ flat_vecs[tree.index[b]]) for a, b in pairs]
    lo, hi = min(cos), max(cos)
    span = (hi - lo) or 1.0  # guard against dividing by zero if every pair scores the same
    meaning = [(c - lo) / span for c in cos]  # rescaled: least similar pair 0, most similar 1
    return [(1 - s) * t + s * m for t, m in zip(tree_sim, meaning)]


def finetune(model, tree: common.Tree, texts: dict[str, str], preset: dict, settings: dict,
             save_to: Path, flat_vecs: np.ndarray | None = None, dry_run: bool = False):
    """Fine-tune `model` in place and save it to `save_to`.

    texts:     code -> the text to train on (path texts, from common.path_texts)
    settings:  the FINETUNE block from config.py, possibly changed on the command line
    flat_vecs: flat vectors for the meaning part of the target (see target_scores)
    dry_run:   build and summarize the pairs, then stop without training

    Returns (model, set of held-out codes).
    """
    # Steps 1-3: held-out codes, pairs and targets.
    holdout = choose_holdout(tree, settings)
    code_pairs = build_pairs(tree, holdout, settings)
    scores = target_scores(code_pairs, tree, settings, flat_vecs)
    print(f"fine-tune: {len(code_pairs)} pairs, {len(holdout)} held-out 6-digit codes; "
          f"target score mean {sum(scores) / len(scores):.2f}, "
          f"share zero {sum(s == 0 for s in scores) / len(scores):.0%}")
    if dry_run:
        for (a, b), score in list(zip(code_pairs, scores))[:3]:
            print(f"  {score:.2f}  {texts[a][:70]!r}  <->  {texts[b][:70]!r}")
        return model, holdout

    # Imported here so a dry run doesn't have to load the training libraries.
    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)

    if preset["lora"]:
        # LoRA: freeze the model's own weights and train small add-on tables instead.
        # FEATURE_EXTRACTION tells peft the model makes vectors rather than generating text.
        from peft import LoraConfig, TaskType
        model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=settings["lora_r"],
                                     lora_alpha=settings["lora_alpha"], lora_dropout=0.05))
    learning_rate = settings["lora_lr"] if preset["lora"] else settings["lr"]

    # Freeze parts of the model we don't train (e.g. the image and audio parts of a
    # multimodal model). Frozen weights get no gradients and no optimizer state.
    frozen = preset.get("freeze", [])
    if frozen:
        for name, param in model.named_parameters():
            if any(f".{part}." in f".{name}." for part in frozen):
                param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Froze {', '.join(frozen)}; training {trainable / 1e6:.0f}M parameters")

    # "text": turn the memory-saving setting on for the text part only, for models
    # whose other parts (e.g. audio) refuse it.
    if preset["grad_checkpointing"] == "text":
        model[0].get_submodule("model.language_model").gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    # Train on shorter texts to save memory; restore the full window afterwards.
    full_window = model.max_seq_length
    model.max_seq_length = preset["train_max_tokens"]

    # The training table: two texts and the target similarity for each pair.
    dataset = Dataset.from_dict({
        "sentence1": [texts[a] for a, _ in code_pairs],
        "sentence2": [texts[b] for _, b in code_pairs],
        "score": scores,
    })

    # Mixed precision: the arithmetic runs in 16-bit where that's safe, while the weights
    # keep whatever format they were loaded in. bf16 if the GPU has it, else fp16.
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    scratch = save_to.parent / (save_to.name + "-trainer")  # trainer's working folder, deleted after
    args = SentenceTransformerTrainingArguments(
        output_dir=str(scratch),
        num_train_epochs=settings["epochs"],
        per_device_train_batch_size=preset["train_batch"],
        learning_rate=learning_rate,
        warmup_steps=settings["warmup_ratio"],  # a number below 1 means a share of all steps
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        seed=config.SEED,
        data_seed=config.SEED,
        gradient_checkpointing=preset["grad_checkpointing"] is True,
        # Put the preset's instruction in front of every training text, as encode() does.
        prompts=model.prompts[preset["prompt"]] if preset.get("prompt") else None,
        save_strategy="no",   # no intermediate checkpoints; we save once at the end
        logging_steps=50,     # print the loss every 50 steps
        report_to="none",     # don't send logs to an online tracking service
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=dataset,
                                         loss=losses.CoSENTLoss(model))
    trainer.train()
    shutil.rmtree(scratch, ignore_errors=True)

    model.max_seq_length = full_window
    if preset.get("save_finetuned", True):  # see config.py
        save_to.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_to))
        # Keep the held-out list with the model too, in case the model is reused elsewhere.
        (save_to / "holdout.txt").write_text("\n".join(sorted(holdout)) + "\n")
        print(f"fine-tuned model saved to {save_to}")
    return model, holdout
