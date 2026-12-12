"""Version 2, hierarchical: three layers on top of the flat version (GUIDE section 4).

1. Path in the text: each code's text starts with its ancestors' titles,
   "Manufacturing > Food Manufacturing > ... > {title}. {description} ...".
2. Fine-tune: train the model on pairs of codes so cosine similarity follows the
   tree (see finetune.py). Skip with --no-finetune.
3. Blend: going down the tree, add a share of each parent's vector to its children's,
   blended = normalize(own + weight * blended parent). Set the weight with --alpha
   (0 turns blending off).

Run:    uv run python src/embed_hier.py [--preset NAME|auto] [--no-finetune] [--alpha W]
                                        [--lr LR] [--semantic-weight S] [--name NAME] [--dry-run]
Output: out/<preset>/<name>/. Unless --name is given, the name says which layers are on:
  hier                all three layers
  hier_path           path text only            (--no-finetune --alpha 0)
  hier_path_blend     path text + blend         (--no-finetune)
  hier_path_tune      path text + fine-tune     (--alpha 0)
and gets a suffix such as _lr1e-05 or _sw0.5 if --lr or --semantic-weight is given,
so experiments don't overwrite the main results.

Run embed_flat.py first: fine-tuning reuses the flat vectors for the meaning part of
its targets (otherwise it encodes the flat texts itself, which takes a few minutes).
"""

from __future__ import annotations

import argparse
import time
import json

import numpy as np

import common
import config
import finetune


def output_name(args, tune: bool, blend: bool) -> str:
    """Folder name for this run under out/<preset>/ (see the module docstring)."""
    if args.name:
        return args.name
    name = "hier" if tune and blend else "hier_path" + ("_tune" if tune else "") + ("_blend" if blend else "")
    if args.lr is not None:
        name += f"_lr{args.lr:g}"
    if args.semantic_weight is not None:
        name += f"_sw{args.semantic_weight:g}"
    return name


def load_flat_vectors(preset_name: str, model_name: str, n_codes: int) -> np.ndarray | None:
    """The flat version's vectors from out/<preset>/flat/, if they were made with the
    same model and cover the same number of codes; otherwise None."""
    folder = config.OUT / preset_name / "flat"
    try:
        made_with = json.loads((folder / "manifest.json").read_text())["model"]
        vecs = np.load(folder / "embeddings.npy")
    except (FileNotFoundError, KeyError):
        return None
    if made_with != model_name or len(vecs) != n_codes:
        return None
    return vecs


def main() -> None:
    ap = argparse.ArgumentParser(description="Hierarchy-aware NAICS embeddings")
    ap.add_argument("--preset", default=config.PRESET, choices=common.preset_choices(),
                    help="model to use (see src/presets.py); default: auto")
    ap.add_argument("--data", default=str(config.DATA), help="path to naics_2022.csv")
    ap.add_argument("--model", help="use this model instead of the preset's (HF id or local folder)")
    ap.add_argument("--no-finetune", action="store_true", help="skip layer 2")
    ap.add_argument("--alpha", type=float, default=config.BLEND_WEIGHT,
                    help="layer 3 blend weight (config.BLEND_WEIGHT); 0 = off")
    ap.add_argument("--lr", type=float, help="use this fine-tune learning rate instead of config.py's")
    ap.add_argument("--semantic-weight", type=float,
                    help="use this semantic weight instead of config.py's (0 = tree only)")
    ap.add_argument("--name", help="output folder name under out/<preset>/")
    ap.add_argument("--dry-run", action="store_true", help="build the training pairs and stop")
    args = ap.parse_args()

    args.preset, preset = common.resolve_preset(args.preset)  # "auto" becomes a real name
    model_name = args.model or preset["model"]
    tune = not args.no_finetune
    blend = args.alpha > 0
    name = output_name(args, tune, blend)

    # Fine-tune settings: a copy of config.FINETUNE with any command-line overrides.
    settings = dict(config.FINETUNE)
    if args.semantic_weight is not None:
        settings["semantic_weight"] = args.semantic_weight
    if args.lr is not None:
        settings["lora_lr" if preset["lora"] else "lr"] = args.lr
    started = time.time()  # to record how long the run took
    common.seed_everything()

    # Layer 1: texts that start with the ancestors' titles.
    df, tree = common.load_data(args.data)
    texts = common.path_texts(df, tree)
    text_of = dict(zip(df["naics_code"], texts))
    print(f"example text: {texts[-1][:160]}...")

    if args.dry_run:
        finetune.finetune(None, tree, text_of, preset, settings, config.MODELS, dry_run=True)
        return

    # Layer 2: fine-tune, or load the model unchanged.
    holdout: set[str] = set()
    if tune:
        # A full fine-tune needs the weights in 32-bit precision (dtype None); with LoRA the
        # model's own weights are frozen, so they can stay in 16-bit to save memory.
        dtype = common.pick_dtype(preset["dtype"]) if preset["lora"] else None
        print(f"loading {model_name} for fine-tuning")
        model = common.load_model(model_name, preset, dtype)
        flat_vecs = None
        if settings["semantic_weight"]:
            flat_vecs = load_flat_vectors(args.preset, model_name, len(tree.codes))
            if flat_vecs is None:
                print("no matching flat vectors in out/; encoding flat texts with the untrained model")
                flat_vecs = common.encode(model, common.flat_texts(df), preset)
        model, holdout = finetune.finetune(model, tree, text_of, preset, settings,
                                           config.MODELS / f"{name}-{args.preset}", flat_vecs)
    else:
        print(f"loading {model_name}")
        model = common.load_model(model_name, preset, common.pick_dtype(preset["dtype"]))

    vecs = common.encode(model, texts, preset)

    # Layer 3: blend each code with its ancestors.
    vecs = common.blend_with_ancestors(vecs, tree, args.alpha)

    folder = common.out_dir(args.preset, name)
    if holdout:
        (folder / "holdout.txt").write_text("\n".join(sorted(holdout)) + "\n")  # read by evaluate.py
    common.save_outputs(vecs, df, folder, {
        "version": name,
        "preset": args.preset,
        "model": model_name,
        "data": args.data,
        "layers": {"path_text": True, "finetune": tune, "blend_weight": args.alpha},
        "finetune": settings if tune else None,
        "max_tokens": preset["max_tokens"],
        "chunk_overlap": config.CHUNK_OVERLAP,
        "run_minutes": round((time.time() - started) / 60, 1),
    })


if __name__ == "__main__":
    main()
