"""Version 1, flat: embed each NAICS code's own text, ignoring the tree (GUIDE section 3).

Text per code: "{title}. {description} Examples: {index entries}; {Canadian examples}."

Run:    uv run python src/embed_flat.py [--preset NAME|auto] [--data PATH] [--model PATH]
Output: out/<preset>/flat/   (the files are listed in README.md)
"""

from __future__ import annotations

import argparse
import time

import common
import config


def main() -> None:
    ap = argparse.ArgumentParser(description="Flat NAICS embeddings")
    ap.add_argument("--preset", default=config.PRESET, choices=common.preset_choices(),
                    help="model to use (see src/presets.py); default: auto")
    ap.add_argument("--data", default=str(config.DATA), help="path to naics_2022.csv")
    ap.add_argument("--model", help="use this model instead of the preset's (HF id or local folder)")
    args = ap.parse_args()

    args.preset, preset = common.resolve_preset(args.preset)  # "auto" becomes a real name
    model_name = args.model or preset["model"]
    started = time.time()  # to record how long the run took
    common.seed_everything()

    # 1. One text per code.
    df, tree = common.load_data(args.data)
    texts = common.flat_texts(df)

    # 2. One vector per text.
    print(f"loading {model_name}")
    model = common.load_model(model_name, preset, common.pick_dtype(preset["dtype"]))
    vecs = common.encode(model, texts, preset)

    # 3. Save vectors, similarity table, PCA and a record of the settings.
    common.save_outputs(vecs, df, common.out_dir(args.preset, "flat"), {
        "version": "flat",
        "preset": args.preset,
        "model": model_name,
        "data": args.data,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "max_tokens": preset["max_tokens"],
        "run_minutes": round((time.time() - started) / 60, 1),
    })


if __name__ == "__main__":
    main()
