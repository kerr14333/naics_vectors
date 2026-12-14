"""Version 1, flat: embed each NAICS code's own text, ignoring the tree (GUIDE section 3).

Text per code: "{title}. {description} Examples: {index entries}; {Canadian examples}."

Run:    uv run python src/embed_flat.py [--preset NAME|auto] [--data PATH] [--model PATH]
                                        [--definition-weight W]
Output: out/<preset>/flat/   (the files are listed in README.md)
        With --definition-weight W, out/<preset>/flat_dwW/: the definition and the examples
        are embedded separately and averaged, W for the definition (GUIDE section 6).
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
    ap.add_argument("--definition-weight", type=float, default=config.DEFINITION_WEIGHT,
                    help="embed definition and examples separately and average them, this "
                         "share for the definition, e.g. 0.5 (default: config.DEFINITION_WEIGHT)")
    args = ap.parse_args()

    args.preset, preset = common.resolve_preset(args.preset)  # "auto" becomes a real name
    model_name = args.model or preset["model"]
    started = time.time()  # to record how long the run took
    common.seed_everything()

    # 1. One text per code.
    df, tree = common.load_data(args.data)
    dw = args.definition_weight

    # 2. One vector per text (or per definition and per example list, averaged).
    print(f"loading {model_name}")
    model = common.load_model(model_name, preset, common.pick_dtype(preset["dtype"]))
    if dw is None:
        vecs = common.encode(model, common.flat_texts(df), preset)
    else:
        vecs = common.encode_split(model, common.flat_texts(df, "definition"),
                                   common.flat_texts(df, "examples"), preset, dw)

    # 3. Save vectors, similarity table, PCA and a record of the settings.
    name = "flat" if dw is None else f"flat_dw{dw:g}"
    common.save_outputs(vecs, df, common.out_dir(args.preset, name), {
        "version": name,
        "definition_weight": dw,
        "preset": args.preset,
        "model": model_name,
        "data": args.data,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "max_tokens": preset["max_tokens"],
        "run_minutes": round((time.time() - started) / 60, 1),
    })


if __name__ == "__main__":
    main()
