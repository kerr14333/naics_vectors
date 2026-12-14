"""List every set of embeddings in out/: what each is, how it was made, how well it
scores, and where its files are. Written for someone who wasn't there when the runs
were made (a colleague, or you in six months).

Everything comes from the files on disk: each version's manifest.json (written when it
was made) and its vectors (scored here with the same code as evaluate.py), so the
listing stays correct as runs are added or redone.

Run:    uv run python src/catalog.py [--out FOLDER] [--to FILE]
        --out  the results folder to list (default: out/). Use it for results copied
               from another machine, e.g. --out results_from_work/out
        --to   where to write the listing (default: FOLDER/CATALOG.md)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import common
import config
import evaluate
from common import SIX_DIGIT

# Short names for the columns of the summary table, with the metric each one shows.
COLUMNS = [
    ("tree", "tree agreement"),
    ("R 4-digit", "R-precision 4-digit"),
    ("R sector", "R-precision sector"),
    ("meaning kept", "semantic retention"),
]


# ------------------------------------------------------------------ describing a run
def uses_lora(m: dict) -> bool:
    """Was this run fine-tuned with LoRA? Older manifests don't say; their preset does."""
    return m.get("lora", config.PRESETS.get(m.get("preset"), {}).get("lora", False))


def how_made(m: dict) -> str:
    """One sentence on how a version was made, from its manifest."""
    layers = m.get("layers")
    if not layers:  # the flat version
        text = "Flat: each code's own text, embedded as it is. Knows nothing about the tree."
    else:
        parts = ["the ancestors' titles put in front of each text (path text)"]
        if layers.get("finetune"):
            ft = m.get("finetune") or {}
            how = "LoRA" if uses_lora(m) else "all weights"
            parts.append(f"the model fine-tuned to follow the tree ({how}, semantic weight "
                         f"{ft.get('semantic_weight', '?')})")
        if layers.get("blend_weight"):
            parts.append(f"each vector blended with its parent's (weight {layers['blend_weight']:g})")
        text = "Hierarchical: " + "; ".join(parts) + "."
    if m.get("definition_weight") is not None:
        w = m["definition_weight"]
        text += (f" Definition and examples embedded separately, then averaged "
                 f"{w:.0%} definition / {1 - w:.0%} examples.")
    return text


def settings_lines(m: dict) -> list[str]:
    """The settings worth knowing, one bullet each."""
    preset = config.PRESETS.get(m.get("preset"), {})
    lines = [
        f"- **Model:** `{m.get('model')}` (preset `{m.get('preset')}`). {preset.get('about', '')}",
        f"- **Vector length:** {m.get('dim')} numbers per code, for all {m.get('rows', 0):,} NAICS codes, every level.",
        f"- **Text:** title, description (standard opening removed) and examples"
        + (f"; instruction `{preset['prompt']}` in front" if preset.get("prompt") else "")
        + f". Texts over {m.get('max_tokens', 0):,} tokens are chunked and averaged.",
    ]
    ft = m.get("finetune")
    if ft:
        lr = ft["lora_lr"] if uses_lora(m) else ft["lr"]
        lines.append(
            f"- **Fine-tuning:** {ft['epochs']} epoch, learning rate {lr:g}, semantic weight "
            f"{ft['semantic_weight']:g}, {ft['holdout']:.0%} of 6-digit codes held out"
            + f", training texts cut to {m.get('train_max_tokens') or preset.get('train_max_tokens', '?')} tokens"
            + ".")
    lines.append(
        f"- **Made:** {m.get('created', '?').replace('T', ' ')} on {m.get('gpu')}, "
        f"{m.get('run_minutes', '?')} minutes (torch {m.get('torch')}, data hash {m.get('data_sha256_16')}).")
    return lines


def load_all(out: Path) -> list[dict]:
    """Every version folder under out/<preset>/ with vectors and a manifest."""
    found = []
    for preset_dir in sorted(p for p in out.iterdir() if p.is_dir()):
        versions = evaluate.load_versions(preset_dir) if preset_dir.exists() else {}
        for name, (vecs, holdout) in versions.items():
            manifest_file = preset_dir / name / "manifest.json"
            if not manifest_file.exists():
                continue
            found.append({"preset": preset_dir.name, "version": name, "vecs": vecs,
                          "holdout": holdout, "folder": preset_dir / name,
                          "manifest": json.loads(manifest_file.read_text())})
    return found


def score_all(runs: list[dict], tree: common.Tree) -> None:
    """Add evaluate.py's metrics to every run (semantic retention against its own
    preset's flat version)."""
    six = tree.codes_at(SIX_DIGIT)
    lca = evaluate.lca_matrix(six, tree)
    flat = {r["preset"]: r["vecs"] for r in runs if r["version"] == "flat"}
    for r in runs:
        base = flat.get(r["preset"], r["vecs"])
        r["metrics"] = evaluate.metrics(r["vecs"], r["holdout"], base, tree, six, lca)


def relative(path: Path) -> str:
    """The path from the repo folder if it's inside it, else in full; with forward slashes."""
    try:
        return path.resolve().relative_to(config.ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def heldout_gap(metrics: dict) -> float | None:
    """Trained minus held-out R-precision at 4 digits (positive = held-out codes do worse)."""
    a = metrics.get("  trained comparable: R-precision 4-digit")
    b = metrics.get("  held-out: R-precision 4-digit")
    return None if a is None or b is None else a - b


# ------------------------------------------------------------------ the listing
def write_catalog(runs: list[dict], out: Path) -> str:
    lines = [
        "# The NAICS embeddings",
        "",
        f"Listing made {datetime.now():%Y-%m-%d %H:%M} by `src/catalog.py` from `{relative(out)}/`. "
        "Every set covers all 2,125 NAICS 2022 codes (sectors down to 6-digit industries). "
        "GUIDE.md explains the methods; section numbers below refer to it.",
        "",
        "## Summary",
        "",
        "| model | version | vector length | tree | R 4-digit | R sector | meaning kept | made on | minutes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        m, s = r["manifest"], r["metrics"]
        cells = " | ".join(evaluate.fmt(s[k]) for _, k in COLUMNS)
        lines.append(f"| {r['preset']} | {r['version']} | {m.get('dim')} | {cells} | "
                     f"{m.get('gpu', '?').replace('NVIDIA ', '')} | {m.get('run_minutes', '?')} |")
    lines += [
        "",
        "**Columns** (section 5 has the details). All scores use the 1,012 six-digit codes.",
        "",
        "- **tree:** tree agreement. How well similarity follows closeness in the NAICS tree (rank correlation, 1 = perfectly).",
        "- **R 4-digit / R sector:** of each code's nearest neighbours, the share in its own 4-digit group / sector. 1 = all of them.",
        "- **meaning kept:** semantic retention. How closely similarities between industries in different sectors still match the flat version's. 1 for flat by definition; below 0.70 means the tree has drowned out meaning.",
        "",
        "**Main versions and experiments.** `flat` and `hier` are each model's main versions. "
        "`hier_path*` are partial versions (layers switched off), and names with a suffix such as "
        "`_sw0.5`, `_tt2048` or `_dw0.5` are experiments with one setting changed.",
        "",
        "**Which to use.** For a model that pools like industries the way NAICS groups them, use a `hier` version; "
        "for pooling by what the industries do, across sectors, use `flat` (GUIDE section 7). "
        "Don't mix vectors from different models or versions in one statistical model.",
        "",
        "## Each set in detail",
        "",
    ]
    for r in runs:
        m, s = r["manifest"], r["metrics"]
        role = ("**Main version.**" if r["version"] in ("flat", "hier") else
                "**Partial version**, built to show what each layer adds (GUIDE section 4)."
                if r["version"].startswith("hier_path") else
                "**Experiment**, kept next to the main versions for comparison.")
        lines += [f"### {r['preset']} / {r['version']}", "", f"{role} {how_made(m)}", ""]
        lines += settings_lines(m)
        gap = heldout_gap(s)
        score = (f"- **Scores:** tree {evaluate.fmt(s['tree agreement'])}, "
                 f"R 4-digit {evaluate.fmt(s['R-precision 4-digit'])}, "
                 f"R sector {evaluate.fmt(s['R-precision sector'])}, "
                 f"meaning kept {evaluate.fmt(s['semantic retention'])}")
        if gap is not None:
            score += (f"; held-out codes {abs(gap):.3f} {'below' if gap > 0 else 'above'} "
                      f"trained ones at 4 digits")
        lines.append(score + ".")
        lines.append(f"- **As a covariance matrix:** smallest eigenvalue {evaluate.fmt(s['kernel min eigenvalue'])} "
                     f"(zero up to rounding, so valid), about {s['kernel effective rank']:.0f} directions in use.")
        lines.append(f"- **Files:** `{relative(r['folder'])}/`: `embeddings.npy` (vectors), "
                     "`similarity.parquet` (code × code), `pca.parquet` (50 components), "
                     "`meta.csv`, `manifest.json`"
                     + (", `holdout.txt`" if r["holdout"] else "") + ".")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="List every set of embeddings")
    ap.add_argument("--out", default=str(config.OUT), help="results folder to list (default out/)")
    ap.add_argument("--to", help="file to write (default OUT/CATALOG.md)")
    ap.add_argument("--data", default=str(config.DATA), help="path to naics_2022.csv")
    args = ap.parse_args()

    out = Path(args.out)
    df, tree = common.load_data(args.data)
    runs = load_all(out)
    if not runs:
        raise SystemExit(f"no results found under {out}")
    print(f"scoring {len(runs)} sets of embeddings")
    score_all(runs, tree)
    text = write_catalog(runs, out)
    target = Path(args.to) if args.to else out / "CATALOG.md"
    target.write_text(text, encoding="utf-8")
    print(f"written: {target}")


if __name__ == "__main__":
    main()
