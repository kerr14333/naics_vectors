"""Compare results made on two machines, e.g. the Blackwell at work and the RTX 4070 at home.

Two steps:

  1. On the machine that made the results (e.g. at work):
         uv run python src/compare_machines.py pack
     writes results_<GPU>_<date>.tar.gz in the repo folder: every version's vectors,
     manifest and held-out list, plus the listing from catalog.py. Copy that one file
     to the other machine (scp, a USB stick, a shared drive). run_all.sh does this step
     for you at the end of a run.

  2. On the other machine (e.g. at home), in the repo folder:
         uv run python src/compare_machines.py report results_<GPU>_<date>.tar.gz
     unpacks it into received/<name>/ and writes received/<name>/vs_this_machine.md:

       - every set of embeddings from both machines, scored the same way;
       - runs made on both machines with the same model and settings, and how far apart
         they came out (GPUs differ slightly in their arithmetic; GUIDE section 8);
       - each run from the other machine against a baseline from this one (default
         gemma/hier), judged by the rule in GUIDE section 5.

Run:    uv run python src/compare_machines.py pack [--out FOLDER]
        uv run python src/compare_machines.py report ARCHIVE_OR_FOLDER [--baseline PRESET/VERSION]
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import catalog
import common
import config
import evaluate
import explain
from common import SIX_DIGIT

KEEP = ("embeddings.npy", "manifest.json", "holdout.txt", "meta.csv")  # files packed per version
HEADLINE = explain.HEADLINE  # R-precision 4-digit, R-precision sector, semantic retention


# ------------------------------------------------------------------ step 1: pack
def pack(out: Path) -> Path:
    """One archive of every version under `out`, named after this machine's GPU."""
    catalog_file = out / "CATALOG.md"
    df, tree = common.load_data()
    runs = catalog.load_all(out)
    if not runs:
        raise SystemExit(f"nothing to pack: no results under {out}")
    catalog.score_all(runs, tree)
    catalog_file.write_text(catalog.write_catalog(runs, out), encoding="utf-8")

    gpu = re.sub(r"[^A-Za-z0-9]+", "-", common.gpu_name().replace("NVIDIA", "")).strip("-")
    target = config.ROOT / f"results_{gpu}_{datetime.now():%Y%m%d-%H%M}.tar.gz"
    with tarfile.open(target, "w:gz") as tar:
        tar.add(catalog_file, arcname="out/CATALOG.md")
        for r in runs:
            for name in KEEP:
                f = r["folder"] / name
                if f.exists():
                    tar.add(f, arcname=f"out/{r['preset']}/{r['version']}/{name}")
    size = target.stat().st_size / 1e6
    print(f"packed {len(runs)} sets of embeddings into {target} ({size:.0f} MB)")
    return target


# ------------------------------------------------------------------ step 2: report
def unpack(source: Path) -> Path:
    """The `out` folder of a received archive (unpacked into received/), or of a folder."""
    if source.is_dir():
        return source / "out" if (source / "out").is_dir() else source
    name = source.name.removesuffix(".tar.gz").removesuffix(".tgz")
    target = config.ROOT / "received" / name
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source) as tar:
        tar.extractall(target, filter="data")  # "data": refuse paths that leave the folder
    return target / "out"


def machine(run: dict) -> str:
    return run["manifest"].get("gpu", "?").replace("NVIDIA ", "")


def same_run(a: dict, b: dict) -> bool:
    """Same model, version and settings (everything that changes the vectors)."""
    keys = ("model", "layers", "finetune", "definition_weight", "max_tokens", "chunk_overlap")
    return (a["preset"], a["version"]) == (b["preset"], b["version"]) and all(
        a["manifest"].get(k) == b["manifest"].get(k) for k in keys if k != "definition_weight"
    ) and a["manifest"].get("definition_weight") == b["manifest"].get("definition_weight")


def verdict(cand: dict, base: dict) -> tuple[str, list[str]]:
    """The GUIDE section 5 decision rule, applied to two scored runs. Returns (verdict, reasons)."""
    mc, mb = cand["metrics"], base["metrics"]
    reasons, ok = [], True
    if mc["semantic retention"] < explain.MIN_RETENTION:
        ok = False
        reasons.append(f"meaning kept {mc['semantic retention']:.2f} is below {explain.MIN_RETENTION}")
    gains = {k: mc[k] - mb[k] for k in HEADLINE}
    if max(gains.values()) < explain.MIN_GAIN:
        ok = False
        reasons.append(f"no headline gain of {explain.MIN_GAIN} or more")
    for k, d in gains.items():
        if d < -explain.MAX_LOSS:
            ok = False
            reasons.append(f"{k} drops by {-d:.3f}")
    gap = catalog.heldout_gap(mc)
    if gap is not None and gap > explain.MAX_HELDOUT_GAP:
        ok = False
        reasons.append(f"held-out codes {gap:.3f} below trained ones")
    if mc["kernel min eigenvalue"] < -5e-5:
        ok = False
        reasons.append("similarity matrix not a valid covariance (min eigenvalue below -0.00005)")
    return ("better" if ok else "keep the baseline"), reasons


def report(source: Path, baseline: str) -> Path:
    other_out = unpack(source)
    df, tree = common.load_data()
    here, there = catalog.load_all(config.OUT), catalog.load_all(other_out)
    if not there:
        raise SystemExit(f"no results found in {other_out}")
    print(f"scoring {len(here)} sets from this machine and {len(there)} from the other")
    catalog.score_all(here, tree)
    catalog.score_all(there, tree)
    this_gpu = common.gpu_name().replace("NVIDIA ", "")
    other_gpu = machine(there[0])

    six = tree.codes_at(SIX_DIGIT)
    rows = np.array([tree.index[c] for c in six])
    upper = np.triu_indices(len(six), 1)

    lines = [
        f"# Results from {other_gpu} compared with {this_gpu}",
        "",
        f"Made {datetime.now():%Y-%m-%d %H:%M} by `src/compare_machines.py` from `{source.name}`. "
        "Scores are computed here, the same way for both machines (GUIDE section 5).",
        "",
        "## Every set of embeddings",
        "",
        "| made on | model | version | tree | R 4-digit | R sector | meaning kept | held-out gap | minutes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for side, r in [("received", r) for r in there] + [("here", r) for r in here]:
        s = r["metrics"]
        gap = catalog.heldout_gap(s)
        lines.append(
            f"| {side}: {machine(r)} | {r['preset']} | {r['version']} | "
            + " | ".join(evaluate.fmt(s[k]) for _, k in catalog.COLUMNS)
            + f" | {'–' if gap is None else f'{gap:+.3f}'} | {r['manifest'].get('run_minutes', '?')} |")
    lines += ["", "Held-out gap: trained minus held-out R-precision at 4 digits; above 0.05 means the "
              "fine-tune memorized its training codes.", ""]

    # Runs made on both machines with the same settings.
    pairs = [(a, b) for a in there for b in here if same_run(a, b)]
    lines += ["## The same run on both machines", ""]
    if not pairs:
        lines += ["No run was made with the same model and settings on both machines.", ""]
    else:
        lines += [
            "Two GPUs never do the arithmetic in exactly the same order, so even the same run "
            "comes out slightly different. Flat versions should agree almost perfectly; "
            "fine-tuned versions drift more, because small differences grow over the training "
            "steps. Score differences under 0.02 are within that noise.",
            "",
            "| model | version | similarity agreement | largest similarity difference | "
            "Δ R 4-digit | Δ R sector | Δ meaning kept |",
            "|---|---|---|---|---|---|---|",
        ]
        for a, b in pairs:
            Sa = a["vecs"][rows] @ a["vecs"][rows].T
            Sb = b["vecs"][rows] @ b["vecs"][rows].T
            agree = spearmanr(Sa[upper], Sb[upper]).statistic
            biggest = float(np.abs(Sa - Sb).max())
            d = [a["metrics"][k] - b["metrics"][k] for k in HEADLINE]
            lines.append(f"| {a['preset']} | {a['version']} | {agree:.4f} | {biggest:.3f} | "
                         + " | ".join(f"{x:+.3f}" for x in d) + " |")
        lines += ["", f"Δ = {other_gpu} minus {this_gpu}. Similarity agreement is the rank "
                  "correlation of all 6-digit pair similarities (1 = same order).", ""]

    # Each run from the other machine against the baseline from this one.
    bp, bv = baseline.split("/")
    base = next((r for r in here if (r["preset"], r["version"]) == (bp, bv)), None)
    lines += [f"## Against {baseline} from this machine", ""]
    if base is None:
        lines += [f"This machine has no {baseline}; choose another with --baseline.", ""]
    else:
        lines += [
            "The rule from GUIDE section 5: switch only if meaning kept is at least "
            f"{explain.MIN_RETENTION}, one headline score gains at least {explain.MIN_GAIN} and none "
            f"drops by more than {explain.MAX_LOSS}, held-out codes are within "
            f"{explain.MAX_HELDOUT_GAP} of trained ones, and the matrix is a valid covariance. "
            "Then check the neighbour lists yourself (`src/explain.py` on the machine that has both).",
            "",
            "| model | version | Δ R 4-digit | Δ R sector | Δ meaning kept | verdict |",
            "|---|---|---|---|---|---|",
        ]
        for r in there:
            if r["version"] == "flat" and bv != "flat":
                continue  # a flat version is never a replacement for a hierarchical one
            v, why = verdict(r, base)
            d = [r["metrics"][k] - base["metrics"][k] for k in HEADLINE]
            lines.append(f"| {r['preset']} | {r['version']} | " + " | ".join(f"{x:+.3f}" for x in d)
                         + f" | {v}{': ' + '; '.join(why) if why else ''} |")
        lines.append("")

    lines += [f"The other machine's own listing, with how each set was made: `{(other_out / 'CATALOG.md').relative_to(config.ROOT).as_posix()}`.", ""]
    target = other_out.parent / "vs_this_machine.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {target}")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare results made on two machines")
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("pack", help="pack this machine's results into one file to copy")
    p.add_argument("--out", default=str(config.OUT), help="results folder (default out/)")
    r = sub.add_parser("report", help="compare a packed file from another machine with this one's results")
    r.add_argument("source", help="the results_*.tar.gz file (or an unpacked folder)")
    r.add_argument("--baseline", default="gemma/hier", help="PRESET/VERSION from this machine to judge against")
    args = ap.parse_args()
    if args.step == "pack":
        pack(Path(args.out))
    else:
        report(Path(args.source), args.baseline)


if __name__ == "__main__":
    main()
