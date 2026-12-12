"""Compare every embedding version in out/<preset>/ and write out/<preset>/comparison.md.
GUIDE section 5 explains how to read the report; section 5a shows the results.

Most metrics use only the 6-digit codes, so every version is judged on the same set:

  tree agreement      Spearman correlation, over all pairs of 6-digit codes, between
                      cosine similarity and the depth of the pair's lowest common
                      ancestor. Does similarity rise as codes get closer in the tree?
  R-precision         for a code with R relatives at some level (e.g. R siblings under
                      the same 5-digit parent): the share of its R nearest 6-digit
                      neighbours that are those relatives. 1 = perfect.
  parent / group MRR  where the true 5-digit parent (or 4-digit group) ranks among all
                      5-digit (4-digit) codes, as 1/rank averaged over codes. 1 = always first.
  trained / held-out  the same numbers for the codes kept out of fine-tuning, next to
                      comparable trained codes (6-digit codes with siblings, the pool the
                      held-out codes were drawn from). Only for fine-tuned versions.
                      A big gap would mean the model memorized its training codes.
  semantic retention  Spearman correlation between this version's similarities and the
                      flat version's, on pairs from different sectors: does it still
                      know which industries are related by meaning across the tree?
  kernel health       smallest eigenvalue (>= 0 up to rounding means a valid covariance
                      matrix) and effective rank of the full similarity matrix.

Run: uv run python src/evaluate.py [--preset NAME|auto] [--also OTHER_PRESET ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import common
import config
from common import DEPTH_LABEL, FIVE_DIGIT, GROUP, SECTOR, SIX_DIGIT, SUBSECTOR

# Column order and headings in the report. Versions with other names come after these.
ORDER = ["flat", "hier_path", "hier_path_blend", "hier_path_tune", "hier"]
LABEL = {
    "flat": "flat",
    "hier_path": "hier: path text only",
    "hier_path_blend": "hier: path + blend",
    "hier_path_tune": "hier: path + fine-tune",
    "hier": "hier: full (path + fine-tune + blend)",
}


# ------------------------------------------------------------------ loading
def load_versions(folder: Path) -> dict[str, tuple[np.ndarray, set[str]]]:
    """Every subfolder of out/<preset>/ that holds embeddings.npy, as
    name -> (vectors, held-out codes). The held-out set is empty for versions that
    weren't fine-tuned."""
    found = {}
    for sub in folder.iterdir():
        if (sub / "embeddings.npy").exists():
            holdout_file = sub / "holdout.txt"
            holdout = set(holdout_file.read_text().split()) if holdout_file.exists() else set()
            found[sub.name] = (np.load(sub / "embeddings.npy"), holdout)
    names = [n for n in ORDER if n in found] + sorted(set(found) - set(ORDER))
    return {n: found[n] for n in names}


def lca_matrix(codes: list[str], tree: common.Tree) -> np.ndarray:
    """For every pair of 6-digit codes, the depth of their lowest common ancestor (0-5).

    The depth equals the number of levels at which the two codes agree: same sector,
    same first 3 digits, first 4, first 5, all 6. Each comparison gives a True/False
    matrix (1/0), and adding the five matrices gives the depth. The sector is compared
    by name rather than by first 2 digits because sectors such as 31-33 span several
    2-digit prefixes (311111 and 325110 are both in sector 31-33).
    """
    keys = [np.array([tree.sector(c) for c in codes])]
    keys += [np.array([c[:n] for c in codes]) for n in (3, 4, 5, 6)]
    depth = np.zeros((len(codes), len(codes)), dtype=np.int8)
    for key in keys:
        depth += key[:, None] == key[None, :]  # True where row code and column code agree
    return depth


# ------------------------------------------------------------------ one function per metric
def tree_agreement(S: np.ndarray, lca: np.ndarray) -> float:
    """Spearman correlation between similarity and common-ancestor depth, over all pairs.
    `upper` picks each pair once (the upper triangle, without the diagonal)."""
    upper = np.triu_indices(len(S), 1)
    return spearmanr(S[upper], lca[upper]).statistic


def r_precision(S: np.ndarray, lca: np.ndarray, depth: int) -> np.ndarray:
    """R-precision of every code for relatives that share its ancestor at `depth`.
    Returns one value per code (NaN for codes with no relatives at that level)."""
    related = lca >= depth            # related[i, j]: do codes i and j share that ancestor?
    np.fill_diagonal(related, False)  # a code is not its own relative
    S = S.copy()
    np.fill_diagonal(S, -np.inf)      # and not its own neighbour
    nearest_first = np.argsort(-S, axis=1)  # each row: other codes, most similar first
    R = related.sum(axis=1)           # number of relatives of each code
    result = np.full(len(S), np.nan)
    for i in np.where(R > 0)[0]:
        top_R = nearest_first[i, :R[i]]       # the code's R nearest neighbours
        result[i] = related[i, top_R].mean()  # share of them that are relatives
    return result


def mrr(query_vecs: np.ndarray, query_codes: list[str], cand_vecs: np.ndarray,
        cand_codes: list[str], true_answer) -> float:
    """Mean reciprocal rank. For each query code, rank all candidates by similarity and
    find where true_answer(query code) lands; average 1/rank. Ties count in its favour."""
    sims = query_vecs @ cand_vecs.T
    position = {c: i for i, c in enumerate(cand_codes)}
    ranks = []
    for row, code in enumerate(query_codes):
        true_sim = sims[row, position[true_answer(code)]]
        ranks.append(1 + int((sims[row] > true_sim).sum()))  # 1 + candidates scoring higher
    return float(np.mean(1 / np.array(ranks)))


def semantic_retention(S: np.ndarray, S_flat: np.ndarray, lca: np.ndarray) -> float:
    """Spearman correlation with the flat version's similarities, over pairs of codes
    in different sectors (common-ancestor depth 0)."""
    upper = np.triu_indices(len(S), 1)
    cross_sector = lca[upper] == 0
    return spearmanr(S[upper][cross_sector], S_flat[upper][cross_sector]).statistic


def kernel_health(vecs: np.ndarray) -> tuple[float, float]:
    """Smallest eigenvalue and effective rank of the full similarity matrix.

    Effective rank: treat the eigenvalues, divided by their total, as shares p, and
    compute exp(entropy) = exp(-sum p log p). If k directions shared the variation
    equally it would be exactly k, so read it as "about how many directions are used".
    """
    eigenvalues = np.linalg.eigvalsh((vecs @ vecs.T).astype(np.float64))
    p = np.clip(eigenvalues, 0, None)  # rounding can leave tiny negatives; drop them
    p = p[p > 0] / p.sum()
    return float(eigenvalues.min()), float(np.exp(-(p * np.log(p)).sum()))


# ------------------------------------------------------------------ all metrics for one version
def metrics(vecs: np.ndarray, holdout: set[str], flat_vecs: np.ndarray, tree: common.Tree,
            six: list[str], lca: np.ndarray) -> dict[str, float]:
    """Every metric for one version, as report row name -> value."""
    rows = np.array([tree.index[c] for c in six])
    V = vecs[rows]   # 6-digit vectors only
    S = V @ V.T      # their similarity matrix
    out = {"tree agreement": tree_agreement(S, lca)}

    held_out = np.array([c in holdout for c in six])
    comparable = np.array([tree.has_siblings(c) for c in six]) & ~held_out

    for depth in (FIVE_DIGIT, GROUP, SUBSECTOR, SECTOR):
        label = DEPTH_LABEL[depth]
        prec = r_precision(S, lca, depth)
        out[f"R-precision {label}"] = np.nanmean(prec)
        if holdout:
            out[f"  trained comparable: R-precision {label}"] = np.nanmean(prec[comparable])
            out[f"  held-out: R-precision {label}"] = np.nanmean(prec[held_out])

    fives, fours = tree.codes_at(FIVE_DIGIT), tree.codes_at(GROUP)
    V5 = vecs[[tree.index[c] for c in fives]]
    V4 = vecs[[tree.index[c] for c in fours]]
    parent = lambda c: tree.parent[c]                      # noqa: E731
    grandparent = lambda c: tree.parent[tree.parent[c]]    # noqa: E731
    out["parent MRR (5-digit)"] = mrr(V, six, V5, fives, parent)
    out["group MRR (4-digit)"] = mrr(V, six, V4, fours, grandparent)
    if holdout:
        for label, mask in [("trained comparable", comparable), ("held-out", held_out)]:
            codes = [c for c, keep in zip(six, mask) if keep]
            out[f"  {label}: parent MRR"] = mrr(V[mask], codes, V5, fives, parent)

    F = flat_vecs[rows]
    out["semantic retention"] = semantic_retention(S, F @ F.T, lca)
    out["kernel min eigenvalue"], out["kernel effective rank"] = kernel_health(vecs)
    return out



# ------------------------------------------------------------------ report
def neighbours(vecs: np.ndarray, tree: common.Tree, code: str, k: int = 5) -> list[str]:
    """The k codes (any level) most similar to `code`, as "code title (similarity)"."""
    i = tree.index[code]
    sims = vecs @ vecs[i]
    sims[i] = -np.inf  # skip the code itself
    top = np.argsort(-sims)[:k]
    return [f"{tree.codes[j]} {tree.title[tree.codes[j]]} ({sims[j]:.2f})" for j in top]


def fmt(v: float) -> str:
    """Number for the report: scientific notation for tiny values, a dash for missing."""
    if np.isnan(v):
        return "–"
    return f"{v:.2e}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare embedding versions")
    ap.add_argument("--preset", default=config.PRESET, choices=common.preset_choices(),
                    help="model to use (see src/presets.py); default: auto")
    ap.add_argument("--also", nargs="+", default=[], choices=list(config.PRESETS), metavar="PRESET",
                    help="add these presets' results as extra columns, e.g. --also granite")
    ap.add_argument("--data", default=str(config.DATA), help="path to naics_2022.csv")
    args = ap.parse_args()

    args.preset, _ = common.resolve_preset(args.preset)  # "auto" becomes a real name
    df, tree = common.load_data(args.data)
    six = tree.codes_at(SIX_DIGIT)
    lca = lca_matrix(six, tree)  # computed once, shared by every version

    # Collect every version of every preset asked for. Each preset's semantic retention
    # is measured against its own flat version.
    shown = [args.preset] + [p for p in args.also if p != args.preset]
    vectors, results = {}, {}
    for preset_name in shown:
        versions = load_versions(config.OUT / preset_name)
        if "flat" not in versions:
            raise SystemExit(f"no out/{preset_name}/flat: run src/embed_flat.py --preset {preset_name} first")
        flat_vecs = versions["flat"][0]
        for name, (vecs, holdout) in versions.items():
            label = LABEL.get(name, name)
            if len(shown) > 1:  # several models in one table: say which model each column is
                label = f"{preset_name}: {label}"
            vectors[label] = vecs
            results[label] = metrics(vecs, holdout, flat_vecs, tree, six, lca)

    # Report rows: take them from the version with the most metrics, since fine-tuned
    # versions add held-out rows. Other versions show a dash in those rows.
    row_names = list(max(results.values(), key=len))
    names = list(results)

    title = " vs ".join(shown)
    lines = [f"# Embedding comparison ({title})", "",
             f"Six-digit codes: {len(six)}.", "",
             "| metric | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for r in row_names:
        lines.append(f"| {r} | " + " | ".join(fmt(results[n].get(r, float("nan"))) for n in names) + " |")

    lines += ["", "## Nearest neighbours", ""]
    for code in config.EXAMPLE_CODES:
        if code not in tree.index:
            continue
        lines += [f"### {code} {tree.title[code]}", ""]
        for n in names:
            lines.append(f"- **{n}:** " + "; ".join(neighbours(vectors[n], tree, code)))
        lines.append("")

    # One model: out/<preset>/comparison.md. Several: a separately named file, so the
    # single-model report isn't overwritten.
    folder = config.OUT / args.preset
    out_file = folder / ("comparison.md" if len(shown) == 1 else f"comparison_vs_{'_'.join(shown[1:])}.md")
    text = "\n".join(lines)
    out_file.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwritten: {out_file}")


if __name__ == "__main__":
    main()
