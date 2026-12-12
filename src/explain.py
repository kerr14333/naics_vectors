"""Explain, in plain language, whether one model's vectors are better than another's.

evaluate.py gives the numbers side by side; this script reads them for you. It compares a
CANDIDATE preset (usually a large model run on the Blackwell) with a BASELINE preset
(usually gemma) and writes a report that says:

  1. the verdict, by the rule in GUIDE.md section 8, step 6;
  2. what each headline number means for the two models, in words;
  3. which NAICS sectors got better or worse;
  4. which codes the candidate places better or worse, with their nearest neighbours,
     so you can see the change for yourself;
  5. which pairs of industries from different sectors the two models judge differently
     (this is where a model that "understands" industries better should show it);
  6. the shape of the vectors (GUIDE section 5b) and what each run cost.

Both presets must have been built first (embed_flat.py and embed_hier.py for each).

Run:    uv run python src/explain.py CANDIDATE BASELINE [--version hier]
        e.g. uv run python src/explain.py harrier27b gemma
Output: out/<CANDIDATE>/explain_vs_<BASELINE>.md   (also printed)
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

import common
import config
import evaluate
from common import DEPTH_LABEL, GROUP, SECTOR, SIX_DIGIT

# The decision rule from GUIDE.md section 8, step 6.
MIN_RETENTION = 0.70  # semantic retention below this means meaning was lost: never switch
MIN_GAIN = 0.02       # a gain smaller than this is within run-to-run noise
MAX_LOSS = 0.01       # a drop bigger than this on a headline metric counts as losing
MAX_HELDOUT_GAP = 0.05  # held-out codes may score at most this much below trained ones
HEADLINE = ["R-precision 4-digit", "R-precision sector", "semantic retention"]


# ------------------------------------------------------------------ loading
def load_preset(name: str, version: str) -> dict:
    """Vectors, held-out codes and manifests for one preset's flat and chosen version."""
    folder = config.OUT / name
    for v in ("flat", version):
        if not (folder / v / "embeddings.npy").exists():
            raise SystemExit(f"missing out/{name}/{v}: build it first "
                             f"(src/embed_flat.py / src/embed_hier.py --preset {name})")
    holdout_file = folder / version / "holdout.txt"
    return {
        "name": name,
        "flat": np.load(folder / "flat" / "embeddings.npy"),
        "vecs": np.load(folder / version / "embeddings.npy"),
        "holdout": set(holdout_file.read_text().split()) if holdout_file.exists() else set(),
        "manifest": json.loads((folder / version / "manifest.json").read_text()),
        "flat_manifest": json.loads((folder / "flat" / "manifest.json").read_text()),
    }


# ------------------------------------------------------------------ small helpers
def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def signed(x: float) -> str:
    return f"{x:+.3f}"


def components_for(vecs: np.ndarray, shares=(0.8, 0.9, 0.95)) -> list[int]:
    """How many principal components hold each share of the variation (GUIDE 5b)."""
    centred = vecs - vecs.mean(axis=0)
    var = np.linalg.svd(centred, compute_uv=False) ** 2
    cumulative = np.cumsum(var) / var.sum()
    return [int(np.searchsorted(cumulative, s) + 1) for s in shares]


def neighbour_line(S: np.ndarray, i: int, six: list[str], tree: common.Tree,
                   lca: np.ndarray, k: int = 5) -> str:
    """The k nearest 6-digit codes to code i. Codes outside its 4-digit group are
    marked with ✗, so a wrong neighbour stands out."""
    sims = S[i].copy()
    sims[i] = -np.inf
    parts = []
    for j in np.argsort(-sims)[:k]:
        mark = "" if lca[i, j] >= GROUP else " ✗"
        parts.append(f"{six[j]} {tree.title[six[j]]} ({sims[j]:.2f}){mark}")
    return "; ".join(parts)


# ------------------------------------------------------------------ report sections
def verdict(cand: dict, base: dict, mc: dict, mb: dict) -> list[str]:
    c, b = cand["name"], base["name"]
    lines = ["## 1. Verdict", ""]
    gains = {m: mc[m] - mb[m] for m in HEADLINE}
    checks = [
        (f"`{c}` keeps semantic retention at {MIN_RETENTION:.2f} or above",
         mc["semantic retention"] >= MIN_RETENTION,
         f"{mc['semantic retention']:.3f}"),
        (f"`{c}` gains at least {MIN_GAIN} on one headline metric",
         max(gains.values()) >= MIN_GAIN,
         ", ".join(f"{m} {signed(g)}" for m, g in gains.items())),
        (f"`{c}` loses no more than {MAX_LOSS} on any headline metric",
         min(gains.values()) >= -MAX_LOSS,
         f"worst change {signed(min(gains.values()))}"),
    ]
    held = [m for m in mc if m.startswith("  held-out: R-precision")]
    gap = max((mc[m.replace("held-out", "trained comparable")] - mc[m] for m in held), default=0)
    checks.append((f"`{c}`'s held-out codes score within {MAX_HELDOUT_GAP} of its trained codes "
                   "(it learned the tree, not a list)", gap <= MAX_HELDOUT_GAP, f"largest gap {gap:.3f}"))
    checks.append((f"`{c}`'s similarity matrix is a valid covariance (min eigenvalue ≥ −0.00005)",
                   mc["kernel min eigenvalue"] >= -5e-5, f"{mc['kernel min eigenvalue']:.1e}"))

    lines += ["| check | passed | value |", "|---|---|---|"]
    lines += [f"| {text} | {'yes' if ok else '**no**'} | {value} |" for text, ok, value in checks]
    lines.append("")
    if all(ok for _, ok, _ in checks):
        lines.append(f"**Switch to `{c}`**, provided its neighbour lists (section 4 below, and the "
                     f"end of `comparison_vs_{b}.md`) look at least as sensible to you as `{b}`'s.")
    else:
        lines.append(f"**Keep `{b}`.** `{c}` fails at least one check above. Section 2 says what "
                     "each number means; sections 3–5 show where the two models differ.")
    lines.append("")
    return lines


def headline_in_words(cand: dict, base: dict, mc: dict, mb: dict) -> list[str]:
    c, b = cand["name"], base["name"]
    lines = ["## 2. The numbers, in words", "",
             f"| metric | `{b}` | `{c}` | change |", "|---|---|---|---|"]
    for m in ["tree agreement", "R-precision 5-digit", "R-precision 4-digit", "R-precision 3-digit",
              "R-precision sector", "parent MRR (5-digit)", "semantic retention"]:
        lines.append(f"| {m} | {mb[m]:.3f} | {mc[m]:.3f} | {signed(mc[m] - mb[m])} |")
    lines += ["",
              f"- **R-precision 4-digit.** Take any 6-digit code with R other codes in its 4-digit "
              f"group, and list its R most similar codes. Under `{b}`, {pct(mb['R-precision 4-digit'])} "
              f"of that list is really in its group; under `{c}`, {pct(mc['R-precision 4-digit'])}.",
              f"- **R-precision sector.** The same with the whole sector as the family: "
              f"{pct(mb['R-precision sector'])} for `{b}`, {pct(mc['R-precision sector'])} for `{c}`. "
              "This is how well pooling follows NAICS at the broadest level.",
              f"- **Semantic retention.** For pairs of industries in different sectors (which the tree "
              f"says nothing about), how closely each model's ranking of the pairs agrees with its own "
              f"flat version, which knows only meaning: {mb['semantic retention']:.3f} for `{b}`, "
              f"{mc['semantic retention']:.3f} for `{c}`. Higher means more of the sense of which "
              "industries resemble each other survived the tree training. 1 is all of it, 0 none.",
              f"- **Tree agreement** ({mb['tree agreement']:.3f} vs {mc['tree agreement']:.3f}) rises "
              "when similarity follows tree distance over all pairs; **parent MRR** near 1 means a "
              "code's own 5-digit parent is nearly always the closest 5-digit code.",
              "",
              "A note on semantic retention: each model is measured against its own flat version. "
              "A model that understands industries better has a better flat version to keep, so "
              "section 5 also compares the two models' meaning directly.",
              ""]
    return lines


def by_sector(cand: dict, base: dict, Sc: np.ndarray, Sb: np.ndarray, six: list[str],
              tree: common.Tree, lca: np.ndarray) -> list[str]:
    c, b = cand["name"], base["name"]
    rows = []
    sector_of = np.array([tree.sector(code) for code in six])
    r4c, r4b = evaluate.r_precision(Sc, lca, GROUP), evaluate.r_precision(Sb, lca, GROUP)
    rsc, rsb = evaluate.r_precision(Sc, lca, SECTOR), evaluate.r_precision(Sb, lca, SECTOR)
    for s in sorted(set(sector_of)):
        m = sector_of == s
        rows.append((np.nanmean(r4c[m]) - np.nanmean(r4b[m]), s, m.sum(),
                     np.nanmean(r4b[m]), np.nanmean(r4c[m]), np.nanmean(rsb[m]), np.nanmean(rsc[m])))
    rows.sort(reverse=True)
    lines = ["## 3. Sector by sector", "",
             "Average R-precision of the 6-digit codes in each sector, best improvement first. "
             "A model can be better overall and still worse in a few sectors; if those sectors "
             "matter most to your data, weigh them more.", "",
             f"| sector | 6-digit codes | 4-digit: `{b}` | 4-digit: `{c}` | change | sector: `{b}` | sector: `{c}` |",
             "|---|---|---|---|---|---|---|"]
    for diff, s, n, b4, c4, bs, cs in rows:
        lines.append(f"| {s} {tree.title[s]} | {n} | {b4:.2f} | {c4:.2f} | {signed(diff)} | {bs:.2f} | {cs:.2f} |")
    lines.append("")
    return lines


def changed_codes(cand: dict, base: dict, Sc: np.ndarray, Sb: np.ndarray, six: list[str],
                  tree: common.Tree, lca: np.ndarray, k: int = 8) -> list[str]:
    c, b = cand["name"], base["name"]
    r4c, r4b = evaluate.r_precision(Sc, lca, GROUP), evaluate.r_precision(Sb, lca, GROUP)
    diff = np.nan_to_num(r4c - r4b)
    lines = ["## 4. Codes that changed most", "",
             "Each code's five nearest 6-digit codes under both models. ✗ marks a neighbour from "
             "outside the code's 4-digit group; only the first R neighbours count toward the score, "
             "where R is the number of other codes in the group. Read a few: are the candidate's "
             "changes the kind a person who knows these industries would agree with?", ""]
    for heading, order in [(f"### Placed better by `{c}`", np.argsort(-diff)),
                           (f"### Placed worse by `{c}`", np.argsort(diff))]:
        lines += [heading, ""]
        shown = [i for i in order[:k] if diff[i] != 0]
        if not shown:
            lines += ["None.", ""]
        for i in shown:
            R = int((lca[i] >= GROUP).sum()) - 1  # other codes in its 4-digit group
            lines += [f"**{six[i]} {tree.title[six[i]]}**: {R} other code{'s' if R != 1 else ''} "
                      f"in its 4-digit group, so its first {R} neighbour{'s' if R != 1 else ''} "
                      f"count. 4-digit R-precision {r4b[i]:.2f} → {r4c[i]:.2f}.", "",
                      f"- `{b}`: {neighbour_line(Sb, i, six, tree, lca)}",
                      f"- `{c}`: {neighbour_line(Sc, i, six, tree, lca)}", ""]
    return lines


def meaning(cand: dict, base: dict, rows: np.ndarray, six: list[str], tree: common.Tree,
            lca: np.ndarray, df, k: int = 12) -> list[str]:
    c, b = cand["name"], base["name"]
    upper = np.triu_indices(len(six), 1)
    cross = lca[upper] == 0                                  # pairs in different sectors
    I, J = upper[0][cross], upper[1][cross]

    def cross_sims(vecs):
        V = vecs[rows]
        return np.einsum("ij,ij->i", V[I], V[J])             # similarity of each pair

    fc, fb = cross_sims(cand["flat"]), cross_sims(base["flat"])
    words = np.array([len(t.split()) for t in common.flat_texts(df)])[rows]
    shorter = np.minimum(words[I], words[J])  # length of the shorter text in each pair

    def length_corr(p):
        return spearmanr(fc if p is cand else fb, shorter).statistic

    hc, hb = cross_sims(cand["vecs"]), cross_sims(base["vecs"])
    agree_flat = spearmanr(fc, fb).statistic
    agree_hier = spearmanr(hc, hb).statistic

    # Compare positions, not raw similarities: each model uses its own scale.
    # 1.0 = the most similar cross-sector pair in that model, 0 = the least. Use the flat
    # versions: they hold each model's sense of meaning without the tree training, which
    # shifts whole sectors together and would make far-apart pairs look different at random.
    pc, pb = rankdata(fc) / len(fc), rankdata(fb) / len(fb)

    def pair(n):
        a, z = six[I[n]], six[J[n]]
        return (f"| {a} {tree.title[a]} | {z} {tree.title[z]} | "
                f"{100 * pb[n]:.1f} | {100 * pc[n]:.1f} |")

    def close_in_one(p_one, p_other):
        """Pairs in this model's top 2% that the other model ranks lowest."""
        candidates = np.where(p_one >= 0.98)[0]
        return candidates[np.argsort(p_other[candidates])[:k]]

    head = ["| industry | industry | percentile in `" + b + "` | percentile in `" + c + "` |",
            "|---|---|---|---|"]
    lines = ["## 5. Meaning across sectors", "",
             f"There are {len(fc):,} pairs of 6-digit codes in different sectors. The tree says "
             "nothing about them, so only a model's sense of meaning can tell them apart. This "
             "section uses the flat versions, which hold that sense before any tree training.", "",
             f"- The two models rank these pairs with a Spearman correlation of {agree_flat:.2f} "
             f"(flat versions; {agree_hier:.2f} for their {cand['manifest']['version']} versions). "
             "Near 1 means they agree about which industries are alike, and switching would change "
             "little in practice. Lower means they disagree, and the lists below show about what.",
             "- Percentile: where the pair falls among all cross-sector pairs in that model "
             "(100 = the most similar pair). A pair in a model's top 2% will borrow strength "
             "noticeably in a model that uses the flat similarities.", "",
             f"### Pairs `{c}` calls close (its top 2%) that `{b}` doesn't", ""] + head
    lines += [pair(n) for n in close_in_one(pc, pb)]
    lines += ["", f"### Pairs `{b}` calls close (its top 2%) that `{c}` doesn't", ""] + head
    lines += [pair(n) for n in close_in_one(pb, pc)]
    lines += ["", "Judge these yourself: the better model is the one whose surprises make sense. "
              "These lists are the most extreme disagreements out of hundreds of thousands of pairs, "
              "so both will contain some oddities; compare how many make sense, not whether any don't.",
              "",
              f"Text length can drive such oddities: some models rate two short texts as alike "
              f"because the shared NAICS wording (\"This U.S. industry comprises establishments "
              f"primarily engaged in ...\") makes up most of each. Rank correlation, over these "
              f"pairs, between flat similarity and the shorter text's length: "
              f"`{b}` {length_corr(base):.2f}, `{c}` {length_corr(cand):.2f}. Near 0 is good; "
              "clearly negative means short texts are being matched on wording.", ""]
    return lines


def shape_and_cost(cand: dict, base: dict, rows: np.ndarray, mc: dict, mb: dict) -> list[str]:
    lines = ["## 6. Vector shape and cost", "",
             "| | `" + base["name"] + "` | `" + cand["name"] + "` |", "|---|---|---|"]

    def both(label, f):
        lines.append(f"| {label} | {f(base)} | {f(cand)} |")

    def floor(p):
        S = p["vecs"] @ p["vecs"].T
        return f"{S[~np.eye(len(S), dtype=bool)].min():.2f}"

    def minutes(p, key):
        v = p[key].get("run_minutes")
        return "not recorded" if v is None else f"{v:.0f} min"

    both("model", lambda p: p["manifest"]["model"])
    both("vector length", lambda p: f"{p['vecs'].shape[1]:,}")
    both("components for 80% / 90% / 95% of the variation (6-digit codes)",
         lambda p: " / ".join(map(str, components_for(p["vecs"][rows]))))
    both("kernel effective rank", lambda p: f"{(mb if p is base else mc)['kernel effective rank']:.1f}")
    both("lowest similarity of any pair (the shared floor, GUIDE section 6)", floor)
    both("GPU", lambda p: p["manifest"].get("gpu", "?"))
    both("flat run time", lambda p: minutes(p, "flat_manifest"))
    both("hierarchical run time", lambda p: minutes(p, "manifest"))
    lines += ["",
              "A longer vector doesn't help by itself: if both models need about the same number "
              "of components, the extra length is unused (GUIDE section 5b). What matters is "
              "sections 1–5. Run time matters if you'll rebuild the vectors often, for example "
              "for a new NAICS edition.", ""]
    return lines


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description="Explain whether one model's vectors beat another's")
    ap.add_argument("candidate", choices=list(config.PRESETS), help="the model to judge, e.g. harrier27b")
    ap.add_argument("baseline", choices=list(config.PRESETS), help="the model to judge it against, e.g. gemma")
    ap.add_argument("--version", default="hier", help="which version to compare (default hier)")
    ap.add_argument("--data", default=str(config.DATA), help="path to naics_2022.csv")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles lack ≥ and ✗

    df, tree = common.load_data(args.data)
    six = tree.codes_at(SIX_DIGIT)
    rows = np.array([tree.index[c] for c in six])
    lca = evaluate.lca_matrix(six, tree)

    cand, base = load_preset(args.candidate, args.version), load_preset(args.baseline, args.version)
    print("computing metrics...")
    mc = evaluate.metrics(cand["vecs"], cand["holdout"], cand["flat"], tree, six, lca)
    mb = evaluate.metrics(base["vecs"], base["holdout"], base["flat"], tree, six, lca)
    Sc = cand["vecs"][rows] @ cand["vecs"][rows].T
    Sb = base["vecs"][rows] @ base["vecs"][rows].T

    lines = [f"# Is `{cand['name']}` better than `{base['name']}`?", "",
             f"Version compared: `{args.version}`. Built from `out/{cand['name']}/` and "
             f"`out/{base['name']}/`. Metrics are explained in GUIDE.md section 5; the "
             "decision rule is in section 8, step 6.", ""]
    lines += verdict(cand, base, mc, mb)
    lines += headline_in_words(cand, base, mc, mb)
    lines += by_sector(cand, base, Sc, Sb, six, tree, lca)
    lines += changed_codes(cand, base, Sc, Sb, six, tree, lca)
    lines += meaning(cand, base, rows, six, tree, lca, df)
    lines += shape_and_cost(cand, base, rows, mc, mb)

    text = "\n".join(lines)
    out_file = config.OUT / cand["name"] / f"explain_vs_{base['name']}.md"
    out_file.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwritten: {out_file}")


if __name__ == "__main__":
    main()
