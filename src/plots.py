"""Pictures of the embeddings, to see what "good" looks like (GUIDE section 5c).

Makes six figures for one preset, comparing its flat and hier versions, plus a list of
suspicious relationships:

  1_map_pca.png        every 6-digit code on a 2-D map (PCA), three sectors highlighted
  2_map_tsne.png       the same with t-SNE, which keeps neighbours together
  3_zoom_311.png       Food Manufacturing up close, each code labelled with its 4-digit group
  4_heatmap.png        the 1,012 x 1,012 similarity matrix in NAICS order
  5_by_relationship.png  similarity of pairs by how closely related they are in the tree
  6_length_bias.png    cross-sector similarity against text length (a known problem)
  odd_relationships.md suspicious pairs, with the likely reason for each

Run:    uv run python src/plots.py [--preset gemma] [--others granite harrier]
Output: out/<preset>/plots/
"""

from __future__ import annotations

import argparse
import sys

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

import common  # noqa: E402
import config  # noqa: E402
import evaluate  # noqa: E402
from common import SIX_DIGIT  # noqa: E402

# Colours: the first three slots of a palette checked for colour-blind safety; with more
# than three colours in one scatter plot, some pairs can't be told apart. Everything
# else is grey.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2 = "#c8c8c8", "#191919", "#666666"
HIGHLIGHT = {"31-33": ("Manufacturing", BLUE), "42": ("Wholesale Trade", ORANGE),
             "44-45": ("Retail Trade", AQUA)}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130})


def load(preset: str, version: str) -> np.ndarray:
    return np.load(config.OUT / preset / version / "embeddings.npy")


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"written: {path}")


# ------------------------------------------------------------------ 1-2: maps
def sector_map(coords: dict, sectors: np.ndarray, title: str, note: str, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, (name, xy) in zip(axes, coords.items()):
        other = ~np.isin(sectors, list(HIGHLIGHT))
        ax.scatter(*xy[other].T, s=9, c=GREY, linewidths=0, label="other sectors")
        for code, (label, colour) in HIGHLIGHT.items():
            m = sectors == code
            ax.scatter(*xy[m].T, s=14, c=colour, edgecolors="white", linewidths=0.4, label=label)
            cx, cy = np.median(xy[m], axis=0)           # direct label at the group's middle
            ax.annotate(label, (cx, cy), fontsize=9, fontweight="bold", color=INK,
                        ha="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colour, lw=1))
        ax.set_title(name, color=INK)
        ax.set_xticks([]), ax.set_yticks([])
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.02, note, color=INK2, fontsize=9, ha="left", wrap=True)
    save(fig, path)


# ------------------------------------------------------------------ 3: one subsector
def zoom(vecs: dict, six: list[str], tree, prefix: str, path) -> None:
    codes = [c for c in six if c.startswith(prefix)]
    rows = [six.index(c) for c in codes]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (name, V) in zip(axes, vecs.items()):
        xy = PCA(2, random_state=config.SEED).fit_transform(V[rows])
        groups = sorted({c[:4] for c in codes})
        for g in groups:                                  # thin line joining each group's codes
            m = np.array([c[:4] == g for c in codes])
            if m.sum() > 1:
                centre = xy[m].mean(axis=0)
                for p in xy[m]:
                    ax.plot([centre[0], p[0]], [centre[1], p[1]], color=GREY, lw=0.8, zorder=1)
        ax.scatter(*xy.T, s=14, c=BLUE, zorder=2)
        for (x, y), c in zip(xy, codes):
            ax.annotate(c[:4], (x, y), xytext=(3, 2), textcoords="offset points", fontsize=7, color=INK)
        ax.set_title(name, color=INK)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{prefix} {tree.title[prefix]}: its {len(codes)} six-digit codes, "
                 "each labelled with its 4-digit industry group", color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.03, "Grey lines join each code to the middle of its group. Good: each group's codes "
             "sit together, short lines. Groups: " +
             "; ".join(f"{g} {tree.title[g]}" for g in sorted({c[:4] for c in codes})),
             color=INK2, fontsize=8, ha="left", wrap=True)
    save(fig, path)


# ------------------------------------------------------------------ 4: heatmap
def heatmap(sims: dict, six: list[str], tree, path) -> None:
    sectors = [tree.sector(c) for c in six]
    starts = [i for i in range(len(six)) if i == 0 or sectors[i] != sectors[i - 1]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    for ax, (name, S) in zip(axes, sims.items()):
        # Colour by percentile within the panel, so both panels use the full colour range
        # even though their raw similarities span different ranges.
        P = rankdata(S).reshape(S.shape) / S.size
        im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        for s in starts[1:]:
            ax.axhline(s - 0.5, color="white", lw=0.3), ax.axvline(s - 0.5, color="white", lw=0.3)
        ticks = [s for s in starts if sum(1 for x in sectors if x == sectors[s]) >= 25]
        ax.set_xticks(ticks, [sectors[s] for s in ticks], rotation=90, fontsize=7)
        ax.set_yticks(ticks, [sectors[s] for s in ticks], fontsize=7)
        ax.set_title(f"{name} (similarity range {S[~np.eye(len(S), dtype=bool)].min():.2f} to 1)", color=INK)
    cbar = fig.colorbar(im, ax=axes, shrink=0.7, label="similarity, as percentile within the panel")
    cbar.outline.set_visible(False)
    fig.suptitle("Similarity of every pair of 6-digit codes, in NAICS order (white lines: sector borders)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.0, "Good: dark squares along the diagonal (a sector's codes resemble each other), "
             "with smaller darker squares inside them (subsectors, groups). Dark spots off the diagonal "
             "are related industries in different sectors.", color=INK2, fontsize=9, ha="left", wrap=True)
    save(fig, path)


# ------------------------------------------------------------------ 5: by relationship
def by_relationship(sims: dict, lca: np.ndarray, path) -> None:
    upper = np.triu_indices(len(lca), 1)
    depth = lca[upper]
    names = ["different\nsector", "same sector", "same 3-digit", "same 4-digit", "same 5-digit\n(siblings)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    for ax, (name, S) in zip(axes, sims.items()):
        values = S[upper]
        data = [values[depth == d] for d in range(5)]
        ax.boxplot(data, showfliers=False, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE),
                   medianprops=dict(color="#0e3d7e", lw=2), whiskerprops=dict(color=BLUE),
                   capprops=dict(color=BLUE))
        ax.set_xticks(range(1, 6), [f"{n}\n({len(d):,} pairs)" for n, d in zip(names, data)], fontsize=8)
        ax.set_ylabel("cosine similarity")
        ax.set_title(name, color=INK)
        ax.grid(axis="y", color="#eeeeee")
    fig.suptitle("Similarity of pairs of 6-digit codes, by how closely related they are in NAICS",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.06, "Boxes span the middle half of the pairs, whiskers most of the rest. Good: "
             "each box clearly above the one to its left, with little overlap. Overlap means some "
             "distant pairs look closer than some close relatives.", color=INK2, fontsize=9, ha="left", wrap=True)
    save(fig, path)


# ------------------------------------------------------------------ 6: length bias
def length_bias(series: dict, words: np.ndarray, sectors: np.ndarray, path) -> dict:
    upper = np.triu_indices(len(words), 1)
    cross = sectors[upper[0]] != sectors[upper[1]]
    shorter = np.minimum(words[upper[0]], words[upper[1]])[cross]
    edges = np.quantile(shorter, np.linspace(0, 1, 11))
    centres, corr = [], {}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for (name, S), colour in zip(series.items(), [BLUE, ORANGE, AQUA]):
        pct = rankdata(S[upper][cross]) / cross.sum()      # percentile among cross-sector pairs
        bins = np.clip(np.searchsorted(edges, shorter, side="right") - 1, 0, 9)
        med = [np.median(pct[bins == b]) * 100 for b in range(10)]
        centres = [np.median(shorter[bins == b]) for b in range(10)]
        corr[name] = spearmanr(S[upper][cross], shorter).statistic
        ax.plot(centres, med, color=colour, lw=2, marker="o", ms=5)
        # Label each line at its right end (no legend box), with its rank correlation.
        ax.annotate(f"{name} ({corr[name]:+.2f})", (centres[-1], med[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=9, va="center")
    ax.axhline(50, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("length of the shorter of the two texts (words, log scale)")
    ax.set_ylabel("median similarity percentile")
    ax.grid(color="#eeeeee")
    fig.suptitle("Pairs from different sectors: does similarity depend on text length?",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.08, "Good: a flat line at 50, meaning length tells you nothing about similarity. "
             "Falling to the right: short texts are rated alike (shared NAICS wording). Rising: long texts "
             "are. In brackets: the rank correlation between similarity and length (near 0 is good).", color=INK2, fontsize=9, ha="left", wrap=True)
    save(fig, path)
    return corr


# ------------------------------------------------------------------ odd relationships
def odd_relationships(sims: dict, six: list[str], tree, lca: np.ndarray, words: np.ndarray, path) -> None:
    upper = np.triu_indices(len(six), 1)
    lines = ["# Suspicious relationships", "",
             "Found automatically; the likely reason for each kind is in GUIDE.md section 5c.", ""]

    def row(i, j, s, extra=""):
        return (f"| {six[i]} {tree.title[six[i]]} ({words[i]} words) | "
                f"{six[j]} {tree.title[six[j]]} ({words[j]} words) | {s:.2f} |{extra}")

    for name, S in sims.items():
        vals = S[upper]
        # (a) cross-sector pairs in the top 1% of all pairs, where both texts are short
        cross = lca[upper] == 0
        cut = np.quantile(vals, 0.99)
        short = np.minimum(words[upper[0]], words[upper[1]]) < 60
        pick = np.where(cross & (vals >= cut) & short)[0]
        pick = pick[np.argsort(-vals[pick])][:12]
        lines += [f"## {name}", "",
                  f"### Different sectors, in the top 1% of all pairs, both texts under 60 words", "",
                  "| code | code | similarity |", "|---|---|---|"]
        lines += [row(upper[0][n], upper[1][n], vals[n]) for n in pick] or ["| none | | |"]
        # (b) siblings (same 5-digit parent) that are far apart
        sib = lca[upper] == 4
        pick = np.where(sib)[0]
        pick = pick[np.argsort(vals[pick])][:10]
        lines += ["", "### Siblings (same 5-digit parent) that are least alike", "",
                  "| code | code | similarity |", "|---|---|---|"]
        lines += [row(upper[0][n], upper[1][n], vals[n]) for n in pick]
        # (c) codes whose single nearest 6-digit code is in another sector
        S2 = S.copy()
        np.fill_diagonal(S2, -np.inf)
        nearest = S2.argmax(axis=1)
        away = [i for i in range(len(six)) if lca[i, nearest[i]] == 0]
        lines += ["", f"### Codes whose nearest 6-digit code is in another sector ({len(away)} of {len(six)})", "",
                  "| code | nearest code | similarity |", "|---|---|---|"]
        lines += [row(i, nearest[i], S2[i, nearest[i]]) for i in away[:25]]
        if len(away) > 25:
            lines.append(f"| … {len(away) - 25} more | | |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"written: {path}")


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description="Plots of the embeddings")
    ap.add_argument("--preset", default="gemma", choices=list(config.PRESETS))
    ap.add_argument("--others", nargs="*", default=["granite"], choices=list(config.PRESETS),
                    help="other presets' flat versions to add to the length-bias plot (only the first is used)")
    ap.add_argument("--data", default=str(config.DATA), help="path to naics_2022.csv")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df, tree = common.load_data(args.data)
    six = tree.codes_at(SIX_DIGIT)
    rows = np.array([tree.index[c] for c in six])
    sectors = np.array([tree.sector(c) for c in six])
    words = np.array([len(t.split()) for t in common.flat_texts(df)])[rows]
    lca = evaluate.lca_matrix(six, tree)
    folder = config.OUT / args.preset / "plots"
    folder.mkdir(parents=True, exist_ok=True)

    V = {"flat": load(args.preset, "flat")[rows], "hier": load(args.preset, "hier")[rows]}
    S = {k: v @ v.T for k, v in V.items()}
    p = args.preset

    print("PCA map...")
    pca = {k: PCA(2, random_state=config.SEED).fit_transform(v) for k, v in V.items()}
    sector_map(pca, sectors, f"{p}: every 6-digit code, placed by PCA (the two directions of largest variation)",
               f"PCA keeps the overall layout honest but squeezes {V['flat'].shape[1]:,} numbers into 2, "
               "so most structure is "
               "hidden. Good: highlighted sectors form separate regions in hier; in flat, related trades "
               "(say, food manufacturing, wholesale and retail) may sit together across sectors.",
               folder / "1_map_pca.png")
    print("t-SNE map (a minute)...")
    tsne = {k: TSNE(2, metric="cosine", init="pca", perplexity=30, random_state=config.SEED).fit_transform(v)
            for k, v in V.items()}
    sector_map(tsne, sectors, f"{p}: every 6-digit code, placed by t-SNE (keeps each code's nearest neighbours close)",
               "t-SNE preserves who is near whom, not distances: the gaps between clusters and the cluster "
               "sizes mean nothing. Good: tight, separate clusters for families in hier, without the "
               "sectors becoming single blobs with no inner structure.",
               folder / "2_map_tsne.png")
    zoom(V, six, tree, "311", folder / "3_zoom_311.png")
    heatmap(S, six, tree, folder / "4_heatmap.png")
    by_relationship(S, lca, folder / "5_by_relationship.png")

    series = {f"{p} flat": S["flat"], f"{p} hier": S["hier"]}
    for o in args.others[:1]:
        if (config.OUT / o / "flat" / "embeddings.npy").exists():
            F = load(o, "flat")[rows]
            series[f"{o} flat"] = F @ F.T
    corr = length_bias(series, words, sectors, folder / "6_length_bias.png")
    print("length correlation:", {k: round(v, 2) for k, v in corr.items()})
    odd_relationships(S, six, tree, lca, words, folder / "odd_relationships.md")


if __name__ == "__main__":
    main()
