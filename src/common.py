"""Shared pieces used by every script: reading the data, the NAICS tree, building the
text for each code, running the model, and saving the results.

Reading order: Tree (the hierarchy), then the text builders, then encode() (turns
texts into vectors), then save_outputs() (writes the files).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import platform
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# The training library normally downloads small speed-up programs ("kernels") from the
# Hugging Face website the first time it trains. That fails offline or behind a blocking
# proxy, so tell it to use its built-in versions. Must be set before the library loads.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# Use exactly one GPU. On a machine with several, the training library would otherwise
# spread the work across all of them. Choose which with CUDA_VISIBLE_DEVICES=N before
# running (run_all.sh does this); if it isn't set, GPU 0 is used. Must be set before
# torch first talks to the GPU.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# The scripts live in src/ but config.py is one folder up; add that folder to Python's
# import path so `import config` works however the script is started.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402  (has to come after the path line above)


# ------------------------------------------------------------------ the NAICS tree
# "Depth" is a code's level in the tree. The code's number of digits is depth + 1,
# except sectors, which are depth 1 but may be written as ranges such as "31-33".
# Depth 0 is an imaginary root above all the sectors.
LEVEL_DEPTH = {"Sector": 1, "Subsector": 2, "Industry Group": 3, "NAICS Industry": 4, "National Industry": 5}
SECTOR, SUBSECTOR, GROUP, FIVE_DIGIT, SIX_DIGIT = 1, 2, 3, 4, 5  # names for the depths
DEPTH_LABEL = {SECTOR: "sector", SUBSECTOR: "3-digit", GROUP: "4-digit", FIVE_DIGIT: "5-digit",
               SIX_DIGIT: "6-digit"}


class Tree:
    """The NAICS hierarchy, built from the parent_code column of naics_2022.csv.

    Codes are strings. Sectors have parent "" (empty string), which is why the code
    below often checks `if parent:` before going up a level.
    """

    def __init__(self, df: pd.DataFrame):
        self.codes: list[str] = df["naics_code"].tolist()          # in CSV row order
        self.index = {c: i for i, c in enumerate(self.codes)}      # code -> row number
        self.title = dict(zip(df["naics_code"], df["title"]))
        self.parent = dict(zip(df["naics_code"], df["parent_code"]))
        self.depth = {c: LEVEL_DEPTH[lvl] for c, lvl in zip(df["naics_code"], df["level"])}
        self.children: dict[str, list[str]] = {}
        for code, parent in self.parent.items():
            if parent:
                self.children.setdefault(parent, []).append(code)

    def codes_at(self, depth: int) -> list[str]:
        """All codes at one level, e.g. codes_at(SIX_DIGIT)."""
        return [c for c in self.codes if self.depth[c] == depth]

    def ancestors(self, code: str) -> list[str]:
        """The codes above this one, sector first. 311111 -> [31-33, 311, 3111, 31111]."""
        out = []
        parent = self.parent[code]
        while parent:
            out.append(parent)
            parent = self.parent[parent]
        return out[::-1]

    def lineage(self, code: str) -> list[str]:
        """Ancestors plus the code itself, sector first."""
        return self.ancestors(code) + [code]

    def sector(self, code: str) -> str:
        return self.lineage(code)[0]

    def lca_depth(self, a: str, b: str) -> int:
        """Depth of the lowest common ancestor: how far down the two lineages agree.
        Two 6-digit siblings -> 4 (their 5-digit parent); different sectors -> 0."""
        n = 0
        for x, y in zip(self.lineage(a), self.lineage(b)):
            if x != y:
                break
            n += 1
        return n

    def wu_palmer(self, a: str, b: str) -> float:
        """Tree similarity from 0 to 1: 2 * depth(common ancestor) / (depth(a) + depth(b)).
        Two 6-digit siblings -> 0.8; different sectors -> 0. See GUIDE section 4."""
        return 2 * self.lca_depth(a, b) / (self.depth[a] + self.depth[b])

    def has_siblings(self, code: str) -> bool:
        """True if the code's parent has at least one other child. A 6-digit code without
        siblings has the same text as its parent, so it can't fairly be held out."""
        return len(self.children.get(self.parent[code], [])) >= 2


def load_data(path: Path | str | None = None) -> tuple[pd.DataFrame, Tree]:
    """Read naics_2022.csv (all columns as text, empty cells as "") and build the tree."""
    path = Path(path or config.DATA)
    if not path.exists():
        sys.exit(f"data not found: {path}\n(clone kerr14333/naics_descriptions next to this folder, or pass --data)")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df, Tree(df)


def data_hash(path: Path | str | None = None) -> str:
    """Short fingerprint of the input CSV, saved in manifest.json to record which data was used."""
    return hashlib.sha256(Path(path or config.DATA).read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------ text for each code
# Nearly every NAICS description opens with the same words, e.g. "This U.S. industry
# comprises establishments primarily engaged in ...". In a short text those words are a
# large share of all the words, and some models (EmbeddingGemma 2 especially) then rate
# two short texts as alike because they share the template, whatever they are about
# (GUIDE section 2). So we cut the opening and keep what follows it.
TEMPLATE_OPENING = re.compile(
    r"^(?:This|The)\s+(?:U\.S\.\s+industry|industry\s+group|industry|subsector|[\w ,'&()-]+?\s+sector)"
    r"\s+comprises:?\s+"                                    # "This industry comprises "
    r"(?:establishments\s+(?:primarily\s+)?engaged\s+in\s+)?"   # "establishments primarily engaged in "
    r"(?:one\s+or\s+more\s+of\s+the\s+following:\s*)?"        # "one or more of the following: "
)


def strip_template(description: str) -> str:
    """The description without its standard opening, starting with a capital letter.
    "This industry comprises establishments primarily engaged in manufacturing mattresses."
    becomes "Manufacturing mattresses." Descriptions that don't start that way are unchanged."""
    rest = TEMPLATE_OPENING.sub("", description, count=1)
    return rest[:1].upper() + rest[1:] if rest else description


def body_text(row, part: str = "all") -> str:
    """Title, description and example activities for one CSV row:
    "{title}. {description} Examples: {index_entries}; {canada_examples}."
    The description's standard opening is removed first (strip_template).

    part="definition" gives "{title}. {description}" only; part="examples" gives
    "{title}. Examples: ..." only, or "" for a code without examples. They are used when
    the two are embedded separately and averaged (encode_split, GUIDE section 6).
    """
    title = f"{row['title']}."
    definition = f"{title} {strip_template(row['description'])}"
    examples = "; ".join(x for x in (row["index_entries"], row["canada_examples"]) if x)
    if part == "definition":
        return definition
    if part == "examples":
        return f"{title} Examples: {examples}." if examples else ""
    return f"{definition} Examples: {examples}." if examples else definition


def flat_texts(df: pd.DataFrame, part: str = "all") -> list[str]:
    """Texts for the flat version: each code's own words, nothing about the tree.
    `part` as in body_text."""
    return [body_text(row, part) for _, row in df.iterrows()]


def path_texts(df: pd.DataFrame, tree: Tree, part: str = "all") -> list[str]:
    """Texts for the hierarchical version: the same text, starting with the titles of
    every ancestor, e.g. "Manufacturing > Food Manufacturing > ... > Dog and Cat Food...".
    `part` as in body_text; an empty part stays empty.
    """
    out = []
    for _, row in df.iterrows():
        body = body_text(row, part)
        if not body:
            out.append("")
            continue
        titles = []
        for ancestor in tree.ancestors(row["naics_code"]):
            title = tree.title[ancestor]
            # NAICS often gives a level the same title as its parent (3111 and 31111 are
            # both "Animal Food Manufacturing"); write each title only once.
            if not titles or titles[-1] != title:
                titles.append(title)
        # The code's own title starts body_text, so don't repeat it at the end of the path.
        if titles and titles[-1] == row["title"]:
            titles.pop()
        path = " > ".join(titles)
        out.append(f"{path} > {body}" if path else body)
    return out


# ------------------------------------------------------------------ the model
def seed_everything(seed: int = config.SEED) -> None:
    """Fix every random-number generator, so reruns give the same results on the same machine."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_dtype(setting: str) -> torch.dtype:
    """Turn a preset's "dtype" setting into a torch number format (see config.py)."""
    if setting == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16 if torch.cuda.is_available() else torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[setting]


def load_model(name_or_path: str, preset: dict, dtype: torch.dtype | None = None):
    """Load an embedding model onto the GPU (or CPU if there is none).

    dtype=None keeps the weights in full 32-bit precision, which a full fine-tune needs.
    The first call downloads the model from Hugging Face; later calls use the copy in
    ~/.cache/huggingface.
    """
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("warning: no CUDA GPU found; running on CPU will be slow")
    model_kwargs = {"torch_dtype": dtype} if dtype is not None else {}
    model = SentenceTransformer(str(name_or_path), device=device, model_kwargs=model_kwargs)
    model.max_seq_length = preset["max_tokens"]
    return model


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def gpu_memory_gb() -> float:
    """Total memory of the first GPU in GB (0 if there is no CUDA GPU)."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def preset_choices() -> list[str]:
    """Valid values for --preset: every preset name, plus "auto"."""
    return ["auto", *config.PRESETS]


def resolve_preset(name: str) -> tuple[str, dict]:
    """Turn a --preset value into (preset name, settings).

    "auto" picks the first preset in config.AUTO_ORDER whose min_gpu_gb fits this GPU.
    A named preset is used as asked, with a warning if the GPU looks too small.
    """
    memory = gpu_memory_gb()
    if name == "auto":
        fitting = [p for p in config.AUTO_ORDER if config.PRESETS[p]["min_gpu_gb"] <= memory + 0.5]
        # +0.5 so a card that reports a little under its advertised size still counts
        if not fitting:
            sys.exit(f"no preset fits this GPU ({gpu_name()}, {memory:.0f} GB); "
                     f"pass --preset NAME to try one anyway")
        name = fitting[0]
        print(f"--preset auto: {gpu_name()} has {memory:.0f} GB, using '{name}'")
    preset = config.PRESETS[name]
    if memory and preset["min_gpu_gb"] > memory + 0.5:
        print(f"warning: '{name}' needs about {preset['min_gpu_gb']} GB of GPU memory; "
              f"this GPU has {memory:.0f} GB")
    return name, preset


# ------------------------------------------------------------------ texts -> vectors
def encode(model, texts: list[str], preset: dict) -> np.ndarray:
    """Turn each text into one vector of length 1 (one row per text).

    A text longer than the model's window is cut into overlapping chunks; each chunk
    is encoded on its own and the chunk vectors are averaged, weighted by chunk length.
    GUIDE section 2 walks through an example.
    """
    tokenizer = model.tokenizer
    # The instruction the model puts in front of every text (if the preset names one).
    prompt_name = preset.get("prompt")
    prompt = model.prompts[prompt_name] if prompt_name else ""
    # The model adds a start and an end marker to every input, which use up 2 tokens of
    # its window, and the instruction uses some more. What's left is room for the text.
    window = preset["max_tokens"] - 2 - len(tokenizer.encode(prompt, add_special_tokens=False))
    step = window - config.CHUNK_OVERLAP  # each chunk starts this many tokens after the last

    # Build one flat list of chunks to encode, remembering for each chunk which text it
    # came from (owner) and how many tokens it holds (weight).
    chunks, owner, weight = [], [], []
    n_split, lengths = 0, []
    for i, text in enumerate(texts):
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        lengths.append(len(token_ids))
        if len(token_ids) <= window:  # short text: one chunk, the text itself
            chunks.append(text)
            owner.append(i)
            weight.append(max(len(token_ids), 1))
            continue
        n_split += 1
        for start in range(0, len(token_ids), step):
            piece = token_ids[start:start + window]
            chunks.append(tokenizer.decode(piece))  # back to text for model.encode
            owner.append(i)
            weight.append(len(piece))
            if start + window >= len(token_ids):  # this chunk reached the end of the text
                break

    lengths = np.array(lengths)
    print(f"tokens per text: median {int(np.median(lengths))}, max {lengths.max()}; "
          f"{n_split} of {len(texts)} texts split into chunks ({len(chunks)} chunks in all)")

    # One vector of length 1 per chunk.
    chunk_vecs = model.encode(chunks, prompt_name=prompt_name, batch_size=preset["batch"],
                              normalize_embeddings=True, show_progress_bar=True,
                              convert_to_numpy=True).astype(np.float32)

    # Weighted sum of each text's chunk vectors. Written as a loop, this is:
    #     for chunk_vec, i, w in zip(chunk_vecs, owner, weight):
    #         out[i] += w * chunk_vec
    # np.add.at does the same thing in one call.
    out = np.zeros((len(texts), chunk_vecs.shape[1]), dtype=np.float32)
    weights = np.array(weight, dtype=np.float32)[:, None]  # column, so it scales whole rows
    np.add.at(out, np.array(owner), chunk_vecs * weights)

    # Rescale each row to length 1. Dividing a weighted sum by its length gives the same
    # direction as the weighted average, so there's no need to divide by the total weight.
    return normalize_rows(out)


def encode_split(model, definitions: list[str], examples: list[str], preset: dict,
                 definition_weight: float) -> np.ndarray:
    """Embed each code's definition and its examples separately and average the two:
    normalize(w * definition vector + (1 - w) * examples vector), w = definition_weight.

    Without this, a code with hundreds of examples gets most of its vector from them and
    its definition counts for little (GUIDE section 6). Codes without examples ("" in
    `examples`) keep their definition vector.
    """
    out = encode(model, definitions, preset)
    have = [i for i, text in enumerate(examples) if text]
    if have:
        ex = encode(model, [examples[i] for i in have], preset)
        out[have] = definition_weight * out[have] + (1 - definition_weight) * ex
    return normalize_rows(out)


def normalize_rows(vecs: np.ndarray) -> np.ndarray:
    """Rescale every row to length 1 (an all-zero row stays zero instead of becoming NaN)."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms)


def blend_with_ancestors(vecs: np.ndarray, tree: Tree, weight: float) -> np.ndarray:
    """Layer 3 of the hierarchical version (GUIDE section 4). Going from the sectors down:

        blended[code] = normalize(vecs[code] + weight * blended[parent])

    Each code thus carries its whole lineage, each level up counting `weight` times as
    much as the level below. weight = 0 returns the vectors unchanged.
    """
    if weight == 0:
        return vecs.copy()
    blended = np.zeros_like(vecs)
    # Sorting by depth guarantees every parent is blended before its children need it.
    for code in sorted(tree.codes, key=lambda c: tree.depth[c]):
        i = tree.index[code]
        v = vecs[i].copy()
        parent = tree.parent[code]
        if parent:  # sectors have no parent and keep their own vector
            v += weight * blended[tree.index[parent]]
        blended[i] = v / np.linalg.norm(v)
    return blended


# ------------------------------------------------------------------ saving results
def out_dir(preset_name: str, version: str) -> Path:
    """out/<preset>/<version>/, created if missing."""
    folder = config.OUT / preset_name / version
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_outputs(vecs: np.ndarray, df: pd.DataFrame, folder: Path, settings: dict) -> None:
    """Write every output file for one version (the README lists them).

    `settings` describes the run (version, model, data path, ...); it is saved in
    manifest.json together with details of the machine. It must include "data".
    """
    from sklearn.decomposition import PCA

    codes = df["naics_code"].tolist()
    np.save(folder / "embeddings.npy", vecs)
    df[["naics_code", "title", "level", "parent_code"]].to_csv(folder / "meta.csv", index=False)

    # Cosine similarity of every pair of codes. The vectors have length 1, so this is
    # just the matrix product V times V-transposed.
    sim = vecs @ vecs.T
    # The codes are saved as a "naics_code" column (the index) as well as the column
    # names, so R's arrow package can read them back.
    pd.DataFrame(sim, index=pd.Index(codes, name="naics_code"), columns=codes).to_parquet(
        folder / "similarity.parquet")

    # Check the similarity matrix is a valid covariance matrix: all its eigenvalues must
    # be >= 0. Tiny negatives such as -5e-6 are rounding error (GUIDE section 1).
    eigenvalues = np.linalg.eigvalsh(sim.astype(np.float64))

    # Principal components, for using the vectors as predictors (GUIDE section 7).
    k = min(config.PCA_COMPONENTS, vecs.shape[1], len(vecs))
    pca = PCA(n_components=k, random_state=config.SEED)
    components = pca.fit_transform(vecs)
    cols = [f"pc{i + 1:02d}" for i in range(k)]
    pd.DataFrame(components, index=pd.Index(codes, name="naics_code"), columns=cols).to_parquet(
        folder / "pca.parquet")
    pd.DataFrame({"component": cols, "explained_variance_ratio": pca.explained_variance_ratio_}).to_csv(
        folder / "pca_variance.csv", index=False)

    manifest = {
        **settings,
        "created": datetime.now().isoformat(timespec="seconds"),
        "rows": len(codes),
        "dim": int(vecs.shape[1]),
        "data_sha256_16": data_hash(settings["data"]),
        "gpu": gpu_name(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "similarity_min_eigenvalue": float(eigenvalues.min()),
        "pca_variance_top10": float(pca.explained_variance_ratio_[:10].sum()),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"saved {vecs.shape} to {folder}  (similarity min eigenvalue {eigenvalues.min():.2e})")
