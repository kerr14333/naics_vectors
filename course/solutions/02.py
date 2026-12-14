# Lesson 2: see course/02 From NAICS text to vectors.md
# Run from the repo folder: uv run python course/solutions/02.py

import os
import re
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_csv("../naics_descriptions/naics_2022.csv", dtype=str, keep_default_na=False)
codes = df["naics_code"].tolist()

TEMPLATE = re.compile(
    r"^(?:This|The)\s+(?:U\.S\.\s+industry|industry\s+group|industry|subsector|[\w ,'&()-]+?\s+sector)"
    r"\s+comprises:?\s+"
    r"(?:establishments\s+(?:primarily\s+)?engaged\s+in\s+)?"
    r"(?:one\s+or\s+more\s+of\s+the\s+following:\s*)?"
)

def body_text(row):
    rest = TEMPLATE.sub("", row["description"], count=1)   # cut the opening
    desc = rest[:1].upper() + rest[1:]                       # capitalize what's left
    text = f"{row['title']}. {desc}"
    examples = "; ".join(x for x in (row["index_entries"], row["canada_examples"]) if x)
    if examples:
        text += f" Examples: {examples}."
    return text

texts = [body_text(row) for _, row in df.iterrows()]
print(texts[codes.index("311111")][:200])

# Check against the project's own code in src/common.py.
sys.path.insert(0, "src")
import common
print("same as the project:", sum(a == b for a, b in zip(texts, common.flat_texts(df))), "of", len(texts))

model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
if os.path.exists("course/workbench/flat.npy"):   # made on an earlier run? load it
    V = np.load("course/workbench/flat.npy")
else:
    V = model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True)
    np.save("course/workbench/flat.npy", V)
print(V.shape)

def neighbours(code, k=4):
    i = codes.index(code)
    sims = V @ V[i]          # this code's cosine with every code
    sims[i] = -1             # not itself
    return [(codes[j], df["title"][j], round(float(sims[j]), 2)) for j in np.argsort(-sims)[:k]]

for row in neighbours("541511"):
    print(row)

P = np.load("out/granite/flat/embeddings.npy")   # the project's flat vectors
agree = (V * P).sum(axis=1)                       # each code's cosine between the two versions
print("lowest agreement:", round(float(agree.min()), 3), "for", codes[int(agree.argmin())])

def parts(row):
    rest = TEMPLATE.sub("", row["description"], count=1)
    definition = f"{row['title']}. {rest[:1].upper() + rest[1:]}"
    examples = "; ".join(x for x in (row["index_entries"], row["canada_examples"]) if x)
    return definition, (f"{row['title']}. Examples: {examples}." if examples else "")

i = codes.index("315120")
d, e = parts(df.iloc[i])
print(len(d.split()), "words of definition,", len(e.split()), "words of examples")

D, E = model.encode([d, e], normalize_embeddings=True)
half = (D + E) / np.linalg.norm(D + E)   # 50/50, rescaled to length 1
print("whole text: cosine with definition", round(float(V[i] @ D), 3), "  with examples", round(float(V[i] @ E), 3))
print("50/50:      cosine with definition", round(float(half @ D), 3), "  with examples", round(float(half @ E), 3))
print("sqrt((1 + D.E) / 2) =", round(float(np.sqrt((1 + D @ E) / 2)), 3))

# ---- Your turn
q = model.encode(["food trucks"], normalize_embeddings=True)[0]
sims = V @ q
for j in np.argsort(-sims)[:3]:
    print(codes[j], df["title"][j], round(float(sims[j]), 2))
