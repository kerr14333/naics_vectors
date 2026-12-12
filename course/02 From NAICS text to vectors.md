# 2. From NAICS text to vectors

**Goal:** build the text the project gives the model for each code, embed all 2,125 codes (the **flat** version), and look up neighbours. **Time:** 30 minutes. **File:** `course/workbench/02.py`.

## Step 1: the text for each code

The text is the title, the description, and the example activities. Almost every description opens with the same words, "This U.S. industry comprises establishments primarily engaged in". Those words make unrelated short texts look alike, so the project cuts them (GUIDE section 2) with a **regular expression**, a pattern that matches text:

```python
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
```

Reading the pattern: `^` is "at the start", `\s+` "one or more spaces", `(?:A|B)` "A or B", and `?` after a group "optional". In the file, `dtype=str` keeps codes as text and `keep_default_na=False` makes empty cells `""`. `f"...{x}..."` fills `x` into the string.

**You should see**

```
Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ingredients, such as grains, oilseed mill products, and meat products. Examples: Animal feed mills, dog and cat, manufacturing; Animal feeds, pr
same as the project: 2125 of 2125
```

## Step 2: embed everything

```python
model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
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
```

`batch_size=8` sends 8 texts to the GPU at a time (lower it if you run out of memory). `np.save` writes the vectors to a file for the next lessons. `np.argsort(-sims)` lists positions from most to least similar.

**You should see** (about 20 seconds on an RTX 4070)

```
(2125, 768)
('54151', 'Computer Systems Design and Related Services', 0.88)
('5415', 'Computer Systems Design and Related Services', 0.88)
('541519', 'Other Computer Related Services', 0.86)
('541512', 'Computer Systems Design Services', 0.85)
```

## Long texts

A model reads at most a fixed number of **tokens** (word pieces), its **window**: 8,192 for this model. One NAICS text, 31525, is 14,078 tokens. `model.encode` silently **truncates** it (drops the rest). The project instead cuts long texts into overlapping chunks, encodes each, and averages the vectors (GUIDE section 2). Compare:

```python
P = np.load("out/granite/flat/embeddings.npy")   # the project's flat vectors
agree = (V * P).sum(axis=1)                       # each code's cosine between the two versions
print("lowest agreement:", round(float(agree.min()), 3), "for", codes[int(agree.argmin())])
```

**You should see**

```
lowest agreement: 0.991 for 31525
```

Every other code matches the project's vector exactly. (If `out/granite/flat` is missing, see [[00 Start here]].)

## Your turn

Search NAICS with a phrase: encode `"food trucks"` and print the three closest codes.

> [!success]- Solution
> ```python
> q = model.encode(["food trucks"], normalize_embeddings=True)[0]
> sims = V @ q
> for j in np.argsort(-sims)[:3]:
>     print(codes[j], df["title"][j], round(float(sims[j]), 2))
> ```
> Top hit: 722330 Mobile Food Services. A trucking code may also show up, matched on the word "truck".

Next: [[03 Adding the tree]].
