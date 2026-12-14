# 2. From NAICS text to vectors

**Goal:** build the text the project gives the model for each code, embed all 2,125 codes (the **flat** version), and look up neighbours. The 2,125 codes are every level of NAICS 2022: 20 sectors, 96 three-digit subsectors, 308 four-digit industry groups, 689 five-digit and 1,012 six-digit industries. **Time:** 30 minutes. **File:** `course/workbench/02.py`.

## Step 1: the text for each code

The text is the title, the description, and the example activities. The examples come from two columns of the file: `index_entries`, short phrases from the Census Bureau's NAICS index naming activities in the code ("Computer programming services, custom"), and `canada_examples`, similar examples from Statistics Canada (GUIDE section 2). Almost every description opens with the same words, "This U.S. industry comprises establishments primarily engaged in". Those words make unrelated short texts look alike, so the project cuts them (GUIDE section 2) with a **regular expression**, a pattern that matches text:

```python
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
```

Reading the pattern: `^` is "at the start", `\s+` "one or more spaces", `(?:A|B)` "A or B", and `?` after a group "optional". In the file, `dtype=str` keeps codes as text and `keep_default_na=False` makes empty cells `""`. `f"...{x}..."` fills `x` into the string.

The Python in the last lines:

- `for _, row in df.iterrows()` goes through the data frame one row at a time. Each step gives two things, the row's label and the row itself; `_` is the usual name for a value you don't need.
- `sys.path.insert(0, "src")` tells Python to also look in the `src` folder when you `import`, so `import common` finds the project's `src/common.py`. It plays the part of `source("src/common.R")` in R, except that the functions then live under the name `common.`.
- `zip(texts, other)` pairs up two lists element by element, like walking down two columns side by side.
- `sum(a == b for a, b in ...)` counts how many pairs are equal: each `a == b` is `True` or `False`, and `sum` counts `True` as 1, as `sum(a == b)` does in R.

**You should see**

```
Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ingredients, such as grains, oilseed mill products, and meat products. Examples: Animal feed mills, dog and cat, manufacturing; Animal feeds, pr
same as the project: 2125 of 2125
```

## Step 2: embed everything

```python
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
```

`batch_size=8` sends 8 texts to the GPU at a time (lower it if you run out of memory). `np.save` writes the vectors to a file, for the next lessons and for your own reruns: the `if os.path.exists(...)` test loads that file when it's there, so only the first run encodes. (If you change the texts, delete `flat.npy` to encode again.) Row *i* of `V` is the *i*-th row of the CSV. `np.argsort(-sims)` lists positions from most to least similar.

**You should see** (about 20 seconds on an RTX 4070)

```
(2125, 768)
('54151', 'Computer Systems Design and Related Services', 0.88)
('5415', 'Computer Systems Design and Related Services', 0.88)
('541519', 'Other Computer Related Services', 0.86)
('541512', 'Computer Systems Design Services', 0.85)
```

The top two are 541511's parent (54151) and grandparent (5415), with the same score. 5415 has a single child, 54151, and in the data the two have the same title, definition and examples; only the order of the examples differs, so their vectors are almost identical. A parent with a single child usually repeats its child like this: 618 of the 690 such parents have exactly the same text as their child. The tree in lesson 3 tells such codes apart; the text can't.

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

(315250 ties with it: it is 31525's only child and has the same text.) Every other code agrees with the project's vector to 0.997 or better. The texts are the same (step 1), so these small differences are numerical, not real. (If `out/granite/flat` is missing, see [[00 Start here]].)

## Definition versus examples

Most of each text is examples: in a typical 6-digit code they're 70% of the words. Does the official definition still count? Split one example-heavy code into its two parts, embed each, and see which one the whole-text vector is closer to:

```python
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
```

**You should see**

```
24 words of definition, 1315 words of examples
whole text: cosine with definition 0.957   with examples 0.992
50/50:      cosine with definition 0.983   with examples 0.986
sqrt((1 + D.E) / 2) = 0.984
```

The whole-text vector leans toward the examples, but only a little: the definition and the examples already point almost the same way, because a long list of examples keeps naming the same activity. The 50/50 vector sits exactly halfway between D and E, so in exact arithmetic its two cosines are equal: both are (1 + D·E) / ‖D + E‖, and since D and E have length 1, ‖D + E‖ = √(2 + 2 D·E), which makes each cosine √((1 + D·E)/2), the 0.984 on the last line. They differ in the third decimal only because the model computes in 16-bit numbers, so its "length 1" vectors are length 1 only to within about 0.3% (the same rounding as lesson 1's 1.01). So averaging the two halves moves the vector only slightly toward the definition. The project has this as an option (`--definition-weight 0.5`); tested on all codes it changed the scores by about 0.01 (GUIDE section 6, "Definition and examples embedded separately").

## Your turn

Search NAICS with a phrase: encode `"food trucks"` and print the three closest codes.

> [!success]- Solution
> ```python
> q = model.encode(["food trucks"], normalize_embeddings=True)[0]
> sims = V @ q
> for j in np.argsort(-sims)[:3]:
>     print(codes[j], df["title"][j], round(float(sims[j]), 2))
> ```
> ```
> 722330 Mobile Food Services 0.87
> 72233 Mobile Food Services 0.87
> 484 Truck Transportation 0.85
> ```
> Mobile Food Services comes first, then its parent with the same text (as with 5415 above). Truck Transportation is third, matched on the word "truck".

Next: [[03 Adding the tree]].
