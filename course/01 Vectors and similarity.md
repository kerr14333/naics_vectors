# 1. Vectors and similarity

**Goal:** see what a vector and a cosine similarity are, then let a real model turn industry titles into vectors. **Time:** 30 minutes. **File:** `course/workbench/01.py`.

## Step 1: cosine by hand

An embedding model turns a text into a **vector**, a list of numbers (768 of them for the model we use). Think of it as an arrow: texts with similar meaning point in similar directions. The **cosine similarity** of two arrows is 1 if they point the same way, 0 at a right angle. It is the **dot product** (multiply pairwise, add up: `a @ b`) divided by both lengths. If every vector is first rescaled to length 1 (**normalized**), the cosine is just the dot product. Try it with three made-up 3-number vectors:

```python
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

def normalize(v):
    return v / np.linalg.norm(v)  # norm = length = sqrt of the sum of squares

bakery = normalize(np.array([3.0, 1.0, 0.0]))
cafe = normalize(np.array([2.5, 1.5, 0.5]))
mine = normalize(np.array([0.0, 0.5, 4.0]))
print("bakery~cafe:", round(bakery @ cafe, 3), " bakery~mine:", round(bakery @ mine, 3))

# Stack them as rows of V: V @ V.T holds every pair's cosine, the similarity matrix.
V = np.vstack([bakery, cafe, mine])
print((V @ V.T).round(3))
print("eigenvalues:", np.linalg.eigvalsh(V @ V.T).round(3))
```

Run it from the repo folder: `uv run python course/workbench/01.py`

**You should see**

```
bakery~cafe: 0.962  bakery~mine: 0.039
[[1.    0.962 0.039]
 [0.962 1.    0.231]
 [0.039 0.231 1.   ]]
eigenvalues: [0.019 0.982 1.999]
```

The eigenvalues are all at least 0. Any matrix built as `V @ V.T` has that property, so it is a valid covariance matrix. That's why the project's similarity matrix can be used as one: in lesson 5 it becomes the covariance matrix of the industry random effects in a mixed model, so that similar industries get correlated effects.

## Step 2: a real model

Add this to the same file. The first run downloads the model (0.3 GB). Use `device="cpu"` if you have no GPU.

```python
model = SentenceTransformer("ibm-granite/granite-embedding-english-r2", device="cuda")
titles = ["Retail Bakeries", "Snack and Nonalcoholic Beverage Bars",
          "Bread and Bakery Product Manufacturing", "Gold Ore and Silver Ore Mining",
          "Coal Mining", "Software Publishers"]
vecs = model.encode(titles, normalize_embeddings=True)
print("shape:", vecs.shape)

S = vecs @ vecs.T
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 10)
short = [t[:12] for t in titles]
print(pd.DataFrame(S, index=short, columns=short).round(2))
```

**You should see**

```
shape: (6, 768)
              Retail Baker  Snack and No  Bread and Ba  Gold Ore and  Coal Mining  Software Pub
Retail Baker          1.00          0.79          0.83          0.71         0.71          0.74
Snack and No          0.79          1.01          0.79          0.70         0.69          0.69
Bread and Ba          0.83          0.79          1.00          0.73         0.71          0.73
Gold Ore and          0.71          0.70          0.73          1.00         0.81          0.69
Coal Mining           0.71          0.69          0.71          0.81         1.00          0.71
Software Pub          0.74          0.69          0.73          0.69         0.71          1.00
```

The pairs that belong together score highest (bakery with bread manufacturing, the two mining codes). Two things to notice:

- **Nothing is below 0.69.** All these texts share English and business language, so scores sit in a narrow band. For finding neighbours only the *ranking* matters, which is why the project's scores all use ranks. (When the matrix becomes a covariance in lesson 5, the levels matter too.)
- **Retail Bakeries is closest to Bread Manufacturing**, though NAICS puts them in different sectors. The model knows meaning, not the NAICS tree. Lessons 3 and 4 add the tree.

(The 1.01 is rounding: the GPU computes with fewer digits.)

## Your turn

Encode `"Retail Bakeries"` and `"shops that bake and sell bread and cakes"`. They share almost no words. How similar are they?

> [!success]- Solution
> ```python
> pair = model.encode(["Retail Bakeries", "shops that bake and sell bread and cakes"], normalize_embeddings=True)
> print("paraphrase:", round(float(pair[0] @ pair[1]), 2))
> ```
> `paraphrase: 0.87`, higher than any pair in the table. The model matches meaning, not words.

Next: [[02 From NAICS text to vectors]].
