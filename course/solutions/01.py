# Lesson 1: see course/01 Vectors and similarity.md
# Run from the repo folder: uv run python course/solutions/01.py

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

# ---- Your turn
pair = model.encode(["Retail Bakeries", "shops that bake and sell bread and cakes"], normalize_embeddings=True)
print("paraphrase:", round(float(pair[0] @ pair[1]), 2))
