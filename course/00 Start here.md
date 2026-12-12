# Start here

A short, hands-on course on the naics_vectors project: five lessons of about 30 minutes. In each one you type and run a small version of something the project does, and check it against the project's own code. `GUIDE.md` in the repo explains the ideas in full; this course is for learning them with your hands.

1. [[01 Vectors and similarity]]: cosine similarity by hand, then a real model.
2. [[02 From NAICS text to vectors]]: the text for each code, and flat vectors for all 2,125 codes.
3. [[03 Adding the tree]]: measure tree fit; add path text and blending.
4. [[04 Fine-tuning]]: train the model on pairs of codes, test on codes it never saw.
5. [[05 Using the vectors in a model]]: score the vectors, then use the similarity matrix as a prior covariance in a simulation (with an optional R version).

Do them in order: later lessons load files that earlier ones save.

## Setup check (once)

Open PowerShell in the repo folder (in File Explorer, open the folder, type `powershell` in the address bar and press Enter). The repo's environment must be installed (`uv sync`) and the NAICS data must sit next to the repo, at `..\naics_descriptions\naics_2022.csv`. Then run:

```
uv run python -c "import torch, pathlib; print('GPU:', torch.cuda.is_available()); print('data:', pathlib.Path('../naics_descriptions/naics_2022.csv').exists()); print('granite results:', pathlib.Path('out/granite/hier/embeddings.npy').exists())"
```

You want three `True`s.

- **GPU False:** lessons 1, 2 and 3 still run with `device="cpu"` in place of `device="cuda"` (slower); lesson 4 needs a GPU; lesson 5 needs none.
- **data False:** clone the `naics_descriptions` repo next to this one.
- **granite results False:** lessons 2 and 5 compare with the project's own results. Make them once (about 10 minutes on a GPU):

```
uv run python src/embed_flat.py --preset granite
uv run python src/embed_hier.py --preset granite
```

The first lesson that loads the model downloads it from Hugging Face (0.3 GB, internet needed once). The course uses `granite` (IBM's granite-embedding-english-r2) because it is small and fast; the project's other models work the same way.

## How to work

1. Make the lesson's file in `course/workbench/`, e.g. `course/workbench/01.py`.
2. Type each code block into it, in order. Typing rather than pasting is the point.
3. Run it from the repo folder: `uv run python course/workbench/01.py`. Each time you add a block, rerun the whole file.
4. Compare with **You should see**. A difference in the last digit is normal: GPUs round slightly differently.
5. Do **Your turn**, then unfold the solution.

If you'd rather run code line by line as in RStudio, open the repo folder in Positron or VS Code, pick the interpreter in `.venv`, and press Ctrl+Enter on a line or selection. The model then loads once instead of on every run.

Python constructs used without a word: `import` (like `library()`), `def` (a function), `for ... in ...:` (a loop; the indented lines are its body), `[x for x in ...]` (build a list in one line), and `@` (matrix multiplication, like `%*%` in R). Python counts from 0, so `vecs[0]` is the first row.

The complete code for every lesson is in `course/solutions/`. The files your code saves (`.npy`, `.csv`) stay out of git; your own `.py` files in `course/workbench/` are kept.
