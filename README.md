# NAICS vectors

Scripts that turn every NAICS 2022 code (2,125 of them, all levels) into an **embedding**: a list of numbers, produced by a text model, placing industries with similar descriptions close together. There are two versions:

- **flat** uses each code's own description only;
- **hierarchical** also teaches the model the NAICS tree, so that codes under the same parent end up closer together.

The main outputs are a similarity table between every pair of codes, usable as a covariance matrix in a statistical model, and a few summary columns per code for use as predictors.

[GUIDE.md](GUIDE.md) (also [GUIDE.pdf](GUIDE.pdf)) explains every step and term, shows the results, and covers how to use the outputs in R. This README only covers how to run the scripts.

## Models

Each model is a **preset** in `config.py`. All five are open models whose licences allow work use.

| preset | model | GPU memory | download | vector length |
|---|---|---|---|---|
| `gemma` | Google EmbeddingGemma 2 | 12 GB | 1.5 GB | 768 |
| `granite` | IBM granite-embedding-english-r2 | 8 GB | 0.3 GB | 768 |
| `harrier` | Microsoft harrier-oss-v1-270m | 8 GB | 0.5 GB | 640 |
| `nemotron` | NVIDIA Nemotron-3-Embed-8B | 40 GB | 16 GB | 4,096 |
| `harrier27b` | Microsoft harrier-oss-v1-27b | 80 GB | 54 GB | 5,376 |

The first three were compared on an RTX 4070 (12 GB), and their results are kept side by side; none is a clear winner, and `gemma` is the default (GUIDE.md section 6). The last two are for a large GPU such as a 96 GB Blackwell card and haven't been run end to end (GUIDE.md section 8).

Without `--preset`, the scripts use `auto`: the first preset in the list `harrier27b, nemotron, gemma, granite, harrier` that fits your GPU's memory. To see what fits and what `auto` would pick:

```
uv run python src/presets.py
```

To choose a model yourself, add `--preset NAME` to every command below.

## What you need

- Windows or Linux with an NVIDIA graphics card (see the table above). Without a GPU the scripts still run, but fine-tuning would take many hours.
- Free disk space: about 5 GB for the installed packages, plus the model download, plus one copy of the fine-tuned model per hierarchical version that is fine-tuned (1.5 GB each for `gemma`).
- git, and [uv](https://docs.astral.sh/uv/). uv is a Python installer that sets up the exact package versions this project needs in a `.venv` folder inside the project. On Windows, install it in PowerShell with `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`. On Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

## Run it (Windows, PowerShell)

On a Linux server, use `run_all.sh` instead (next section).

1. **Get both repos side by side.** The scripts read `../naics_descriptions/naics_2022.csv`, from a sibling folder:
   ```
   git clone https://github.com/kerr14333/naics_descriptions
   git clone https://github.com/kerr14333/naics_vectors
   cd naics_vectors
   ```
   Run every command below from inside `naics_vectors`. To use a CSV somewhere else, add `--data path\to\naics_2022.csv` to each command.

2. **Install the packages.** This takes a few minutes the first time:
   ```
   uv sync
   uv run python -c "import torch; print(torch.cuda.is_available())"
   ```
   The second line should print `True`. If it prints `False`, the graphics card isn't visible to PyTorch; update the NVIDIA driver (version 570 or newer) and try again.

3. **Build the flat version** (a few minutes; the first run also downloads the model):
   ```
   uv run python src/embed_flat.py
   ```

4. **Build the hierarchical version** (about an hour for `gemma` on an RTX 4070, most of it fine-tuning):
   ```
   uv run python src/embed_hier.py
   ```

5. **Compare them:**
   ```
   uv run python src/evaluate.py
   ```
   This writes `out\gemma\comparison.md` (the folder is named after the preset). GUIDE.md section 5 explains how to read it.

Steps 3–5 are all you need. To see what each part of the hierarchical method adds (GUIDE.md section 4), you can also build three partial versions before step 5:

```
uv run python src/embed_hier.py --no-finetune --alpha 0
uv run python src/embed_hier.py --no-finetune
uv run python src/embed_hier.py --alpha 0
```

`evaluate.py` compares whichever versions exist. To put two or more models side by side, build each one, then name the others with `--also`:

```
uv run python src/evaluate.py --preset gemma --also granite harrier
```

This writes `out\gemma\comparison_vs_granite_harrier.md`.

## Run it on a Linux server

`run_all.sh` runs steps 3–5 for one preset on one GPU and saves a log in `out/logs/`:

```
./run_all.sh PRESET [GPU] [COMPARE_PRESET]
./run_all.sh harrier27b 3 gemma
```

The second line uses GPU 3 only. It builds `gemma` first if it isn't built yet, then `harrier27b`, and writes `out/harrier27b/comparison_vs_gemma.md` with the numbers side by side, and `out/harrier27b/explain_vs_gemma.md`, which reads them for you: a verdict, what each number means, and where the two models differ. To write that second report for any two built presets: `uv run python src/explain.py CANDIDATE BASELINE`. Put `PARTS=1` in front of the command to build the partial versions too, and `DEFW=0.5` to also build versions with each code's definition and examples embedded separately and averaged (GUIDE.md section 6). At the end it lists every result in `out/CATALOG.md` and packs them into `results_<GPU>_<date>.tar.gz`. Copy that file to another machine and run `uv run python src/compare_machines.py report <file>` there to compare the two machines' results. GUIDE.md section 8 walks through a whole run on a server, from cloning to reading the report.

## What has been made

`uv run python src/catalog.py` writes `out/CATALOG.md`: every set of embeddings on disk, how it was made (model, layers, settings, GPU, date) and how it scores. Send that file to anyone who needs to know what the vectors are.

## Where the outputs go

Each version writes to `out\<preset>\<version>\`, for example `out\gemma\flat\` and `out\gemma\hier\` (plus `hier_path`, `hier_path_blend` and `hier_path_tune` if you built them, and experiments with a suffix such as `_sw0.5`, `_tt2048` or `_dw0.5`). Each folder holds:

| file | contents |
|---|---|
| `similarity.parquet` | 2,125 × 2,125 table of cosine similarities. One column per code, plus a `naics_code` column (the pandas index; R puts it last). Valid as a covariance matrix (GUIDE.md section 7). |
| `pca.parquet` | The first 50 principal components for each code, for use as predictors. |
| `pca_variance.csv` | The share of variation each component captures. |
| `embeddings.npy` | The raw vectors: one row per code, in the order of `meta.csv`. |
| `meta.csv` | Code, title, level and parent code, in row order. |
| `manifest.json` | The model, settings, data checksum and GPU that produced the folder. |
| `holdout.txt` | Fine-tuned versions only: the codes kept out of training, used to check generalization. |

Parquet is a compact table format. Read it in R with `arrow::read_parquet()`, or in Python with `pandas.read_parquet()`. GUIDE.md section 7 has a tested R example.

Fine-tuned models are saved in `models\`. Neither `out\` nor `models\` is tracked by git; rerun the scripts to rebuild them.

## The code

GUIDE.md section 9 walks through the code in the order it runs, with snippets. In short:

| file | what it does |
|---|---|
| `config.py` | every setting: the presets, fine-tuning, blending and chunking |
| `src/common.py` | shared code: reading the data, the NAICS tree, building the texts, picking the preset, encoding, saving |
| `src/embed_flat.py` | builds the flat version |
| `src/embed_hier.py` | builds the hierarchical version; calls `src/finetune.py` for the training step |
| `src/evaluate.py` | computes the metrics for every version on disk and writes `comparison.md` |
| `src/explain.py` | writes the plain-language comparison of two presets |
| `src/plots.py` | draws the maps and charts in `out/<preset>/plots/` (GUIDE.md section 6) |
| `src/presets.py` | lists the presets and which ones fit your GPU |
| `src/catalog.py` | lists every set of embeddings on disk with how it was made and its scores (`out/CATALOG.md`) |
| `src/compare_machines.py` | packs one machine's results into a file; compares a received file with this machine's results |
| `run_all.sh` | runs everything for one preset on a Linux server |

`make_pdf.py` rebuilds GUIDE.pdf from GUIDE.md. It needs Chrome or Edge installed: `uv run python make_pdf.py`.

## Hands-on course

`course/` is an Obsidian vault with a short course (five lessons of about 30 minutes): you type and run small versions of what the project does, from cosine similarity to fine-tuning and a pooling simulation, checking each step against the project's code. Open the `course` folder as a vault in Obsidian (or read the `.md` files in any editor) and start with `00 Start here.md`. Complete solutions are in `course/solutions/`.
