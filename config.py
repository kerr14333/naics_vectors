"""Every setting for the NAICS embedding scripts lives here.

To choose a model, pass --preset NAME on the command line, or leave the default "auto",
which picks the best model that fits your GPU. `uv run python src/presets.py` lists them.
GUIDE.md explains each idea in more detail; the section numbers below point to it.

A few terms used in the comments:
  token         the unit a model reads: a word or part of a word (GUIDE section 2)
  batch         how many texts (or training pairs) go through the GPU at once.
                Bigger is faster but needs more GPU memory.
  epoch         one pass through all the training pairs
  learning rate how big a step training takes each time it adjusts the model
  bf16 / fp16   storing numbers in 16 bits instead of 32: faster, half the memory
  LoRA          fine-tuning small add-on weights instead of the whole model, to save
                memory (GUIDE section 8)
"""

from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parent            # this folder (naics_vectors)
DATA = ROOT.parent / "naics_descriptions" / "naics_2022.csv"  # input; override with --data
OUT = ROOT / "out"         # embeddings, similarity tables and reports go here
MODELS = ROOT / "models"   # fine-tuned models go here

SEED = 2022  # fixes every random choice (held-out codes, training pairs), so reruns match

# ------------------------------------------------------------------ models
# Each preset is a bundle of settings for one model. All are from US or European
# developers, built on US or European base models, with licences that allow work use.
# Keys:
#   model:              Hugging Face model id, or a local folder (for offline machines)
#   about:              one line for `src/presets.py`
#   min_gpu_gb:         GPU memory needed to fine-tune it (with the settings below)
#   download_gb:        size of the model download
#   prompt:             name of an instruction the model puts in front of every text, from
#                       the model's own list (None = no instruction). We pick the one meant
#                       for comparing texts by meaning ("semantic similarity").
#   max_tokens:         the most tokens the model reads at once (its "context window").
#                       Longer texts are split into overlapping chunks (GUIDE section 2).
#   batch:              texts encoded at once. Lower it if you get "CUDA out of memory"
#                       while encoding.
#   train_batch:        training pairs per step. Lower it if you run out of memory while
#                       fine-tuning.
#   train_max_tokens:   texts are cut to this length during training only, to save memory.
#                       The final vectors still use the full text.
#   grad_checkpointing: saves memory during training by recomputing intermediate results
#                       instead of storing them; about 30% slower. Turn off on a big GPU.
#                       "text" = only for the model's text part (EmbeddingGemma 2, whose
#                       audio part refuses it).
#   lora:               True = fine-tune with LoRA instead of changing every weight
#   freeze:             optional list of model parts left untouched by fine-tuning (the
#                       image and audio parts of EmbeddingGemma 2; we only feed it text).
#   save_finetuned:     keep the fine-tuned model in models/. Only needed to embed new text
#                       later; set False to save disk (16-54 GB for the large models).
#   dtype:              number format for the model weights: "auto" picks bf16 if the GPU
#                       supports it, else fp16 (or fp32 on CPU). Also "bf16", "fp16", "fp32".
PRESETS = {
    # --- small models: NVIDIA cards with 8-12 GB (all three tested on an RTX 4070, 12 GB)
    "granite": {
        "model": "ibm-granite/granite-embedding-english-r2",
        "about": "IBM, 149M parameters, 768 numbers per code, reads 8,192 tokens; Apache-2.0",
        "min_gpu_gb": 8, "download_gb": 0.3,
        "prompt": None,
        "max_tokens": 8192, "batch": 8, "train_batch": 32, "train_max_tokens": 512,
        "grad_checkpointing": True, "lora": False, "dtype": "auto", "save_finetuned": True,
    },
    "harrier": {
        "model": "microsoft/harrier-oss-v1-270m",
        "about": "Microsoft (built on Google Gemma 3), 270M parameters, 640 numbers, reads 32,768 tokens; MIT",
        "min_gpu_gb": 8, "download_gb": 0.5,
        "prompt": "sts_query",  # "Instruct: Retrieve semantically similar text"
        "max_tokens": 16384, "batch": 8, "train_batch": 32, "train_max_tokens": 512,
        "grad_checkpointing": True, "lora": False, "dtype": "auto", "save_finetuned": True,
    },
    "gemma": {
        "model": "google/embeddinggemma-2",
        "about": "Google EmbeddingGemma 2, ~270M-parameter text part, 768 numbers, reads 8,192 tokens; Apache-2.0",
        "min_gpu_gb": 12, "download_gb": 1.5,
        "prompt": "document",  # "title: none | text: " (least length bias of its prompts; GUIDE section 2)
        "max_tokens": 8192, "batch": 8, "train_batch": 32, "train_max_tokens": 512,
        "grad_checkpointing": "text",  # text part only: the audio part refuses it
        "lora": False, "dtype": "auto", "save_finetuned": True,
        # Only the text part is trained; the image and audio parts stay frozen, so they need no training memory.
        "freeze": ["vision_tower", "audio_tower", "embed_vision", "embed_audio"],
    },
    # --- large models: big GPUs such as the 96 GB Blackwell. Not tested end to end.
    "nemotron": {
        "model": "nvidia/Nemotron-3-Embed-8B-BF16",
        "about": "NVIDIA (built on Mistral's Ministral 3), 8B parameters, 4,096 numbers, reads 32,768 tokens; OpenMDW",
        "min_gpu_gb": 40, "download_gb": 16,
        "prompt": "query",  # "query: "; when comparing texts with each other, every text is a query
        "max_tokens": 16384, "batch": 4, "train_batch": 16, "train_max_tokens": 1024,
        "grad_checkpointing": True, "lora": True, "dtype": "auto", "save_finetuned": True,
    },
    "harrier27b": {
        "model": "microsoft/harrier-oss-v1-27b",
        "about": "Microsoft (built on Google Gemma 3), 27B parameters, 5,376 numbers, reads 32,768 tokens; MIT",
        "min_gpu_gb": 80, "download_gb": 54,
        "prompt": "sts_query",
        "max_tokens": 16384, "batch": 2, "train_batch": 8, "train_max_tokens": 1024,
        "grad_checkpointing": True, "lora": True, "dtype": "auto", "save_finetuned": True,
    },
}

# "auto" (the default) takes the first preset in this list that fits the GPU's memory.
AUTO_ORDER = ["harrier27b", "nemotron", "gemma", "granite", "harrier"]
PRESET = "auto"  # used when --preset is not given

# ------------------------------------------------------------------ text
CHUNK_OVERLAP = 64  # tokens shared by neighbouring chunks of a long text (GUIDE section 2)

# None: embed each code's whole text at once (the default; how every result in GUIDE.md
# was made). A number such as 0.5: embed the definition (title + description) and the
# examples separately, and average the two vectors with this share for the definition,
# so codes with hundreds of examples don't drown out their definition (GUIDE section 6).
# Runs made this way are saved under their own name (flat_dw0.5, hier_dw0.5).
# The same can be set per run with --definition-weight.
DEFINITION_WEIGHT = None

# ------------------------------------------------------------------ fine-tuning (GUIDE section 4, layer 2)
FINETUNE = {
    "epochs": 1,              # passes through the training pairs
    "lr": 2e-5,               # learning rate when every weight is trained (small models)
    "lora_lr": 1e-4,          # learning rate when LoRA is used (large models); LoRA needs a
                              # bigger step because it trains far fewer numbers
    "lora_r": 16,             # size of the LoRA add-on tables; bigger = more capacity, more memory
    "lora_alpha": 32,         # LoRA's scaling factor; by convention 2 x lora_r
    "warmup_ratio": 0.1,      # the first 10% of steps ramp the learning rate up from 0,
                              # so early steps don't jolt the model
    "semantic_weight": 0.25,  # share of each pair's training target taken from meaning
                              # (flat similarity) instead of the tree. 0 = tree only.
    "holdout": 0.10,          # share of 6-digit codes kept out of training, to test on
    "pairs": {                # training pairs built for each code:
        "parent": 1,          #   with its parent (1 = yes, 0 = no; there is only one parent)
        "sibling": 2,         #   with up to 2 codes that share its parent
        "cousin": 1,          #   with 1 code that shares its grandparent but not its parent
        "same_sector": 1,     #   with 1 code in the same sector but a different subsector
        "random": 2,          #   with 2 codes picked at random (mostly other sectors)
    },
}

# ------------------------------------------------------------------ blending (GUIDE section 4, layer 3)
# Each code's vector gets BLEND_WEIGHT times its parent's (already blended) vector added,
# then is rescaled to length 1. 0 turns blending off. Called beta in GUIDE.md.
BLEND_WEIGHT = 0.5

# ------------------------------------------------------------------ outputs
PCA_COMPONENTS = 50  # principal components saved per code, for use as predictors
EXAMPLE_CODES = ["541511", "311111", "722511", "4451", "23", "621111"]  # neighbour tables in the report
