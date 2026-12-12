#!/usr/bin/env bash
# Run the whole pipeline for one model on one GPU, with a log file. For Linux servers.
#
# Usage:  ./run_all.sh PRESET [GPU] [COMPARE_PRESET]
#   PRESET          model to run, e.g. harrier27b or nemotron (list: uv run python src/presets.py)
#   GPU             which GPU to use, 0-7 (default 0). `nvidia-smi` shows which are free.
#   COMPARE_PRESET  optional small model to compare against, e.g. gemma. It is built
#                   first if it hasn't been, and the side-by-side report is written to
#                   out/PRESET/comparison_vs_COMPARE_PRESET.md, with a plain-language
#                   reading of it in out/PRESET/explain_vs_COMPARE_PRESET.md
#
# Set PARTS=1 to also build the three partial hierarchical versions (GUIDE section 4).
#
# Examples:
#   ./run_all.sh harrier27b 0 gemma
#   ./run_all.sh nemotron 0 gemma            # afterwards, on the same GPU
#
# Everything runs on the single GPU you name; the other GPUs are never touched.

set -euo pipefail

preset=${1:?"usage: ./run_all.sh PRESET [GPU] [COMPARE_PRESET]"}
gpu=${2:-0}
compare=${3:-}

cd "$(dirname "$0")"                    # run from the repo folder, wherever we're called from
export CUDA_VISIBLE_DEVICES=$gpu        # the scripts see only this one GPU
mkdir -p out/logs
log="out/logs/${preset}-gpu${gpu}-$(date +%Y%m%d-%H%M).log"
echo "logging to $log"

{
  echo "=== $(date)  preset=$preset  gpu=$gpu  compare=${compare:-none}"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv -i 0
  uv run python src/presets.py

  # The small comparison model first, if asked for and not built yet (about an hour for gemma).
  if [[ -n "$compare" && ! -f "out/$compare/hier/embeddings.npy" ]]; then
    echo "=== building comparison model $compare"
    uv run python src/embed_flat.py --preset "$compare"
    uv run python src/embed_hier.py --preset "$compare"
  fi

  echo "=== flat version"
  uv run python src/embed_flat.py --preset "$preset"
  echo "=== hierarchical version"
  uv run python src/embed_hier.py --preset "$preset"

  if [[ "${PARTS:-0}" == "1" ]]; then
    echo "=== partial versions"
    uv run python src/embed_hier.py --preset "$preset" --no-finetune --alpha 0
    uv run python src/embed_hier.py --preset "$preset" --no-finetune
    uv run python src/embed_hier.py --preset "$preset" --alpha 0
  fi

  echo "=== evaluation"
  uv run python src/evaluate.py --preset "$preset"
  uv run python src/plots.py --preset "$preset" ${compare:+--others "$compare"}
  if [[ -n "$compare" ]]; then
    uv run python src/evaluate.py --preset "$preset" --also "$compare"
    echo "=== plain-language comparison with $compare"
    uv run python src/explain.py "$preset" "$compare"
    echo "=== done $(date). Read first: out/$preset/explain_vs_$compare.md"
  else
    echo "=== done $(date). Report: out/$preset/comparison.md"
  fi
} 2>&1 | tee "$log"
