#!/bin/bash
# Example SLURM job: back-patch sweep + judge scoring for Gemma-3-12B on the
# artwork domain, vision AND text entities, source layers 24..47 patched into
# layer 0 (matches the sweep used for the paper's Figure 5).
#
# Adapt -A/-p/--qos/--gres to your own cluster's GPU partition; only the
# `cd`, conda env, and python invocations below are specific to this repo.

#SBATCH -J bp_gemma_artwork
#SBATCH -A default
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
mkdir -p logs

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT/src"

# module load miniforge3/...   # if your cluster uses environment modules
# source "${MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh"
conda activate cmc-qwen-gemma   # Gemma-3 uses the Qwen/Gemma environment

MODEL_NAME="google/gemma-3-12b-it"
MODEL_TAG="gemma"
DATASET="artwork"

RESULTS_DIR="${CMC_INTERP_RESULTS_DIR:-$REPO_ROOT/results/interpretability}"
mkdir -p "$RESULTS_DIR"

echo "Running MODEL=$MODEL_TAG DATASET=$DATASET"

for MODALITY in vision text; do
  for SRC in $(seq 24 47); do

    OUT_CSV="${RESULTS_DIR}/FRQ_backpatch_entity_resid_ctxt_mem_confl_${MODEL_TAG}_${DATASET}_${MODALITY}_src${SRC}_tgt0_w1_stride1.csv"

    echo "============================================================"
    echo "MODEL=$MODEL_TAG DATASET=$DATASET MODALITY=$MODALITY SRC=$SRC -> TGT=0"
    echo "OUT_CSV=$OUT_CSV"
    echo "============================================================"

    python backpatch.py \
      --model_name "$MODEL_NAME" \
      --dataset "$DATASET" \
      --entity_modality "$MODALITY" \
      --exp_type ctxt_mem_confl \
      --source_start "$SRC" \
      --target_start 0 \
      --window_size 1 \
      --layer_stride 1 \
      --max_new_tokens 10 \
      --out_csv "$OUT_CSV"

    python backpatch_scorer.py --csv "$OUT_CSV"

  done
done

echo "Done. Plot with:"
echo "  python plot_backpatch.py --models gemma --datasets $DATASET"
