#!/bin/bash
# Slurm array job to retrain the 42-run 50-epoch experiment matrix.
# Configure paths via environment variables or run from the repository root:
#   REPO_DIR=/path/to/final-project-9 PYBIN=python3 sbatch slurm/slurm_train_matrix.sh
# Optional: set DATA_ROOT=/path/to/local/HF_snapshot for offline compute nodes.
#SBATCH --job-name=e3dti_planb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=0-41%8
#SBATCH --output=logs/%x_%a_%A.out

set -euo pipefail
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
mkdir -p logs runs_planb

LINE_NO=$((SLURM_ARRAY_TASK_ID + 2))
IFS=$'\t' read -r DATASET SPLIT ARCH ABLATION EXTRA SEED EPOCHS < <(sed -n "${LINE_NO}p" slurm/matrix_planb.tsv)

echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} task=$SLURM_ARRAY_TASK_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "job: dataset=$DATASET split=$SPLIT arch=$ARCH ablation=$ABLATION extra=$EXTRA seed=$SEED epochs=$EPOCHS"

export PYTHONUNBUFFERED=1
PYBIN="${PYBIN:-python3}"

EXTRA_ARGS=()
if [ "$EXTRA" != "-" ]; then
  read -r -a EXTRA_ARGS <<< "$EXTRA"
fi
if [ -n "${DATA_ROOT:-}" ]; then
  EXTRA_ARGS+=(--data-root "$DATA_ROOT")
fi

"$PYBIN" train_e3dti.py \
  --dataset "$DATASET" \
  --split "$SPLIT" \
  --arch "$ARCH" \
  --ablation "$ABLATION" \
  --seed "$SEED" \
  --epochs "$EPOCHS" \
  --patience 10 \
  --output-root "${OUTPUT_ROOT:-$REPO_DIR/runs_planb}" \
  --resume \
  "${EXTRA_ARGS[@]}"
