#!/bin/bash
# Slurm array job to predict Boltz-2 monomer structures for the Novel Target Benchmark.
# Note: packed C-alpha coordinates are already committed in results/novel_benchmark/
# so running Boltz-2 is only needed if regenerating structures from scratch.
#SBATCH --job-name=boltz_novel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=0-7%3
#SBATCH --output=logs/%x_%a_%A.out

set -euo pipefail
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
mkdir -p logs data/novel/boltz_out

sleep $(( (SLURM_ARRAY_TASK_ID % 3) * 10 ))

echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} shard=$SLURM_ARRAY_TASK_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BOLTZ_BIN="${BOLTZ_BIN:-boltz}"

SHARD_DIR="data/novel/boltz_inputs/shard_${SLURM_ARRAY_TASK_ID}"
OUT_DIR="data/novel/boltz_out/shard_${SLURM_ARRAY_TASK_ID}"
echo "=== Predicting $SHARD_DIR -> $OUT_DIR ==="
"$BOLTZ_BIN" predict "$SHARD_DIR" \
  --use_msa_server \
  --out_dir "$OUT_DIR" \
  --output_format mmcif \
  --recycling_steps 3 \
  --diffusion_samples 1
echo "=== Shard $SLURM_ARRAY_TASK_ID complete ==="
