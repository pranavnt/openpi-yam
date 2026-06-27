#!/bin/bash
# 1-hour smoke test of pi05_yam_bimanual on 4x H200 (Tillicum has no H100).
# Submit from the openpi repo root:
#   sbatch scripts/test_yam_4gpu.sbatch
#
# bs=128 / fsdp=4 -> 32 samples/GPU, matching the real 8xH200 bs=256 per-GPU footprint, so the
# measured steps/sec directly validates the 24h plan. Computes norm stats first if missing.
#SBATCH --job-name=yam-test
#SBATCH --account=weirdlab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=200G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scrubbed/%u/slurm_logs/%x-%j.out
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

# --- environment (mirrors the Tillicum openpi convention; all caches off the 10GB home) ---
export SCRATCH="/gpfs/scrubbed/$USER"
export OPENPI_DATA_HOME="$SCRATCH/openpi_data"
export UV_CACHE_DIR="$SCRATCH/uv-cache"
export UV_LINK_MODE=symlink
export HF_HOME="$SCRATCH/hf_home"
export XDG_CACHE_HOME="$SCRATCH/.cache"
export JAX_COMPILATION_CACHE_DIR="$SCRATCH/jax_compile_cache"
# Dataset: lerobot resolves <repo_id> under HF_LEROBOT_HOME.
export HF_LEROBOT_HOME="$SCRATCH/molmo-act-dataset"
export HF_HUB_ENABLE_HF_TRANSFER=0          # hf_transfer hangs on this cluster
export WANDB_MODE=offline                   # avoid auth; sync later if wanted
export WANDB_DIR="$SCRATCH/wandb"            # keep wandb off the full project quota
mkdir -p "$OPENPI_DATA_HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR" "$WANDB_DIR" "$SCRATCH/slurm_logs" "$SCRATCH/checkpoints"

NGPU="${SLURM_GPUS_ON_NODE:-4}"
echo "=== node info ($(date)) ==="; nvidia-smi -L; echo "gpus=$NGPU"

# --- norm stats (required by training); compute once if not present ---
NORM_DIR="assets/pi05_yam_bimanual/allenai/MolmoAct2-BimanualYAM-Dataset"
ALT_NORM_DIR="assets/allenai/MolmoAct2-BimanualYAM-Dataset"
if [ ! -f "$NORM_DIR/norm_stats.json" ] && [ ! -f "$ALT_NORM_DIR/norm_stats.json" ]; then
  echo "=== computing norm stats (max-frames 50000) $(date) ==="
  uv run scripts/compute_norm_stats.py --config-name pi05_yam_bimanual --max-frames 50000
else
  echo "=== norm stats already present, skipping ==="
fi

# --- training: short run to verify pipeline + measure throughput ---
echo "=== training start $(date) ==="
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run python scripts/train.py pi05_yam_bimanual \
    --exp-name=yam_test_4xh200 \
    --fsdp-devices="$NGPU" \
    --batch-size=128 \
    --num-train-steps=100 \
    --save-interval=100 \
    --log-interval=5 \
    --checkpoint-base-dir="$SCRATCH/checkpoints" \
    --overwrite
echo "=== job done $(date) ==="
