#!/bin/bash
# Batch-size headroom sweep for pi05_yam_bimanual on 4x H200 (fsdp=1, DDP -- matches the real run's
# parallelism, so per-GPU batch = bs/4 here maps directly to bs/8 on the 8-GPU run).
# Runs a few steps at each global batch size, continuing past OOM, and reports fit + throughput.
#SBATCH --job-name=yam-bs-sweep
#SBATCH --account=weirdlab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=200G
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs/scrubbed/%u/slurm_logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"

export SCRATCH="/gpfs/scrubbed/$USER"
export OPENPI_DATA_HOME="$SCRATCH/openpi_data"
export UV_CACHE_DIR="$SCRATCH/uv-cache"; export UV_LINK_MODE=symlink
export HF_HOME="$SCRATCH/hf_home"; export XDG_CACHE_HOME="$SCRATCH/.cache"
export JAX_COMPILATION_CACHE_DIR="$SCRATCH/jax_compile_cache"
export HF_LEROBOT_HOME="$SCRATCH/molmo-act-dataset"
export HF_HUB_ENABLE_HF_TRANSFER=0
export WANDB_MODE=disabled
mkdir -p "$OPENPI_DATA_HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR"

NGPU="${SLURM_GPUS_ON_NODE:-4}"
nvidia-smi -L

# Global batch sizes on 4 GPUs -> per-GPU = bs/4. (256->64, 384->96, 512->128, 640->160, 768->192)
for BS in 256 384 512 640 768; do
  PERGPU=$(( BS / NGPU ))
  echo "================ TRY bs=$BS (per-GPU=$PERGPU) $(date +%H:%M:%S) ================"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run python scripts/train.py pi05_yam_bimanual \
      --exp-name="bs_sweep_${BS}" \
      --fsdp-devices=1 \
      --batch-size="$BS" \
      --num-train-steps=12 \
      --log-interval=4 \
      --save-interval=100000 \
      --checkpoint-base-dir="$SCRATCH/checkpoints" \
      --overwrite
  rc=$?
  if [ $rc -eq 0 ]; then echo ">>> bs=$BS FIT (per-GPU=$PERGPU) rc=0"; else echo ">>> bs=$BS FAILED rc=$rc (likely OOM)"; fi
done
echo "=== sweep done $(date) ==="
