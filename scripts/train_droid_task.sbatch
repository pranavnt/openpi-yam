#!/bin/bash
# Fine-tune pi0.5 on the custom DROID teleop dataset (data/blocks), from the pi05_droid checkpoint.
# 15k steps x bs32 on 4xH200 -> a couple hours (fits one window); requeue+resume kept as a safety net.
#
#   sbatch scripts/train_droid_teleop.sbatch     # first launch (or resubmit; it auto-resumes)
#
#SBATCH --job-name=droid-task
#SBATCH --account=weirdlab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --cpus-per-gpu=7
#SBATCH --mem-per-gpu=180G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --open-mode=append
#SBATCH --exclude=g018             # faulty GPU 1 (thermal throttle) on this node
#SBATCH --output=/gpfs/scrubbed/%u/slurm_logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"

CONFIG="${1:?usage: sbatch train_droid_task.sbatch <config-name>}"
EXP="$CONFIG"

# --- environment (caches on scrubbed; home is tiny). Dataset lives in ./data/blocks in this checkout. ---
export SCRATCH="/gpfs/scrubbed/$USER"
export OPENPI_DATA_HOME="$SCRATCH/openpi_data"
export UV_CACHE_DIR="$SCRATCH/uv-cache"; export UV_LINK_MODE=symlink
export HF_HOME="$SCRATCH/hf_home"; export XDG_CACHE_HOME="$SCRATCH/.cache"
export JAX_COMPILATION_CACHE_DIR="$SCRATCH/jax_compile_cache"
export HF_LEROBOT_HOME="$SLURM_SUBMIT_DIR/data"          # lerobot resolves repo_id "blocks" under here
export HF_HUB_ENABLE_HF_TRANSFER=0
export WANDB_MODE="${WANDB_MODE:-online}"; export WANDB_DIR="$SCRATCH/wandb"
mkdir -p "$OPENPI_DATA_HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR" "$WANDB_DIR" \
         "$SCRATCH/slurm_logs" "$SCRATCH/checkpoints"

# --- requeue on the pre-timeout signal ---
requeue_handler() {
    echo "=== [USR1] approaching time limit $(date); requeuing job $SLURM_JOB_ID ==="
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
trap requeue_handler USR1

NGPU="${SLURM_GPUS_ON_NODE:-4}"
echo "=== restart $(date) | job=$SLURM_JOB_ID restarts=${SLURM_RESTART_COUNT:-0} gpus=$NGPU ==="
nvidia-smi -L

# --- preflight: self-heal env if scrubbed purged the uv-cache (dangling symlinks) ---
if ! uv run python -c "import openpi.training.config" >/dev/null 2>&1; then
  echo "=== env broken (likely purged uv-cache); repairing: uv sync --reinstall $(date) ==="
  uv sync --reinstall
fi

# NOTE: no norm-stats step — pi05_droid_teleop reuses the released DROID stats
# (gs://openpi-assets/checkpoints/pi05_droid/assets, asset_id=droid), downloaded at load time.

# --- resume if a checkpoint already exists for this exp, else start fresh ---
CKPT_DIR="$SCRATCH/checkpoints/$CONFIG/$EXP"
if ls -d "$CKPT_DIR"/*/ >/dev/null 2>&1; then
  RESUME_FLAG="--resume"; echo "=== resuming from $CKPT_DIR ==="
else
  RESUME_FLAG="--overwrite"; echo "=== fresh start ==="
fi

# --- launch training in the background so the USR1 trap can fire during `wait` ---
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run python scripts/train.py "$CONFIG" \
    --exp-name="$EXP" \
    --fsdp-devices=1 \
    --checkpoint-base-dir="$SCRATCH/checkpoints" \
    $RESUME_FLAG &
TRAIN_PID=$!
wait "$TRAIN_PID"
RC=$?
echo "=== training exited rc=$RC $(date) ==="
exit $RC
