#!/bin/bash
# Production training: pi05_yam_bimanual, 200k steps, global BS 256 on 8x H200.
# 200k x bs256 (~1 s/step) ~= 55h, so it spans multiple 24h windows: the job auto-requeues at the
# time limit and resumes from the latest checkpoint (model+optimizer+EMA+step are all saved).
#
#   sbatch scripts/train_yam.sbatch              # first launch (or resubmit; it auto-resumes)
#
#SBATCH --job-name=yam-ah30
#SBATCH --account=weirdlab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --cpus-per-gpu=7        # 56 of 64 CPUs (can't grab 100%); plenty for 16 dataloader workers
#SBATCH --mem-per-gpu=180G      # 1440G of ~1912G allocatable (RealMem minus 100G MemSpecLimit)
#SBATCH --time=23:59:00         # qos normal MaxWall is exactly 24h; stay just under
#SBATCH --requeue
#SBATCH --signal=B:USR1@120        # SIGUSR1 to the batch script 120s before the time limit
#SBATCH --open-mode=append         # same JOBID across requeues -> append to the one log
#SBATCH --output=/gpfs/scrubbed/%u/slurm_logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"

EXP="yam_bs256_200k_ah30"

# --- environment (caches/data on scrubbed; home is tiny) ---
export SCRATCH="/gpfs/scrubbed/$USER"
export OPENPI_DATA_HOME="$SCRATCH/openpi_data"
export UV_CACHE_DIR="$SCRATCH/uv-cache"; export UV_LINK_MODE=symlink
export HF_HOME="$SCRATCH/hf_home"; export XDG_CACHE_HOME="$SCRATCH/.cache"
export JAX_COMPILATION_CACHE_DIR="$SCRATCH/jax_compile_cache"
export HF_LEROBOT_HOME="$SCRATCH/molmo-act-dataset"      # lerobot resolves <repo_id> under here
export HF_HUB_ENABLE_HF_TRANSFER=0                       # hf_transfer hangs on this cluster
export WANDB_MODE="${WANDB_MODE:-online}"; export WANDB_DIR="$SCRATCH/wandb"  # ~/.netrc creds; egress works
mkdir -p "$OPENPI_DATA_HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR" "$WANDB_DIR" \
         "$SCRATCH/slurm_logs" "$SCRATCH/checkpoints"

# --- requeue on the pre-timeout signal: re-queue this same job, which then resumes from checkpoint ---
requeue_handler() {
    echo "=== [USR1] approaching time limit $(date); requeuing job $SLURM_JOB_ID ==="
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
trap requeue_handler USR1

NGPU="${SLURM_GPUS_ON_NODE:-8}"
echo "=== restart $(date) | job=$SLURM_JOB_ID restarts=${SLURM_RESTART_COUNT:-0} gpus=$NGPU ==="
nvidia-smi -L

# --- preflight: scrubbed periodically purges the uv-cache, leaving dangling symlinks in the venv
# (import fails before training starts). Self-heal so a requeue doesn't die on a stale env. ---
if ! uv run python -c "import openpi.training.config" >/dev/null 2>&1; then
  echo "=== env broken (likely purged uv-cache); repairing: uv sync --reinstall $(date) ==="
  uv sync --reinstall
fi

# --- norm stats: compute once (cached under assets/), reused on every requeue ---
NORM_JSON="assets/pi05_yam_bimanual/allenai/MolmoAct2-BimanualYAM-Dataset/norm_stats.json"
if [ ! -f "$NORM_JSON" ]; then
  echo "=== computing norm stats $(date) ==="
  uv run scripts/compute_norm_stats.py --config-name pi05_yam_bimanual --max-frames 200000
fi

# --- resume if a checkpoint already exists for this exp, else start fresh ---
CKPT_DIR="$SCRATCH/checkpoints/pi05_yam_bimanual/$EXP"
if ls -d "$CKPT_DIR"/*/ >/dev/null 2>&1; then
  RESUME_FLAG="--resume"; echo "=== resuming from $CKPT_DIR ==="
else
  RESUME_FLAG="--overwrite"; echo "=== fresh start ==="
fi

# --- launch training in the background so the USR1 trap can fire during `wait` ---
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run python scripts/train.py pi05_yam_bimanual \
    --exp-name="$EXP" \
    --model.action-horizon=30 \
    --fsdp-devices=1 \
    --checkpoint-base-dir="$SCRATCH/checkpoints" \
    $RESUME_FLAG &
TRAIN_PID=$!
wait "$TRAIN_PID"
RC=$?
echo "=== training exited rc=$RC $(date) ==="
exit $RC
