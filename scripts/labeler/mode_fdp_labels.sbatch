#!/bin/bash
#SBATCH --job-name=mode-fdp-labels
#SBATCH --account=nstx-u
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gpfs/EKOLEMEN/nc1514/FusionAIHub/.cache/labeler/runs/slurm/%x_%A_%a.out
#SBATCH --error=/scratch/gpfs/EKOLEMEN/nc1514/FusionAIHub/.cache/labeler/runs/slurm/%x_%A_%a.out

# omnimode TokEye track finding (`omnimode batch --variant ermap-magrot`) on one list, one array
# task a slice shots[I::N]. When MODE_FDP_MODE=surrogate (default), immediately scores every
# candidate |n|=1-3 track with the 1.67M Causal RoPE-SwiGLU Ring Transformer ensemble
# (scripts/labeler/mode_fdp_surrogate.py) into B0.5-v6-a0.01-fzv6-surrogate-ring/.
# Submitted by mode_all_shots.py with --array=0-<N-1> for the whole list: never resubmit a subset.
#   LIST=... [LABEL_ARGS=--force] sbatch --array=0-9 scripts/labeler/mode_fdp_labels.sbatch
set -euo pipefail
source "${REPO:-/scratch/gpfs/EKOLEMEN/nc1514/FusionAIHub}/scripts/labeler/mode_fdp_env.sh"
cd "$OMNIMODE_REPO"
read -ra EXTRA <<< "${LABEL_ARGS:-}"
.venv/bin/python -I -m omnimode batch --shots-file "$LIST" --variant ermap-magrot \
    --task-index "${SLURM_ARRAY_TASK_ID:-0}" --task-count "${SLURM_ARRAY_TASK_COUNT:-1}" "${EXTRA[@]}"
if [ "$MODE_FDP_MODE" = "surrogate" ]; then
    RAW_STORE="$(.venv/bin/python -I -c '
from omnimode.config import Paths
from omnimode.frontend import config as FC
from omnimode.modes import pipeline
cfg = FC.frontend(FC.DEFAULT_FRONTEND)
print(pipeline.cache_dir(Paths.from_env(), None if pipeline.is_port(cfg) else cfg, variant="ermap-magrot"))
')"
    SURROGATE_STORE="$OMNIMODE_DATA/labels/B0.5-v6-a0.01-fzv6-surrogate-ring"
    cd "$REPO"
    export PYTHONPATH="$REPO/src"
    SURR_EXTRA=()
    for arg in "${EXTRA[@]+"${EXTRA[@]}"}"; do
        [ "$arg" = "--force" ] && SURR_EXTRA+=(--force)
    done
    "$REPO/.pixi/envs/labeler/bin/python" -u scripts/labeler/mode_fdp_surrogate.py \
        --shots-file "$LIST" \
        --raw-store "$RAW_STORE" \
        --out-store "$SURROGATE_STORE" \
        --corpus "$OMNIMODE_CORPUS" \
        --weights "$OMNIMODE_SURROGATE_WEIGHTS" \
        --p-conf "$SURROGATE_P_CONF" \
        --task-index "${SLURM_ARRAY_TASK_ID:-0}" \
        --task-count "${SLURM_ARRAY_TASK_COUNT:-1}" \
        "${SURR_EXTRA[@]+"${SURR_EXTRA[@]}"}"
fi
echo "finished at $(date -Is)"
