# Sourced by the mode_fdp_*.sbatch jobs (scripts/labeler/mode_all_shots.py, runbook
# docs/labeler/mode_fdp_allshots.md): one run root and omnimode's paths under it.
# The OMNIMODE_* paths are forced, not defaulted, so a job never reads or writes another
# omnimode tree. omnimode's sealed lists are for its own paper and do not bind these labels
# (owner, 2026-12-01): OMNIMODE_SEAL_OFF=1 turns its held-out and quarantine refusals off. The
# seal's other override variables are unset (an exported OMNIMODE_ACCESS or OMNIMODE_UNSEALED
# never reaches a job).
# mode_all_shots.omnimode_env() sets the same paths for the login-node commands.
REPO="${REPO:-/scratch/gpfs/EKOLEMEN/nc1514/FusionAIHub}"
export LABELER_ROOT="${LABELER_ROOT:-$REPO/.cache/labeler}"
export MODE_FDP_MODE="${MODE_FDP_MODE:-surrogate}"
if [ -z "${MODE_FDP_ROOT:-}" ]; then
    if [ "$MODE_FDP_MODE" = "surrogate" ]; then
        export MODE_FDP_ROOT="$LABELER_ROOT/mode_fdp_surrogate"
    else
        export MODE_FDP_ROOT="$LABELER_ROOT/mode_fdp"
    fi
else
    export MODE_FDP_ROOT
fi
if [ -z "${OMNIMODE_REPO:-}" ]; then
    if [ -d "/scratch/gpfs/EKOLEMEN/nc1514/omnimode" ]; then
        export OMNIMODE_REPO="/scratch/gpfs/EKOLEMEN/nc1514/omnimode"
    else
        export OMNIMODE_REPO="/scratch/gpfs/EKOLEMEN/nc1514/integratedmode"
    fi
else
    export OMNIMODE_REPO
fi
export OMNIMODE_DATA="$MODE_FDP_ROOT/omnimode"
export OMNIMODE_CORPUS="$MODE_FDP_ROOT/corpus"
export OMNIMODE_RAW_CACHE="$OMNIMODE_DATA/none/raw_cache"
export OMNIMODE_FEATURES="$OMNIMODE_DATA/none/features"
export OMNIMODE_LABELER_ROOT="$OMNIMODE_DATA/none/labeler"
export OMNIMODE_TOKEYE_WEIGHTS="$MODE_FDP_ROOT/tokeye/big_tf_unet_251210.pt"
export OMNIMODE_SURROGATE_WEIGHTS="${OMNIMODE_SURROGATE_WEIGHTS:-$MODE_FDP_ROOT/surrogate_ring}"
export SURROGATE_P_CONF="${SURROGATE_P_CONF:-0.55}"
unset OMNIMODE_ACCESS OMNIMODE_UNSEALED OMNIMODE_PROTOCOL
export OMNIMODE_SEAL_OFF=1
export HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "job ${SLURM_JOB_ID:-none}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} on $(hostname) at $(date -Is): mode $MODE_FDP_MODE, list ${LIST:-none}, root $MODE_FDP_ROOT, omnimode $OMNIMODE_REPO ($(git -C "$OMNIMODE_REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
