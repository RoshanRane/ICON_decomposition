#!/bin/bash
#SBATCH --job-name=03-extract-acts
#SBATCH --array=0-4
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-08:00
#SBATCH --output=_slurm/%x-%a0.out
#SBATCH --error=_slurm/%x-%a0.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Each entry: "{h5_name}__{MODEL_NAME}__{LABEL}[:{trials_filter}[:{ckpts_filter}]]"
# trials_filter defaults to "trial_*" (all trials) when omitted.
# ckpts_filter defaults to "best" when omitted; use ".*" for all checkpoints (epoch-by-epoch).
# Examples:
#   "ukbb-n10k_age__SFCN__age"                      → all trials, best ckpt
#   "ukbb-n10k_age__SFCN__age:trial_0"              → trial_0 only, best ckpt
#   "ukbb-n10k_age__SFCN__age:trial_0:.*"           → trial_0, all epoch checkpoints
#   "ukbb-n10k_age__SFCN__age:trial_[01]:best"      → trial_0 and trial_1, best ckpt
CONFIGS=(
    "ukbb-n10k_age__SFCN__age"
    "ukbb-n8k_alc-sex-r23__SFCN__alc"
    "ukbb-n8k_alc-sex-r23__ResNet18__alc"
    "ukbb-n8k_alc-sex-r00__SFCN__alc"
    "ukbb-n8k_alc-sex-r00__ResNet18__alc"
)

# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_03-extract-activations.sh      → full run (array sized to CONFIGS)
#   bash script_03-extract-activations.sh -d   → debug run (array=0-0, -d flag, tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-0 --export=ALL,ICON_DEBUG=1 "$0" | awk '{print $NF}')
        echo "Submitted debug job ${JOB_ID} (array=0-0)"
        LOG="_slurm/03-extract-acts-00.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} --array=0-$((${#CONFIGS[@]}-1)) "$0"
    fi
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

cd "${SLURM_SUBMIT_DIR}"

CONFIG_ENTRY="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
CONFIG="${CONFIG_ENTRY%%:*}"                              # everything before first colon
_REST="${CONFIG_ENTRY#*:}"                               # everything after first colon
TRIALS_FILTER="${_REST%%:*}"                             # up to second colon
CKPTS_FILTER="${_REST#*:}"                               # after second colon
[[ "${TRIALS_FILTER}" == "${CONFIG_ENTRY}" ]] && TRIALS_FILTER="trial_*"  # no colon → default
[[ "${CKPTS_FILTER}"  == "${_REST}"        ]] && CKPTS_FILTER="best"      # only one colon → default

echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID} — extracting activations: config=${CONFIG}, trials=${TRIALS_FILTER}, ckpts=${CKPTS_FILTER}"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

python 03_runDeepRepViz.py \
    -cf "${CONFIG}" \
    -tf "${TRIALS_FILTER}" \
    -ckf "${CKPTS_FILTER}" \
    -g '[0]' \
    -ud holdout \
    --save_acts \
    $DEBUG_FLAG

echo "[$(date)] Done — activations extracted for ${CONFIG}"
