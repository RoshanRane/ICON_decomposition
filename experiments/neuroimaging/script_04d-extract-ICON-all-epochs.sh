#!/bin/bash
#SBATCH --job-name=extract-icon-all-epochs
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-02:00
#SBATCH --output=_slurm/%x_%a.out
#SBATCH --error=_slurm/%x_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Computes the ICON scores (03_runDeepRepViz.py -m icon on the hold-out set; written to
# deeprepvizlog/<ckpt>/metametadata.json) for EVERY saved epoch checkpoint of one trial, one array task per
# checkpoint. These per-epoch scores feed the training-dynamics panel of the diagnostics figure
# (05_show_results.ipynb, trial_1, epochs 0/13/97). Requires the age config to have been trained with save_top_k=-1
# (as configs/ukbb-n10k_age__SFCN__age.py does) so that all epoch checkpoints exist.
#
# ---------- configuration — override via env vars at submission time ----------
# Example (trial_1; this launcher sizes the array itself):
#   CONFIG_FILTER=ukbb-n10k_age__SFCN__age TRIAL_FILTER=trial_1 bash script_04d-extract-ICON-all-epochs.sh
CONFIG_FILTER="${CONFIG_FILTER:-ukbb-n10k_age__SFCN__age}"
TRIAL_FILTER="${TRIAL_FILTER:-trial_1}"
CONCEPTS_TABLE="${CONCEPTS_TABLE:-dataset/concepts_n40k_confounds.csv}"
# ------------------------------------------------------------------------------

# [Debug launcher] Run directly (not via sbatch) to test against the first checkpoint:
#   bash script_04d-extract-ICON-all-epochs.sh      → submit full array
#   bash script_04d-extract-ICON-all-epochs.sh -d   → submit array=0-0 and tail log
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    N=$(ls "output/${CONFIG_FILTER}/${TRIAL_FILTER}/checkpoints/"*.ckpt | wc -l)
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-0 --export=ALL,ICON_DEBUG=1 "$0" | awk '{print $NF}')
        echo "Submitted debug job ${JOB_ID} (array=0-0)"
        LOG="_slurm/extract-icon-all-epochs_0.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} --array=0-$((N-1)) "$0"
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

# ---- Build sorted checkpoint list for this config/trial ----
CKPT_DIR="output/${CONFIG_FILTER}/${TRIAL_FILTER}/checkpoints"
mapfile -t CKPTS < <(ls "${CKPT_DIR}"/*.ckpt | sort -V)
N_CKPTS=${#CKPTS[@]}

CKPT="${CKPTS[${SLURM_ARRAY_TASK_ID}]}"
CKPT_NAME=$(basename "${CKPT%.ckpt}")   # e.g. epoch=5-MeanAbsoluteError_val=8.12

echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID}/${N_CKPTS}: config=${CONFIG_FILTER}, trial=${TRIAL_FILTER}, ckpt=${CKPT_NAME}"

# ---- Skip if deeprepvizlog directory already exists for this checkpoint ----
DRVLOG_DIR="output/${CONFIG_FILTER}/${TRIAL_FILTER}/deeprepvizlog/${CKPT_NAME}"
if [ -d "${DRVLOG_DIR}" ]; then
    echo "[SKIP] deeprepvizlog already exists: ${DRVLOG_DIR}"
    exit 0
fi

# ---- Extract epoch number to build an exact single-checkpoint regex ----
# The trailing '-' prevents epoch=1 from matching epoch=10, epoch=12, etc.
EPOCH=$(echo "${CKPT_NAME}" | grep -oP 'epoch=\K[0-9]+')

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

python 03_runDeepRepViz.py \
    -cf "${CONFIG_FILTER}" \
    -tf "${TRIAL_FILTER}" \
    -ckf "epoch=${EPOCH}-.*" \
    -ud holdout \
    -l '[]' \
    -m icon \
    -g '[0]' \
    -j 5 \
    -v 1 \
    -c "${CONCEPTS_TABLE}" \
    $DEBUG_FLAG

echo "[$(date)] Done — ICON extracted for epoch=${EPOCH} of ${CONFIG_FILTER}/${TRIAL_FILTER}"
