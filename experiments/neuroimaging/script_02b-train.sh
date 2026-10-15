#!/bin/bash
#SBATCH --job-name=02b-train
#SBATCH --array=0-4
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=02-00:00
#SBATCH --output=_slurm/%x_t%a.out
#SBATCH --error=_slurm/%x_t%a.out
#SBATCH --open-mode=truncate

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Usage
# -----
# Default run: array 0-4 = 5 CV trials. The array size is also the number of CV folds
# (N_CV_TRIALS = SLURM_ARRAY_TASK_MAX + 1, so each validation fold holds 1/N_CV_TRIALS of the data).
#   CONFIG_FILE=configs/ukbb-n10k_age__SFCN__age.py bash script_02b-train.sh
#   CONFIG_FILE=configs/ukbb-n8k_alc-sex-r23__ResNet18__alc.py bash script_02b-train.sh

# Modified run with CV trials = 3 then use the sbatch command instead as follows:
#   sbatch ${ICON_SBATCH_OPTS} --array=0-2 --job-name=02b-train-ukbb-n10k_age__SFCN__age     --export=ALL,CONFIG_FILE=configs/ukbb-n10k_age__SFCN__age.py     script_02b-train.sh
#   sbatch ${ICON_SBATCH_OPTS} --array=0-2 --job-name=02b-train-ukbb-n8k_alc-sex-r23__SFCN__alc     --export=ALL,CONFIG_FILE=configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py     script_02b-train.sh
#   sbatch ${ICON_SBATCH_OPTS} --array=0-2 --job-name=02b-train-ukbb-n8k_alc-sex-r23__ResNet18__alc --export=ALL,CONFIG_FILE=configs/ukbb-n8k_alc-sex-r23__ResNet18__alc.py script_02b-train.sh
# Log: _slurm/02b-train-{config_name}_{trial_idx}.out
#
# Debug run (array=0-0, 5 epochs, 100 samples, streams log live):
#   bash script_02b-train.sh -d                                                          # uses DEFAULT_DEBUG_CONFIG
#   CONFIG_FILE=configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py bash script_02b-train.sh -d  # explicit config

DEFAULT_DEBUG_CONFIG="configs/ukbb-n10k_age__SFCN__age.py"
# DEFAULT_DEBUG_CONFIG="configs/ukbb-n8k_alc-sex-r23__ResNet18__alc.py"
# DEFAULT_DEBUG_CONFIG="configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py"
# DEFAULT_DEBUG_CONFIG="configs/ukbb-n8k_alc-sex-r00__SFCN__alc.py"

# [Debug launcher] Run directly (not via sbatch) to submit and tail the log
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    : "${CONFIG_FILE:=${DEFAULT_DEBUG_CONFIG}}"
    CONFIG_STEM=$(basename "${CONFIG_FILE%.py}")
    JOB_NAME="02b-train-${CONFIG_STEM}"
    if [[ "$1" == "-d" ]]; then
        LOG="_slurm/${JOB_NAME}_t0.out"
        sbatch ${ICON_SBATCH_OPTS} --array=0-0 \
               --job-name="${JOB_NAME}" \
               --output="${LOG}" \
               --error="${LOG}" \
               --export=ALL,CONFIG_FILE="${CONFIG_FILE}",ICON_DEBUG=1 \
               "$0"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} --job-name="${JOB_NAME}" \
                    --output="_slurm/${JOB_NAME}_t%a.out" \
                    --error="_slurm/${JOB_NAME}_t%a.out" \
                    "$0"
    fi
fi

# ---- SLURM job body ----

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

cd "${SLURM_SUBMIT_DIR}"

if [[ -z "${CONFIG_FILE}" ]]; then
    echo "[ERROR] CONFIG_FILE is not set. Pass it via --export=ALL,CONFIG_FILE=configs/....py"
    exit 1
fi

N_CV_TRIALS=$(( SLURM_ARRAY_TASK_MAX + 1 ))
echo "[$(date)] Trial ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_MAX} — config=${CONFIG_FILE} (N_CV_TRIALS=${N_CV_TRIALS})"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

HOLDOUT_ONLY_FLAG=""
[[ "${HOLDOUT_ONLY:-0}" == "1" ]] && HOLDOUT_ONLY_FLAG="--holdout_only"

python 02b_runDLpipeline.py \
    "${CONFIG_FILE}" \
    -g '[0]' \
    --holdout_test \
    --trial_idx "${SLURM_ARRAY_TASK_ID}" \
    --n_cv_trials "${N_CV_TRIALS}" \
    $DEBUG_FLAG \
    $HOLDOUT_ONLY_FLAG

echo "[$(date)] Done — $(basename ${CONFIG_FILE%.py}) trial ${SLURM_ARRAY_TASK_ID} complete"
