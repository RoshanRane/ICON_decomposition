#!/bin/bash
#SBATCH --job-name=02a-hptune
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=02-00:00
#SBATCH --output=_slurm/%x.out
#SBATCH --error=_slurm/%x.out
#SBATCH --open-mode=truncate

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Usage
# -----
# Run Optuna hyperparameter search for one flat config.
#
# Submit:
#  CONFIG_FILE=configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py bash script_02a-hptune.sh 
#  CONFIG_FILE=configs/ukbb-n10k_age__SFCN__age.py bash script_02a-hptune.sh 
#  CONFIG_FILE=configs/ukbb-n8k_alc-sex-r23__ResNet18__alc.py bash script_02a-hptune.sh
#
# Debug (submits single job, 5 trials, 5 epochs each, streams log):
#   bash script_02a-hptune.sh -d
#   CONFIG_FILE=configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py bash script_02a-hptune.sh -d

DEFAULT_DEBUG_CONFIG="configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py"
N_TRIALS=50

# [Debug launcher] Run directly (not via sbatch) to submit and tail the log
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    : "${CONFIG_FILE:=${DEFAULT_DEBUG_CONFIG}}"
    CONFIG_STEM=$(basename "${CONFIG_FILE%.py}")
    JOB_NAME="02a-hptune-${CONFIG_STEM}"
    if [[ "$1" == "-d" ]]; then
        LOG="_slurm/${JOB_NAME}.out"
        sbatch ${ICON_SBATCH_OPTS} --job-name="${JOB_NAME}" \
               --output="${LOG}" \
               --error="${LOG}" \
               --export=ALL,CONFIG_FILE="${CONFIG_FILE}",ICON_DEBUG=1 \
               "$0"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} --job-name="${JOB_NAME}" \
                    --output="_slurm/${JOB_NAME}.out" \
                    --error="_slurm/${JOB_NAME}.out" \
                    "$0"
    fi
fi

# ---- SLURM job body ----

scontrol show job $SLURM_JOB_ID
pwd

icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

cd "${SLURM_SUBMIT_DIR}"

if [[ -z "${CONFIG_FILE}" ]]; then
    echo "[ERROR] CONFIG_FILE is not set."
    exit 1
fi

echo "[$(date)] Hyperparameter tuning — config=${CONFIG_FILE}, n_trials=${N_TRIALS}"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

python 02a_hparam_tune.py \
    "${CONFIG_FILE}" \
    -g '[0]' \
    --n_trials "${N_TRIALS}" \
    $DEBUG_FLAG

echo "[$(date)] Done — hyperparameter tuning for $(basename ${CONFIG_FILE%.py}) complete"
