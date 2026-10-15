#!/bin/bash
#SBATCH --job-name=02-train
#SBATCH --array=0-2
#SBATCH --partition=2080-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-08:00
#SBATCH --output=_slurm/%x-%A_%a.out
#SBATCH --error=_slurm/%x-%A_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Submits one array job per CV trial for a SINGLE config (matches neuroimaging's script_02b-train.sh
# pattern). To train the full 6-scenario x 5-architecture grid (30 configs), submit once per config file:
#   for cfg in configs/*__SimpleCNN_*.py; do CONFIG_FILE="$cfg" bash script_02-train.sh; done
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   CONFIG_FILE=configs/xxx__SimpleCNN_2048-512.py bash script_02-train.sh      → full run (array=0-{N_FOLD-1})
#   CONFIG_FILE=configs/xxx__SimpleCNN_2048-512.py bash script_02-train.sh -d  → debug run (array=0-0, tails log)
# The default debug config is the scenario that `bash script_01-prepare-data.sh -d` generates (the first
# EFFECTS_COMBO entry of 01_prepare_data.py). The debug data-prep does not write training configs, so run
# `python configs/_generate_train_configs.py` once before the debug training run.
DEFAULT_DEBUG_CONFIG="configs/con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y065_c2y070_Xy050_err3__SimpleCNN_2048-512.py"

if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    CONFIG_FILE="${CONFIG_FILE:-$DEFAULT_DEBUG_CONFIG}"
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-0 --export=ALL,CONFIG_FILE="${CONFIG_FILE}",ICON_DEBUG=1 "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "[ERROR] job submission failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID} (config=${CONFIG_FILE}, array=0-0)"
        LOG="_slurm/02-train-${JOB_ID}_0.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        # number of CV trials = Config.N_FOLD of the config file (read as text, so that no python
        # environment has to be active on the submit host)
        N_FOLD=$(sed -nE 's/^[[:space:]]*N_FOLD[[:space:]]*=[[:space:]]*([0-9]+).*/\1/p' "${CONFIG_FILE}" | head -1)
        if [[ -z "${N_FOLD}" ]]; then
            echo "[ERROR] could not read N_FOLD from ${CONFIG_FILE}" >&2
            exit 1
        fi
        exec sbatch ${ICON_SBATCH_OPTS} --array=0-$((N_FOLD-1)) --export=ALL,CONFIG_FILE="${CONFIG_FILE}" "$0"
    fi
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo "Config file: ${CONFIG_FILE}"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID} — training trial_${SLURM_ARRAY_TASK_ID} of ${CONFIG_FILE}"

python 02_train.py "${CONFIG_FILE}" --trial_idx "${SLURM_ARRAY_TASK_ID}" --gpus 0 $DEBUG_FLAG

echo "[$(date)] Done — trial_${SLURM_ARRAY_TASK_ID} of ${CONFIG_FILE}"
