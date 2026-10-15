#!/bin/bash
#SBATCH --job-name=02-train
#SBATCH --array=0-9
#SBATCH --partition=a100-galvani
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=02-00:00
#SBATCH --output=_slurm/%x-%a0.out
#SBATCH --error=_slurm/%x-%a0.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_02-train.sh      → full run (array=0-9)
#   bash script_02-train.sh -d   → debug run (array=0-0, tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-0 "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "sbatch failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID} (array=0-0)"
        LOG="_slurm/02-train-00.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} "$0"
    fi
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate fhhi conda environment
icon_activate "$FHHI_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

# Array index 0-9 maps to configs: microscope-00, microscope-10, ..., microscope-90
CONFIG_IDX=$(printf "%02d" $((SLURM_ARRAY_TASK_ID * 10)))
# FHHI_REPO (the pinned medical-ai-safety fork) comes from experiments/_env.sh
DATASET_PATH="${SLURM_SUBMIT_DIR}/dataset/"   # absolute: training runs from inside ${FHHI_REPO}
CONFIG_FILE="${FHHI_REPO}/config_files/training/icon/vgg16_microscope-${CONFIG_IDX}.yaml"
# The training yamls in the fork carry 'batch_size: 64'; all reported models were trained with 128
# (the only '64' in these yamls is that key, so the substitution below touches nothing else).
BATCH_SIZE=128

echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID}/9 — training vgg16-microscope-${CONFIG_IDX}"

# Fill in the dataset / checkpoint placeholders and the batch size, then train
PATCHED_CONFIG="${TMPDIR:-/tmp}/vgg16_microscope-${CONFIG_IDX}.yaml"
sed \
    -e "s|ICON_DATASET_PATH|${DATASET_PATH%/}|g" \
    -e "s|FHHI_MODEL_SAVEDIR|${FHHI_REPO}/model_checkpoints|g" \
    -e "s|^batch_size: 64\$|batch_size: ${BATCH_SIZE}|" \
    "${CONFIG_FILE}" > "${PATCHED_CONFIG}"

echo "Patched config:"
cat "${PATCHED_CONFIG}"

cd "${FHHI_REPO}"
python -m model_training.start_training \
    --config_file "${PATCHED_CONFIG}" \
    --device cuda:0

rm -f "${PATCHED_CONFIG}"
echo "[$(date)] Done — vgg16-microscope-${CONFIG_IDX} training complete"
