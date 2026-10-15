#!/bin/bash
#SBATCH --job-name=01-gen-data_micro
#SBATCH --array=1-9
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=50
#SBATCH --mem=100G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-04:00
#SBATCH --output=_slurm/%x-%a0.out
#SBATCH --error=_slurm/%x-%a0.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_01a-gen-data_micro.sh      → full run (array=1-9)
#   bash script_01a-gen-data_micro.sh -d   → debug run (array=1-1, tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=1-1 "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "sbatch failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID} (array=1-1)"
        LOG="_slurm/01-gen-data_micro-10.out"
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

# Array index 1-9 maps to p_artifact 0.10, 0.20, ..., 0.90
# Produces directories: dataset/microscope-10, ..., dataset/microscope-90
P_VALUE=$(printf "%.2f" "$(echo "${SLURM_ARRAY_TASK_ID} / 10" | bc -l)")
# FHHI_REPO (the pinned medical-ai-safety fork) comes from experiments/_env.sh
DATASET_PATH="${SLURM_SUBMIT_DIR}/dataset/"   # absolute: the generator runs from inside ${FHHI_REPO}
OUTPUT_DIR="${DATASET_PATH}microscope-${SLURM_ARRAY_TASK_ID}0/"
echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID}/9 — generating microscope-${SLURM_ARRAY_TASK_ID}0 (p_artifact=${P_VALUE})"

cd "${FHHI_REPO}"
python generate_attacked_dataset.py \
    --dataset_name isic \
    --dataset_path "${DATASET_PATH}" \
    --output_dir "${OUTPUT_DIR}" \
    --attacked_classes 0 \
    --artifact_type microscope \
    --p_artifact "${P_VALUE}"

echo "[$(date)] Done — output at ${OUTPUT_DIR}/"
