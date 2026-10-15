#!/bin/bash
#SBATCH --job-name=01-gen-data_micro+time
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
#   bash script_01b-gen-data_micro+time.sh      → full run (array=1-9)
#   bash script_01b-gen-data_micro+time.sh -d   → debug run (array=1-1, tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=1-1 "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "sbatch failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID} (array=1-1)"
        LOG="_slurm/01-gen-data_micro+time-10.out"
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

# Array index 1-9 maps to p_artifact_to_artifact 0.10, 0.20, ..., 0.90
# Produces directories: dataset/timestamp-on-microscope-10, ..., dataset/timestamp-on-microscope-90
# Base dataset is microscope-40 (40% microscope artifact prevalence)
P_VALUE=$(printf "%.2f" "$(echo "${SLURM_ARRAY_TASK_ID} / 10" | bc -l)")
# FHHI_REPO (the pinned medical-ai-safety fork) comes from experiments/_env.sh
DATASET_PATH="${SLURM_SUBMIT_DIR}/dataset/"   # absolute: the generator runs from inside ${FHHI_REPO}
OUTPUT_DIR="${DATASET_PATH}timestamp-on-microscope-${SLURM_ARRAY_TASK_ID}0/"

echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID}/9 — generating timestamp-on-microscope-${SLURM_ARRAY_TASK_ID}0 (p_artifact_to_artifact=${P_VALUE})"

cd "${FHHI_REPO}"
python generate_attacked_dataset.py \
    --dataset_name isic \
    --dataset_path "${DATASET_PATH}microscope-40/" \
    --output_dir "${OUTPUT_DIR}" \
    --attacked_artifact microscope \
    --artifact_type timestamp \
    --p_artifact_to_artifact "${P_VALUE}"

echo "[$(date)] Done — output at ${OUTPUT_DIR}/"
