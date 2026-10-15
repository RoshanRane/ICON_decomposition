#!/bin/bash
#SBATCH --job-name=07b-infer-reference
#SBATCH --array=0-4
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-01:00
#SBATCH --output=_slurm/%x_%a.out
#SBATCH --error=_slurm/%x_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Per-participant reference predictions of the brain-age model on the fixed test set, one array task per trial
# (0..4); see sfcn_infer_cxai.py. They are the input of the conditional independence test (script_07-run-CIT.sh),
# so run this script before it. Output: output/ukbb-n10k_age__SFCN__age/trial_{t}/predictions_ukbb-n5k_age-non-healthy_cxai.csv
# (participant-level, never released). An existing file is kept; pass OVERWRITE=1 to regenerate it.
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_07b-infer-reference-predictions.sh      -> normal run (array 0-4)
#   bash script_07b-infer-reference-predictions.sh -d   -> submit trial 0 only and tail its log
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-0 "$0" | awk '{print $NF}')
        echo "Submitted debug job ${JOB_ID} (array=0-0)"
        LOG="_slurm/07b-infer-reference_0.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} "$0"
    fi
fi

scontrol show job $SLURM_JOB_ID
icon_activate "$ICON_ENV"
cd "${SLURM_SUBMIT_DIR}"

OVERWRITE_FLAG=""
[[ "${OVERWRITE:-0}" == "1" ]] && OVERWRITE_FLAG="--overwrite"

echo "[$(date)] reference predictions, trial=${SLURM_ARRAY_TASK_ID}"
python sfcn_infer_cxai.py --trials "${SLURM_ARRAY_TASK_ID}" $OVERWRITE_FLAG
echo "[$(date)] Done: trial=${SLURM_ARRAY_TASK_ID}"
