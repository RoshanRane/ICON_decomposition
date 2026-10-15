#!/bin/bash
#SBATCH --job-name=08-eval-ood-persubject
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-01:00
#SBATCH --array=0-4
#SBATCH --output=_slurm/%x_%a.out
#SBATCH --error=_slurm/%x_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Per-subject predictions on the 6 OOD-feasible concepts' OOD/random-control sets, needed
# for the stratified (age-bin) bootstrap test of ΔMAE -- see
# 08_export_ood_persubject_predictions.py and 08_bootstrap_delta_mae.py.
# array index = trial_idx (0..4); each task loads that trial's checkpoint once and runs
# inference across all 6 concepts x 2 conditions (12 h5 files).
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_08-eval-ood-persubject.sh      → normal run
#   bash script_08-eval-ood-persubject.sh -d   → debug run (tail trial_0's log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} "$0" | awk '{print $NF}')
    echo "Submitted job array ${JOB_ID}"
    if [[ "$1" == "-d" ]]; then
        LOG="_slurm/08-eval-ood-persubject_0.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    fi
    exit 0
fi

scontrol show job $SLURM_JOB_ID
pwd

cd "${SLURM_SUBMIT_DIR}"

icon_activate "$ICON_ENV"
echo "Python: $(which python)"

TRIAL_IDX=$SLURM_ARRAY_TASK_ID
echo "[$(date)] trial_idx=${TRIAL_IDX}: running per-subject OOD/random-control inference"
python 08_export_ood_persubject_predictions.py "${TRIAL_IDX}"
echo "[$(date)] Done trial_idx=${TRIAL_IDX}"
