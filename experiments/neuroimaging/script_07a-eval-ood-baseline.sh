#!/bin/bash
#SBATCH --job-name=07a-eval-baseline
#SBATCH --array=0-4
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-01:00
#SBATCH --output=_slurm/%x_%a.out
#SBATCH --error=_slurm/%x_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Baseline of the OOD validation (Table 1): evaluates the brain-age model on the standard fixed test set
# (cfg.H5_HOLD_FILE = dataset/test/ukbb-n5k_age-non-healthy.h5), one array task per trial (0..4).
# 02b_runDLpipeline.py --holdout_only picks, per trial, the checkpoint with the lowest loss_holdout among
# deeprepvizlog/*/metametadata.json -- the same checkpoint that script_06-eval-ood.sh and the ICON/probe scores use --
# and writes output/ukbb-n10k_age__SFCN__age/trial_{t}/holdout_results_pinned.json
# (the "pinned" baseline read by 06_validate_CXAI.ipynb; mean MAE 2.89 years / R2 0.750 over the 5 trials).
# Run it after script_04-run-backend.sh and before/alongside script_06-eval-ood.sh.
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_07a-eval-ood-baseline.sh      -> normal run (array 0-4)
#   bash script_07a-eval-ood-baseline.sh -d   -> submit trial 0 only and tail its log
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-0 "$0" | awk '{print $NF}')
        echo "Submitted debug job ${JOB_ID} (array=0-0)"
        LOG="_slurm/07a-eval-baseline_0.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} "$0"
    fi
fi

scontrol show job $SLURM_JOB_ID
icon_activate "$ICON_ENV"
cd "${SLURM_SUBMIT_DIR}"

TRIAL_IDX=${SLURM_ARRAY_TASK_ID}
echo "[$(date)] baseline hold-out evaluation, trial=${TRIAL_IDX}"

python 02b_runDLpipeline.py \
    configs/ukbb-n10k_age__SFCN__age.py \
    --holdout_only \
    --trial_idx ${TRIAL_IDX} \
    --out_filename holdout_results_pinned.json

echo "[$(date)] Done: trial=${TRIAL_IDX}"
