#!/bin/bash
#SBATCH --job-name=06-eval-ood
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-01:00
#SBATCH --output=_slurm/%x_%a.out
#SBATCH --error=_slurm/%x_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Evaluates every confound's OOD set AND its matched random control, for all 5 trials, on
# the checkpoint with the lowest loss_holdout among deeprepvizlog/*/metametadata.json (the one the
# ICON/probe scores were computed on; resolved inside 02b_runDLpipeline.py --holdout_only). The
# confound short-name list is read from dataset/test_OOD/_control_confound_names.txt, written by the
# OOD+random-control generation cell of 06_validate_CXAI.ipynb -- run that cell first. The
# un-shifted baseline on the standard hold-out set is evaluated by script_07a-eval-ood-baseline.sh.
#
# task_id = (conf_idx * 5 + trial_idx) * 2 + is_rc   (is_rc: 0=OOD, 1=random control)

CONF_LIST_FILE="dataset/test_OOD/_control_confound_names.txt"

# Self-submit if not in SLURM: size the array from the confound-name file.
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ ! -f "$CONF_LIST_FILE" ]]; then
        echo "ERROR: $CONF_LIST_FILE not found -- run the notebook's OOD+random-control generation cell first"
        exit 1
    fi
    N_CONF=$(grep -c . "$CONF_LIST_FILE")
    N_TASKS=$(( N_CONF * 5 * 2 ))
    JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-$((N_TASKS-1)) "$0" | awk '{print $NF}')
    echo "Submitted array job ${JOB_ID} (${N_TASKS} tasks: ${N_CONF} confounds x 5 trials x 2 [ood,randomcontrol])"
    exit 0
fi

scontrol show job $SLURM_JOB_ID
icon_activate "$ICON_ENV"
cd "${SLURM_SUBMIT_DIR}"

mapfile -t CONF_NAMES < "$CONF_LIST_FILE"

TASK=${SLURM_ARRAY_TASK_ID}
IS_RC=$(( TASK % 2 ))
REST=$(( TASK / 2 ))
TRIAL_IDX=$(( REST % 5 ))
CONF_IDX=$(( REST / 5 ))
CONF_NAME="${CONF_NAMES[$CONF_IDX]}"

if [[ "$IS_RC" == "1" ]]; then
    H5_FILE=$(ls dataset/test_OOD/ukbb-n*_age-${CONF_NAME}-randomcontrol.h5 2>/dev/null | head -1)
    OUT_NAME="holdout_results_randcontrol_${CONF_NAME}.json"
else
    H5_FILE=$(ls dataset/test_OOD/ukbb-n*_age-${CONF_NAME}.h5 2>/dev/null | grep -v randomcontrol | head -1)
    OUT_NAME="holdout_results_ood_${CONF_NAME}.json"
fi

if [[ -z "$H5_FILE" ]]; then
    echo "ERROR: No h5 found for conf=${CONF_NAME} is_rc=${IS_RC}"
    exit 1
fi

echo "[$(date)] task=${TASK} conf=${CONF_NAME} trial=${TRIAL_IDX} is_rc=${IS_RC}"
echo "H5 file: ${H5_FILE}"

python 02b_runDLpipeline.py \
    configs/ukbb-n10k_age__SFCN__age.py \
    --holdout_only \
    --trial_idx ${TRIAL_IDX} \
    --holdout_file "${H5_FILE}" \
    --out_filename "${OUT_NAME}"

echo "[$(date)] Done: conf=${CONF_NAME} trial=${TRIAL_IDX} is_rc=${IS_RC}"
