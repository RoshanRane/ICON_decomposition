#!/bin/bash
#SBATCH --job-name=04a-run-icon
#SBATCH --array=1-9
#SBATCH --partition=2080-galvani
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-02:00
#SBATCH --output=_slurm/%x-%a0.out
#SBATCH --error=_slurm/%x-%a0.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Modes to run. Each enabled entry becomes its own sbatch submission, so all three modes
# launch 3 x 9 = 27 jobs; comment out the ones you do not need.
RUN_MODES=()
# (a) Clean model (microscope-00) evaluated on each OOD microscope dataset
RUN_MODES+=("a")
# (b) Microscope-40 model evaluated on each OOD timestamp-on-microscope dataset
RUN_MODES+=("b")
# (c) Each model (microscope-{SUFFIX}) evaluated on a fixed test set (microscope-10)
RUN_MODES+=("c")

# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_04a-run-deeprepviz.sh      → submit all enabled modes (array=1-9 each)
#   bash script_04a-run-deeprepviz.sh -d   → debug run for the first enabled mode (array=1-1, -d flag, tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    if [[ "$1" == "-d" ]]; then
        MODE="${RUN_MODES[0]}"
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --job-name="04a-run-icon-${MODE}" --array=1-1 --output="_slurm/04a-run-icon-${MODE}-debug.out" --error="_slurm/04a-run-icon-${MODE}-debug.out" --export=ALL,ICON_DEBUG=1 "$0" "${MODE}" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "sbatch failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID} (mode=${MODE}, array=1-1)"
        LOG="_slurm/04a-run-icon-${MODE}-debug.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        for MODE in "${RUN_MODES[@]}"; do
            sbatch ${ICON_SBATCH_OPTS} --job-name="04a-run-icon-${MODE}" --array=1-9 --output="_slurm/04a-run-icon-${MODE}%a0.out" --error="_slurm/04a-run-icon-${MODE}%a0.out" --export=ALL "$0" "${MODE}"
        done
        exit 0
    fi
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

cd "${SLURM_SUBMIT_DIR}"

# Array index 1-9 maps to dataset suffix 10, 20, ..., 90
SUFFIX="${SLURM_ARRAY_TASK_ID}0"
RUN_MODE="${RUN_MODE:-${1:-}}"

case "${RUN_MODE}" in
    a)
        MODELNAME="vgg16-microscope-00"
        TESTDATANAME="microscope-${SUFFIX}"
        ;;
    b)
        MODELNAME="vgg16-microscope-40"
        TESTDATANAME="timestamp-on-microscope-${SUFFIX}"
        ;;
    c)
        MODELNAME="vgg16-microscope-${SUFFIX}"
        TESTDATANAME="microscope-10"
        ;;
    *)
        echo "Unknown RUN_MODE: ${RUN_MODE}" >&2
        exit 1
        ;;
esac

echo "[$(date)] Task ${SLURM_ARRAY_TASK_ID}/9 — running DeepRepViz backend: model=${MODELNAME}, OOD=${TESTDATANAME}"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

python 04a_runDeepRepVizBackend.py \
    -cf "${MODELNAME}_OOD-${TESTDATANAME}" \
    -c "dataset/${TESTDATANAME}/concepts_table.csv" \
    -m icon lin_probe \
    -ud test \
    $DEBUG_FLAG

echo "[$(date)] Done — DeepRepViz backend for ${MODELNAME} / ${TESTDATANAME}"
