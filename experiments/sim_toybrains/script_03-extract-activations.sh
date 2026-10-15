#!/bin/bash
#SBATCH --job-name=03-get-acts
#SBATCH --partition=2080-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-06:00
#SBATCH --output=_slurm/%x.out
#SBATCH --error=_slurm/%x.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Runs after all desired script_02-train.sh trials have completed. Extracts activations +
# gradients for the checkpoint of every (dataset, model, trial) combo found under output/.
# (script_03-extract-activations_array.sh does the same, one SLURM array task per scenario.)
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_03-extract-activations.sh      → full run (all trained checkpoints)
#   bash script_03-extract-activations.sh -d   → debug run (2 random checkpoints, tails log)
#   DATASET_FILTER="*mypattern*" bash script_03-extract-activations.sh → scoped run (only
#     matching dataset dirs). IMPORTANT when re-running against a subset of scenarios: the
#     unmodified run_deeprepviz_logger()/on_save_checkpoint() path OVERWRITES metametadata.json
#     with only {"metrics": ...} (not a merge) -- running this unscoped against an
#     already-fully-processed checkpoint (steps 3+4 already done) would destroy its existing
#     act_metrics/ground_truth sections. Scope DATASET_FILTER to just the checkpoints that
#     actually need (re-)extracting.
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    DATASET_FILTER="${DATASET_FILTER:-toybrains_*}"
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --job-name="03-get-acts-debug" --output="_slurm/03-get-acts-debug.out" --error="_slurm/03-get-acts-debug.out" --export=ALL,ICON_DEBUG=1,DATASET_FILTER="${DATASET_FILTER}" "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "[ERROR] job submission failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID}"
        LOG="_slurm/03-get-acts-debug.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        exec sbatch ${ICON_SBATCH_OPTS} --export=ALL,DATASET_FILTER="${DATASET_FILTER}" "$0"
    fi
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

echo "[$(date)] Extracting activations + gradients for checkpoints matching filter: ${DATASET_FILTER:-toybrains_*}"

python 03_extract_activations.py --dataset_filter "${DATASET_FILTER:-toybrains_*}" $DEBUG_FLAG

echo "[$(date)] Done"
