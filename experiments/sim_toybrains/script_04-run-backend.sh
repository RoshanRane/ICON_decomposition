#!/bin/bash
#SBATCH --job-name=04-run-backend
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-08:00
#SBATCH --output=_slurm/%x-%a.out
#SBATCH --error=_slurm/%x-%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Computes ICON (+ linear/SVM probe) relevance on the activations extracted in step 03.
# CPU-only and cheap to re-run -- rerun this alone (without redoing 02/03) whenever icon.py changes.
#
# Runs as a SLURM ARRAY, one checkpoint (one scenario x architecture x trial triple) per array
# task. The full n/q ablation sweep on a single checkpoint alone is ~2880 compute_metric() calls
# across 3 layers (~2-3h observed on 32 cores) -- a single serial job covering all ~90 checkpoints
# would need days and blow the 8h time limit long before finishing, so each array task narrows
# 04_run_backend.py's existing --dataset_filter/--models_filter/--trials_filter to exactly one
# checkpoint, selected by indexing into the sorted list of output/*/trial_*/deeprepvizlog/
# directories with SLURM_ARRAY_TASK_ID. No concurrency cap is set (no --array=0-N%K) -- the shared
# partition's own scheduler/fair-share naturally bounds how many run at once; that's expected, not
# a bug.
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_04-run-backend.sh      → full run (one array task per checkpoint, all found)
#   bash script_04-run-backend.sh -d   → debug run (array task 0 only, tails log, does not write metametadata.json)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    N_CKPTS=$(ls -d output/*__*/trial_*/deeprepvizlog/ 2>/dev/null | grep -v RawData | sort -u | wc -l)
    if [[ "$N_CKPTS" -eq 0 ]]; then
        echo "[ERROR] No checkpoint output directories found under output/*/trial_*/deeprepvizlog/ -- run steps 1-3 first." >&2
        exit 1
    fi
    if [[ "$1" == "-d" ]]; then
        JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} --array=0-0 --job-name="04-run-backend-debug" --output="_slurm/04-run-backend-debug_%a.out" --error="_slurm/04-run-backend-debug_%a.out" --export=ALL,ICON_DEBUG=1 "$0" | awk '{print $NF}')
        [[ -n "${JOB_ID}" ]] || { echo "[ERROR] job submission failed" >&2; exit 1; }
        echo "Submitted debug job ${JOB_ID} (array=0-0, checkpoint 1 of ${N_CKPTS})"
        LOG="_slurm/04-run-backend-debug_0.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    else
        echo "Submitting array=0-$((N_CKPTS-1)) (${N_CKPTS} checkpoints, one array task each, unthrottled)"
        exec sbatch ${ICON_SBATCH_OPTS} --array=0-$((N_CKPTS-1)) "$0"
    fi
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

# Isolate numba's JIT cache per array task. Without this, numba defaults to writing its cache
# into the shared package directory (.../site-packages/dcor/__pycache__/), which every array
# task's joblib workers (n_jobs=-1, so up to 32 processes each) all write to concurrently -- torn
# concurrent writes corrupt the cache index and crash worker processes with
# "_pickle.UnpicklingError: invalid load key" -> joblib.BrokenProcessPool. Confirmed this happened
# in 17/28 tasks (61%) of the first --array=0-89 submission before this fix. A few seconds of
# recompilation per task is the cost; correctness is the point.
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$NUMBA_CACHE_DIR"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

# Select this array task's single checkpoint by indexing into the same sorted enumeration used
# at submission time above (deterministic as long as output/ isn't modified between submit and
# run, which holds here since we're only reading, not writing, dataset/model/trial directories).
mapfile -t OUT_DIRS < <(ls -d output/*__*/trial_*/deeprepvizlog/ 2>/dev/null | grep -v RawData | sort -u)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
DIR="${OUT_DIRS[$TASK_ID]}"
if [[ -z "$DIR" ]]; then
    echo "[ERROR] No checkpoint at array index ${TASK_ID} (found ${#OUT_DIRS[@]} total) -- output/ directory changed since submission?" >&2
    exit 1
fi
DATASET_MODEL=$(basename "$(dirname "$(dirname "$DIR")")")   # e.g. toybrains_n5000_..._c1y065...__SimpleCNN_512-128
DATASET_NAME="${DATASET_MODEL%__*}"
MODEL_NAME="${DATASET_MODEL##*__}"
TRIAL_NAME=$(basename "$(dirname "$DIR")")                    # e.g. trial_0

echo "[$(date)] Array task ${TASK_ID}/$((${#OUT_DIRS[@]}-1)): dataset='${DATASET_NAME}' model='${MODEL_NAME}' trial='${TRIAL_NAME}'"

DEBUG_FLAG=""
[[ "${ICON_DEBUG:-0}" == "1" ]] && DEBUG_FLAG="-d"

echo "[$(date)] Computing ICON + linear/SVM probe relevance for this checkpoint"

python 04_run_backend.py \
    --dataset_filter "$DATASET_NAME" --models_filter "$MODEL_NAME" --trials_filter "$TRIAL_NAME" \
    --metrics icon coef shap r2_conditional r2_marginal lin_probe svm_probe tcav tcav_svm tcav_pattern \
    --save_icon_vecs $DEBUG_FLAG

echo "[$(date)] Computing the n-sweep / q-sweep ablation (EXPERIMENT_ABLATION_N/C) for the MAIN Results plots"

# Separate invocation: --exp_ablation_n/-c switches max_n_samples/max_n_covariates from scalars to lists,
# which makes compute_metrics() take its list-branch for every metric -- that branch never saves icon
# vectors (needed for the entanglement plots), so it must run as a second pass, not replace the call above.
# update_metametadata() does a read-modify-write merge, so the two passes' metametadata.json writes don't
# clobber each other.
python 04_run_backend.py \
    --dataset_filter "$DATASET_NAME" --models_filter "$MODEL_NAME" --trials_filter "$TRIAL_NAME" \
    --metrics icon coef shap r2_conditional r2_marginal lin_probe svm_probe tcav tcav_svm tcav_pattern \
    --exp_ablation_n --exp_ablation_c $DEBUG_FLAG

echo "[$(date)] Done — see output/{dataset}__{model}/{trial}/deeprepvizlog/{ckpt}/metametadata.json"
