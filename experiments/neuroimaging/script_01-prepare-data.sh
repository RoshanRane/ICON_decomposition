#!/bin/bash
#SBATCH --job-name=01-prepare-data
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-08:00
#SBATCH --output=_slurm/%x.out
#SBATCH --error=_slurm/%x.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_01-prepare-data.sh      → normal run
#   bash script_01-prepare-data.sh -d   → debug run (tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} "$0" | awk '{print $NF}')
    echo "Submitted job ${JOB_ID}"
    if [[ "$1" == "-d" ]]; then
        LOG="_slurm/01-prepare-data-${JOB_ID}.out"
        echo "Waiting for log: ${LOG}"; until [[ -f "${LOG}" ]]; do sleep 1; done
        exec tail -f "${LOG}"
    fi
    exit 0
fi

# Diagnostics
scontrol show job $SLURM_JOB_ID
pwd

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

cd "${SLURM_SUBMIT_DIR}"

echo "[$(date)] Preparing UK Biobank datasets (brain age, alcohol binge)"

# Needs the upstream inputs described in the README (dataset/ukbb-n26k.h5, dataset/test/ukbb-n26k.h5,
# dataset/concepts_n40k_confounds.csv and ${ICON_UKB_SRC}/tables/UKBB_confs_40k.csv).
# The binge files are written as dataset/{,test/}ukbb-n<N>k-alc-sex-r<rr>.h5; the configs and notebooks use the
# historical names ukbb-n8k_alc-sex-r<rr>.h5 (rename them, see README).
python 01_prepare_data.py \
    --h5 \
    --age \
    --alc \
    --splits train test

# Fixed 5,000-subject brain-age test set (hold-out set of the age config); needs dataset/ukbb-n10k_age.h5 from above
python gen_holdout.py --target-n 5000

echo "[$(date)] Done — datasets written to dataset/"
