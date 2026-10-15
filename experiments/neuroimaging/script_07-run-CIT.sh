#!/bin/bash
#SBATCH --job-name=07-run-CIT
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-02:00
#SBATCH --output=_slurm/%x.out
#SBATCH --error=_slurm/%x.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Runs the conditional independence test (CIT) of the brain-age model (Table 1, last column):
# 07_export_cit_input.py builds the per-trial complete-case input, then
# 07_run_CIT.R runs the GCM test (comets::gcm, random-forest nuisance
# regressions) for all 8 concepts.
#
# [Debug launcher] Run directly (not via sbatch) to submit:
#   bash script_07-run-CIT.sh      -> normal run
#   bash script_07-run-CIT.sh -d   -> debug run (tail log)
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    JOB_ID=$(sbatch ${ICON_SBATCH_OPTS} "$0" | awk '{print $NF}')
    echo "Submitted job ${JOB_ID}"
    if [[ "$1" == "-d" ]]; then
        LOG="_slurm/07-run-CIT-${JOB_ID}.out"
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
echo "[$(date)] Exporting CIT input data"
python 07_export_cit_input.py

conda deactivate
icon_activate "$ICON_R_ENV"
echo "Rscript: $(which Rscript)"
echo "[$(date)] Running the GCM CIT"
Rscript 07_run_CIT.R output/ukbb-n10k_age__SFCN__age/cit

echo "[$(date)] Done -- output/ukbb-n10k_age__SFCN__age/cit/cit_results.csv"
