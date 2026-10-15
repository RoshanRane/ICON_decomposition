#!/bin/bash
#SBATCH --job-name=03-get-acts
#SBATCH --partition=2080-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00-02:00
#SBATCH --array=0-5
#SBATCH --output=_slurm/%x_%a.out
#SBATCH --error=_slurm/%x_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Parallelizes script_03-extract-activations.sh across the 6 scenarios via a SLURM array -- each
# task extracts activations+gradients for its own scenario's 15 checkpoints (5 archs x 3 trials)
# only, via --dataset_filter, so the 6 tasks never touch the same metametadata.json file.
if [[ -z "$SLURM_JOB_ID" ]]; then
    cd "$(dirname "$(realpath "$0")")"
    mkdir -p _slurm
    exec sbatch ${ICON_SBATCH_OPTS} "$0"
fi

scontrol show job $SLURM_JOB_ID
pwd
icon_activate "$ICON_ENV"
echo "Python: $(which python)"

SCENARIOS=(
  "toybrains_n5000_con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y050_c2y078_Xy085_err3"
  "toybrains_n5000_con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y050_c2y090_Xy078_err3"
  "toybrains_n5000_con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y055_c2y090_Xy080_err3"
  "toybrains_n5000_con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y067_c2y050_Xy075_err3"
  "toybrains_n5000_con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y065_c2y070_Xy050_err3"
  "toybrains_n5000_con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y065_c2y085_Xy065_err3"
)
DATASET_FILTER="${SCENARIOS[$SLURM_ARRAY_TASK_ID]}"
echo "[$(date)] Extracting activations+gradients for scenario ${DATASET_FILTER}"

python 03_extract_activations.py --dataset_filter "$DATASET_FILTER"

echo "[$(date)] Done"
