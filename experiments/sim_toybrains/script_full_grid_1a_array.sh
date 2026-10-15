#!/bin/bash
#SBATCH --job-name=full-grid-1a
#SBATCH --partition=a100-fat-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --time=00-01:00
#SBATCH --array=0-5
#SBATCH --output=_slurm/%x_%a.out
#SBATCH --error=_slurm/%x_%a.out

source "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}/../_env.sh"

# Ground-truth chain, step 1 (see README.md): runs gt_var_full_grid_1a.py (per-concept eta2/eps2 of every
# layer's activations, from output/*/trial_*/deeprepvizlog/*/layer*/tensors.h5) as a SLURM array over the
# 6 scenarios (serial: ~20 min/scenario, dominated by H5 reads across 90 checkpoints; in parallel the
# whole grid takes about one scenario's wall time). Each task writes its own
# figures/gt_var_full_grid_1a_results__<scenario>.parquet; combine_full_grid_1a.py merges them afterwards.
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
  "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y050_c2y078_Xy085_err3"
  "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y050_c2y090_Xy078_err3"
  "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y055_c2y090_Xy080_err3"
  "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y067_c2y050_Xy075_err3"
  "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y065_c2y070_Xy050_err3"
  "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y065_c2y085_Xy065_err3"
)
SCENARIO_ID="${SCENARIOS[$SLURM_ARRAY_TASK_ID]}"
echo "[$(date)] full_grid_1a for scenario ${SCENARIO_ID}"

python -u gt_var_full_grid_1a.py --scenario_id "$SCENARIO_ID"

echo "[$(date)] Done"
