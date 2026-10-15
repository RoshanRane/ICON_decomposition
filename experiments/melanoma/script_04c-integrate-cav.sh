#!/bin/bash
# Integrate CAV results into the metametadata JSON files (light CPU work; run it directly with
# 'bash script_04c-integrate-cav.sh' once all 04a and 04b array tasks have finished)
cd "$(dirname "$(realpath "$0")")"
source ../_env.sh

# Activate icon conda environment
icon_activate "$ICON_ENV"

echo "Python: $(which python)"
echo "Python version: $(python --version)"

echo "[$(date)] Integrating CAV results into metametadata JSON files"

python 04c_integrate_cav_results.py \
    -cf configs/isic_vgg16_cxai.json \
    --base-dir output/isic_y-lbl-NV__vgg16/trial_0/deeprepvizlog \
    --metametadata-name test

echo "[$(date)] Done — CAV results integrated"
