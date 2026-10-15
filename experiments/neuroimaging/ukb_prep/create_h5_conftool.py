#!/usr/bin/env python
"""Writes the image h5 files used by the paper from the label tables of `build_concepts_table.py`:
T1 in MNI space, brain-masked, zoom 0.525 -> 96 x 114 x 96 voxels, with one dataset per label column and the participant IDs (`i`).
    python create_h5_conftool.py [--splits holdout train] [--lbl-dir DIR]
Reads `df_lbls_<split>.csv` from --lbl-dir (default $ICON_UKB_SRC/tables) and writes
$ICON_UKB_SRC/h5files/UKBB_conftool_<split>-<...>.h5 (the files used as dataset/ukbb-n26k.h5 (train) and dataset/test/ukbb-n26k.h5
(holdout) were renamed copies). Takes many hours and ~100 GB for the train split: run on a compute node."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ukbb2020_dataloader import UKBB2020, UKB_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["holdout", "train"], choices=["holdout", "train"])
ap.add_argument("--lbl-dir", default=os.path.join(UKB_DIR, "tables"))
args = ap.parse_args()

for data_split in args.splits:
    print(f"{'-' * 30}\nGenerating H5 file for {data_split} datasplit")
    df_lbl = pd.read_csv(os.path.join(args.lbl_dir, f'df_lbls_{data_split}.csv')).set_index('subjectID')
    dataset_h5 = UKBB2020()
    for col in df_lbl.columns:
        dataset_h5.add_var_to_h5(df_lbl, col, typ='lbl', viz=False)
    dataset_h5.prepare_X(mri_col='path_T1_MNI', viz=False)
    dataset_h5.save_h5(f"UKBB_conftool_{data_split}", mri_kwargs={'z_factor': 0.525})
