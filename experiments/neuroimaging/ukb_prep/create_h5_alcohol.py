#!/usr/bin/env python
"""Writes the image h5 files of the first alcohol analyses (T1 in MNI space, zoom 0.525 -> 96 x 114 x 96 voxels) with the AUDIT-based
labels `highalc`, `bingeaudit`, `alcfreq` and the confounds sex and age, for the train and the holdout (Newcastle) split.
Outputs go to $ICON_UKB_SRC/h5files/. Needs the UKB working directory of ukbb2020_dataloader.py; takes hours, run on a compute node.
Not used for the final experiments of the paper (see create_h5_conftool.py); kept because `build_concepts_table.py` and the
dataloader were developed with it."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ukbb2020_dataloader import UKBB2020

dataset = UKBB2020()

for i, split in enumerate(['train', 'holdout']):
    df = dataset.get_metadata(predefined=[], cols=["1558-2.0",                          # lifestyle: alcohol intake frequency
                                                   "1628-2.0", "2664-2.0", "3859-2.0",  # lifestyle: previous drinkers
                                                   "20414-0.0", "20403-0.0", "20416-0.0",  # AUDIT
                                                   '31-0.0', '21003-2.0'                # demographics: sex, age at imaging
                                                   ], split=split, rename_cols=False)

    df = df.rename(columns={'1558-2.0': 'freq',
                            '1628-2.0': 'Alcohol intake versus 10 years previously',
                            '2664-2.0': 'Reason for reducing amount of alcohol drunk',
                            '3859-2.0': 'Reason former drinker stopped drinking alcohol',
                            '20414-0.0': 'freqaudit',
                            '20403-0.0': 'amtaudit',
                            '20416-0.0': 'bingeaudit',
                            '31-0.0': 'Sex',
                            '21003-2.0': 'Age'})

    alc_cols = ['freq', 'freqaudit', 'amtaudit', 'bingeaudit']

    # change the dtype to float; invalid (negative) categories become NaN
    for c in alc_cols:
        for cat in df[c].cat.categories:
            if float(cat) < 0.0:
                df[c] = df[c].replace(cat, np.nan)
        df[c] = df[c].astype(float)

    # apply the AUDIT skip rules to 'amtaudit' and 'bingeaudit'
    df.loc[df['freqaudit'] == 0, 'amtaudit'] = 1.0
    df.loc[df['freqaudit'] == 0, 'bingeaudit'] = 1.0

    def get_alc_lvl(row):
        if (row['freq'] <= 3 and (row['amtaudit'] + row['bingeaudit']) >= 4):
            return 2  # high alcohol use
        elif row[['freq', 'freqaudit']].isna().any() or (  # also exclude very high values in any of the variables
                row['amtaudit'] > 3 or row['bingeaudit'] > 3 or row['freq'] <= 1):
            return 1  # excluded
        else:
            return 0  # low alcohol use

    df['highalc'] = df.apply(lambda row: get_alc_lvl(row), axis=1)

    dataset = UKBB2020()

    dataset.add_var_to_h5(df, 'highalc', typ='lbl', binarize=True, class0=0, class1=2, viz=False)
    dataset.add_var_to_h5(df, 'bingeaudit', typ='lbl', binarize=True, class0=1, class1=3, viz=False)
    dataset.add_var_to_h5(df, 'freq', y_colname='alcfreq', typ='lbl', norm=True, viz=False)
    dataset.add_var_to_h5(df, 'Sex', typ='conf', viz=False)
    dataset.add_var_to_h5(df, 'Age', typ='conf', viz=False)

    print(split, len(dataset.df_h5.dropna()), dataset.all_labels, dataset.all_confs)

    dataset.prepare_X(mri_col='path_T1_MNI', viz=False)

    prefix = 'holdout' if split == 'holdout' else ''

    dataset.save_h5(prefix, mri_kwargs={'z_factor': 0.525})
