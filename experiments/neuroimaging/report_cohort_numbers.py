#!/usr/bin/env python
"""Prints the cohort statistics quoted in the paper's Experiment 3 methods (aggregates only; needs UK Biobank data under dataset/).
Run from experiments/neuroimaging/ after 01_prepare_data.py / gen_holdout.py:   python report_cohort_numbers.py"""
import json
import os
import h5py
import numpy as np
import pandas as pd

D = 'dataset/'
cc = pd.read_csv(D + 'concepts_n40k_confounds.csv', index_col='subjectID')
ids = lambda p: h5py.File(p)['i'][:].astype(int)
lab = lambda p, k: h5py.File(p)[k][:]

print("== Brain age")
tr26, ho26 = ids(D + 'ukbb-n26k.h5'), ids(D + 'test/ukbb-n26k.h5')
age10k, test5k = ids(D + 'ukbb-n10k_age.h5'), ids(D + 'test/ukbb-n5k_age-non-healthy.h5')
print(f"n26k train file {len(tr26)} | holdout (Newcastle) file {len(ho26)} | age training set {len(age10k)} | fixed test set {len(test5k)}")
pool_tr = set(tr26) - set(age10k); pool_all = (set(tr26) | set(ho26)) - set(age10k)
print(f"pool = train-site file minus training set: {len(pool_tr)} | pool = all n26k minus training set: {len(pool_all)}")
print(f"test set in train-site pool: {len(set(test5k) & pool_tr)} | in holdout-site file: {len(set(test5k) & set(ho26))} | overlap with training set: {len(set(test5k) & set(age10k))}")
for name, s in (("training set", age10k), ("test set", test5k)):
    a = lab(D + 'ukbb-n10k_age.h5', 'age') if name == "training set" else lab(D + 'test/ukbb-n5k_age-non-healthy.h5', 'age')
    print(f"age of {name}: {a.mean():.2f} +- {a.std(ddof=1):.2f}")
# ICD-10 exclusion flags (ukb_prep/build_concepts_table.py): any chapter-F diagnosis, or G20/G30/G35/G40-G47,
# recorded after 2010-01-01. A participant counts once if they have either flag.
fg = (cc['MH-HasPsychiatricDisorder'].astype(bool) | cc['PH-HasNeurologicalDisease'].astype(bool)).astype(int)
print(f"participants with an ICD-10 F/G exclusion diagnosis -- test set: {int(fg.reindex(test5k).sum())}; "
      f"training set: {int(fg.reindex(age10k).sum())}")
cols = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'precomputed/ukbb-n10k_age__SFCN__age/cit/column_types.json')))['concepts']
present = [c for c in cols if c in cc.columns]
print(f"8 CIT concepts present in the concept table: {len(present)}/{len(cols)}; test participants with all of them: {int(cc.reindex(test5k)[present].notna().all(axis=1).sum())}")

print("== Binge drinking")
for tag in ("r23", "r00"):
    tr_i, te_i = ids(D + f'ukbb-n8k_alc-sex-{tag}.h5'), ids(D + f'test/ukbb-n8k_alc-sex-{tag}.h5')
    y = np.concatenate([lab(D + f'ukbb-n8k_alc-sex-{tag}.h5', 'alc'), lab(D + f'test/ukbb-n8k_alc-sex-{tag}.h5', 'alc')]); allid = np.concatenate([tr_i, te_i])
    sex = (cc.reindex(allid)['Dem-Sex'] == 'Male').astype(float).values; age = cc.reindex(allid)['Dem-Age'].values
    print(f"{tag}: n={len(allid)} ({len(tr_i)} train / {len(te_i)} hold-out), positives {100*y.mean():.1f}%, male share {100*sex.mean():.1f}%, "
          f"age {np.nanmean(age):.2f} +- {np.nanstd(age, ddof=1):.2f}, r(sex, outcome)={np.corrcoef(sex, y)[0, 1]:.3f}, male share among positives {100*sex[y == 1].mean():.1f}% / controls {100*sex[y == 0].mean():.1f}%")
_all = lambda tag: set(ids(D + f'ukbb-n8k_alc-sex-{tag}.h5')) | set(ids(D + f'test/ukbb-n8k_alc-sex-{tag}.h5'))
print("participants shared between the r23 and r00 subsamples:", len(_all("r23") & _all("r00")))
