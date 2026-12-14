"""Stratified (age-bin) bootstrap test for ΔMAE (OOD − matched control).

Step 08 (08_export_ood_persubject_predictions.py + script_08-eval-ood-persubject.sh)
caches per-subject OOD/control predictions, and this script uses them as follows: for
each (trial, concept), draws B bootstrap resamples *within each 2-year age bin*
(matching how the OOD/control sets were originally constructed -- see
06_validate_CXAI.ipynb cell 4's create_age_stratified_ood), recomputes ΔMAE on each
resample, and reports a percentile bootstrap 95% CI plus a two-sided empirical p-value
(min(1, 2*min(p_ge, p_le)), with p_ge/p_le the fraction of resampled ΔMAE at or past
zero in each direction) from the resulting empirical distribution. The spread is
estimated directly from each set's own per-subject errors, with no normality
assumption on ΔMAE.

Bootstrap design note: the OOD/control sets are matched at the age-bin/sample-size level
(same per-bin counts by construction), not built as literal 1:1 subject pairs, so this is
a *stratified* (block) bootstrap, not a paired bootstrap in the strict sense.

Usage: python 08_bootstrap_delta_mae.py   (run from experiments/neuroimaging/)
Input:  output/ukbb-n10k_age__SFCN__age/trial_{t}/predictions_{ood|randomcontrol}_{concept}.csv
Output: output/ukbb-n10k_age__SFCN__age/ood_bootstrap/bootstrap_results.csv
        (columns: trial, concept, d_mae, ci_lo, ci_hi, p_value, n_ood, n_rc, B)
"""
import os
from os.path import exists, join

import numpy as np
import pandas as pd

MODEL_OUTDIR = 'output/ukbb-n10k_age__SFCN__age'
N_TRIALS = 5
CONCEPT_SHORTNAMES = ['scannertableposition', 'bloodpressuresystolic', 'frequencyofalcoholuse',
                      'householdincome', 'sex', 'snapreactiontime']
# Concepts added after the original run (2026-12: Sca-DateOfAcquisition, ordinal encoding). They
# draw from their OWN random stream (seeded by RANDOM_SEED and their position in this list), so
# that adding them leaves the bootstrap draws -- and thus the CIs/p-values -- of the original
# six concepts above bit-identical.
ADDED_CONCEPT_SHORTNAMES = ['dateofacquisition']
OUT_DIR = f'{MODEL_OUTDIR}/ood_bootstrap'
AGE_BIN_WIDTH = 2.0
B = 5000
RANDOM_SEED = 42


def _age_bins(ages, bin_lo, width):
    return np.floor((ages - bin_lo) / width).astype(int)


def bootstrap_delta_mae(err_ood, bin_ood, err_rc, bin_rc, rng, B):
    """Stratified bootstrap: resample within each age bin separately for OOD/control,
    same per-bin count as observed, pool across bins, recompute ΔMAE each iteration."""
    bins = np.union1d(np.unique(bin_ood), np.unique(bin_rc))
    ood_by_bin = {b: err_ood[bin_ood == b] for b in bins if (bin_ood == b).any()}
    rc_by_bin = {b: err_rc[bin_rc == b] for b in bins if (bin_rc == b).any()}

    d_mae_boot = np.empty(B)
    for i in range(B):
        ood_resampled = np.concatenate([rng.choice(v, size=len(v), replace=True)
                                         for v in ood_by_bin.values()])
        rc_resampled = np.concatenate([rng.choice(v, size=len(v), replace=True)
                                        for v in rc_by_bin.values()])
        d_mae_boot[i] = ood_resampled.mean() - rc_resampled.mean()
    return d_mae_boot


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    jobs = [(t, shortname, rng) for t in range(N_TRIALS) for shortname in CONCEPT_SHORTNAMES]
    for k, shortname in enumerate(ADDED_CONCEPT_SHORTNAMES):
        rng_added = np.random.default_rng([RANDOM_SEED, k + 1])
        jobs += [(t, shortname, rng_added) for t in range(N_TRIALS)]

    for t, shortname, rng in jobs:
        p_ood = f'{MODEL_OUTDIR}/trial_{t}/predictions_ood_{shortname}.csv'
        p_rc = f'{MODEL_OUTDIR}/trial_{t}/predictions_randomcontrol_{shortname}.csv'
        if not (exists(p_ood) and exists(p_rc)):
            print(f"  [SKIP] trial_{t}/{shortname}: missing {p_ood if not exists(p_ood) else p_rc}")
            continue

        df_ood = pd.read_csv(p_ood)
        df_rc = pd.read_csv(p_rc)
        err_ood = (df_ood['y_hat'] - df_ood['age']).abs().values
        err_rc = (df_rc['y_hat'] - df_rc['age']).abs().values

        bin_lo = np.floor(min(df_ood['age'].min(), df_rc['age'].min()))
        bin_ood = _age_bins(df_ood['age'].values, bin_lo, AGE_BIN_WIDTH)
        bin_rc = _age_bins(df_rc['age'].values, bin_lo, AGE_BIN_WIDTH)

        d_mae_obs = err_ood.mean() - err_rc.mean()
        d_mae_boot = bootstrap_delta_mae(err_ood, bin_ood, err_rc, bin_rc, rng, B)
        ci_lo, ci_hi = np.percentile(d_mae_boot, [2.5, 97.5])
        p_ge = float(np.mean(d_mae_boot >= 0))
        p_le = float(np.mean(d_mae_boot <= 0))
        p_value = min(1.0, 2 * min(p_ge, p_le))

        rows.append(dict(trial=t, concept=shortname, d_mae=d_mae_obs,
                          ci_lo=ci_lo, ci_hi=ci_hi, p_value=p_value,
                          n_ood=len(err_ood), n_rc=len(err_rc), B=B))
        print(f"trial={t} concept={shortname:<22} d_mae={d_mae_obs:+.4f} "
              f"CI=[{ci_lo:+.4f}, {ci_hi:+.4f}] p={p_value:.4f} "
              f"n_ood={len(err_ood)} n_rc={len(err_rc)}")

    df_out = pd.DataFrame(rows)
    out_path = join(OUT_DIR, 'bootstrap_results.csv')
    df_out.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}  ({len(df_out)} rows)")


if __name__ == '__main__':
    main()
