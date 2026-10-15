"""Export per-trial complete-case (age, y_hat, 8 concepts) data for the conditional
independence test (CIT; Table 1, last column, see 07_run_CIT.R).

Reproduces the concept selection of notebook cell 5 (union of top-5 ICON + top-5
linear-probe relevance at LAYER, over N_TRIALS trials) and the predictions/concepts join
in 06_validate_CXAI.ipynb, so the R side only has to run the actual conditional-
independence tests.

Usage: python 07_export_cit_input.py   (run from experiments/neuroimaging/)
"""
import json
import sys
from os.path import abspath, dirname, exists, join

import pandas as pd

ICON_DIR = dirname(dirname(dirname(abspath(__file__))))
if ICON_DIR not in sys.path:
    sys.path.append(ICON_DIR)
from icon_utils.naming_utils import _resolve_best_ckpt_name

MODEL_OUTDIR = 'output/ukbb-n10k_age__SFCN__age'
N_TRIALS = 5
LAYER = 'acts_layer7'
SEL_TOP_K = 5
CONCEPTS_CSV = 'dataset/concepts_n40k_confounds.csv'
OUT_DIR = f'{MODEL_OUTDIR}/cit'

# Column type buckets for the R side: a random forest nuisance regressor handles a
# continuous date ordinal directly, so dates only need a numeric (ordinal) encoding,
# not binning.
CATEGORICAL_COLS = {'Sca-ImagingSite', 'SES-EmploymentStatus'}
BINARY_COLS = {'Dem-Sex'}
DATE_COLS = {'Sca-DateOfAcquisition'}
# -> R factor (dummy coded by 07_run_CIT.R); everything else -> R numeric
FACTOR_COLS = CATEGORICAL_COLS | BINARY_COLS


def _conf_shortname(col):
    return col.split('-', 1)[-1].lower()


def select_concepts():
    """Reproduces 06_validate_CXAI.ipynb cell 5."""
    icon_rows, lp_rows, trials = [], [], []
    for t in range(N_TRIALS):
        trial_outdir = f'{MODEL_OUTDIR}/trial_{t}'
        ckpt_name, _ = _resolve_best_ckpt_name(trial_outdir)
        meta_path = f'{trial_outdir}/deeprepvizlog/{ckpt_name}/metametadata.json'
        with open(meta_path) as f:
            meta = json.load(f)
        layer = meta['act_metrics'][LAYER]
        trials.append(t)
        icon_rows.append(pd.Series(layer['icon']['relevance'], name=t))
        lp_rows.append(pd.Series(layer['lin_probe']['relevance'], name=t))

    df_icon = pd.DataFrame(icon_rows, index=trials)
    df_lp = pd.DataFrame(lp_rows, index=trials)
    exclude = ['lbl-Age', 'unexplained']
    icon_rank = df_icon.drop(columns=exclude, errors='ignore').mean().sort_values(ascending=False)
    lp_rank = df_lp.drop(columns=exclude, errors='ignore').mean().sort_values(ascending=False)
    top_icon = list(icon_rank.head(SEL_TOP_K).index)
    top_lp = list(lp_rank.head(SEL_TOP_K).index)
    return sorted(set(top_icon) | set(top_lp))


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)

    control_cols = select_concepts()
    print(f"Selected {len(control_cols)} concepts: {control_cols}")

    df_concepts_full = pd.read_csv(CONCEPTS_CSV)

    frames = []
    for t in range(N_TRIALS):
        pred_path = f'{MODEL_OUTDIR}/trial_{t}/predictions_ukbb-n5k_age-non-healthy_cxai.csv'
        if not exists(pred_path):
            print(f"  [SKIP] trial_{t}: missing {pred_path}")
            continue
        df_p = pd.read_csv(pred_path)[['subjectID', 'age', 'y_hat']]
        df_sub = (df_p.merge(df_concepts_full[['subjectID'] + control_cols], on='subjectID', how='inner')
                       .dropna(subset=['age', 'y_hat'] + control_cols)
                       .reset_index(drop=True))
        for col in control_cols:
            if col in DATE_COLS:
                df_sub[col] = pd.to_datetime(df_sub[col]).map(pd.Timestamp.toordinal).astype(float)
        df_sub.insert(0, 'trial', t)
        frames.append(df_sub)
        print(f"  trial_{t}: n_complete_case={len(df_sub)}")

    assert frames, ("No per-trial predictions found -- run sfcn_infer_cxai.py first "
                     "(or script_07b-infer-reference-predictions.sh).")
    df_all = pd.concat(frames, ignore_index=True)

    for col in sorted(FACTOR_COLS & set(control_cols)):
        counts = df_all[df_all['trial'] == df_all['trial'].min()][col].value_counts()
        print(f"{col} levels (per trial): {counts.to_dict()}")

    out_csv = join(OUT_DIR, 'cit_input.csv')
    df_all.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}  shape={df_all.shape}")

    column_types = {col: ('factor' if col in FACTOR_COLS else 'numeric') for col in control_cols}
    out_json = join(OUT_DIR, 'column_types.json')
    with open(out_json, 'w') as f:
        json.dump({'concepts': control_cols, 'types': column_types}, f, indent=2)
    print(f"Wrote {out_json}")


if __name__ == '__main__':
    main()
