"""Per-subject predictions on the OOD/random-control sets for the 7 OOD-feasible concepts.

Needed for a proper resampling-based test of ΔMAE (bootstrap CI / significance) --
`02b_runDLpipeline.py`'s `runDLpipelineTest` only ever saves 3 aggregate scalars
(loss/R2/MAE) per (trial, concept, condition), never per-subject predictions. This
generalizes the pattern used for the reference test set
(sfcn_infer_cxai.py) across all 7 concepts x 2 conditions
(ood, randomcontrol) for ONE trial, loading that trial's checkpoint once and reusing it
across all 14 h5 files (cheaper than reloading per concept/condition).

Usage: python 08_export_ood_persubject_predictions.py <trial_idx>   (0..N_TRIALS-1)
Output: output/ukbb-n10k_age__SFCN__age/trial_{t}/predictions_{ood|randomcontrol}_{concept}.csv
        columns: subjectID, age, y_hat
"""
import sys
from glob import glob
from os.path import abspath, dirname, exists

import h5py
import numpy as np
import pandas as pd
import torch
from torchvision import transforms

REPO_DIR = dirname(dirname(dirname(abspath(__file__))))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from icon_utils.naming_utils import _resolve_best_ckpt_name
from icon_utils.DLpipe_lightningmodel import LightningModel
from icon_utils.DLpipe_transforms import IntensityRescale, ToTensor3D
from icon_utils.DLpipe_models import SFCN

MODEL_OUTDIR = 'output/ukbb-n10k_age__SFCN__age'
OOD_DIR = 'dataset/test_OOD'
CONCEPT_SHORTNAMES = ['scannertableposition', 'bloodpressuresystolic', 'frequencyofalcoholuse',
                      'householdincome', 'sex', 'snapreactiontime',
                      'dateofacquisition']  # added 2026-12 (ordinal encoding, see nb06 cell 8)
CONDITIONS = ['ood', 'randomcontrol']
MODEL_PARAMS = dict(task_type='regression', out_classes=1, debug_print=False, dropout=True)
CHUNK = 500
BATCH_SIZE = 32


def _h5_path(shortname, condition):
    if condition == 'randomcontrol':
        matches = glob(f"{OOD_DIR}/ukbb-n*_age-{shortname}-randomcontrol.h5")
    else:
        matches = [m for m in glob(f"{OOD_DIR}/ukbb-n*_age-{shortname}.h5")
                   if not m.endswith('-randomcontrol.h5')]
    assert len(matches) == 1, f"Expected exactly 1 match for {shortname}/{condition}, got {matches}"
    return matches[0]


def run_inference(model, device, x_tfm, h5_path):
    with h5py.File(h5_path, 'r') as f:
        age = f['age'][:].astype(float)
        subj_ids = f['i'][:]
        n = len(subj_ids)

    all_preds = []
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        with h5py.File(h5_path, 'r') as f:
            X_chunk = f['X'][start:end]
        X_t = torch.stack([x_tfm(X_chunk[i]) for i in range(len(X_chunk))])
        with torch.no_grad():
            for b in range(0, len(X_t), BATCH_SIZE):
                X_b = X_t[b:b + BATCH_SIZE].to(device)
                y_s = model(X_b).cpu().numpy().reshape(-1, 1)
                all_preds.append(np.atleast_1d(model.y_transform_fn.inverse_transform(y_s).squeeze()))
    y_hat = np.concatenate(all_preds)
    return pd.DataFrame({'subjectID': subj_ids, 'age': age, 'y_hat': y_hat})


def main():
    assert len(sys.argv) == 2, "Usage: python 08_export_ood_persubject_predictions.py <trial_idx>"
    t = int(sys.argv[1])
    trial_outdir = f'{MODEL_OUTDIR}/trial_{t}'

    ckpt_name, loss_holdout = _resolve_best_ckpt_name(trial_outdir)
    ckpt_path = f'{trial_outdir}/checkpoints/{ckpt_name}.ckpt'
    print(f"trial_{t}: checkpoint={ckpt_name} (loss_holdout={loss_holdout:.5f})")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", flush=True)

    x_tfm = transforms.Compose([IntensityRescale(masked=True), ToTensor3D()])
    _model = SFCN(**MODEL_PARAMS)
    lm = LightningModel.load_from_checkpoint(ckpt_path, model=_model, weights_only=False)
    assert lm.y_transform_fn is not None, "No y_transform_fn in checkpoint"
    lm.eval()
    lm.to(device)

    for shortname in CONCEPT_SHORTNAMES:
        for condition in CONDITIONS:
            h5_path = _h5_path(shortname, condition)
            out_path = f"{trial_outdir}/predictions_{condition}_{shortname}.csv"
            if exists(out_path):
                print(f"  [SKIP] {out_path} already exists")
                continue
            df_out = run_inference(lm, device, x_tfm, h5_path)
            df_out.to_csv(out_path, index=False)
            print(f"  trial_{t} {shortname}/{condition}: {len(df_out)} predictions -> {out_path}", flush=True)


if __name__ == '__main__':
    main()
