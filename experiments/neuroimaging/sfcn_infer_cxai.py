"""Reference predictions of the brain-age SFCN on the fixed test set (input of the conditional independence test).

For each requested trial the checkpoint with the lowest loss_holdout among
output/ukbb-n10k_age__SFCN__age/trial_{t}/deeprepvizlog/*/metametadata.json is loaded (same rule as
icon_utils.naming_utils._resolve_best_ckpt_name, used by every later step), the hold-out set
dataset/test/ukbb-n5k_age-non-healthy.h5 is run through the network, and the per-participant predictions (subjectID,
age, y_hat in years) are written to
output/ukbb-n10k_age__SFCN__age/trial_{t}/predictions_ukbb-n5k_age-non-healthy_cxai.csv.
07_export_cit_input.py joins these files with the concepts table. The files contain participant-level data and are
not part of the released repository.

Usage (GPU recommended; run from experiments/neuroimaging/, or submit with script_07b-infer-reference-predictions.sh):
    python sfcn_infer_cxai.py                     # trials 0-4, existing prediction files are kept
    python sfcn_infer_cxai.py --trials 0 --overwrite
"""
import argparse
import os, sys
from os.path import abspath, dirname
import numpy as np
import pandas as pd
import h5py
import torch
from torchvision import transforms

EXP_DIR      = dirname(abspath(__file__))              # experiments/neuroimaging
REPO_DIR     = dirname(dirname(EXP_DIR))
H5_HOLD      = f'{EXP_DIR}/dataset/test/ukbb-n5k_age-non-healthy.h5'
MODEL_OUTDIR = f'{EXP_DIR}/output/ukbb-n10k_age__SFCN__age'
MODEL_PARAMS = dict(task_type="regression", out_classes=1, debug_print=False, dropout=True)
CHUNK        = 500   # subjects read from the h5 file per contiguous slice
BATCH_SIZE   = 8     # GPU mini-batch size

sys.path.insert(0, REPO_DIR)
from icon_utils.DLpipe_lightningmodel import LightningModel
from icon_utils.DLpipe_transforms import IntensityRescale, ToTensor3D
from icon_utils.DLpipe_models import SFCN
from icon_utils.naming_utils import _resolve_best_ckpt_name

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--trials', type=int, nargs='+', default=[0, 1, 2, 3, 4], help='trial indices to process')
parser.add_argument('--overwrite', action='store_true', help='regenerate prediction files that already exist')
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)
x_tfm = transforms.Compose([IntensityRescale(masked=True), ToTensor3D()])

with h5py.File(H5_HOLD, "r") as f:
    age_hold = f["age"][:]
    subj_ids = f["i"][:]
n = len(subj_ids)
n_chunks = (n + CHUNK - 1) // CHUNK

for t in args.trials:
    trial_outdir = f'{MODEL_OUTDIR}/trial_{t}'
    pred_cache = f'{trial_outdir}/predictions_ukbb-n5k_age-non-healthy_cxai.csv'
    if os.path.exists(pred_cache) and not args.overwrite:
        print(f"trial_{t}: [skip] {pred_cache} already exists (use --overwrite)", flush=True)
        continue

    ckpt_name, loss_holdout = _resolve_best_ckpt_name(trial_outdir)
    ckpt_path = f'{trial_outdir}/checkpoints/{ckpt_name}.ckpt'
    print(f"\n=== trial_{t}: ckpt={ckpt_name}  loss_holdout={loss_holdout:.5f} ===", flush=True)
    assert os.path.exists(ckpt_path), f"checkpoint not found: {ckpt_path}"

    _model = SFCN(**MODEL_PARAMS)
    lm = LightningModel.load_from_checkpoint(ckpt_path, model=_model, weights_only=False)
    scaler = lm.y_transform_fn
    assert scaler is not None, "No y_transform_fn in checkpoint"
    lm.eval(); lm.to(device)

    all_preds = []
    for chunk_i, start in enumerate(range(0, n, CHUNK), 1):
        end = min(start + CHUNK, n)
        with h5py.File(H5_HOLD, "r") as f:
            X_chunk = f["X"][start:end]
        X_t = torch.stack([x_tfm(X_chunk[i]) for i in range(len(X_chunk))])
        with torch.no_grad():
            for b in range(0, len(X_t), BATCH_SIZE):
                X_b = X_t[b:b + BATCH_SIZE].to(device)
                y_s = lm(X_b).cpu().numpy().reshape(-1, 1)
                all_preds.append(np.atleast_1d(scaler.inverse_transform(y_s).squeeze()))
        print(f"  chunk {chunk_i}/{n_chunks}  subjects {start}-{end - 1}", flush=True)

    y_hat = np.concatenate(all_preds)
    mae = float(np.mean(np.abs(y_hat - age_hold)))
    r2 = 1.0 - np.sum((age_hold - y_hat) ** 2) / np.sum((age_hold - age_hold.mean()) ** 2)
    print(f"trial_{t}: MAE={mae:.3f}  R2={r2:.3f}  (ckpt={ckpt_name}, loss_holdout={loss_holdout:.5f})", flush=True)

    df_out = pd.DataFrame({"subjectID": subj_ids, "age": age_hold, "y_hat": y_hat})
    df_out.to_csv(pred_cache, index=False)
    print(f"trial_{t}: saved -> {pred_cache}", flush=True)

    del lm, _model
    torch.cuda.empty_cache()

print("\nDone.", flush=True)
