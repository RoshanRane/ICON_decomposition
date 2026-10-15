#!/usr/bin/python3
from datetime import datetime
import os, sys
import shutil
from os.path import dirname, abspath, join, basename, exists
from glob import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import math
from copy import copy, deepcopy
import argparse
import importlib
import re
import h5py
import json

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import torch.optim as optim
from torchvision import transforms
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
torch.set_float32_matmul_precision('medium') # will trade-off precision for performance. For more details, read https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision

# import ICON's utils
ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.DLpipe_lightningmodel import LightningModel
from icon_utils.DLpipe_utils import show_MRI_stats
from icon_utils.DLpipe_dataloaders import MRIDataloader
from icon_utils.DLpipe_transforms import SagittalFlip, CoronalFlip, SagittalTranslate, CoronalTranslate, AxialTranslate, IntensityRescale, ToTensor3D

# disable some unneccesary lightning warnings
import logging
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.WARNING)

# set GPU settings
# torch.set_float32_matmul_precision('medium')
# os.environ["CUDA_LAUNCH_BLOCKING"]="1"
# os.environ["TF_ENABLE_ONEDNN_OPTS"]="0"

from icon_utils.deeprepviz.DeepRepViz import DeepRepViz, get_all_model_layers
from icon_utils.deeprepviz.DeepRepVizBackend import DeepRepVizBackend

    
###########################################################################################
############       MAIN function: train deep learning models     #############
###########################################################################################
def DLpipeline(X_data, y_data, data_val_idx, i_data,
                h5_X_name='X', h5_y_name='y', 
                trial='trial_0',
                batch_size=16, num_workers=8, # HARD CODED to 1 as it doesn't go well with the outer parallel jobs, multiprocessing_context='fork') # pytorch issue #44687
                model_class=None, model_params=dict(num_classes=1, 
                                                    task_type='regression', 
                                                    pretrained_model=None, 
                                                    freeze_feature_extractor=False, 
                                                    debug_print=False), 
                lightning_model_params={},
                dataloader_params=dict(x_transforms=[]), 
                rescale_y=False,               
                lightning_trainer_params=dict(max_epochs=100, accelerator='gpu'),
                optimizer=optim.Adam, optimizer_params=dict(lr=1e-4, weight_decay=1e-4),
                scheduler=optim.lr_scheduler.StepLR, scheduler_params=dict(step_size=30, gamma=0.1),
                callbacks=[EarlyStopping(monitor="loss_val", mode="min",  patience=15)],
                ckpt_callback_kwargs=dict(monitor="loss_val", mode="min", save_top_k=1, save_last=False, filename='{epoch}-{loss_val:.2f}'),
                output_dir='output/test',
                gpus=[1],
                random_seed=None, debug=False, 
                holdout_h5_file=None,
                ):

    """
    Parameters
    ----------
    model: An intialized pytorch model (torch.nn.Module)
    gpu: the GPU index to when running the CNNpipeline
    
    X_name, y_name : defines which keys to use as input 'X' and as the label 'y'
                      in the provided data h5 files / dicts
    data_val_idx: the sample indexes in 'data' that will be used as validation data.
                  (default) If set to None, then the 20% of 'data' is randomly sampled as validation.
    """
    
    ### STEP 1) LOAD DATA
    start_time = datetime.now()
    print(f"[INFO][DL PIPE][{output_dir.split('/')[-2:]}] Start time: {start_time.strftime('%H:%M::%S')} with n={len(X_data)} | GPUs={gpus}", flush=True)

    if data_val_idx is None:
        data_val_idx = np.random.randint(0, len(y_data), size=round(0.2*len(y_data)))
        print(f"[INFO][DL PIPE][{output_dir.split('/')[-2:]}] Since 'data_val_idx' is not explicitly provided,\
                randomly sampled n={len(data_val_idx)}/{len(y_data)} as validation data")
    val_mask = np.zeros(len(y_data), dtype=bool)
    val_mask[data_val_idx] = True

    # save the validation IDs as a json in the output directory
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/val_ids.json", "w") as f:
        data_val_ids = i_data[data_val_idx] 
        json.dump(data_val_ids.tolist(), f)

    ### STEP 2) DATALOADERS
    # append Intensity Rescale and ToTensor transform to the x_transforms and compose them into a single transform
    x_transforms_default =  [IntensityRescale(masked=True), ToTensor3D()]
    x_transforms_train = transforms.Compose(dataloader_params.pop('x_transforms', []) + x_transforms_default) 
    x_transforms_val = transforms.Compose(x_transforms_default) # don't apply any additional augmentations during validation
    # compute the scaler only on the training data, if rescale_y is True use StandardScaler
    if rescale_y:
        y_transform_fn = StandardScaler().fit(y_data[~val_mask].reshape(-1, 1))
        y_transforms = [y_transform_fn.transform]
    else:
        y_transform_fn = None
        y_transforms = None
    # y_transforms = [MinMaxScaler(feature_range=(-1, 1)).fit(y_data[~val_mask].reshape(-1, 1))] if rescale_y else None

    # Create Pytorch data loaders: (1) Train
    train_data = MRIDataloader(X_data[~val_mask], y_data[~val_mask],
                                x_transforms=x_transforms_train,
                                y_transforms=y_transforms,
                                lbl_type=model_params['task_type'])
    train_loader = DataLoader(train_data, shuffle=True, 
                                batch_size=batch_size, num_workers=num_workers) # HINT don't use num_workers as it doesnt go well with the outer parallel jobs, multiprocessing_context='fork') #https://github.com/pytorch/pytorch/issues/44687

    # # Create Pytorch data loaders: (2) Validation
    # batch_size_val = batch_size if batch_size<=len(data_val_idx) else len(data_val_idx) # for validation ensure the batch size is not bigger than the data size itself
    val_data = MRIDataloader(X_data[val_mask], y_data[val_mask],
                            x_transforms=x_transforms_val, 
                            y_transforms=y_transforms,
                            lbl_type= model_params['task_type'])
    val_loader = DataLoader(val_data, shuffle=False, drop_last=False, 
                            batch_size=batch_size, num_workers=num_workers) # HINT don't use num_workers as it doesnt go well with the outer parallel jobs, multiprocessing_context='fork') #
    # show one sample MRI from the validation set before and after applying the transforms
    if debug: 
        # enable debug_print in the model_params 
        model_params['debug_print'] = True 
        # the debug plots are saved to disk (no experiment logger is used)
        save_fig_path = output_dir + '/figures/' 
        os.makedirs(save_fig_path, exist_ok=True)
        # plot a sample MRI before augmentation
        rand_sub_idx = np.random.randint(0, len(y_data[val_mask]))
        X_i, y_i = X_data[val_mask][rand_sub_idx], y_data[val_mask][rand_sub_idx]
        show_MRI_stats(X_i, save_fig_path=save_fig_path+'sample',
            title=f"Sample i={rand_sub_idx}: X shape={X_i.shape},  y={y_i}")
        # plot the same sample again after augmentation
        data_sample = train_data[rand_sub_idx]
        X_i, y_i = data_sample[0][0].numpy(), data_sample[1].numpy() # remove the batch dimension with an extra [0] indexing
        show_MRI_stats(X_i, save_fig_path=save_fig_path+'sample_processed',
            title=f"Sample i={rand_sub_idx} after augmentation: X shape={X_i.shape},  y={y_i}")

    ### 3) LOAD MODEL 
    model = model_class(**model_params)

    # if debug: print(f"[DL PIPE][{output_dir.replace('output/',''):50s}] {'-'*30}  Model Architecture  {'-'*30}\n{model}", flush=True)
    lightning_model = LightningModel(model, 
                        y_transform_fn=y_transform_fn, 
                        **lightning_model_params)

    # No Lightning logger is attached: the outputs are the checkpoints, val_ids.json and holdout_results.json.
    loggers = []

    # use ModelCheckpoint callback 
    callbacks.append(ModelCheckpoint(dirpath=output_dir + '/checkpoints/',  # DeepRepViz Callback expects model to be saved in a folder called 'checkpoints'
                                    **ckpt_callback_kwargs))

    trainer = L.Trainer(callbacks=callbacks,
                        logger=loggers,
                        enable_progress_bar= False if not debug else True,
                        # if debug mode, overfit only 5 batches
                        overfit_batches= 0 if not debug else 5, 
                        devices=gpus if torch.cuda.is_available() else None,
                        gradient_clip_algorithm='norm', # clip gradients by norm by default
                        **lightning_trainer_params) # deterministic=True
    # Fit the model to the data
    trainer.fit(model=lightning_model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    
    # After training is done, run holdout testing if requested
    if holdout_h5_file is not None:
        best_ckpt = trainer.checkpoint_callback.best_model_path
        if best_ckpt:
            runDLpipelineTest(
                holdout_h5_file=holdout_h5_file,
                output_dir=output_dir,
                best_ckpt_path=best_ckpt,
                model_class=model_class,
                model_params=model_params,
                gpus=gpus,
                batch_size=batch_size,
                num_workers=num_workers,
                h5_y_name=h5_y_name,
                y_transform_fn=y_transform_fn,
                debug=debug,
            )
        else:
            print(f'[RUN DL PIPE][WARN] No best checkpoint found after training, skipping holdout test.')
    return trainer, loggers

def runDLpipelineTest(holdout_h5_file, output_dir, best_ckpt_path,
                      model_class, model_params, gpus,
                      batch_size, num_workers, h5_y_name, y_transform_fn=None, debug=False,
                      out_filename='holdout_results.json'):
    """Run inference on holdout data using the best checkpoint and save metrics to a JSON file.

    Pass out_filename='holdout_results_ood.json' when evaluating on a custom OOD test set so
    the standard holdout_results.json is not overwritten.
    """
    print(f"[RUN DL PIPE][TEST] Running holdout test with checkpoint: {best_ckpt_path}")
    n_max = 100 if debug else None
    with h5py.File(holdout_h5_file, 'r') as f:
        X_hold = f['X'][:n_max]
        lbl_key = [k for k in f.keys() if k.lower() == h5_y_name.lower()]
        assert lbl_key, f"Label '{h5_y_name}' not found in holdout h5. Keys: {list(f.keys())}"
        y_hold = f[lbl_key[0]][:n_max]

    task_type = model_params.get('task_type', 'classif_binary')
    x_transforms = transforms.Compose([IntensityRescale(masked=True), ToTensor3D()])

    # Load checkpoint first so we can fall back to its stored scaler if y_transform_fn wasn't passed
    model = model_class(**{**model_params, 'debug_print': False})
    lightning_model = LightningModel.load_from_checkpoint(best_ckpt_path, model=model, weights_only=False)
    if y_transform_fn is None:
        y_transform_fn = lightning_model.y_transform_fn

    y_transforms = [y_transform_fn.transform] if y_transform_fn is not None else None
    hold_data = MRIDataloader(X_hold, y_hold, x_transforms=x_transforms, y_transforms=y_transforms, lbl_type=task_type)
    hold_loader = DataLoader(hold_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    trainer = L.Trainer(
        devices=gpus if torch.cuda.is_available() else 1,
        logger=False,
        enable_progress_bar=False,
    )
    results = trainer.test(lightning_model, hold_loader, verbose=False)
    results_dict = {k: float(v) for k, v in results[0].items()} if results else {}

    out_path = f"{output_dir}/{out_filename}"
    with open(out_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"[RUN DL PIPE][TEST] Holdout results saved to {out_path}: {results_dict}")
    return results_dict


###########################################################################################
########################             MAIN function end             ########################
###########################################################################################

if __name__ == "__main__":
    start_time = datetime.now()
    print(f"{'-'*100}\n[RUN DL PIPE] Script started on {str(start_time).split('.')[0]}\n{'-'*100}")

    parser = argparse.ArgumentParser('runDLpipeline Setting')
    parser.add_argument('config', type=str, help='path to flat config file (configs/{name}.py)')
    parser.add_argument('-s', '--unique_name', type=str, default='',
                        help='suffix appended to output folder name')
    parser.add_argument('-d', '--debug', action='store_true', help='enable debug mode')
    parser.add_argument('-g', '--gpus', type=str, default='[0]',
                        help='GPU list, e.g. "[0]" or "[0,1]"')
    parser.add_argument('-t', '--holdout_test', action='store_true',
                        help='run holdout test after training')
    parser.add_argument('--trial_idx', type=int, default=0,
                        help='CV fold index to run (0-indexed). Set via SLURM_ARRAY_TASK_ID.')
    parser.add_argument('--n_cv_trials', type=int, default=1,
                        help='Total number of CV folds. Derived from SLURM array size (SLURM_ARRAY_TASK_MAX+1).')
    parser.add_argument('--holdout_only', action='store_true',
                        help='skip training; run holdout test on existing checkpoint')
    parser.add_argument('--holdout_file', type=str, default=None,
                        help='override cfg.H5_HOLD_FILE with a custom h5 path (for OOD evaluation)')
    parser.add_argument('--out_filename', type=str, default=None,
                        help='override output JSON filename (default: holdout_results_ood.json with --holdout_file)')
    option = parser.parse_args()

    config_name = option.config
    DEBUG_MODE = option.debug
    GPUS = eval(option.gpus)
    TRIAL_IDX = option.trial_idx
    N_CV_TRIALS = option.n_cv_trials

    pkg = importlib.import_module(config_name.replace('/', '.').replace('.py', ''))
    cfg = deepcopy(pkg.Config)
    cfg_path = os.path.abspath(sys.modules[cfg.__module__].__file__)
    OUTPUT_DIR = dirname(cfg_path).replace('configs', 'output')
    # Remove the leftovers of earlier debug runs (-d) of ALL configs: every folder in output/ whose name contains 'debugmode'.
    os.system(f'rm -rf {OUTPUT_DIR}/*debugmode*')

    # Deep-copy the single model setting so debug modifications don't mutate the class
    cfg_setting = deepcopy(cfg.MODEL_SETTING)

    # Apply per-trial overrides (e.g. save all checkpoints for trial 0)
    per_trial_overrides = getattr(cfg, 'PER_TRIAL_OVERRIDES', {})
    for key, val in per_trial_overrides.get(TRIAL_IDX, {}).items():
        cfg_setting[key] = val
        print(f"[INFO][RUN DL PIPE] PER_TRIAL_OVERRIDES[{TRIAL_IDX}]: {key} = {val}")

    if DEBUG_MODE:
        cfg.RAND_STATE = 42
        cfg_setting['lightning_trainer_params']['max_epochs'] = 5
        cfg_setting['batch_size'] = 8
        print(f"{'-'*20} Running in DEBUG MODE {'-'*20} \
                \n Forcing settings:\
                \n\tRAND_STATE: {cfg.RAND_STATE}\
                \n\tN_CV_TRIALS: {N_CV_TRIALS}\
                \n\tmax_epochs: 5\
                \n\tbatch_size: 8")

    if cfg.RAND_STATE is not None:
        # CV split geometry is keyed on cfg.RAND_STATE directly (shared across trials so every
        # trial_idx sees the same fold assignment); model init is keyed on a per-trial offset so
        # each of the N_CV_TRIALS trials gets its own initialization.
        init_seed = cfg.RAND_STATE + TRIAL_IDX
        random.seed(init_seed)
        np.random.seed(init_seed)
        torch.manual_seed(init_seed)

    if option.holdout_only:
        holdout_h5_file = option.holdout_file or getattr(cfg, 'H5_HOLD_FILE', None)
        assert holdout_h5_file, "--holdout_only requires cfg.H5_HOLD_FILE or --holdout_file to be set"
        config_stem = basename(config_name).replace('.py', '')
        suffix = f'__{option.unique_name.strip("_")}' if option.unique_name else ''
        OUTPUT_DIR_RUN = f"{OUTPUT_DIR}/{config_stem}{suffix}"
        output_dir = f'{OUTPUT_DIR_RUN}/trial_{TRIAL_IDX}'
        ckpt_files = glob(f'{output_dir}/checkpoints/*.ckpt')
        assert ckpt_files, f'[holdout_only] No checkpoint found in {output_dir}/checkpoints/'

        # Pin to the checkpoint with the lowest holdout loss (DeepRepVizBackend's own
        # best_ckpt_by="loss_holdout" criterion) so OOD/holdout evaluation always runs on
        # the exact same checkpoint that the layer7 ICON/lin_probe scores were computed
        # from. Resolved by scanning each checkpoint's OWN deeprepvizlog/{ckpt}/metametadata.json
        # (written by step 03/04) rather than trusting deeprepvizlog/best_checkpoint.json's
        # cached ckpt_name directly: that bookkeeping file has been observed to mislabel the
        # checkpoint (its cached metrics belong to a different epoch than the name it
        # stores), likely from a non-deterministic os.listdir()-based index mapping upstream.
        # Falls back to the MAE_val-min filename heuristic only when no per-checkpoint
        # metametadata exists yet (i.e. before step 03/04 has ever been run).
        meta_paths = glob(f'{output_dir}/deeprepvizlog/*/metametadata.json')
        best_ckpt = None
        if meta_paths:
            best_loss, best_ckpt_name = float('inf'), None
            for mp in meta_paths:
                with open(mp) as f:
                    loss_holdout = json.load(f).get('metrics', {}).get('loss_holdout')
                if loss_holdout is not None and loss_holdout < best_loss:
                    best_loss, best_ckpt_name = loss_holdout, basename(dirname(mp))
            assert best_ckpt_name is not None, \
                f"[holdout_only] No checkpoint under {output_dir}/deeprepvizlog/*/metametadata.json has a 'loss_holdout' metric"
            best_ckpt_path = f'{output_dir}/checkpoints/{best_ckpt_name}.ckpt'
            assert exists(best_ckpt_path), \
                f"[holdout_only] Resolved best checkpoint '{best_ckpt_name}' (loss_holdout={best_loss}) but " \
                f"{best_ckpt_path} does not exist."
            best_ckpt = best_ckpt_path

        if best_ckpt is None:
            def _ckpt_score(p):
                m = re.search(r'MeanAbsoluteError_val=([\d]+\.[\d]+)', p)
                if m: return float(m.group(1))
                m2 = re.search(r'loss_val=([\d]+\.[\d]+)', p)
                if m2: return float(m2.group(1))
                return float('inf')
            best_ckpt = min(ckpt_files, key=_ckpt_score)

        # Save to a separate file when using a custom OOD h5 so the standard results are not overwritten
        out_filename = option.out_filename or ('holdout_results_ood.json' if option.holdout_file else 'holdout_results.json')
        gpu_i = GPUS[0] if torch.cuda.is_available() else None
        print(f"[RUN DL PIPE][holdout_only] trial {TRIAL_IDX} — checkpoint: {best_ckpt}", flush=True)
        runDLpipelineTest(
            holdout_h5_file=holdout_h5_file,
            output_dir=output_dir,
            best_ckpt_path=best_ckpt,
            model_class=cfg_setting['model_class'],
            model_params=cfg_setting['model_params'],
            gpus=[gpu_i],
            batch_size=cfg_setting.get('batch_size', 16),
            num_workers=cfg_setting.get('num_workers', 8),
            h5_y_name=cfg.LABEL,
            debug=DEBUG_MODE,
            out_filename=out_filename,
        )
        sys.exit(0)

    # Load data from the single h5 file
    h5_file = cfg.H5_FILE
    print(f"[INFO][RUN DL PIPE] Loading data from h5 file : {h5_file} "
          f"(size = {os.path.getsize(h5_file)/1024**3:.2f}GB) into memory", flush=True)
    start_time_data = datetime.now()
    with h5py.File(h5_file, 'r') as data:
        assert 'i' in data.keys(), \
            f"h5file must contain column 'i' with unique subject IDs. Keys: {list(data.keys())}"
        assert 'X' in data.keys(), \
            f"h5file must contain column 'X' with imaging data. Keys: {list(data.keys())}"
        n_samples = len(data['i'])
        n_max_samples = 100 if DEBUG_MODE else (cfg.N_MAX_SAMPLES if cfg.N_MAX_SAMPLES is not None else n_samples)
        if DEBUG_MODE:
            print(f"[DEBUG][RUN DL PIPE] using only {n_max_samples} data points")
        i_data = data['i'][:n_max_samples]
        X_data = data['X'][:n_max_samples]
        # resolve label name (case-insensitive)
        lbl = [col for col in data.keys() if col.lower() == cfg.LABEL.lower()]
        assert lbl, f"Label '{cfg.LABEL}' not found in h5file. Columns: {list(data.keys())}"
        lbl = lbl[0]
        y_data = data[lbl][:n_max_samples]
    data_load_time = int((datetime.now() - start_time_data).total_seconds())
    print(f"[INFO][RUN DL PIPE] Dataset loaded successfully in {data_load_time//60}m:{data_load_time%60}s..", flush=True)

    # Holdout file
    holdout_h5_file = None
    if option.holdout_test:
        h5_hold = getattr(cfg, 'H5_HOLD_FILE', None)
        assert h5_hold is not None, \
            "[RUN DL PIPE][ERROR] --holdout_test requested but cfg.H5_HOLD_FILE is not set."
        holdout_h5_file = h5_hold
        print(f"[RUN DL PIPE] Holdout test will be performed using: {holdout_h5_file}", flush=True)

    # Output directory
    h5_name     = basename(h5_file).replace('.h5', '')  # kept for logging only
    config_stem = basename(config_name).replace('.py', '')
    assert config_stem.split('__')[2] == cfg.LABEL, \
        f"Config filename label '{config_stem.split('__')[2]}' does not match cfg.LABEL '{cfg.LABEL}'"
    suffix = ''
    if option.unique_name:
        suffix += f'__{option.unique_name.strip("_")}'
    if DEBUG_MODE:
        suffix += '__debugmode'
    OUTPUT_DIR_RUN = f"{OUTPUT_DIR}/{config_stem}{suffix}"
    os.makedirs(OUTPUT_DIR_RUN, exist_ok=True)
    # All trials (SLURM array tasks) of a config share OUTPUT_DIR_RUN. Only THIS trial's folder is deleted when it is
    # re-run, because deleting the whole directory would also remove the trials written by the other array tasks
    # (checkpoints, val_ids.json, deeprepvizlog/).
    trial_dir_old = f"{OUTPUT_DIR_RUN}/trial_{TRIAL_IDX}"
    if os.path.isdir(trial_dir_old):
        print(f"[RUN DL PIPE][WARN] output dir '{trial_dir_old}' already exists, deleting old files.")
        shutil.rmtree(trial_dir_old, ignore_errors=True)
    os.system(f'cp {config_name} {OUTPUT_DIR_RUN}/config.py')

    # Build CV splitter and pick the requested trial
    task_type = cfg_setting['model_params']['task_type']
    if N_CV_TRIALS <= 1:
        splitter = ShuffleSplit(n_splits=1, test_size=0.2, random_state=cfg.RAND_STATE)
    else:
        splitter = StratifiedKFold(n_splits=N_CV_TRIALS, shuffle=True, random_state=cfg.RAND_STATE)
    strat_by = y_data.copy()
    if task_type == 'regression':
        strat_by = pd.cut(strat_by, bins=5, labels=False)
    all_splits = list(splitter.split(strat_by, strat_by))
    assert TRIAL_IDX < len(all_splits), \
        f"--trial_idx={TRIAL_IDX} out of range; --n_cv_trials={N_CV_TRIALS} yields {len(all_splits)} split(s)."
    _, val_idx = all_splits[TRIAL_IDX]
    trial_name = f'trial_{TRIAL_IDX}'

    gpu_i = GPUS[0] if torch.cuda.is_available() else None
    cfg_setting['gpus'] = [gpu_i]

    print(f"[INFO][RUN DL PIPE] Running trial {TRIAL_IDX}/{N_CV_TRIALS-1} | "
          f"h5={h5_name} | label={lbl} | model={cfg.MODEL_NAME} | GPU={gpu_i}", flush=True)

    DLpipeline(
        X_data=X_data, y_data=y_data, i_data=i_data,
        data_val_idx=val_idx,
        h5_X_name='X', h5_y_name=lbl,
        trial=trial_name,
        output_dir=f'{OUTPUT_DIR_RUN}/{trial_name}',
        debug=DEBUG_MODE,
        holdout_h5_file=holdout_h5_file,
        **cfg_setting,
    )

    end_time = datetime.now()
    elapsed = int((end_time - start_time).total_seconds())
    print(f"[INFO][RUN DL PIPE] Finished in {elapsed//60}m:{elapsed%60}s", flush=True)
    print(f"{'-'*100}\n[INFO][RUN DL PIPE] Script finished on {str(end_time).split('.')[0]}\n{'-'*100}", flush=True)