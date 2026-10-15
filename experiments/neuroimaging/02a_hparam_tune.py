#!/usr/bin/python3
"""Minimal Optuna hyperparameter search for the ICON DL pipeline.

Reuses DLpipeline() from 02b_runDLpipeline.py. Runs N_TRIALS with
reduced max_epochs on the first CV fold. Saves the best params to
configs/_optuna_hptune/{config_stem}/best_params.json (+ trials.csv, study.pkl).

Usage:
    python 02a_hparam_tune.py configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py --n_trials 20 -g '[0]'
    python 02a_hparam_tune.py configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py --n_trials 5 -g '[0]' -d
"""
from datetime import datetime
import gc
import os, sys
import shutil
import tempfile
from os.path import dirname, abspath, join, basename
import argparse
import importlib
import json
import pickle
import random
import numpy as np
import pandas as pd
from copy import deepcopy

import torch
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, ShuffleSplit
from sklearn.preprocessing import StandardScaler
import h5py
import optuna
from optuna.integration.pytorch_lightning import PyTorchLightningPruningCallback

ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)

# Import DLpipeline from the sibling script
_script_dir = dirname(abspath(__file__))
if _script_dir not in sys.path: sys.path.insert(0, _script_dir)
from importlib.util import spec_from_file_location, module_from_spec
_spec = spec_from_file_location("runDLpipeline", join(_script_dir, "02b_runDLpipeline.py"))
_mod  = module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DLpipeline = _mod.DLpipeline

import logging
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.WARNING)
optuna.logging.set_verbosity(optuna.logging.WARNING)


###############################################################################
# Hyperparameter search space
###############################################################################
SEARCH_SPACE = {
    "lr":                 dict(type="float",       low=1e-5, high=1e-2, log=True),
    "weight_decay":       dict(type="float",       low=1e-8, high=1e-3, log=True),
    "scheduler_factor":   dict(type="float",       low=0.3,  high=0.9),
    "scheduler_patience": dict(type="categorical", choices=[1, 2, 3, 5]),
    # "batch_size": dict(type="categorical", choices=[16, 32, 64]),
    # "loss": dict(type="categorical", choices=["mse", "huber"]), # for regression tasks
}


def suggest_params(trial):
    params = {}
    for name, spec in SEARCH_SPACE.items():
        if spec["type"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
    return params


###############################################################################
# Objective
###############################################################################
def make_objective(cfg, X_data, y_data, i_data, val_idx,
                   output_dir_tune, gpus, debug, max_epochs_tune):

    def objective(trial):
        cfg_setting = deepcopy(cfg.MODEL_SETTING)

        # Apply suggested hyperparameters
        params = suggest_params(trial)
        cfg_setting['lightning_model_params']['optimizer_params']['lr']           = params['lr']
        cfg_setting['lightning_model_params']['optimizer_params']['weight_decay'] = params['weight_decay']
        sched = cfg_setting['lightning_model_params'].get('scheduler_params')
        if sched is not None:
            sched['factor']  = params['scheduler_factor']
            sched['patience'] = params['scheduler_patience']
        cfg_setting['lightning_trainer_params']['max_epochs'] = max_epochs_tune
        if debug:
            cfg_setting['batch_size'] = 8

        # Add pruning callback
        pruning_cb = PyTorchLightningPruningCallback(trial, monitor='loss_val')
        cfg_setting['callbacks'] = deepcopy(cfg_setting.get('callbacks', [])) + [pruning_cb]

        gpu_i = gpus[0] if torch.cuda.is_available() else None
        cfg_setting['gpus'] = [gpu_i]

        cfg_setting['ckpt_callback_kwargs'] = dict(monitor='loss_val', mode='min', save_top_k=0)
        tmp_dir = tempfile.mkdtemp()
        try:
            trainer, _ = DLpipeline(
                X_data=X_data, y_data=y_data, i_data=i_data,
                data_val_idx=val_idx,
                h5_X_name='X', h5_y_name=cfg._label,
                trial=f'trial_{trial.number}',
                output_dir=tmp_dir,
                debug=debug,
                holdout_h5_file=None,
                **cfg_setting,
            )
            val_loss = trainer.callback_metrics.get('loss_val', float('inf'))
            return float(val_loss)
        except optuna.exceptions.TrialPruned:
            raise
        except Exception as e:
            print(f"[WARN][hparam_tune] Trial {trial.number} failed: {e}")
            return float('inf')
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            gc.collect()
            torch.cuda.empty_cache()

    return objective


###############################################################################
# Main
###############################################################################
if __name__ == "__main__":
    start_time = datetime.now()

    parser = argparse.ArgumentParser('runDLpipeline Hyperparameter Tuning')
    parser.add_argument('config',     type=str, help='path to flat config file')
    parser.add_argument('-g', '--gpus',     type=str, default='[0]')
    parser.add_argument('-d', '--debug',    action='store_true')
    parser.add_argument('--n_trials',       type=int, default=50)
    parser.add_argument('--n_cv_trials',    type=int, default=5,
                        help='Number of CV folds used to determine the train/val split geometry.')
    parser.add_argument('--max_epochs',     type=int, default=30,
                        help='max epochs per Optuna trial (default 30; use 5 in debug)')
    option = parser.parse_args()

    GPUS      = eval(option.gpus)
    DEBUG     = option.debug
    N_TRIALS  = 5 if DEBUG else option.n_trials
    MAX_EPOCHS_TUNE = 5 if DEBUG else option.max_epochs

    # Load config
    pkg = importlib.import_module(option.config.replace('/', '.').replace('.py', ''))
    cfg = deepcopy(pkg.Config)

    if cfg.RAND_STATE is not None:
        random.seed(cfg.RAND_STATE)
        np.random.seed(cfg.RAND_STATE)
        torch.manual_seed(cfg.RAND_STATE)

    # Output directory
    cfg_stem = basename(option.config).replace('.py', '')
    cfg_dir  = dirname(abspath(option.config))
    output_dir_tune = join(cfg_dir, '_optuna_hptune', cfg_stem)
    os.makedirs(output_dir_tune, exist_ok=True)

    # Load data
    h5_file = cfg.H5_FILE
    n_max = 100 if DEBUG else None
    print(f"[HPARAM TUNE] Loading {h5_file} ({'debug: 100 samples' if DEBUG else 'full'})...")
    with h5py.File(h5_file, 'r') as data:
        lbl = [k for k in data.keys() if k.lower() == cfg.LABEL.lower()][0]
        cfg._label = lbl
        n = min(n_max or len(data['i']), len(data['i']))
        i_data = data['i'][:n]
        X_data = data['X'][:n]
        y_data = data[lbl][:n]

    # Build CV splitter — use first fold for all Optuna trials
    task_type = cfg.MODEL_SETTING['model_params']['task_type']
    n_cv_trials = option.n_cv_trials
    if n_cv_trials <= 1:
        splitter = ShuffleSplit(n_splits=1, test_size=0.2, random_state=cfg.RAND_STATE or 42)
    else:
        splitter = StratifiedKFold(n_splits=n_cv_trials, shuffle=True,
                                   random_state=cfg.RAND_STATE or 42)
    strat_by = y_data.copy()
    if task_type == 'regression':
        strat_by = pd.cut(strat_by, bins=5, labels=False)
    _, val_idx = list(splitter.split(strat_by, strat_by))[0]

    print(f"[HPARAM TUNE] Starting Optuna study: {N_TRIALS} trials, max_epochs={MAX_EPOCHS_TUNE}")
    print(f"[HPARAM TUNE] Search space: {list(SEARCH_SPACE.keys())}")
    print(f"[HPARAM TUNE] Output dir: {output_dir_tune}")

    sampler = optuna.samplers.TPESampler(seed=42)
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=min(5, N_TRIALS//2),
                                          n_warmup_steps=5)
    study = optuna.create_study(direction='minimize', sampler=sampler, pruner=pruner)

    objective = make_objective(cfg, X_data, y_data, i_data, val_idx,
                                output_dir_tune, GPUS, DEBUG, MAX_EPOCHS_TUNE)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    # Save results
    best = study.best_trial
    best_params = {**best.params, 'best_val_loss': best.value}
    print(f"\n[HPARAM TUNE] Best trial #{best.number}: loss_val={best.value:.4f}")
    for k, v in best.params.items():
        print(f"  {k}: {v:.6g}")

    with open(join(output_dir_tune, 'best_params.json'), 'w') as f:
        json.dump(best_params, f, indent=2)
    with open(join(output_dir_tune, 'study.pkl'), 'wb') as f:
        pickle.dump(study, f)

    # Save per-trial summary
    rows = []
    for t in study.trials:
        row = {'trial': t.number, 'val_loss': t.value, 'state': str(t.state)}
        row.update(t.params)
        rows.append(row)
    import csv
    with open(join(output_dir_tune, 'trials.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    elapsed = int((datetime.now() - start_time).total_seconds())
    print(f"\n[HPARAM TUNE] Finished in {elapsed//60}m:{elapsed%60}s")
    print(f"[HPARAM TUNE] Results saved to {output_dir_tune}/")
    param_str = ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in best.params.items())
    print(f"[HPARAM TUNE] To use best params, update config: {param_str}")
