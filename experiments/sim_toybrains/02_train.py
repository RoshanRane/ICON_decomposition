#!/usr/bin/python3
# print date and time
from datetime import datetime
start_time = datetime.now()
print(f"{'-'*100}\n[TRAIN] Script started on {str(start_time).split('.')[0]}\n{'-'*100}")

# standard python packages
import os, sys, shutil
from os.path import dirname, abspath, join, basename
from glob import glob
import importlib.util
import numpy as np
import pandas as pd
import random
from copy import copy, deepcopy
import argparse
from datetime import datetime

from sklearn.model_selection import StratifiedShuffleSplit

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

from lightning_model import LightningModel
# import the ToyBrains library (v1.1.0, see README.md): location from $TOYBRAINS_DIR, default <repo>/external/toybrains.
# Its top-level package is called `utils` (generic name), hence TOYBRAINS_DIR is put on sys.path. The trained
# checkpoints pickle `utils.DLutils.SimpleCNN`, so the same ToyBrains version is needed to load them again.
TOYBRAINS_DIR = os.environ.get('TOYBRAINS_DIR') or abspath(join(dirname(abspath(__file__)), '../../external/toybrains'))
if TOYBRAINS_DIR not in sys.path: sys.path.append(TOYBRAINS_DIR)
from utils.DLutils import ToyBrainsDataloader

# disable some unneccesary lightning warnings
import logging
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.WARNING)

# set GPU settings
torch.set_float32_matmul_precision('medium')
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

###########################################################################################
############       MAIN function: train deep learning models on toybrains     #############
###########################################################################################

def fit_DL_model(dataset_path,
                datasplit_df, trial='trial_0',
                ID_col='subjectID', label_col='lbl_y', datasplit_col='datasplit',
                model_class=None,
                learning_rate=0.05,
                model_kwargs=dict(num_classes=1, act_size_penultimate=128, act_size_antepenultimate=256),
                trainer_args=dict(max_epochs=50, devices=[1]),
                batch_size=64, num_workers=8,
                early_stop_patience=15,
                show_batch=False, random_seed=None, debug=False,
                unique_name=''):
    """Train one CV trial of `model_class` on the toybrains dataset at `dataset_path`.

    The default values of the keyword arguments above (learning_rate=0.05, max_epochs=50, batch_size=64, ...)
    are NOT used by the command line entry point: `__main__` always passes the values of the Config file
    (learning rate, batch size, max epochs, early-stopping patience, see configs/_generate_train_configs.py).

    Training stops through EarlyStopping on `val_loss` (`early_stop_patience` epochs without improvement) or at
    `max_epochs`. No `ModelCheckpoint` is configured, so Lightning's default one keeps only the latest
    checkpoint: the checkpoint that is used downstream is the LAST epoch, not the epoch of the best `val_loss`.

    NOTE: this function does not call `run_deeprepviz_logger`; activation/gradient extraction is a
    separate, re-runnable pipeline step (see 03_extract_activations.py), mirroring the melanoma/neuroimaging
    experiments where training (02) and activation extraction (03) are independent stages.
    """
    # forcefully set a random seed in debug mode
    if random_seed is None and debug:
        random_seed = 42
    if random_seed is not None:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        random.seed(random_seed)
        L.seed_everything(random_seed)

    # load the dataset
    dataset_name = basename(dataset_path)

    # split the dataset as defined in the datasplit_df
    if datasplit_df.index.name == ID_col: datasplit_df = datasplit_df.reset_index()
    # Select a specific trial given by 'trial' out of the k-folds
    datasplit_df = datasplit_df.rename(columns={trial: datasplit_col})
    datasplit_df = datasplit_df[[ID_col, label_col, datasplit_col]]

    df_train = datasplit_df[datasplit_df[datasplit_col] == 'train']
    df_val = datasplit_df[datasplit_df[datasplit_col] == 'val']
    print(f"[TRAIN][INFO] Dataset Loaded: {dataset_name} \n\tn(Training data) = {len(df_train)} \
\n\tn(Validation data) = {len(df_val)}")

    # Create Pytorch data loaders: (1) Train
    train_dataset = ToyBrainsDataloader(
        img_names=df_train[ID_col].values,
        labels=df_train[label_col].values,
        img_dir=dataset_path + '/train/images',
        transform=transforms.Compose([transforms.ToTensor()])  # scale image to [0,1] range
        )
    train_loader = DataLoader(
                    dataset=train_dataset,
                    shuffle=True, batch_size=batch_size, drop_last=True,
                    num_workers=num_workers,
                    )
    # Create Pytorch data loaders: (2) Validation
    val_dataset = ToyBrainsDataloader(
        img_names=df_val[ID_col].values,
        labels=df_val[label_col].values,
        img_dir=dataset_path + '/train/images',
        transform=transforms.Compose([transforms.ToTensor()])  # scale image to [0,1] range
        )
    val_loader = DataLoader(
                    dataset=val_dataset,
                    shuffle=False, batch_size=batch_size, drop_last=True,
                    num_workers=num_workers,
                    )

    if show_batch:
        from utils.DLutils import viz_batch
        viz_batch(val_loader, title="Validation data")

    # load model
    model = model_class(**model_kwargs)
    lightning_model = LightningModel(model, learning_rate=learning_rate,
                                     num_classes=model_kwargs['num_classes'])

    # configure TensorBoardLogger as the main logger
    # create a unique name for the logs based on the dataset, model and user provided suffix
    if unique_name != '': unique_name = '_' + unique_name
    unique_name = f'{dataset_name}__{model_class.__name__}{unique_name}'
    loggers = [TensorBoardLogger(save_dir='output', name=unique_name, version=trial)]

    callbacks = []
    if early_stop_patience:
        callbacks.append(EarlyStopping(monitor="val_loss", mode="min",
                                       patience=early_stop_patience))

    trainer = L.Trainer(callbacks=callbacks,
                        logger=loggers,
                        overfit_batches=5 if debug else 0,
                        log_every_n_steps=2 if debug else 20,
                        **trainer_args)
    trainer.fit(
        model=lightning_model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader)

    print(f'[TRAIN][INFO] Finished training. Saved checkpoint (last epoch): {trainer.checkpoint_callback.best_model_path}\n\
[TRAIN][INFO] Run 03_extract_activations.py next to extract DeepRepViz activations/gradients for this checkpoint.')

    return trainer, loggers

###########################################################################################
########################             MAIN function end             ########################
###########################################################################################

def _load_config(config_file):
    spec = importlib.util.spec_from_file_location("config", config_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one CV trial of a ToyBrains DL model, as defined by a flat configs/*.py Config file.")
    parser.add_argument('config_file', type=str, help="Path to a flat configs/{dataset}__{model}.py file (see configs/_generate_train_configs.py).")
    parser.add_argument('--trial_idx', type=int, default=0, help="Which CV trial (0-indexed) to train. Maps 1:1 to the SLURM array index in script_02-train.sh.")
    parser.add_argument('--n_cv_trials', type=int, default=None, help="Total number of CV trials/folds to split the data into (defaults to Config.N_FOLD).")
    parser.add_argument('--no_ood_val', action='store_true')
    parser.add_argument('--gpus', nargs='+', default=None, type=int)
    parser.add_argument('-d', '--debug', action='store_true')
    parser.add_argument('-r', '--random_seed', default=None, type=int,
                         help="Base random seed for the CV split and model init. Defaults to Config.RANDOM_SEED when not given.")
    args = parser.parse_args()

    Config = _load_config(args.config_file)
    if args.random_seed is None:
        args.random_seed = getattr(Config, 'RANDOM_SEED', None)
    n_cv_trials = args.n_cv_trials or Config.N_FOLD
    assert 0 <= args.trial_idx < n_cv_trials, f"trial_idx={args.trial_idx} must be in [0, {n_cv_trials})"

    # resolve the on-disk dataset directory: it is prefixed with 'toybrains_n{N}_' by 01_prepare_data.py
    dataset_matches = sorted(glob(f"dataset/*{Config.DATASET_NAME}"))
    assert len(dataset_matches) == 1, f"Expected exactly 1 dataset directory matching '*{Config.DATASET_NAME}' but found: {dataset_matches}. \
Run 01_prepare_data.py first (see README.md)."
    DATA_DIR = abspath(dataset_matches[0])
    DATA_CSV = glob(DATA_DIR + '/train/toybrains*.csv')
    assert len(DATA_CSV) == 1, f"Expected exactly 1 toybrains*.csv under {DATA_DIR}/train/, found: {DATA_CSV}"
    DATA_CSV = DATA_CSV[0]

    ID_COL = Config.ID_COL
    LABEL_COL = Config.LABEL
    # derive the architecture suffix (e.g. "2048-512") from Config.MODEL_NAME (e.g. "SimpleCNN_2048-512")
    # so that output/{dataset}__{model_class.__name__}_{suffix}/ matches Config.MODEL_NAME exactly --
    # this is required by run_deeprepviz_logger.py/04_run_backend.py which all
    # parse the output directory name back into (dataset, model, trial).
    unique_name = Config.MODEL_NAME.split('_', 1)[-1]

    model_setting = deepcopy(Config.MODEL_SETTING)
    max_epochs = model_setting['max_epochs']
    batch_size = model_setting['batch_size']

    if args.debug:
        # start from a clean output directory of THIS config's debug run: only the directory this debug
        # mode creates (its name ends in 'debugmode') is removed, never a regular output/ directory
        shutil.rmtree(join('output', f"{basename(DATA_DIR)}__{model_setting['model_class'].__name__}_{unique_name}debugmode"),
                      ignore_errors=True)
        unique_name = unique_name + 'debugmode'
        max_epochs = 2
        batch_size = 5
        n_cv_trials = min(n_cv_trials, 2)

    num_workers = model_setting['num_workers'] if batch_size > 8 else batch_size
    start_time = datetime.now()

    # prepare the data splits as a dataframe mapping the subjectID to the split and trial
    data = pd.read_csv(DATA_CSV)
    assert ID_COL in data.columns, f"ID_col={ID_COL} not present in the dataset's csv file. Available colnames = {data.columns.tolist()}"
    assert LABEL_COL in data.columns, f"label_col={LABEL_COL} not present in the dataset's csv file. Available colnames = {data.columns.tolist()}"

    ### SPLITS: Create the n-fold splits for the data (same split logic/seed regardless of which trial_idx is requested,
    ### so that each SLURM array task independently reproduces the identical global k-fold assignment)
    datasplit_df = data.drop(columns=[c for c in data.columns if c not in [ID_COL, LABEL_COL]])
    datasplit_df = datasplit_df.set_index(ID_COL)
    for trial in range(n_cv_trials):
        datasplit_df[f'trial_{trial}'] = 'unknown'

    trainval_idxs = datasplit_df.index
    splitter = StratifiedShuffleSplit(n_splits=n_cv_trials, test_size=0.1, random_state=args.random_seed)
    splits = splitter.split(trainval_idxs, y=datasplit_df[LABEL_COL])
    for trial_idx, (train_idxs_i, val_idxs_i) in enumerate(splits):
        datasplit_df.loc[trainval_idxs[train_idxs_i], f'trial_{trial_idx}'] = 'train'
        datasplit_df.loc[trainval_idxs[val_idxs_i], f'trial_{trial_idx}'] = 'val'

    datasplit_df = datasplit_df.sort_index()
    assert (datasplit_df.filter(like='trial').map(lambda x: x != 'unknown')).all().all(), \
        f"some data points are not assigned to any split. {datasplit_df}"

    ### MODEL: configure the DL model from the Config
    accelerator = "gpu" if args.gpus is not None else "auto"
    devices = args.gpus if args.gpus is not None else "auto"

    # each trial gets its own model-init seed, offset from the config's base seed by trial_idx,
    # so the 3 CV trials of one config are reproducible individually and distinct from each other
    # (the split above stays on the unmodified base seed, since all trials must agree on the same
    # global fold assignment)
    init_seed = args.random_seed + args.trial_idx if args.random_seed is not None else None

    trainer, logger = fit_DL_model(
                            DATA_DIR,
                            label_col=LABEL_COL, ID_col=ID_COL,
                            trial=f'trial_{args.trial_idx}', datasplit_df=datasplit_df,
                            model_class=model_setting['model_class'], model_kwargs=model_setting['model_params'],
                            debug=args.debug, random_seed=init_seed,
                            learning_rate=model_setting['learning_rate'],
                            batch_size=batch_size, num_workers=num_workers,
                            early_stop_patience=model_setting.get('early_stop_patience', 15),
                            trainer_args=dict(max_epochs=max_epochs, accelerator=accelerator, devices=devices),
                            unique_name=unique_name)

    total_time = datetime.now() - start_time
    minutes, seconds = divmod(total_time.total_seconds(), 60)
    print(f"Total runtime: {int(minutes)} minutes {int(seconds)} seconds")
