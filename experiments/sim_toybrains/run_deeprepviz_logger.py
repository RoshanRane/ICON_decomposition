"""Step 3 helper: extract DeepRepViz activations + gradients of ONE trained ToyBrains checkpoint.

`run_deeprepviz_logger()` is called by 03_extract_activations.py for every checkpoint. It loads the checkpoint
(`output/{dataset}__{model}/{trial}/checkpoints/*.ckpt`) and ALL dataset splits found in
`dataset/{dataset}/` (train and every test* split), runs one forward/backward pass through DeepRepViz
(icon_utils/deeprepviz/DeepRepViz.py) and writes, next to the checkpoint,
`deeprepvizlog/{epoch=E-step=S}/{data.csv, metametadata.json, layer*/tensors.h5, layer*/gradients.h5}`.
`metametadata.json` is written by a plain overwrite (not a merge): re-running this on a checkpoint whose
step-4/ground-truth entries already exist deletes them.
Can also be run directly (`python run_deeprepviz_logger.py -h`), from the experiment directory.
Needs the ToyBrains library (v1.1.0) at $TOYBRAINS_DIR (default <repo>/external/toybrains), see README.md.
"""
# print date and time
from datetime import datetime
start_time = datetime.now()
print(f"{'-'*100}\n[RUN LOGGER] Script started on {str(start_time).split('.')[0]}\n{'-'*100}")

# %%
# standard python packages
import os, sys
from os.path import abspath, join, dirname, isdir, basename
from glob import glob
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
from copy import copy, deepcopy
import argparse as arg
from pprint import pprint

from sklearn.preprocessing import LabelEncoder

import torch
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from torchvision import transforms
from lightning_model import LightningModel

# Paths below are resolved relative to the current working directory, which has to be this experiment
# directory (as output/ and dataset/ are cwd-relative anyway; the SLURM launchers cd here).
__file__ = os.path.curdir
# import the ToyBrains library (v1.1.0): location from $TOYBRAINS_DIR, default <repo>/external/toybrains
# (its top-level package is called `utils`, hence TOYBRAINS_DIR is put on sys.path)
TOYBRAINS_DIR = os.environ.get('TOYBRAINS_DIR') or abspath(join(dirname(__file__), '../../external/toybrains'))
if TOYBRAINS_DIR not in sys.path: sys.path.append(TOYBRAINS_DIR)
# from utils.genutils_all import break_dataset_name
from utils.DLutils import *  # ToyBrainsDataloader and all DL models

ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.deeprepviz.DeepRepViz import DeepRepViz, get_all_model_layers

######################################################################################################
# DeepRepViz (icon_utils/deeprepviz/DeepRepViz.py) computes activations and gradients in a single
# `on_save_checkpoint()` pass, controlled by the `also_grads` flag, and expects ONE combined
# `datasets_kwargs` dict (not separate train/test dicts) -- the same pattern as
# experiments/neuroimaging/03_runDeepRepViz.py.


def _load_checkpoint_and_model(ckpt_path, model_class, devices=None, save_tensorboard=False, trainer=None):
    """Derive dataset/trial paths from ckpt_path, load the checkpoint + model, build a dummy Trainer."""
    ckpt_dir = dirname(ckpt_path)
    # change output/{dataset}__{model}/{trial}/checkpoints/ to dataset/{dataset}
    model_dir = dirname(dirname(ckpt_dir.replace('output/', 'dataset/').rstrip('/')))
    dataset_path = model_dir.split('__')[0]
    model_class_name, model_name_suffix = model_dir.split('__')[1].split('_')
    trial = basename(dirname(ckpt_dir.rstrip('/')))

    # use GPU if available
    if torch.cuda.is_available():
        device = torch.device('cuda')
        if devices is None: devices = [0]  # first GPU (a hard-coded index > 0 fails on single-GPU nodes)
    else:
        device = torch.device('cpu')
        devices = None
    # PyTorch >=2.6 defaults torch.load(weights_only=True), which rejects the custom model
    # classes (e.g. SimpleCNN) pickled into the Lightning checkpoints -- only disable it for
    # checkpoints produced by 02_train.py (or downloaded from the release of this repository)
    # and trusted, since unpickling can execute code.
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = model_class.load_from_checkpoint(ckpt_path, map_location=device, weights_only=False)
    # disable randomness, dropout, etc...
    model.eval()

    # Create a dummy Trainer object if not provided
    if trainer is None:
        loggers = TensorBoardLogger(save_dir='output', name=model_dir, version=trial) if save_tensorboard else []

        trainer = L.Trainer(callbacks=None,
                            logger=loggers,
                            accelerator="auto",  # use whatever is available (CPU/GPU) if args.gpu is None
                            devices=devices,
                            )

    ## Resolve the dataset directory
    data_dir = glob(dataset_path)
    assert len(data_dir) == 1, f"the query '{dataset_path}' should match 1 and only 1 dataset but it matched the following: {data_dir}."
    data_dir = data_dir[0]

    return dict(model=model, checkpoint=checkpoint, trainer=trainer, data_dir=data_dir,
                dataset_path=dataset_path, trial=trial, model_dir=model_dir,
                model_class_name=model_class_name, model_name_suffix=model_name_suffix)


def _build_datasets_kwargs(data_dir, df_data, ID_col, label_col, datasplit_col):
    """Group df_data (must have ID_col/label_col/datasplit_col columns) by datasplit_col and build
    the combined datasets_kwargs dict required by DeepRepViz(datasets_kwargs=...) (it does not
    accept separate train/test dicts)."""
    drv_datasets_kwargs = {}
    for split, df_split in df_data.groupby(datasplit_col):
        drv_datasets_kwargs[split] = {
                'dataloader_kwargs': dict(img_dir=f"{data_dir}/{split}/images",
                                        img_names=df_split[ID_col].values,
                                        labels=df_split[label_col].values,
                                        transform=transforms.ToTensor()),
                "expected_IDs": df_split[ID_col].values,
                "expected_labels": LabelEncoder().fit_transform(df_split[label_col].values)}
    return drv_datasets_kwargs


def run_deeprepviz_logger(
                    ckpt_path,
                    model_class,
                    df_data=None,
                    trainer=None,
                    ID_col='subjectID', label_col='lbl_y', datasplit_col='datasplit',
                    drv_hook_layers=[-2, -1],
                    also_grads=True,
                    save_tensorboard=False,
                    devices=None,
                    verbose=0):
    loaded = _load_checkpoint_and_model(ckpt_path, model_class, devices=devices,
                                         save_tensorboard=save_tensorboard, trainer=trainer)
    model, checkpoint, trainer = loaded['model'], loaded['checkpoint'], loaded['trainer']
    data_dir, dataset_path, trial = loaded['data_dir'], loaded['dataset_path'], loaded['trial']
    model_class_name, model_name_suffix = loaded['model_class_name'], loaded['model_name_suffix']
    if verbose > 0: print(f"[RUN LOGGER] Running on: \n\t\
Model={model_class_name} (suffix={model_name_suffix}) \n\t\
Dataset={dataset_path}\n\t\
Trial={trial}")

    ## Load all the dataset splits requested from the dataset directory
    # list all the available datasplits and load all of them
    datasplits = sorted([d for d in os.listdir(data_dir) if isdir(f"{data_dir}/{d}") and ('test' in d or 'train' in d)])
    if verbose > 0: print(f"[RUN LOGGER][INFO] Loading Dataset (splits={datasplits}) from: {data_dir}")

    # if some datasplits are already preloaded and provided (Ex: by 02_train.py), then do not load it again
    if df_data is not None:
        # HACK 'val' datasplit is dynamically created by 02_train.py, so remove it from the list of datasplits
        df_data[datasplit_col] = df_data[datasplit_col].replace('val', 'train')
        for loaded_datasplit in df_data[datasplit_col].unique():
            datasplits.remove(loaded_datasplit)
    else: df_data = pd.DataFrame()

    # load all remaining datasplits
    for datasplit in datasplits:
        data_table = glob(f"{data_dir}/{datasplit}/toybrains*.csv")
        assert len(data_table) == 1, f"Found {len(data_table)} data tables for datasplit '{datasplit}' in dataset '{dataset_path}'. Expected 1 data table."
        df_data_i = pd.read_csv(data_table[0])
        df_data_i[datasplit_col] = datasplit
        df_data_i = df_data_i.reset_index(drop=True)
        df_data = pd.concat([df_data, df_data_i])

    # sanity checks: check if the ID_col and label_col names are valid
    assert ID_col in df_data.columns, f"ID_col={ID_col} is not present in the dataset's csv file. \
Available colnames = {df_data.columns.tolist()}"
    assert label_col in df_data.columns, f"label_col={label_col} is not present in the dataset's csv file. \
Available colnames = {df_data.columns.tolist()}"
    assert datasplit_col in df_data.columns, f"datasplit_col={datasplit_col} is not present in the dataset's csv file. \
Available colnames = {df_data.columns.tolist()}"

    # build ONE combined datasets_kwargs dict (train + all test splits) -- required by the current
    # DeepRepViz(datasets_kwargs=...) API (it no longer accepts separate train/test dicts).
    drv_datasets_kwargs = _build_datasets_kwargs(data_dir, df_data, ID_col, label_col, datasplit_col)

    # hook all layers with DeepRepViz by default
    if not isinstance(drv_hook_layers, (list, tuple)) and drv_hook_layers == 'all':
        drv_hook_layers = list(range(len(get_all_model_layers(model))))

    ## Create the DeepRepViz callback with the dataloaders
    drv = DeepRepViz(
                    dataloader_class=ToyBrainsDataloader,
                    datasets_kwargs=drv_datasets_kwargs,
                    log_testdata_too=True,
                    hook_layers=drv_hook_layers,
                    also_grads=also_grads,
                    save_grads=also_grads,
                    best_ckpt_by=None,  # disable accuracy improvement check
                    save_acts_for_tensorboard=save_tensorboard,
                    verbose=verbose)

    # Run the callback by triggering it manually
    drv.on_save_checkpoint(trainer, model, checkpoint)

    if verbose > 0: print(f"[RUN LOGGER] DeepRepViz log generated successfully !!! Saved at '{drv.drvlog_dir}'")
    return drv.drvlog_dir


######################################################################################################

if __name__ == "__main__":
    # check if debug mode is requested using argparser
    parser = arg.ArgumentParser(description="Run DeepRepViz Logger (activations + gradients) on all datasets with logs")
    parser.add_argument("--verbose", '-v', type=int, default=1, help="Set verbosity level")
    parser.add_argument("--debug", '-d', action='store_true', help="Run in debug mode")
    parser.add_argument("--dataset_filter", '-df', type=str, default="toybrains_*", help="Filter for dataset names")
    parser.add_argument("--models_filter", '-mf', type=str, default="*", help="Filter for model names")
    parser.add_argument("--trials_filter", '-tf', type=str, default="trial_*", help="Filter for trial names")
    parser.add_argument("--run_ckpt", '-c', type=str, default='best', help="Checkpoint index to load")
    parser.add_argument("--hook_layers", '-l', nargs="*", type=int, default=-1, help="The layers to Hook with DeepRepViz (can also use negative indexing for the layers)")
    parser.add_argument("--also_grads", '-g', action='store_true', default=True, help="Also compute gradients (sensitivity scores) for the hooked layers")
    parser.add_argument("--save_tensorboard", '-t', action='store_true', help="Save tensorboard logs")
    args = parser.parse_args()
    DEBUG = args.debug  # Default is False
    VERBOSE = args.verbose  # Default is False
    DATASET_FILTER = args.dataset_filter
    MODELS_FILTER = args.models_filter
    TRIALS_FILTER = args.trials_filter
    run_ckpt = args.run_ckpt

    # get the list of pretrained model output folders and call run_deeprepviz_logger() on each of them
    model_ckpts = []
    assert run_ckpt in ['best', 'all'], f"Invalid run_ckpt='{run_ckpt}'. Choose from ['best', 'all']"

    MODEL_CKPT_DIR = "output/{}__{}/{}/checkpoints/"  # fixed query. Do not alter unless the output directory structure changes

    for ckpt_dir in sorted(glob(MODEL_CKPT_DIR.format(DATASET_FILTER, MODELS_FILTER, TRIALS_FILTER))):
        if 'debug' not in ckpt_dir:
            if run_ckpt == 'best':
                ckpt_file_path = sorted(glob(f"{ckpt_dir}/*.ckpt"))[-1]
                model_ckpts.append(ckpt_file_path)
            elif run_ckpt == 'all':
                ckpt_files = sorted(glob(f"{ckpt_dir}/*.ckpt"))
                model_ckpts.extend(ckpt_files)

    print(f"[RUN LOGGER] Found {len(model_ckpts)} pretrained model checkpoints with \
dataset filter='{DATASET_FILTER}'  model filter='{MODELS_FILTER}' trials filter='{TRIALS_FILTER}':")
    # randomly select atmost 2 datasets for debugging
    if DEBUG:
        VERBOSE = 2
        if len(model_ckpts) > 2:
            model_ckpts = np.random.choice(model_ckpts, 2, replace=False).tolist()
            print(f"runnning in DEBUG mode .. \nRandomly selecting only {len(model_ckpts)} datasets:")
    pprint(model_ckpts)

    for ckpt_file in tqdm(model_ckpts):
        run_deeprepviz_logger(ckpt_path=ckpt_file,
                            model_class=LightningModel,
                            verbose=VERBOSE,
                            drv_hook_layers=args.hook_layers,
                            also_grads=args.also_grads,
                            save_tensorboard=args.save_tensorboard)
    print(f"{'-'*100}\nScript finished in {str(datetime.now()-start_time).split('.')[0]} sec\n{'-'*100}")
