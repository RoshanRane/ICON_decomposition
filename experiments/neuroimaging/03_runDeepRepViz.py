# print date and time
from datetime import datetime
start_time = datetime.now()
print(f"{'-'*100}\n[RUN DEEPREPVIZ] Script started on {str(start_time).split('.')[0]}\n{'-'*100}")

# %%
# standard python packages
import os, sys
import shutil
from os.path import abspath, join, dirname, isdir, exists, basename
from glob import glob
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
from copy import copy, deepcopy
import argparse as arg
from pprint import pprint
import importlib
import importlib.util
import json
import h5py
import re

import torch

from sklearn.preprocessing import LabelEncoder, StandardScaler

import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from torchvision import transforms

CURDIR = os.path.abspath(os.path.curdir)
# add current directory to sys.path
if CURDIR not in sys.path: sys.path.append(CURDIR)
from runDeepRepVizBackend import run_compute_metrics

# import ICON's utils
ICON_DIR = abspath(join(CURDIR, '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.DLpipe_lightningmodel import LightningModel
from icon_utils.DLpipe_utils import parse_output_dir, load_concepts_df, show_MRI_stats, create_copies_for_debugmode
from icon_utils.DLpipe_dataloaders import MRIDataloader
from icon_utils.DLpipe_transforms import SagittalFlip, CoronalFlip, SagittalTranslate, CoronalTranslate, AxialTranslate, IntensityRescale, ToTensor3D
import icon_utils.DLpipe_models as models_lib

from icon_utils.deeprepviz.DeepRepViz import DeepRepViz, get_all_model_layers

######################################################################################################

def _gap_transform(acts):
    """Global Average Pool spatial dims: 5D (B,C,D,H,W)→(B,C), 4D (B,C,H,W)→(B,C), 2D pass-through."""
    if acts.ndim == 5:
        return acts.mean(dim=(2, 3, 4))
    elif acts.ndim == 4:
        return acts.mean(dim=(2, 3))
    return acts

######################################################################################################

def run_deeprepviz(model_ckpt_files,
                    trainer=None, lightning_model=LightningModel,
                    ID_col='subjectID', label_col='Dem-Age', datasplit_col='datasplit',
                    drv_hook_layers='all',
                    use_datasplits=['val'], max_samples=None,
                    also_grads=False,
                    save_acts=False, save_grads=False, save_preds=False,
                    save_acts_for_tensorboard=False,
                    gpu_idx=1,
                    # args for DeepRepVizBackend
                    metrics=['icon'], save_icon_vecs=False,
                    df_concepts="dataset/concepts_n40k_confounds.csv",
                    verbose=0, n_jobs=-1, debug=False):

    if (debug and (save_acts or save_acts_for_tensorboard)) and ('debugmode' not in model_ckpt_files[0]): # ask the user to confirm
        raise ValueError(f"[ERROR][RUN DEEPREPVIZ] You are running in debug mode with save_acts={save_acts} and \
save_acts_for_tensorboard={save_acts_for_tensorboard} model checkpoints = {len(model_ckpt_files)}  and \
This will overwrite all current activations in the output logsdir, therefore abandoning run...")
    # if metrics has 'tcav' or other cav-related metrics then force  also_grads=True
    if any('cav' in metric for metric in metrics): 
        if not also_grads:
            print("[WARN][RUN DEEPREPVIZ] Metrics include CAV-related metrics but also_grads is False. Forcing also_grads=True.")
            also_grads = True
    # check if additional (new) datasets have been provided in use_datasplits other than train, val, holdout
    other_dataset_paths = {}
    for split in use_datasplits:
        if split not in ['train', 'val', 'holdout']:
            assert os.path.isfile(split), f"[ERROR][RUN DEEPREPVIZ] The provided datasplit '{split}' is not one of the supported ['train', 'val', 'holdout'] splits. If '{split}' is a new dataset please ensure that the h5 file exists."
            h5_name = basename(split).replace('.h5', '')
            other_dataset_paths[h5_name] = split
            # replace the datasplit name with the h5_name in use_datasplits
            i = use_datasplits.index(split)
            use_datasplits[i] = h5_name
            
    ckpt_dir = dirname(model_ckpt_files[0])
    # parse the output directory name to get the dataset name, label, trial name, model name and model training suffix
    dataset_path, output_dir_name, dataset_name, trial_name, label_name, model_name, model_name_suffix = parse_output_dir(ckpt_dir)

    ### LOAD CONFIG settings from the copy of the config file used saved in the output_dir by 02b_runDLpipeline.py
    config_path = join(CURDIR, 'output', output_dir_name, 'config.py')
    if not os.path.isfile(config_path):  # debugmode dirs don't get config.py copied — fall back to original
        config_path = join(CURDIR, 'output', output_dir_name.replace('-debugmode', ''), 'config.py')
    _spec = importlib.util.spec_from_file_location("config", config_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    cfg = _mod.Config
    # If no layers were specified via -l CLI arg, use the config's HOOK_LAYERS (fallback: all layers)
    if not drv_hook_layers:
        drv_hook_layers = getattr(cfg, 'HOOK_LAYERS', None)
        if drv_hook_layers is None:
            # output config copy predates HOOK_LAYERS; try the source config in configs/
            src_cfg_name = f"{dataset_name}__{model_name}__{label_name}"
            src_cfg_path = join(CURDIR, 'configs', f'{src_cfg_name}.py')
            if os.path.isfile(src_cfg_path):
                _src_spec = importlib.util.spec_from_file_location("config_src", src_cfg_path)
                _src_mod = importlib.util.module_from_spec(_src_spec)
                _src_spec.loader.exec_module(_src_mod)
                drv_hook_layers = getattr(_src_mod.Config, 'HOOK_LAYERS', 'all')
            else:
                drv_hook_layers = 'all'
    cfg_lbl_settings = cfg.MODEL_SETTING
    # cfg.H5_HOLD_FILE is __file__-relative in the config, which breaks when the config is copied to
    # output/. Reconstruct it using just the filename and the known dataset/test/ location in CURDIR.
    holdout_file = join(CURDIR, 'dataset', 'test', basename(cfg.H5_HOLD_FILE))
    # remove pretrained model loading if it is present in the model settings as it is redundant here
    if 'pretrained_model' in cfg_lbl_settings['model_params']:
        cfg_lbl_settings['model_params'].pop('pretrained_model')

    torch.multiprocessing.set_sharing_strategy('file_system') # to avoid too many open files error
    if verbose>0: 
        print_str = f"[RUN DEEPREPVIZ] Running on: \n\tModel    ={model_name} (suffix={model_name_suffix}) \n\tTrial    ={trial_name}"
        if 'train' in use_datasplits or 'val' in use_datasplits:
            print_str += f"\n\tDataset  ={dataset_path} (split={use_datasplits}) with label={label_name}"
        elif 'holdout' in use_datasplits:
            print_str += f"\n\tDataset  ={holdout_file} (split=holdout) with label={label_name}"
        if len(other_dataset_paths)>0:
            for other_dataset_name, other_dataset_path in other_dataset_paths.items():
                print_str += f"\n\tDataset  ={other_dataset_path} (split={other_dataset_name}) with label={label_name}"
        print(print_str)

    ### LOAD DATA from H5 files
    ## Load all the dataset splits requested, from the dataset directory
    data = {} # store as a dict of {split: {X:, y:, i:}}
    start_time_data = datetime.now()
    X_name, y_name, i_name = 'X', label_name, 'i'  # default expected names for UKBB
    data_dir = glob(dataset_path)
    assert len(data_dir)==1, f"the h5_file query '{dataset_path}' should match 1 and only 1 dataset but it matched the following: {data_dir}."
    data_dir = data_dir[0]

    # load the train/ val data from the main (same) h5 file 
    if ('train' in use_datasplits) or ('val' in use_datasplits): 
        start_time = datetime.now()
        with h5py.File(data_dir, 'r') as h5_file:
            if y_name not in h5_file.keys():
                print(f"[LOAD DATA H5][WARN]: label '{y_name}' not found in h5 file. Using the default label_name 'y' instead.")
                y_name = 'y'
            i_data = h5_file[i_name][:]
            with open(join(dirname(ckpt_dir), 'val_ids.json'), "r") as f:
                data_val_ids = json.load(f)
            val_mask = np.isin(i_data, data_val_ids)
            total_len = len(i_data)

            # determine how many to keep for val and train (None means keep all)
            if debug:
                keep_val = min(100, int(val_mask.sum()))
                keep_train = min(100, int((~val_mask).sum()))
            elif max_samples is not None:
                keep_val = min(max_samples, int(val_mask.sum()))
                keep_train = min(max_samples, int((~val_mask).sum()))
            else:
                keep_val = keep_train = None

            if keep_val is None and keep_train is None:
                val_select_mask = val_mask
                train_select_mask = ~val_mask
            else:
                val_indices = np.where(val_mask)[0].tolist()
                train_indices = np.where(~val_mask)[0].tolist()
                val_select_mask = _random_select_mask(val_indices, keep_val, total_len) if 'val' in use_datasplits else np.zeros(total_len, dtype=bool)
                train_select_mask = _random_select_mask(train_indices, keep_train, total_len) if 'train' in use_datasplits else np.zeros(total_len, dtype=bool)

            if 'val' in use_datasplits:
                Xv, yv, iv = _load_h5_split(h5_file, val_select_mask)
                data['val'] = {'X': Xv, 'y': yv, 'i': iv}
            if 'train' in use_datasplits:
                Xt, yt, it = _load_h5_split(h5_file, train_select_mask)
                data['train'] = {'X': Xt, 'y': yt, 'i': it}
        print(f"[LOAD DATA H5] Loaded data from {data_dir} in {str(datetime.now()-start_time_data).split('.')[0]} sec")

    # load the holdout data from the separate h5 file
    if 'holdout' in use_datasplits:
        start_time_data = datetime.now()
        assert hasattr(cfg, 'H5_HOLD_FILE'), \
            f"Since using the holdout is requested in args.use_datasplits, the cfg file must have H5_HOLD_FILE set."
        data_dir_holdout = holdout_file
        with h5py.File(data_dir_holdout, 'r') as h5_file_holdout:
            if y_name not in h5_file_holdout.keys(): 
                print(f"[LOAD DATA H5] Warning: label '{y_name}' not found in h5 holdout file. Using the default label_name 'y' instead.")
                y_name = 'y'

            n_holdout_samples = len(h5_file_holdout[i_name])
            if debug:
                n_keep = min(100, n_holdout_samples)
            elif max_samples is not None:
                n_keep = min(max_samples, n_holdout_samples)
            else:
                n_keep = n_holdout_samples
            mask = np.array([True]*n_keep + [False]*(n_holdout_samples - n_keep))
            
            data['holdout'] = {
                'X': h5_file_holdout[X_name][mask],
                'y': h5_file_holdout[y_name][mask],
                'i': h5_file_holdout[i_name][mask]
            }
        print(f"[LOAD DATA H5] Loaded data from {data_dir_holdout} in {str(datetime.now()-start_time_data).split('.')[0]} sec")

    # load any additional datasets requested
    for split, other_dataset_path in other_dataset_paths.items():
        start_time_data = datetime.now()
        with h5py.File(other_dataset_path, 'r') as h5_file:
            if y_name not in h5_file.keys(): 
                print(f"[LOAD DATA H5] Warning: label '{y_name}' not found in h5 file. Using the default label_name 'y' instead.")
                y_name = 'y'

            n_samples = len(h5_file[i_name])
            if debug:
                n_keep = min(100, n_samples)
            elif max_samples is not None:
                n_keep = min(max_samples, n_samples)
            else:
                n_keep = n_samples
            mask = np.array([True]*n_keep + [False]*(n_samples - n_keep))
            
            data[split] = {
                'X': h5_file[X_name][mask],
                'y': h5_file[y_name][mask],
                'i': h5_file[i_name][mask]
            }
        print(f"[LOAD DATA H5] Loaded data from {other_dataset_path} in {str(datetime.now()-start_time_data).split('.')[0]} sec")

    ### create the train and val DATALOADER kwargs
    # do only Intensity Rescale and ToTensor transform to the x_transforms and ignore all other augmentation transforms
    x_transforms = transforms.Compose([IntensityRescale(masked=True), ToTensor3D()])

    # if y_scale is True, then rescale the labels to [-1, 1] range
    if cfg_lbl_settings.get('rescale_y', False):
        # NOTE: the label scaler is re-fit here on the labels of the splits loaded in THIS run (the hold-out set for
        # `-ud holdout`), not on the training folds as in 02b_runDLpipeline.py (see README, known issues).
        y_datas = np.concatenate([d['y'] for s, d in data.items()])
        y_transform_fn = StandardScaler().fit(y_datas.reshape(-1, 1))
        y_transforms = [y_transform_fn.transform]
        
    else:
        y_transform_fn = None
        y_transforms = None

    #### Prepare the dataloader kwargs and the sanity check info required in DeepRepViz 
    drv_datasets_kwargs = {}
    for datasplit, data_split_i in data.items():
        drv_datasets_kwargs[datasplit] = {}
        # (1) add the sanity check args expected by DeepRepViz
        drv_datasets_kwargs[datasplit]['expected_IDs'] = data_split_i['i'].flatten()
        # for the expected_labels apply any y_transforms if it exists
        expected_labels = data_split_i['y'].flatten()
        if y_transforms is not None:
            for y_transform_i in y_transforms: 
                expected_labels = y_transform_i(expected_labels.reshape(-1, 1))
        drv_datasets_kwargs[datasplit]['expected_labels'] = expected_labels.flatten()

        # (2) add the parameters to be passed to the MRIDataloader
        drv_datasets_kwargs[datasplit]['dataloader_kwargs'] = cfg_lbl_settings['dataloader_params'] | dict(
            X=data_split_i['X'],
            y=data_split_i['y'],
            x_transforms=x_transforms,
            y_transforms=y_transforms,
            lbl_type=cfg_lbl_settings["model_params"]['task_type']
        )

   
    model = getattr(models_lib, model_name)(**cfg_lbl_settings['model_params']) # create the model so that you can dynamically determine all its layer names.
    # hook all layers with DeepRepViz by default
    if drv_hook_layers=='all':
        drv_hook_layers = list(range(len(get_all_model_layers(model))))
    print(f"[RUN DEEPREPVIZ] Hooking layers: {drv_hook_layers} for the model {model_name}.")

    ## Create the DeepRepViz callback with the dataloaders        
    drv = DeepRepViz(dataloader_class=MRIDataloader,
                    datasets_kwargs=drv_datasets_kwargs,
                    batch_size=cfg_lbl_settings['batch_size'], num_workers=cfg_lbl_settings['num_workers'],
                    hook_layers=drv_hook_layers,
                    best_ckpt_by=None, # disable accuracy improvement check
                    also_grads=also_grads,
                    save_acts=save_acts, save_grads=save_grads,
                    save_acts_for_tensorboard=save_acts_for_tensorboard,
                    activation_transform=_gap_transform,
                    verbose=verbose)
        
    # create a trainer if not provided
    if trainer is None:
        trainer = L.Trainer(
            devices=[gpu_idx] if gpu_idx is not None else 'auto',
            accelerator='gpu' if gpu_idx is not None else 'cpu',
            logger=None,
            callbacks=[],
            **cfg_lbl_settings['lightning_trainer_params'],
            enable_progress_bar=False, # disable progress bar
        )
    
    pl_model_kwargs = dict(model=model, y_transform_fn=y_transform_fn, **cfg_lbl_settings['lightning_model_params'])
    # run the DeepRepViz callback on all the model checkpoint files iteratively
    for ckpt_file in model_ckpt_files:
        start_time = datetime.now()
        if verbose>0: print(f"[RUN DEEPREPVIZ] Generating DeepRepViz log for the checkpoint: {ckpt_file}")
        # PyTorch 2.6 changed weights_only default to True, rejecting optimizer/sklearn objects in ckpts.
        pl_model = lightning_model.load_from_checkpoint(ckpt_file, weights_only=False, **pl_model_kwargs)
        # disable randomness, dropout, etc...
        pl_model.eval()
        # Run the callback by triggering it manually
        checkpoint = torch.load(ckpt_file, map_location=torch.device('cpu') if gpu_idx is None else torch.device(f'cuda:{gpu_idx}'), weights_only=False)
        # in debug mode, update the ckpt dirname with the new new as on_save_checkpoint() uses this to determine the path
        if debug: 
            for k in checkpoint['callbacks']:
                if 'ModelCheckpoint' in k:
                    checkpoint['callbacks'][k]['dirpath'] = ckpt_dir
        # clear any previously saved activations in drv to release memory
        drv.reset()
        drv.on_save_checkpoint(trainer, pl_model,
                            checkpoint=checkpoint, 
                            ckpt_name=basename(ckpt_file).replace('.ckpt', ''))
        if verbose>0: 
            print(f"[RUN DEEPREPVIZ][Runtime:{str(datetime.now()-start_time).split('.')[0]}s] DeepRepVizlog generated successfully for {ckpt_file} !!!")
            if save_acts or save_acts_for_tensorboard:
                print(f"[RUN DEEPREPVIZ] Activations saved in {drv.drvlog_dir} folder.")
            else:
                print(f"[RUN DEEPREPVIZ] Activations can be accessed in drv.deeprepvizlog object (size={sys.getsizeof(drv.deeprepvizlog)}B).")

        ### RUN DEEPREPVIZ BACKEND
        if len(metrics) > 0:
            # select only the subset of the datapoints for which activations were saved 
            select_ids_labels = {}
            for split_name, df_split in drv_datasets_kwargs.items():
                # create a new column for the datasplit
                df_split[datasplit_col] = split_name
                # add the expected IDs to the select_ids dict
                select_ids_labels[split_name] = (df_split['expected_IDs'].tolist(), df_split['expected_labels'].tolist())

            drvlog_dir = ckpt_dir.replace('/checkpoints', '/deeprepvizlog')
            datapoints_str = [f"{s}: n={len(ids)}" for s,(ids,_) in select_ids_labels.items()]
            print(f"[RUN DEEPREPVIZ][INFO] Calling DeepRepViz Backend on {drvlog_dir} to compute metrics={metrics} for datapoints={datapoints_str}")
                        
            run_compute_metrics(drv=drv, 
                                drvlog_dir=drvlog_dir,
                                df_concepts=df_concepts,
                                ID_col=ID_col, datasplit_col=datasplit_col,
                                select_ids_labels=select_ids_labels,
                                use_datasplits=use_datasplits, # use all datasplits already filtered and presented in the df_concepts
                                metrics=metrics, 
                                ckpt_filter='.*', # compute metrics for all checkpoints loaded in drv.deeprepvizlog as they are already filtered
                                # best_ckpt_by = "loss_train", # determine the best checkpoint based on val_loss
                                save_icon_vecs=save_icon_vecs,
                                save_v1_table=False, # do not save the metrics in a table compatible with DeepRepViz v1 frontend
                                n_jobs=n_jobs,
                                verbose=verbose, debug=debug)

    return drv
    

# helper: create a boolean mask selecting at most keep_n indices from the provided indices list
def _random_select_mask(indices, keep_n, total_len):
    if keep_n is None or keep_n >= len(indices):
        mask = np.zeros(total_len, dtype=bool)
        mask[indices] = True
        return mask
    sel = np.random.choice(indices, size=keep_n, replace=False)
    mask = np.zeros(total_len, dtype=bool)
    mask[sel] = True
    return mask

# helper: load X,y,i given an open h5 file and a boolean mask
def _load_h5_split(h5file, mask):
    if mask is None:
        return h5file[X_name][:], h5file[y_name][:], h5file[i_name][:]
    return h5file[X_name][mask], h5file[y_name][mask], h5file[i_name][mask]

######################################################################################################

if __name__ == "__main__":
    # check if debug mode is requested using argparser
    parser = arg.ArgumentParser(description="Run DeepRepViz Logger and Backend on all datasets with logs")
    parser.add_argument("--verbose", '-v', type=int, default=1, help="Set verbosity level")
    parser.add_argument("--debug", '-d', action='store_true', help="Run in debug mode")
    parser.add_argument("--concepts_table", '-c' , type=str, default="dataset/concepts_n40k_confounds.csv", help="Path to the concepts table CSV file")
    parser.add_argument("--config_filter", '-cf', type=str, default="ukbb*", help="Glob matching config stems, e.g. 'ukbb-n8k*__SFCN*'")
    parser.add_argument("--trials_filter", '-tf', type=str, default="trial_*", help="Filter for trial names")
    parser.add_argument("--ckpts_filter", '-ckf', type=str, default='best', help="Checkpoints to load (only 'best' or regex string allowed)")
    parser.add_argument("--hook_layers", '-l', type=str,  default='[]', help="The layers to Hook with DeepRepViz (can also use negative indexing for the layers)")
    parser.add_argument( "--gpus", "-g", type=str, default='[0]', help="List of GPU ids to use. If None, then run on CPUs.")
    parser.add_argument("--use_datasplits", '-ud', type=str, nargs='+', default=['holdout'], help="Which datasplit to use for computing metrics among ['train', 'val', 'holdout']") 
    parser.add_argument("--max_samples", '-n', type=int, default=None, help="Maximum number of samples to use for computing the metrics (default: use all samples)")
    parser.add_argument("--save_acts", '-sa', action='store_true', help="Save the activations in the DeepRepViz logger instead of the full activations?")
    parser.add_argument("--save_acts_for_tensorboard", '-st', action='store_true', help="Save tensorboard logs")
    parser.add_argument("--also_grads", '-gr', action='store_true', help="Also compute gradients for the hooked layers?")
    parser.add_argument("--save_grads", '-sg', action='store_true', help="Save the gradients in the DeepRepViz logger instead of the full activations?")

    # args for the DeepRepViz Backend
    parser.add_argument("--metrics", '-m', type=str, nargs='+', default=[], help="List of metrics to compute")
    parser.add_argument("--n_jobs", '-j', type=int, default=5, help="Number of parallel compute_metrics() jobs to run")
    parser.add_argument("--save_icon_vecs", '-si', action='store_true', help="Save the ICON vectors in the DeepRepViz logger instead of the full activations?")

    args = parser.parse_args()
    DEBUG = args.debug # Default is False
    VERBOSE = args.verbose # Default is False
    CONFIG_FILTER = args.config_filter
    TRIALS_FILTER = args.trials_filter
    ckpts_filter = args.ckpts_filter
    args.hook_layers = eval(args.hook_layers) # convert the string to list
    assert isinstance(args.hook_layers, (list, tuple)), "[RUN DEEPREPVIZ][ERROR] hook_layers must be a list of layer indices or 'all'."
    args.gpus = eval(args.gpus)  
        # check if ckpts_filter is 'best' or a valid regex pattern
    if ckpts_filter != 'best':
        try:
            re.compile(ckpts_filter)
        except re.error:
            raise ValueError(f"Checkpoint filter '{ckpts_filter}' is not a valid regex pattern.")
    # if save_grads is True, then also_grads must be True
    if args.save_grads and not args.also_grads:
        print(f"[WARN][RUN DEEPREPVIZ] Since save_grads=True, also_grads is forcefully set to True.")
        args.also_grads = True

    model_ckpts_to_run = []
    MODEL_CKPT_DIR_FILTER = "output/{}/{}/checkpoints/"
    for ckpt_dir in sorted(glob(MODEL_CKPT_DIR_FILTER.format(CONFIG_FILTER, TRIALS_FILTER))):
        # ignore models trained in debug mode if not running in debug mode
        if ('debug' not in ckpt_dir) or DEBUG:
            ckpt_files = glob(f"{ckpt_dir}/*.ckpt")
            # sort by epoch number 
            ckpt_files = sorted(ckpt_files, key=lambda ckpt_dir_i: int(re.search(r'epoch=([\d]+)', basename(ckpt_dir_i)).group(1)))
            if ckpts_filter == 'best':
                # if the [loss_val, MeanAbsoluteError_val, MeanSquareError_val] is in the filename, 
                # then select the best checkpoint file as the one with the lowest {<metric>}_val value
                if any(metric in ckpt_files[0].lower() for metric in ['loss_val', 'meanabsoluteerror_val', 'meansquareerror_val']):
                    # get the best checkpoint file by sorting the files by the metric value
                    ckpt_file_best = sorted(glob(f"{ckpt_dir}/*.ckpt"), key=lambda ckpt_dir_i: float(re.search(r'(\w+)_val=([\d\.]+)', basename(ckpt_dir_i).replace('.ckpt','')).group(2)))[0]
                # if Accuracy_val or R2Score_val is in the filename, then select the best checkpoint file as the one with the highest Accuracy_val value
                elif any(metric in ckpt_files[0].lower() for metric in ['accuracy_val', 'bac_val', 'f1score_val', 'r2score_val']):
                    # get the best checkpoint file by sorting the files by the metric value
                    ckpt_file_best = sorted(glob(f"{ckpt_dir}/*.ckpt"), key=lambda ckpt_dir_i: float(re.search(r'(\w+)_val=([\d\.]+)', basename(ckpt_dir_i).replace('.ckpt','')).group(2)), reverse=True)[0]
                # if no metric is in the filename, then select the last checkpoint file as the best one
                else:
                    ckpt_file_best = ckpt_files[0] # last checkpoint file is the best one
                if VERBOSE>0: print(f"[RUN DEEPREPVIZ] Determined the best checkpoint file in {ckpt_dir} as: {ckpt_file_best.split('/')[-1]}")
            
                model_ckpts_to_run.append([ckpt_file_best])
                
            else:
                # regex string match for ckpt name (without .ckpt extension)
                matched_ckpts = [ckpt for ckpt in ckpt_files if re.match(ckpts_filter, basename(ckpt).replace('.ckpt',''))]
                # if no matched ckpts found, raise a warning
                if len(matched_ckpts)==0:
                    print(f"[RUN DEEPREPVIZ][ERROR] No checkpoint files matched the ckpts_filter='{ckpts_filter}' in the directory: {ckpt_dir}. Available ckpt files are: {[basename(ckpt) for ckpt in ckpt_files]}")
                model_ckpts_to_run.append(matched_ckpts)

    print(f"[RUN DEEPREPVIZ] Found {len(model_ckpts_to_run)} DL pipeline output directories using config filter='{CONFIG_FILTER}' trials filter='{TRIALS_FILTER}':")
    pprint(model_ckpts_to_run)
    if DEBUG: 
        VERBOSE = 2
        # in debug select at most 2 ckpts to run (the first and the last one) if there are several ckpts
        for i, ckpts in enumerate(model_ckpts_to_run):
            if len(ckpts)>2: model_ckpts_to_run[i] = [ckpts[0], ckpts[-1]]
        # create copies of the model_ckpts_to_run with a suffix 'debugmode' added to the output folder name and work on that instead of the original folders
        model_ckpts_to_run = create_copies_for_debugmode(model_ckpts_to_run)
        pprint(model_ckpts_to_run)
    
    # # run parallely on multiple GPUs using joblib TODO error "AttributeError: 'Process' object has no attribute 'env'"
    # joblib.Parallel(n_jobs=5)( 
    #     joblib.delayed(run_deeprepviz_logger)(
    #         model_ckpt_files=ckpt_files,
    #         lightning_model=LightningModel,
    #         verbose=VERBOSE, 
    #         drv_hook_layers=args.hook_layers,
    #         gpu_idx=args.gpus[i%len(args.gpus)], # use only 1 GPU per process
    #         debug=DEBUG,
    #         ) for i, ckpt_files in enumerate(tqdm(model_ckpts_to_run, desc="[RUN DEEPREPVIZ] Parallelly saving Activations using the DeepRepViz Logger"))
    # )
    run_print = "[RUN DEEPREPVIZ] \n\t(1) Collecting Predictions"
    if args.hook_layers: 
        run_print += f", Activations (H_l) "
        if args.also_grads: run_print += f", and Gradients (G_l) "
        run_print += f"] for layers {args.hook_layers} ... "
    run_print += f"\n\t(2) Saving Predictions"
    if args.save_acts: run_print += f", Activations "
    if args.save_grads: run_print += f", and Gradients "
    run_print += f" in 'deeprepvizlog/'..."
    if not ((args.metrics is None) or len(args.metrics)==0):
        run_print = f"\n\t(3) Then running DeepRepVizBackend() to compute metrics= {args.metrics}..."
    
    # run sequentially on each model ckpts
    for i, ckpt_files in enumerate(tqdm(model_ckpts_to_run, 
                                        desc=run_print)):
        run_deeprepviz(
            model_ckpt_files=ckpt_files,
            lightning_model=LightningModel,
            drv_hook_layers=args.hook_layers,
            gpu_idx=args.gpus[i%len(args.gpus)] if args.gpus is not None else None, # use only 1 GPU per process
            use_datasplits=args.use_datasplits, max_samples=args.max_samples,
            also_grads=args.also_grads,
            save_acts=args.save_acts, save_grads=args.save_grads,
            metrics=args.metrics,
            save_icon_vecs=args.save_icon_vecs,
            df_concepts=args.concepts_table,
            n_jobs=args.n_jobs,
            verbose=VERBOSE,
            debug=DEBUG,
        )

    print(f"{'-'*100}\nScript finished in {str(datetime.now()-start_time).split('.')[0]} sec\n{'-'*100}")


# %%
