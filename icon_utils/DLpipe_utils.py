import os, sys
from os.path import join, dirname, basename, abspath
from glob import glob
import matplotlib.pyplot as plt 
import numpy as np
import pandas as pd
from copy import copy, deepcopy
import shutil

# pytorch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

import h5py
from datetime import datetime

# import ICON's utils
ICON_DIR = abspath(dirname(__file__))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.DLpipe_models import *


################################        DATA functions      #################################
from icon_utils.naming_utils import _parse_output_dir


def parse_output_dir(some_drv_path):
    '''Parse the output directory to the level of the base output folder from any level in the
    DeepRepViz log directory. It returns the
    dataset path, output_dir_name, dataset name, trial name, label name, model name, and model name suffix.'''
    some_drv_path = some_drv_path.rstrip('/')
    if 'trial' in basename(some_drv_path):
        trial_dir_path = some_drv_path
    elif 'deeprepvizlog' in basename(some_drv_path) or 'checkpoints' in basename(some_drv_path):
        trial_dir_path = dirname(some_drv_path)
    elif 'deeprepvizlog' in basename(dirname(some_drv_path)) or 'checkpoints' in basename(dirname(some_drv_path)):
        trial_dir_path = dirname(dirname(some_drv_path))
    else:
        raise ValueError(f"Cannot parse the output directory {some_drv_path}. It should be at the level of 'trial' or 'deeprepvizlog' or 'checkpoints' in the output directory.")

    trial_dir_path  = trial_dir_path.rstrip('/')
    trial_name      = basename(trial_dir_path)
    output_dir      = dirname(trial_dir_path)
    output_dir_name = basename(output_dir)

    dataset_name, model_name, label_name, model_name_suffix = _parse_output_dir(trial_dir_path)
    dataset_path = output_dir.replace('output/', 'dataset/').replace(output_dir_name, dataset_name) + '.h5'
    if not os.path.isfile(dataset_path):
        print(f"[WARN] dataset path parsed from the folder {output_dir} = {dataset_path} does not exist."
              " Is the output directory in the correct format?")
    if model_name not in globals():
        print(f"[WARN] the model name {model_name} parsed from the output directory {output_dir} is not defined in the DLpipe_models.py file.")

    return dataset_path, output_dir_name, dataset_name, trial_name, label_name, model_name, model_name_suffix


#########################       CONCEPTS DATAFRAME functions     ###############################

def load_concepts_df(df_path, select_ids_labels, 
                    label_name='y', ID_col='subjectID', datasplit_col='datasplit'):
    ### Load the CONCEPTS DATAFRAME for the Backend
    df = pd.read_csv(df_path)
    # if select IDs is empty then select all IDs and set it as the 'train' dataset
    # sanity checks: check if the ID_col name are valid
    assert ID_col in df.columns, f"ID_col={ID_col} is not present in the dataset's csv file. \
Available colnames = {df.columns.tolist()}"

    # infer the correct label_col name from the concepts table ("{}-{label_name.title()}" format) that matches the name in the h5 file 'label_name'
    label_col = [c for c in df.columns if (label_name.lower() in c.lower())]
    assert len(label_col) <= 1, f"label_name={label_name.lower()} should match only one column in the dataset's csv file. \
But it matched multiple columns {label_col} in colnames = {df.columns.tolist()}"
    label_col = label_col[0] if label_col else None

    # If not found, try stripping trailing confound-correction suffixes (e.g. "trailmakingtest-age" → "trailmakingtest")
    # and match the base concept column. The h5 labels (confound-corrected) will override the raw CSV values below.
    label_col_from_base = False
    if label_col is None:
        import re
        base_label = re.sub(r'(-(age|bmi|sex))+$', '', label_name, flags=re.IGNORECASE)
        if base_label != label_name:
            candidates = [c for c in df.columns if base_label.lower() in c.lower()]
            if len(candidates) == 1:
                label_col = candidates[0]
                label_col_from_base = True
                print(f"[DF_CONCEPTS][INFO] label_name='{label_name}' not found in CSV; matched base concept '{label_col}'.")

    # create a new column for the datasplit
    df[datasplit_col] = np.nan
    # select only the subset of datapoints that are in select_ids_labels
    df_selected = []
    for split_name, (ids, labels) in select_ids_labels.items():
        df_subset = df.set_index(ID_col).loc[ids].reset_index()
        df_subset[datasplit_col] = split_name
        # if label_col is not None: # check that the labels match
        #    assert np.all(np.isclose(df_subset[label_col].values, labels)), \
        #        f"Labels for split='{split_name}' do not match. Expected {labels}, but got {df_subset.loc[:, label_col].values}."
        if label_col is None: # if label_col is None, then insert the labels as a new column
            label_name_formatted = f"lbl-{label_name.title()}"
            df_subset[label_name_formatted] = labels
        elif label_col_from_base:
            # Override raw CSV values with the confound-corrected labels from the h5 file
            df_subset[label_col] = labels
        df_selected.append(df_subset)

    df_selected = pd.concat(df_selected, ignore_index=True)

    # Sanity check: ensure that all the splits have been loaded and match the expected counts from select_ids
    for split_name, (ids, labels) in select_ids_labels.items():
        if len(df_selected.loc[df_selected[datasplit_col]==split_name]) != len(ids):
            print(f"[LOAD CONCEPTS DF][WARN] For the split='{split_name}' \
only {df_selected[datasplit_col].isin([split_name]).sum()}/{len(ids)} rows were found.")

    # rename the label_col to have the category prefix 'lbl-'  # ex: 'Dem-Age' is renamed to 'lbl-Age'
    if label_col is None: label_col = label_name_formatted
    if not label_col.startswith('lbl-'):
        label_col_new = f"lbl-{label_col.split('-')[-1]}"
        print(f"[DF_CONCEPTS][INFO] renaming label_col {label_col} to {label_col_new}.")
        df_selected = df_selected.rename(columns={label_col: label_col_new})
        label_col = label_col_new

    ### clean up the dataframe further
    # additionally, also drop columns that are completely empty
    empty_cols = df_selected.columns[df_selected.isnull().all(axis=0)].tolist()
    single_val_cols = df_selected.columns[df_selected.nunique() == 1].tolist()
    ignore_cols = [c for c in empty_cols + single_val_cols if c not in [ID_col, datasplit_col, label_col]]
    if ignore_cols:
        print(f"[DF_CONCEPTS][WARN] Dropping columns {ignore_cols} from the concepts dataframe that are completely empty or have a single value.")
        df_selected = df_selected.drop(columns=ignore_cols)
    # sanity check in the end: 
    assert ID_col in df_selected.columns and datasplit_col in df_selected.columns and label_col in df_selected.columns, \
        f"After cleaning up the concepts dataframe, the ID_col={ID_col}, datasplit_col={datasplit_col}, and label_col={label_col} should be present in the dataframe colnames = {df_selected.columns.tolist()}"
    
    return df_selected, label_col


################################             DEBUG MODE           ###########################################

def create_copies_for_debugmode(model_ckpts_to_run):
    # exclude any dirs that are already debugmode copies to avoid recursive accumulation
    model_ckpts_to_run = [mc for mc in model_ckpts_to_run if '-debugmode' not in (mc if isinstance(mc, str) else str(mc))]
    outdirs_to_run_debugmode = []
    for i, model_ckpts in enumerate(model_ckpts_to_run):
        outdirs_debugmode = []
        not_list = False
        # only run in debugmode for atmost 2 different output dirs
        if i<2:
            if not isinstance(model_ckpts, (list, tuple)): not_list = True; model_ckpts = [model_ckpts]
            for outdir in model_ckpts:
                dataset_path, output_dir_name, dataset_name, trial_name, label_name, model_name, model_name_suffix = parse_output_dir(outdir)
                # copy the contents to this new folder with 'debugmode' in it
                outdir_debugmode = outdir.replace(output_dir_name, f"{output_dir_name}-debugmode")
                print(f"[DEBUG] Create a 'debug mode' copy of model logs:\n\t{outdir} \n\t--> \n\t{outdir_debugmode}")
                # delete existing folder and rewrite it
                if os.path.exists(outdir_debugmode):
                    shutil.rmtree(outdir_debugmode) if os.path.isdir(outdir_debugmode) else os.remove(outdir_debugmode)
                # if its a deeprepvizlog folder, copy the entire folder and its contents
                if os.path.isdir(outdir):
                    # copy only the ckpt dir within the deeprepvizlog folder that is requested
                    shutil.copytree(outdir, outdir_debugmode)
                 # if its a ckpt file, copy the file
                elif os.path.isfile(outdir):
                    os.makedirs(dirname(outdir_debugmode), exist_ok=True)
                    shutil.copy(outdir, outdir_debugmode)
                # also copy other important files 
                also_copy_files = ['val_ids.json', 'config.py']
                for fname in also_copy_files:
                    src_path = join(dirname(dirname(outdir)), fname)
                    if os.path.isfile(src_path):
                        dst_path = join(dirname(dirname(outdir_debugmode)), fname)
                        shutil.copy(src_path, dst_path)

                outdirs_debugmode.append(outdir_debugmode)
        if not_list: outdirs_debugmode = outdirs_debugmode[0]
        outdirs_to_run_debugmode.append(outdirs_debugmode)
    print(f"[DEBUG] In Debug mode, only running on the copies (with suffix '-debugmode') of the last 2 model ckpts detected:")
    return outdirs_to_run_debugmode


#######################  helper GPU functions   ########################

def get_all_gpu_status(gpus):
    c = torch.cuda
    devices = [torch.device(f"cuda:{gpu}" if c.is_available() else 'cpu') for gpu in gpus]
    print(f"{'-'*26} GPU  STATUS {'-'*29}\
          \nTorch version:     {torch.__version__}\
          \nCUDA available:    {c.is_available()}\
          \ngraphic name:      {c.get_device_name()}\
          \nusing GPUs:        {[str(dev) for dev in devices]}\
          \nmemory alloc:      {[str(round(c.memory_allocated(dev)/1024**3,1))+' GB' for dev in devices]}\
          \nmemory cached:     {[str(round(c.memory_reserved(dev)/1024**3,1))+' GB' for dev in devices]}\
          \nrandom_seed:       {torch.initial_seed()}\
          \n{'-'*68}")
    return devices
    
# delete all tensors present on the current GPU and free up space
def clear_reset_gpu(gpu, print_debug=False):
    try:
        for obj in gc.get_objects():
            if torch.is_tensor(obj) or (hasattr(obj,'data') and
               torch.is_tensor(obj.data) and obj.get_device()==int(str(gpu).replace('cuda:',''))):
                if print_debug: print(f"deleting ... cuda{obj.get_device()}: ", type(obj), obj.size())                     
                del obj
    except: pass
    time.sleep(5)
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(20)
    

#########################  helper DEBUG functions   ########################
    
def show_MRI_stats(X_i, title=None, save_fig_path=''):
    img_arr = X_i if isinstance(X_i, np.ndarray) else np.array(X_i)
    assert img_arr.ndim == 3, f"Expected 3D array, got shape {img_arr.shape}"
    cx, cy, cz = img_arr.shape[0]//2, img_arr.shape[1]//2, img_arr.shape[2]//2
    f, ax = plt.subplots(1, 3, figsize=(10, 5))
    ax[0].set_title(f"Sagittal x={cx}");  ax[0].imshow(np.rot90(img_arr[cx, :, :]), cmap='hot')
    ax[1].set_title(f"Coronal y={cy}");   ax[1].imshow(np.rot90(img_arr[:, cy, :]), cmap='hot')
    ax[2].set_title(f"Axial z={cz}");     ax[2].imshow(np.rot90(img_arr[:, :, cz]), cmap='hot')
    plt.suptitle(title)
    if save_fig_path:
        plt.savefig(save_fig_path+'.jpg', bbox_inches='tight', pad_inches=0.01, dpi=50)
        plt.close()
    else:
        plt.show()
    # plot voxel value distribution
    vals = X_i.ravel()
    vals = vals[vals != 0]
    plt.figure(figsize=(3,3))
    plt.hist(vals, bins=20)
    plt.title("voxel values distribution (showing only non-zeros)")
    plt.xlabel(f"Voxel value at [1,1,1] = {X_i[1,1,1]} (expected val 0)")
    plt.tight_layout()
    if save_fig_path: 
        plt.savefig(save_fig_path +'_dist.jpg', 
                    bbox_inches='tight', pad_inches=0.01, dpi=50)
        plt.close()
    else:
        plt.show()
