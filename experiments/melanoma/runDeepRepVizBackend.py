# print date and time
from datetime import datetime

# %%
# standard python packages
import os, sys
from os.path import abspath, join, dirname, isdir, exists, basename, normpath
from glob import glob
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
import traceback
from copy import copy, deepcopy
import argparse as arg
from pprint import pprint
import json
import h5py
import importlib
import re
__file__ = os.path.curdir

# import ICON's utils
ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.DLpipe_utils import parse_output_dir

from icon_utils.deeprepviz.DeepRepVizBackend import DeepRepVizBackend

# pinned medical-ai-safety fork (FHHI_REPO is set by experiments/_env.sh; see README)
FHHI_REPO = os.path.abspath(os.environ.get("FHHI_REPO") or join(ICON_DIR, "external", "medical-ai-safety"))
assert os.path.exists(FHHI_REPO+'/README.md'), "Path to the medical-ai-safety repository is incorrect or the repository is not found. Set FHHI_REPO."
if FHHI_REPO not in sys.path: sys.path.insert(0, FHHI_REPO)

# from datasets import load_dataset

#######################################################################################################


def run_compute_metrics(
                drvlog_dir, drv=None, 
                df_concepts=None, # path to a concepts_table.csv; if None it is inferred from the checkpoint name (see below)
                ID_col='image', datasplit_col = 'datasplit', # default column names in the confounds table
                use_datasplits=['test', 'val'],  
                metrics=['icon'],
                ckpt_filter = '.*', # Ask the backend to compute metrics for at the 'best' checkpoint or a specific subset of ckpt regex filter string 'epoch-*'
                # best_ckpt_by = "loss_val", # if None, will use default best_ckpt_by in DeepRep
                cov_cols_reg_fil='', # for Toybrains, use ^(lbl_.*|cov_.*)
                select_ids_labels=None, # if None, will load the IDs from the dataset_path
                n_jobs=5, debug=False, verbose=1,
                save_icon_vecs=False,
                save_v1_table=False,
                ):
    """
    Parameters
    ----------
    output_dir : str
        The path to the output directory of model training + DeepRepVizlog. It is used to query the dataset directory.
    df_concepts : str, optional
        Path to the concepts table (CSV). If None, 'dataset/<ood dataset>/concepts_table.csv' is used for checkpoints
        evaluated on an OOD test set ('..._OOD-<ood dataset>') and 'dataset/concepts_table.csv' otherwise.
    ID_col : str, optional
        The column name of the image ID in the concepts table. The default is 'image'.
    datasplit_col : str, optional
        The column name of the datasplit in the dataset. The default is 'datasplit'.
    use_datasplit : str, optional
        The datasplit to use for computing metrics. The default is 'train'.
    metrics : list, optional
        The list of metrics to compute. The default is ['icon','dcor', 'mi', 'con', 'r2'].
    debug : bool, optional
        If True, print debug messages. The default is False.
    save_v1_table : bool, optional
        If True, create a table compatible with the DeepRepViz v1 frontend. The default is False.

    Returns
    -------
    None.
    """
    start_time = datetime.now()
    if verbose>0: print(f"[INFO][RUN BACKEND METRICS] Starting compute_metrics() for {basename(drvlog_dir)} with use_datasplits={use_datasplits}, metrics={metrics}, ckpt_filter={ckpt_filter}, n_jobs={n_jobs}, debug={debug}")
    # parse the output directory name to get the dataset name, label, trial name, model name and model training suffix
    dataset_path, output_dir_name, dataset_name, trial_name, label_col, model_name, model_name_suffix = parse_output_dir(drvlog_dir)
    ### Load the confounds table data
    # infer concepts table from the datasetname if not explicitly provided
    if df_concepts is None:
        ckpt_dirs = [f"{drvlog_dir}/{ckpt}" for ckpt in os.listdir(drvlog_dir) if (isdir(f"{drvlog_dir}/{ckpt}") and re.match(ckpt_filter, ckpt))]
        ckpt_name = basename(ckpt_dirs[0])
        if '_OOD' in ckpt_name: # use the corresponding concepts table for the OOD dataset if the checkpoint name contains '_OOD'
            ood_dataset_name = ckpt_name.split('_OOD-')[-1]
            df_concepts = f"dataset/{ood_dataset_name}/concepts_table.csv"
        else: # otherwise use the concepts table of the original data
            df_concepts = "dataset/concepts_table.csv" 
        print(f"[INFO] Concepts table path inferred as '{df_concepts}' from the checkpoint name {ckpt_name}")
    assert exists(df_concepts), f"Expected a concepts table at '{df_concepts}' but not found."
    df_concepts = pd.read_csv(df_concepts)

    ### Initialize the DeepRepViz Backend
    drv_backend = DeepRepVizBackend(        
                    covs_table=df_concepts,
                    ID_col=ID_col, label_col=label_col, # this is a HACK for melanoma: we hardcode label_col='lbl-NV' in the output folder name to match a column in the concepts table but in reality the true label is a multiclass combining all 'lbl-*' columns.
                    datasplit_col=datasplit_col,
                    best_ckpt_by=None,
                    n_jobs=n_jobs, verbose=verbose)
    if verbose>0: print(f"[RUN BACKEND METRICS][INFO] Loaded and preprocessed the concepts dataframe successfully with n={len(drv_backend.df_covs)} samples and n={len(drv_backend.df_covs.columns)} covariates.")
    # Load all the logs present in deeprepvizlog/{ckpt_folder}  
    drv_backend.load_log(drvlog_dir, ckpt_filter=ckpt_filter)
    ## In melanoma we want a single result for 'val' and 'test' datasplits combined, therefore rename the split to 'test-val' in the concepts
    datasplit_name_combined ='-'.join(sorted(use_datasplits))
    df_covs_indexes = drv_backend.df_covs.index.names
    df_temp = drv_backend.df_covs.reset_index() # copy
    df_temp.loc[df_temp[datasplit_col].isin(use_datasplits), datasplit_col] = datasplit_name_combined # rename
    df_temp = df_temp[df_temp[datasplit_col] == datasplit_name_combined] # keep only requested split
    drv_backend.df_covs = df_temp.set_index(df_covs_indexes) # set back the index
    drv_backend.logs_rename_datasplits(drvlog_dir, rename_map={ds: datasplit_name_combined for ds in use_datasplits})
    # Select only the requested (IDs,datasplits) in the tensors and ensure all requested datapoints are present
    drv_backend.logs_filter_datasplits(drvlog_dir, datasplit_name_combined)
    ### Reorder the datapoints between the Tensors and self.df_covs once to avoid repeated reordering during metric computations
    drv_backend._reorder_log_tensors(drv_backend.deeprepvizlogs[drvlog_dir], drv_backend.df_covs)
       
    # the logs are loaded in drv_backend.deeprepvizlogs and can be printed
    loaded_drvlog_keys = list(drv_backend.deeprepvizlogs.keys())  # get all the log keys
    if verbose>0: print(f"[INFO][RUN BACKEND METRICS] Loaded the following DeepRepViz Logs {loaded_drvlog_keys}") 
    if verbose>1: drv_backend._pprint_deeprepvizlogs()

    # ### Compute metrics
    # Compute it and store it in the file 'metametadata.json['act_metrics']' in the drvlog folder
    try:
        result = drv_backend.compute_metrics(
                        log_keys=loaded_drvlog_keys,
                        metrics=metrics,
                        datasplit=datasplit_name_combined, ckpt_filter=ckpt_filter, 
                        cov_cols_reg_fil=cov_cols_reg_fil,
                        metrics_kwargs={'icon': dict(save_icon_vecs=save_icon_vecs), 
                                        'lin_probe': dict(H_zero_mean=True,
                                                        H_scale='std', 
                                                        hyperparam_gridsearch=False),
                                        'svm_probe': dict(H_zero_mean=True,
                                                        H_scale='std', 
                                                        hyperparam_gridsearch=False),
                                        'tcav': dict(H_zero_mean=True,
                                                        H_scale='max', 
                                                        hyperparam_gridsearch=False),
                                            'tcav_svm': dict(H_zero_mean=True,
                                                            H_scale='max', 
                                                            hyperparam_gridsearch=False)
                                                            })
        ### Write Results and update metametadata.json
        print(f"[INFO][RUN BACKEND METRICS] Computed metrics={metrics} for datasplits={use_datasplits} and ckpt_filter={ckpt_filter} with results:")

        if verbose>1 or debug:
            print(f"{'-'*100}\nResults:\n{'-'*100}")
            pprint(result)    
        if debug and 'debugmode' not in drvlog_dir:
            print(f"[ERROR][RUN BACKEND METRICS] You are running in debug mode with log directory={drvlog_dir}.\
This will overwrite all current activations in the output logsdir. \nTherefore not writing results to the metametadata.json file...")

        # if split is 'holdout' or 'test', then save a metametadata.json with no suffix
        datasplit_suffix = f'_{datasplit_name_combined.split("_")[-1]}' if datasplit_name_combined not in ['holdout', 'test'] else ""
        drv_backend.update_metametadata(datasplit_suffix=datasplit_suffix) 

        # you can also ask the backend to create a table compatible with the DeepRepViz v1 frontend for each log individually
        if save_v1_table:
            drv_backend.debug = False
            df = drv_backend.convert_log_to_v1_table(log_key=drvlog_dir, overwrite=False, 
                                                    unique_name=f"{drvlog_dir.split('/')[-4]}_{datasplit_name_combined}")
            drv_backend.debug = debug

    except Exception as e:
        print(f"[ERROR][RUN BACKEND METRICS] For {loaded_drvlog_keys} unable to compute metrics={metrics} for datasplits={use_datasplits} and ckpt_filter={ckpt_filter} with error:")
        raise e

    

    print(f"{'-'*100}\n[RUN BACKEND METRICS][INFO] Script finished for '{drvlog_dir}' after {str(datetime.now()-start_time).split('.')[0]} sec\n{'-'*100}")
