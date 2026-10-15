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
import importlib.util
__file__ = os.path.curdir

# import ICON's utils
ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.DLpipe_dataloaders import MRIDataloader
from icon_utils.DLpipe_utils import parse_output_dir, load_concepts_df


from icon_utils.deeprepviz.DeepRepVizBackend import DeepRepVizBackend

#######################################################################################################


def run_compute_metrics(
                drvlog_dir, drv=None, 
                df_concepts="dataset/concepts_n40k_confounds.csv",
                ID_col='subjectID', 
                datasplit_col = 'datasplit', # default datasplit column name in the confounds table
                use_datasplits=['train', 'val', 'holdout'],  
                metrics=['icon'],
                ckpt_filter = 'best', # Ask the backend to compute metrics for at the 'best' checkpoint or a specific subset of ckpt regex filter string 'epoch-*'
                # best_ckpt_by = "loss_val", # if None, will use default best_ckpt_by in DeepRep
                cov_cols_reg_fil='', # for Toybrains, use ^(lbl_.*|cov_.*)
                select_ids_labels=None, # if None, will load the IDs from the dataset_path
                n_jobs=5, debug=False, verbose=1,
                save_icon_vecs=False,
                save_v1_table=False, # TODO test save_v1_table=True
                output_suffix='', # appended to the metametadata{suffix}.json filename, e.g. '_allfeatures'
                exclude_label_from_concepts=False): # if True, exclude label_col from the ICON/lin_probe concept set
    """
    Parameters
    ----------
    output_dir : str
        The path to the output directory of model training + DeepRepVizlog. It is used to query the dataset directory.
    label_col : str, optional
        The column name of the label_col in the dataset. The default is 'lbl_y'.
    ID_col : str, optional
        The column name of the subject ID in the dataset. The default is 'subjectID'.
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
    dataset_path, output_dir_name, dataset_name, trial_name, label_name, model_name, model_name_suffix = parse_output_dir(drvlog_dir)

    # determine the best checkpoint metric to use based on the datasplits used
    # Preferbly use '_holdout' if 'holdout' in use_datasplits, else '_val', else '_train'
    if 'holdout' in use_datasplits:
        best_ckpt_by = "loss_holdout"  # default fallback best_ckpt_by
    elif 'val' in use_datasplits:
        best_ckpt_by = "loss_val" 
    elif 'train' in use_datasplits:
        best_ckpt_by = "loss_train"
    else:
        best_ckpt_by = None
   
    ### Load the confounds table data
    # load only the data rows from the confounds table for which the activations are available

    if select_ids_labels is None:
        # load the IDs from the dataset_path
        select_ids_labels = {}
        if 'train' in use_datasplits or 'val' in use_datasplits:
            with h5py.File(dataset_path, 'r') as data:
                ids_train = data['i'][:]
                labels_train = data[label_name][:]
                if 'val' in use_datasplits:
                    with open(join(dirname(drvlog_dir.rstrip('/')), 'val_ids.json'), 'r') as f:
                        ids_val = np.array(json.load(f))
                        labels_val = labels_train[np.isin(ids_train, ids_val)]
                    labels_train = labels_train[~np.isin(ids_train, ids_val)]
                    ids_train = np.setdiff1d(ids_train, ids_val) # remove val ids from train ids
                    select_ids_labels['val'] = (ids_val.tolist(), labels_val.tolist())
                if 'train' in use_datasplits:
                    select_ids_labels['train'] = (ids_train.tolist(), labels_train.tolist())

        if 'holdout' in use_datasplits:
            # for holdout, determine the equivalent holdout dataset path from the corresponding config.py file in the output folder
            _curdir = os.path.abspath(os.path.curdir)
            _cfg_path = join(_curdir, 'output', output_dir_name, 'config.py')
            if not os.path.isfile(_cfg_path):  # debugmode dirs don't get config.py copied
                _cfg_path = join(_curdir, 'output', output_dir_name.replace('-debugmode', ''), 'config.py')
            _spec = importlib.util.spec_from_file_location("config", _cfg_path)
            _mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
            cfg = _mod.Config
            assert hasattr(cfg, 'H5_HOLD_FILE'), \
                f"The cfg file must have H5_HOLD_FILE set for holdout to work."
            holdout_dataset_path = join(_curdir, 'dataset', 'test', basename(cfg.H5_HOLD_FILE))
            with h5py.File(holdout_dataset_path, 'r') as data:
                ids_holdout = data['i'][:]
                labels_holdout = data[label_name][:]
            select_ids_labels['holdout'] = (ids_holdout.tolist(), labels_holdout.tolist())
        
        # now iterate through any custom datasets, if present
        for dataset_path in use_datasplits:
            if dataset_path not in ['holdout', 'train', 'val']:
                assert os.path.isfile(dataset_path) and dataset_path.endswith('.h5'), f"[ERROR][RUN BACKEND METRICS] Custom dataset path {dataset_path} is not a valid hdf5 file."
                dataset_name = basename(normpath(dataset_path)).replace('.h5', '')
                with h5py.File(dataset_path, 'r') as data:
                    ids_custom = data['i'][:]
                    labels_custom = data[label_name][:]
                select_ids_labels[dataset_name] = (ids_custom.tolist(), labels_custom.tolist())                
                # replace the custom datasplit path with its dataset_name(s)
                use_datasplits[use_datasplits.index(dataset_path)] = dataset_name

    if verbose>0: print('[INFO][RUN BACKEND METRICS] Using following datasplits and sample sizes :\n\t', {k: len(ids) for k, (ids,lbl) in select_ids_labels.items()})
    df_concepts, label_col = load_concepts_df(df_concepts, 
                                            select_ids_labels=select_ids_labels, 
                                            ID_col=ID_col, datasplit_col=datasplit_col,
                                            label_name=label_name)
                                            
    # if verbose>0: print(f"[RUN BACKEND METRICS][INFO] Loaded the concepts dataframe successfully: \n{df_concepts.info()}")

    drv_backend = DeepRepVizBackend(
                    covs_table=df_concepts,
                    ID_col=ID_col, label_col=label_col, datasplit_col=datasplit_col,
                    best_ckpt_by=best_ckpt_by, best_ckpt_metric_should_be="min",
                    n_jobs=n_jobs, verbose=verbose)
    if exclude_label_from_concepts:
        drv_backend.df_covs = drv_backend._preprocess_covs_table(drv_backend.df_covs_raw, exclude_cols=[label_col])
        if verbose>0: print(f"[INFO][RUN BACKEND METRICS] Excluded label_col='{label_col}' from concept set. Remaining concepts: {drv_backend.df_covs.columns.tolist()}")
    # Impute missing concept values (e.g. in SES-HouseholdIncome) to avoid NaN errors: median for continuous, most frequent value for categorical concepts.
    for ck, dtype in drv_backend.cov_pred_type.items():
        col = drv_backend.df_covs[ck]
        col_nans_count = col.isnull().sum()
        if col_nans_count > 0:
            pd.set_option('future.no_silent_downcasting', True) # avoiding the warning FutureWarning: Downcasting object dtype arrays on .fillna, .ffill, .bfill is deprecated and will change in a future version. Call result.infer_objects(copy=False) instead.
            if 'regression' in dtype:
                impute_val = col.median()
                print(f"[WARN][DF_CONCEPTS] Column '{ck}' has n={col_nans_count} missing values. Imputing missing values with {impute_val:.2f} (median value).")
            elif 'classif' in dtype: # fill with most frequent value
                impute_val = col.value_counts().idxmax()
                print(f"[WARN][DF_CONCEPTS] Column '{ck}' has n={col_nans_count} missing values. Imputing missing values with '{impute_val}' (most frequent value).")
            drv_backend.df_covs[ck] = drv_backend.df_covs[ck].fillna(impute_val)
    if verbose>0: print(f"[RUN BACKEND METRICS][INFO] Loaded and preprocessed the concepts dataframe successfully with n={len(drv_backend.df_covs)} samples and n={len(drv_backend.df_covs.columns)} covariates.")

    ### Load all the logs present in deeprepvizlog/{ckpt_folder}  
    if drv is not None:
        # Transfer all the loaded logs from DeepRepViz to DeepRepVizBackend
        drv_log = deepcopy(drv.deeprepvizlog)
        drv_log["best_ckpt_idx"] = drv_backend.determine_best_ckpt(drv_log, 
                    write_best_ckpt_json=None if debug else f'{drvlog_dir}/best_checkpoint.json')  # determine the best checkpoint if there are multiple checkpoints
        drv_backend.deeprepvizlogs = {drvlog_dir: drv_log}  # transfer the logs from DeepRepViz to DeepRepVizBackend

    else: # load it manually from the log dir
        try:
            # if ckpt_filter=='best' load all checkpoints and compute_metric on the best one later
            drv_backend.load_log(drvlog_dir, ckpt_filter=".*" if ckpt_filter=='best' else ckpt_filter) 
        except Exception as e:
            print(f"[ERROR][RUN BACKEND METRICS] drv_backend.load_log({drvlog_dir}) failed with error:")
            raise e
    # Select only the requested (IDs,datasplits) in the tensors and ensure all requested datapoints are present
    drv_backend.logs_filter_datasplits(drvlog_dir, use_datasplits)
    ### Reorder the datapoints between the Tensors and self.df_covs once to avoid repeated reordering during metric computations
    drv_backend.deeprepvizlogs[drvlog_dir] = drv_backend._reorder_log_tensors(drv_backend.deeprepvizlogs[drvlog_dir], drv_backend.df_covs)
    
    # the logs are loaded in drv_backend.deeprepvizlogs and can be printed
    loaded_drvlog_keys = list(drv_backend.deeprepvizlogs.keys())  # get all the log keys
    if verbose>0: print(f"[INFO][RUN BACKEND METRICS] Loaded the following DeepRepViz Logs {loaded_drvlog_keys}") 
    if verbose>1: drv_backend._pprint_deeprepvizlogs()

    # ### downsample the activations to 3D using ICON method or PCA ? TODO
    # drv_backend.downsample_activations(overwrite=False, method='default')

    # ### Compute metrics
    # Compute it and store it in the file 'metametadata.json['act_metrics']' in the drvlog folder
    try:
        results = {}
        for split in use_datasplits:
            result = drv_backend.compute_metrics(
                            log_keys=loaded_drvlog_keys,
                            metrics=metrics,
                            datasplit=split, ckpt_filter=ckpt_filter, 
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
            results[split] = result
            
            ### write the newly computed metrics to the metametadata.json file of the resp. output dir
            if debug and 'debugmode' not in drvlog_dir:
                print(f"[ERROR][RUN BACKEND METRICS] You are running in debug mode with log directory={drvlog_dir}.\
        This will overwrite all current activations in the output logsdir. \nTherefore not writing results to the metametadata.json file...")
            else:
                # if split is 'holdout', then save a metametadata.json with no datasplit suffix
                datasplit_suffix = (f'_{split.split("_")[-1]}' if split!='holdout' else "") + output_suffix
                drv_backend.update_metametadata(datasplit_suffix=datasplit_suffix)

            # clear the drv_backend.deeprepvizlog results to create memory for next datasplit
            drv_backend.clear_metametadata_metrics()

        # you can also ask the backend to create a table compatible with the DeepRepViz v1 frontend for each log individually
        if save_v1_table:
            drv_backend.debug = False
            df = drv_backend.convert_log_to_v1_table(log_key=drvlog_dir, overwrite=False, 
                                                    unique_name=f"{drvlog_dir.split('/')[-4]}_{split}")
            drv_backend.debug = debug

    except Exception as e:
        print(f"[ERROR][RUN BACKEND METRICS] For {loaded_drvlog_keys} unable to compute metrics={metrics} for datasplits={use_datasplits} and ckpt_filter={ckpt_filter} with error:")
        raise e

    

    print(f"{'-'*100}\n[RUN BACKEND METRICS][INFO] Script finished for '{drvlog_dir}' after {str(datetime.now()-start_time).split('.')[0]} sec\n{'-'*100}")
