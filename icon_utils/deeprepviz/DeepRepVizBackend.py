# License: Apache 2.0
import json
import os
import sys

# from sklearn.manifold import TSNE
import warnings
from glob import glob
from os.path import join, isfile, isdir, basename, dirname, normpath

import numpy as np
np.set_printoptions(suppress=True)
import pandas as pd
from joblib import Parallel, delayed
from sklearn import preprocessing
from sklearn.decomposition import PCA
from tqdm import tqdm
from copy import copy, deepcopy
import re 
from datetime import datetime

import h5py

from icon_utils.deeprepviz.metrics import compute_metric
from icon_utils.deeprepviz import metrics as metrics_file
# from metrics import (
    # compute_metric,
    # compute_icon,
    # compute_con,
    #  compute_dcor,
    # compute_mi,
    # compute_coef,
    # compute_r2_marginal,
    # compute_r2_conditional,
    # compute_shap,
# )



import itertools
from collections import defaultdict
import math
import hashlib

def _compute_shapley_values(causal_vars, coo_scores):
    """
    Computes Shapley values for a given list of causal variables.
    
    Parameters:
    - causal_vars: List[str] - names of the predictor variables
    - coo_scores: Dict[frozenset, float] - mapping from subsets of variables to f(.) predictions
    
    Returns:
    - shapley_values: Dict[str, float] - mapping from variable to its Shapley value
    """
    n = len(causal_vars)
    shapley_values = defaultdict(float)

    for var in causal_vars:
        others = [v for v in causal_vars if v != var]
        
        for r in range(len(others) + 1):
            for subset in itertools.combinations(others, r):
                S = frozenset(subset)
                S_with_var = S.union([var])
                
                weight = (math.factorial(len(S)) * math.factorial(n - len(S) - 1)) / math.factorial(n)
                marginal_contribution = coo_scores[S_with_var] - coo_scores[S]
                
                shapley_values[var] += weight * marginal_contribution

    return dict(shapley_values)

##############################################################################################################
#######################################     DeepRepVizBackend  begin      ####################################

class DeepRepVizBackend:
    """Backend for DeepRepViz."""

    def __init__(
        self,
        covs_table=None,
        ID_col="ID",
        label_col="label",
        datasplit_col="datasplit",
        best_ckpt_by="loss_train",
        best_ckpt_metric_should_be="min",
        n_jobs=-1,
        overwrite=False, verbose=0
    ):
        self.verbose = verbose
        # check and prepare the conf table 
        if isinstance(covs_table, str) and isfile(covs_table):
            covs_table = pd.read_csv(covs_table)
        elif isinstance(covs_table, pd.DataFrame):
            covs_table = covs_table.copy()
        else:
            # raise a warning if the covs_table is not provided
            warnings.warn(f"[WARN][DeepRepVizBackend]  Provided covs_table '{covs_table}' is neither a pandas Dataframe nor a path to a table. Skipping all covs_table operations.. ")

        self.df_covs = None
        if covs_table is not None:
            assert label_col in covs_table.columns, f"[ERROR][DeepRepVizBackend] label_col '{label_col}' in not present in the columns of the concepts table ({covs_table.columns.to_list()})"
            self.label_col = label_col
            assert ID_col in covs_table.columns, f"[ERROR][DeepRepVizBackend] the covs_table MUST have an ID column with provided \
name '{ID_col}' that has a unique value for each datapoint."
            self.ID_col = ID_col
            assert datasplit_col in covs_table.columns
            self.datasplit_col = datasplit_col
            # check that the IDs are unique within each datasplit
            assert (covs_table.groupby([self.datasplit_col, self.ID_col]).size().max() == 1), f"[ERROR][DeepRepVizBackend]  the ID column should have unique values within each datasplit column.\
The following IDs are repeated within the same datasplit: {covs_table.groupby([self.datasplit_col, self.ID_col]).size().loc[lambda x: x>1].to_dict()}"
            
            self.df_covs_raw = covs_table.set_index([self.ID_col, self.datasplit_col])  # .astype({self.ID_col: str})
            # check that the index are unique
            assert self.df_covs_raw.index.is_unique, f"the index of the covs_table should be unique but it is not.\
The following IDs are repeated: {self.df_covs_raw.index[self.df_covs_raw.index.duplicated()].to_list()}"
            self.df_covs = self._preprocess_covs_table(self.df_covs_raw)
            
        self.deeprepvizlogs = {}
        self.best_ckpt_by = best_ckpt_by
        self.best_ckpt_metric_should_be = best_ckpt_metric_should_be
        self.overwrite = overwrite
        self.n_jobs = n_jobs
        if self.df_covs is None:
            warnings.warn(
                f"[WARN][DeepRepVizBackend]  No covs_table has been initialized.\
compute_metrics() will not be able to compute any metrics unless df_covs is set using _preprocess_covs_table(df_covs)."
            )


    def _preprocess_covs_table(self, covs_table, exclude_cols=[]):
        """Clean and process the confounds table such as preprocess the
        covariates to numerical values that can be used for metric computations"""
        # drop any concepts in covs_table that are completely empty and warn the user about the dropped columns
        empty_cols = covs_table.columns[covs_table.isnull().all(axis=0)].tolist()
        if empty_cols:
            warnings.warn(f"[WARN][DeepRepVizBackend] Dropped the following columns from covs_table as they are completely empty: {empty_cols}")
        # drop them along with any other columns that are provided in exclude_cols
        exclude_cols += empty_cols
        if exclude_cols:
            covs_table = covs_table.drop(columns=exclude_cols)

        # initialize a new dataframe to store the processed confounds
        df_confs = pd.DataFrame(columns=covs_table.columns, index=covs_table.index)
        for c in covs_table.columns:
            df_confs[c] = [np.nan] * len(covs_table)
        conf_dtypes = {}

        categorical_dtypes = ["object", "bool", "category"]
        if self.verbose>2: print("[INFO][DeepRepVizBackend] Potential Confounders to be assessed:")

        for conf_col in df_confs.columns:

            c = covs_table[conf_col]
            # first check that a string column is not containing datetime format -> if it does then change to
            if c.dtype.name == 'object':
                try:
                    # ignore userwarnings from pd.to_datetime
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        c = pd.to_datetime(c, errors='raise')
                    # if successful, convert to ordinal
                    c = c.map(lambda x: x.toordinal())
                    c = c.astype(int) # set dtype to int to trigger regression process below
                except (ValueError, TypeError):
                    pass

            # if a conf column is categorical; also probe with pd.to_numeric to catch object columns
            # whose dtype escaped the categorical_dtypes check (e.g. mixed-type or post-join columns)
            _c_num = pd.to_numeric(c, errors='coerce')
            _is_numeric = c.notna().any() and (_c_num.notna().sum() == c.notna().sum())
            if (c.dtype.name in categorical_dtypes) or c.nunique() == 2 or not _is_numeric:
                # now encode the values with sklearn's labelencoder()
                encoder = preprocessing.LabelEncoder()
                mask_non_nan = ~pd.isnull(c.values)
                c_vals = c.values[mask_non_nan]
                df_confs.loc[mask_non_nan, conf_col] = encoder.fit_transform(c_vals)
                if c.nunique() == 2:
                    pred_type = "classif_binary"
                else:
                    pred_type = "classif"
                    df_confs[conf_col] = df_confs[conf_col].astype(int)
                appendlog = f"states = {sorted(c.unique().tolist())}"
            else:
                # scale continuous values using min max scalar
                encoder = preprocessing.MinMaxScaler()
                mask_non_nan = ~pd.isnull(c.values)
                c_vals = c.values[mask_non_nan].reshape(
                    -1, 1
                )  # minmax expects 2D input
                df_confs.loc[mask_non_nan, conf_col] = encoder.fit_transform(c_vals)
                pred_type = "regression"
                df_confs[conf_col] = df_confs[conf_col].astype(float)
                # check if its int or float
                if pd.api.types.is_integer_dtype(c):
                    appendlog = f"[min = {c.min()}, max = {c.max()}]"
                else:
                    appendlog = f"[min = {c.min():.2f}, max = {c.max():.2f}]"

            if self.verbose>2:
                print(f"[INFO][DeepRepVizBackend] \t {c.name} {' '*(25-len(c.name))} predtype: {pred_type}  {' '*(15-len(pred_type))} {appendlog}"
                )
            conf_dtypes.update({c.name: pred_type})

        self.cov_pred_type = conf_dtypes

        return df_confs


    def load_log(self, logsdir, ckpt_filter=".*"):
        """Load all DeepRepViz log/checkpoints present in the directory into a dictionary:
            self.deeprepvizlogs = {logsdir: {IDs, 
                                            labels, 
                                            datasplit, 
                                            best_ckpt_idx, 
                                            checkpoints = [(ckpt_name_1, ckpt_values_1), ..., (ckpt_name_n, ckpt_values_n)]}
            where ckpt_values save the latent representations and metrics i.e.
            ckpt_values = {acts, acts_3D, metrics, ...}}
        """
        assert isdir(logsdir), f"the logsdir {logsdir} does not exist. Please provide a valid path to the logsdir."

        deeprepvizlog = {}
        ### (1) first load the IDs, Labels, Datasplits from per-checkpoint data.csv files:
#         # HACK ignore all the counterfactual OOD 'test_with_' datasplits and 'test_none' datasplits
#         ignore_cood_tests_mask = (df_logdir_ids['datasplit'].str.startswith('test_with_')) | (df_logdir_ids['datasplit'] == 'test_none')
#         if self.verbose>0 and ignore_cood_tests_mask.sum() > 0: print(f"[DeepRepVizBackend][Toybrains HACK] Ignoring counterfactual OOD test data splits from the logsdir\
#  that amount to {ignore_cood_tests_mask.sum()}/{len(df_logdir_ids)} samples...") 
#         df_logdir_ids = df_logdir_ids[~ignore_cood_tests_mask]
        # look for data.csv inside checkpoint subfolders (logsdir/*/data.csv). Use first found as canonical.
        # 1) enumerate checkpoint dirs and find matching ckpt_filter
        ckpt_dirs = [f"{logsdir}/{ckpt}" for ckpt in os.listdir(logsdir) if (isdir(f"{logsdir}/{ckpt}") and re.match(ckpt_filter, ckpt))]
        if len(ckpt_dirs) == 0:
            print(f"[ERROR][DeepRepVizBackend] No checkpoint folders found matching filter '{ckpt_filter}' in logsdir '{logsdir}'. Aborting load.")
            return    
        elif self.verbose>0: 
            print(f"[INFO][DeepRepVizBackend] Found {len(ckpt_dirs)} checkpoint folders matching filter '{ckpt_filter}' in logsdir '{logsdir}':")
            for i, ckpt_dir in enumerate(ckpt_dirs):
                print(f"\t {i+1} {ckpt_dir}")

        # 2) collect per-checkpoint data.csv files and build a unified IDs/labels/datasplit dataframe
        df_list = [pd.read_csv(join(ckpt_dir, "data.csv"))[['IDs', 'datasplit', 'labels']].copy() for ckpt_dir in ckpt_dirs if isfile(join(ckpt_dir, "data.csv"))]
        if len(df_list) > 0:
            df_all = pd.concat(df_list, ignore_index=True)
            # deduplicate on (IDs, datasplit) to ensure no repeated entries across checkpoints
            df_all = df_all.drop_duplicates(subset=['IDs', 'datasplit'], keep='first').reset_index(drop=True)
        else:
            # Fallback for Toybrains: try single top-level data.csv if present
            top_csv = join(logsdir, 'data.csv')
            if isfile(top_csv):
                df_all = pd.read_csv(top_csv)[['IDs', 'datasplit', 'labels']].copy()
                if self.verbose>0: print(f"[INFO][DeepRepVizBackend] Using top-level {top_csv} as canonical IDs/labels/datasplit.")
            else:
                warnings.warn(f"[ERROR][DeepRepVizBackend] No data.csv found in any checkpoint subfolder or at {logsdir}/data.csv. Cannot determine IDs/labels/datasplit. Aborting load.")
                return

        deeprepvizlog["IDs"] = df_all["IDs"].values
        deeprepvizlog["datasplit"] = df_all["datasplit"].values
        deeprepvizlog["labels"] = df_all["labels"].values
        # HACK for Neuroimaging: forcefully replace any 'val' datasplits to 'train' if the confound table does not have 'val' datasplits
        if 'val' not in self.df_covs.index.get_level_values(self.datasplit_col) and 'val' in deeprepvizlog["datasplit"]:
            deeprepvizlog["datasplit"][deeprepvizlog["datasplit"]=='val'] = 'train' 

        if self.verbose>0: print(f"[INFO][DeepRepVizBackend] Loading DeepRepViz Logs from:\
\n\t logsdir='{logsdir}'\
\n\t n(IDs)        ={len(deeprepvizlog['IDs'])}\
\n\t labels states ={np.around(np.unique(np.array(deeprepvizlog['labels'])), decimals=2)}\
\n\t datasplits    ={np.unique(np.array(deeprepvizlog['datasplit']))}")

        # proceed to load checkpoint tensors/metadata but only for ckpt_dirs that matched the filter
        checkpoints = []
        layer_names_all = []
        for ckpt_dir in ckpt_dirs:
            ckpt_name = basename(normpath(ckpt_dir))

            ckpt_values = {}
            
            if self.verbose > 0: print(f"[INFO][DeepRepVizBackend] Loading checkpoint with name '{ckpt_name}'...")
            layer_names = []
            ### (2) load the tensors.tsv or tensors.h5 file of all layers
            # go through all the available layers in the ckpt_dir and load all the tensors as "acts_{layer_name}_{act_suffix}"
            for tensors_path in sorted(glob(ckpt_dir + "/*/tensors.*")): #TODO {tensor_suffix} support tensors_icon.* and tensors_pca.* etc.
                tensor_name, tensor_type = basename(normpath(tensors_path)).split('.')
                # tensor_suffix = tensor_name.replace('tensors', '') #{tensor_suffix}
                layer_name = basename(dirname(normpath(tensors_path)))
                layer_names.append(layer_name)
                if self.verbose > 0: print(f"[INFO][DeepRepVizBackend] Loading {tensor_name}.{tensor_type} for '{layer_name}'...")
                start_time_tensor = datetime.now()
                # if the tensors.h5 file is present then load it with h5py
                if tensor_type.lower() == 'h5':
                    with h5py.File(tensors_path, "r") as f:
                        acts = f["acts"][()] #[~ignore_cood_tests_mask]
                elif tensor_type.lower() == 'tsv':
                    # otherwise the tensors.tsv file (tensorboard) is present. Load it with pd.read_csv()
                    acts = pd.read_csv(tensors_path, sep="\t", header=None).values
                if self.verbose > 0: print(f"[INFO][DeepRepVizBackend] Loaded {tensor_name}.{tensor_type} for '{layer_name}' of shape {acts.shape} in {str(datetime.now() - start_time_tensor).split('.')[0]} s")

                # (3) load the gradients.h5 file, if present (won't be present for the final layer)
                grads = None
                grad_file = f"{ckpt_dir}/{layer_name}/gradients.h5"
                if isfile(grad_file):
                    start_time_grad = datetime.now()
                    with h5py.File(grad_file, "r") as f:
                        if "grads" not in f: 
                            print(f"[WARN][DeepRepVizBackend] gradients.h5 for layer '{layer_name}' in checkpoint '{ckpt_name}' has unexpected keys {list(f.keys())} instead of the expected key 'grads'. \
Skipping loading gradients for this layer...")
                        else:
                            grads = f["grads"][()] #[~ignore_cood_tests_mask]
                            if self.verbose>0: print(f"[INFO][DeepRepVizBackend] Loaded gradients for layer '{layer_name}' of shape {grads.shape} in {str(datetime.now() - start_time_grad).split('.')[0]} s")

                # update the ckpt_values with the loaded tensor
                ckpt_values[f"acts_{layer_name}"] = (acts, grads) #{tensor_suffix} # TODO in future remove the 'acts_' prefix, makes it confusing

            # # (3) load any additional weights saved in weights.h5
            # weights_file = f'{ckpt_dir}/weights.h5'
            # if isfile(weights_file):
            #     with h5py.File(weights_file, "r") as f:
            #         # save all available datasets in ckpt_values
            #         for k, v in f.items():
            #             ckpt_values[k] = np.array(v).tolist()



            checkpoints.append((ckpt_name, ckpt_values))
            # save ckpt_name and layer_name in the log_dict for future writing operations
            deeprepvizlog["checkpoints"] = checkpoints
            deeprepvizlog["layers"] = layer_names
            if len(checkpoints) == 0:
                warnings.warn(f"[ERROR][DeepRepVizBackend] No checkpoints found in the logsdir {logsdir}... It seems to be empty? Skipping ...")
                return
            # (4) Determine the best checkpoint using the metrics saved in the metametadata.json
            # if this feature is not requested then just select the last available checkpoint as the best                
            if self.best_ckpt_by is None: 
                deeprepvizlog["best_ckpt_idx"] = -1
                self.best_ckpt_by = None
                print(f"[WARN][DeepRepVizBackend] No best_ckpt_by metric is specified. \
Selecting the last checkpoint in the logs by default.")
            else:
                metametadata_file = f'{ckpt_dir}/metametadata.json'
                with open(metametadata_file) as fp:
                    metametadata = json.load(fp)
                    ckpt_values.update(metametadata)
                    score = metametadata["metrics"][self.best_ckpt_by]
                deeprepvizlog["best_ckpt_idx"] = self.determine_best_ckpt(
                                                    drv_log=deeprepvizlog, 
                                                    write_best_ckpt_json=join(logsdir, 'best_checkpoint.json'))


        ### finally update the global deeprepvizlogs with the log loaded from this logdir
        self.deeprepvizlogs.update({logsdir: deeprepvizlog})



    def determine_best_ckpt(self, drv_log, write_best_ckpt_json=None):
        ''' Determine the best checkpoint index based on the best_ckpt_by metric for each self.deeprepvizlogs[log_key] '''
        best_ckpt_idx = -1
        best_ckpt_score = float('inf') if self.best_ckpt_metric_should_be == "min" else float('-inf')
        for i, (ckpt_name, ckpt_values) in enumerate(drv_log["checkpoints"]):
            if self.best_ckpt_by not in ckpt_values["metrics"]:
                warnings.warn(f"[WARN][DeepRepVizBackend]  The specified best_ckpt_by metric '{self.best_ckpt_by}' is not present. Available metrics are: {list(ckpt_values['metrics'].keys())}. Skipping this checkpoint...")
                continue
            score = ckpt_values["metrics"][self.best_ckpt_by]
            if ((self.best_ckpt_metric_should_be == "min" and score < best_ckpt_score) or
                (self.best_ckpt_metric_should_be == "max" and score > best_ckpt_score)):
                best_ckpt_score = score
                best_ckpt_idx = i
                
        # write the newly computed best checkpoint info into best_checkpoint.json
        if write_best_ckpt_json:
            os.makedirs(dirname(write_best_ckpt_json), exist_ok=True)
            with open(write_best_ckpt_json, 'w') as fp:
                if 'train' in self.best_ckpt_by:
                    # throw a warning message that the best checkpoint is not decided on a test metric
                    warnings.warn(f"[WARN][DeepRepVizBackend]  The 'best_checkpoint' is decided based on the '{self.best_ckpt_by}' metric \
which is calculated on the training data. It is recommended to configure DeepRepVizBackend(best_ckpt_by=..) \
to a test or validation data metric instead.")
                json.dump({
                    'ckpt_idx' : best_ckpt_idx,
                    'ckpt_name': drv_log["checkpoints"][best_ckpt_idx][0],
                    'metrics'  : drv_log["checkpoints"][best_ckpt_idx][1]['metrics']
                }, fp, indent=4)

        return best_ckpt_idx

    def __str__(self):
        self._pprint_deeprepvizlogs()

    def _pprint_deeprepvizlogs(self):
        if self.deeprepvizlogs == {}:
            print(
                "[WARN][DeepRepVizBackend]  No DeepRepViz logs loaded yet. Please load the logs using the load_log() method first."
            )
        else:
            for i, (log_key, log_dict) in enumerate(self.deeprepvizlogs.items(), 1):
                print(f"{'-'*100}\nDeepRepViz log no.{i}: \n{log_key}")
                print(f"\tn(samples)        : {len(log_dict['IDs'])}")
                print(
                    f"\tIDs               : {log_dict['IDs'][:3]} ... {log_dict['IDs'][-3:]}"
                )
                print(
                    f"\tlabels            : {log_dict['labels'][:3]} ... {log_dict['labels'][-3:]}"
                )
                print(
                    f"\tunique(datasplit) : {sorted([str(v) for v in  np.unique(log_dict['datasplit'])])}"
                )
                print(f"\tn(checkpoints)    : {len(log_dict['checkpoints'])}")
                best_ckpt = log_dict["checkpoints"][log_dict["best_ckpt_idx"]]
                # print the other keys present in the log_dict
                print(f"\t\t\t   Each checkpoint has the following data: ")
                for k, v in best_ckpt[1].items():
                    if isinstance(v, np.ndarray):
                        print(f"\t\t\t   {k}.shape : {v.shape}")
                    elif isinstance(v, tuple) and isinstance(v[0], np.ndarray):
                        print(f"\t\t\t   {k}.shapes : {tuple([f'{vi.shape}' if vi is not None else None for vi in v])}")
                    else:
                        show_val = ""
                        if isinstance(v, dict):
                            show_val = f"| keys: {list(v.keys())}"
                        elif isinstance(v, list):
                            show_val = f"| len: {len(v)}"
                        print(f"\t\t\t   {k} : {type(v)} {show_val}")
                print(
                    f"\tbest checkpoint   : best_ckpt_idx = {log_dict['best_ckpt_idx']}) \t name = {best_ckpt[0]}"
                )
                if "metrics" in best_ckpt[1]:
                    print(
                        "\t\t\t   {}".format(
                            {
                                k: "{:.2f}".format(v)
                                for k, v in best_ckpt[1]["metrics"].items()
                            }
                        )
                    )

                print(f"\n\tSummary of the covariates table loaded (shape = {self.df_covs_raw.shape}):")
                cov_cols = [c for c in self.df_covs_raw.columns
                            if c not in [self.ID_col, self.label_col, self.datasplit_col]]
                print(f"\t\t\t ID_col = {self.ID_col} \t label_col = {self.label_col} \t datasplit_col = {self.datasplit_col} \t n(cov cols) = {len(cov_cols)}")
                print(f"\t\t\t cov_types = {pd.Series(self.cov_pred_type).value_counts().to_dict()}")
                print(f"\t\t\t covs = {cov_cols[:2]} ... {cov_cols[-2:]}")
                print(f"\t\t\t unique(datasplits) = {sorted(list(self.df_covs.index.get_level_values(self.datasplit_col).unique()))}")
                print(f"{'-'*100}")

    ###############################        get & set DRV logs     #######################################

    def get_ckpt(self, log_key, ckpt_idx="best"):
        """Check if the metric is already computed for the specified checkpoint and return it"""
        assert log_key in self.deeprepvizlogs, \
f"the log_key {log_key} is not present in the loaded logs.\
Currently present logs are {list(self.deeprepvizlogs.keys())}. Please load the log first using the self.load_log() method."

        if ckpt_idx == "best":
            assert "best_ckpt_idx" in self.deeprepvizlogs[log_key], \
f"the best_ckpt_idx is not available for {log_key}. Please compute it first using self.load_log() method."
            ckpt_idx = self.deeprepvizlogs[log_key]["best_ckpt_idx"]
            print(f"[DeepRepVizBackend][{log_key}] The best checkpoint is chosen as {self.deeprepvizlogs[log_key]['checkpoints'][ckpt_idx][0]} at index {ckpt_idx}.")
        elif isinstance(ckpt_idx, int):
            assert  0 <= ckpt_idx < len(self.deeprepvizlogs[log_key]["checkpoints"]), \
f"the ckpt_idx should be between 0 and {len(self.deeprepvizlogs[log_key]['checkpoints'])-1} or 'best' but it is {ckpt_idx}"
        else:
            raise ValueError(f"Invalid ckpt_idx {ckpt_idx}. It can either be 'best', 'all', or an integer index.")

        ckpt_name, ckpt_tensors = self.deeprepvizlogs[log_key]["checkpoints"][ckpt_idx]
        return ckpt_idx, ckpt_name, ckpt_tensors


    def get_metrics(self, log_key, ckpt_idx="best"):
        _,_, src_ckpt = self.get_ckpt(log_key, ckpt_idx)
        if "act_metrics" in src_ckpt:
            return src_ckpt["act_metrics"]
        else:
            return None

    def logs_filter_datasplits(self, log_key, datasplits):
        """Filter and select only the specified (IDs, datasplits) from the loaded log_key"""
        assert log_key in self.deeprepvizlogs
        drv_log = self.deeprepvizlogs[log_key]
        mask_select = np.isin(drv_log["datasplit"], datasplits)
        if mask_select.sum() < len(drv_log["IDs"]):
            # filter the drv_log entries
            drv_log["IDs"] = drv_log["IDs"][mask_select]
            drv_log["datasplit"] = drv_log["datasplit"][mask_select]
            drv_log["labels"] = drv_log["labels"][mask_select]
            for i, (ckpt_name, ckpt_data) in enumerate(drv_log["checkpoints"]):
                # filter the acts_{layer_name} tensors
                for layer_name in drv_log["layers"]:
                    acts, grads = ckpt_data[f"acts_{layer_name}"]
                    ckpt_data[f"acts_{layer_name}"] = (acts[mask_select], grads[mask_select] if grads is not None else None)
            if self.verbose>0: print(f"[INFO][DeepRepVizBackend][logs_filter_datasplits] Selected a subset of {mask_select.sum()}/{len(mask_select)} samples based on the provided datasplits = {datasplits}.")

            # finally update the deeprepvizlogs
            self.deeprepvizlogs[log_key] = drv_log
        
    def logs_rename_datasplits(self, log_key, rename_map):
        """Rename datasplits in the loaded log_key based on the provided rename_map dict"""
        assert log_key in self.deeprepvizlogs
        drv_log = self.deeprepvizlogs[log_key]
        for old_ds, new_ds in rename_map.items():
            replace_mask = np.array([ds==old_ds for ds in drv_log["datasplit"]], dtype=bool)
            drv_log["datasplit"][replace_mask] = new_ds
            if self.verbose>0: print(f"[INFO][DeepRepVizBackend][logs_rename_datasplits] Renamed datasplit from '{old_ds}' to '{new_ds}' for n={replace_mask.sum()} samples.")
        # finally update the deeprepvizlogs
        self.deeprepvizlogs[log_key] = drv_log

    ###############################         downsampling        ########################################

    def _is_downsampled(self, log_key):
        """Check if the activations are already downsampled to 3D for the specified log_key"""
        assert (
            log_key in self.deeprepvizlogs
        ), f"the log_key {log_key} is not present in the loaded logs.\
    Currently present logs are {list(self.deeprepvizlogs.keys())}. Please load the log first using the self.load_log() method."
        return isfile(
            join(
                log_key,
                self.deeprepvizlogs[log_key]["checkpoints"][-1][0],
                self.deeprepvizlogs[log_key]["checkpoints"][-1][0],
                "tensors_3D.tsv",
            )
        )
    
    # TODO obsolete: adapt ckpt_data["acts"] to ckpt_data["acts_layeri"]
    # def downsample_activations(self, method=PCA(n_components=3), overwrite=False):
    #     """Perform dimensionality reduction on activations using the specified method.

    #     Args:
    #         method: A sklearn dimensionality reduction method (e.g.,
    #         sklearn.decomposition.PCA(), sklearn.manifold.TSNE()).

    #     Returns:
    #         numpy.ndarray: Activations reduced to 3D."""
    #     print(f"Reducing activations to 3D using {method.__class__.__name__}")
    #     for log_key, log_dict in self.deeprepvizlogs.items():
    #         if self._is_downsampled(log_key) and not overwrite:
    #             print(f"[DeepRepVizBackend] The activations have already been reduced to 3D for {log_key}. Skipping ...")
    #             continue
    #         else:
    #             for i, (ckpt_name, ckpt_data) in enumerate(
    #                 (log_dict["checkpoints"])
    #             ):
    #                 acts = ckpt_data["acts"] 
    #                 method_fit = method.fit(acts)
    #                 acts_3D = method_fit.transform(acts)
    #                 ckpt_data["acts_3D"] = acts_3D
    #                 # save the acts_3D to the checkpoint folder as tensors_3D.tsv
    #                 np.savetxt(
    #                     join(log_key, ckpt_name, ckpt_name, "tensors_3D.tsv"),
    #                     acts_3D,
    #                     delimiter="\t",
    #                 )
    #                 assert (
    #                     acts_3D.shape[-1] == 3
    #                 ), f"the dim_reduct_method should be configured \
    # to reduce the dimensions to 3 but it is currently reduced to {acts_3D.shape[-1]} from {acts.shape[-1]}"

    ###############################         OOD score       #######################################

    def compute_ood_scores(self):
        """Compute the OOD scores for all the loaded logs"""

        for log_key, log_dict in self.deeprepvizlogs.items():
            for i, (ckpt_name, ckpt_data) in enumerate(log_dict["checkpoints"]):
                ckpt_metrics = ckpt_data["metrics"]
                # group them by variable name and the metrics used to compute them (accuracy, R^2, etc.)
                metrics, datasplits = zip(*[m.split('_', 1) for m in ckpt_metrics.keys()])
                unique_metrics = list(set([m for m in list(set(metrics)) if 'loss' not in m])) # exclude the loss metric

                unique_datasplits = list(set(datasplits))
                # get the OOD test datasplits -- excludes '_n<digits>'-suffixed splits (e.g.
                # 'test_with_cov_1_cat2_n5000'), which are sample-size-ablation resamplings of an
                # already-included canonical split (e.g. 'test_with_cov_1_cat2'), not a distinct
                # causal variable. Without this exclusion, unique_causal_vars ends up containing
                # both a var and its '_n5000' twin as separate variables, but no
                # 'test_with_X--X_n5000' split ever exists to score their joint subset, so
                # _compute_shapley_values() KeyErrors on that subset (only the canonical splits'
                # combinations are actually reachable from the physical dataset directories).
                causal_vars = [ds.replace('test_with_','').split('--') for ds in unique_datasplits if (
                    ds.startswith('test_with_') and (ds not in ['train', 'val', 'test_all', 'test_none'])
                    and not re.search(r'_n\d+$', ds))]
                # flatten the list of lists causal vars and get the unique variable names
                unique_causal_vars = list(set([v for sublist in causal_vars for v in sublist]))
                
                ## Save the intermediary accuracies in the ground_truth_scores dict with a '_' prefix
                ground_truth_scores = {}
                for m in unique_metrics: # supported D2, BAC
                    if m=='Deviance': continue # Deviance not supported  
                    acc = {
                        'all': ckpt_metrics[f"{m}_test_all"],
                        'none': ckpt_metrics[f"{m}_test_none"]}
                    for v_set in causal_vars:
                        v_str = '--'.join(v_set)
                        acc[v_str] = ckpt_metrics[f"{m}_test_with_{v_str}"]
                    
                    ground_truth_scores[f'_{m}'] = acc

                    # compute Shapley over the OOD scores for all the different metrics
                    cood_scores = {frozenset()                  : acc['none'],
                                   frozenset(unique_causal_vars): acc['all']}
                    for v_set in causal_vars:
                        v_str = '--'.join(v_set)
                        cood_scores[frozenset(v_set)] = acc[v_str]
                
                    shapley_relevance = _compute_shapley_values(unique_causal_vars, cood_scores)
                    ground_truth_scores[f'_{m}_relevance'] = shapley_relevance

                ## Compute relative contribution score ratios using the BAC score
                # NOTE: was 'D2' (a McFadden pseudo-R^2 computed from log-loss), but D2 is unbounded
                # below and blows up whenever the model is confidently wrong on a counterfactual OOD
                # split -- exactly the regime these splits are designed to probe -- making the resulting
                # Shapley relevance wildly unstable across trials. BAC is bounded in [0,1] and matches
                # the paper's "Shapley-decomposed accuracy" definition of ground-truth relevance.
 # Compute relative importance ratios from the BAC-based Shapley values.
                # We use BAC (bounded in [0,1]) rather than D2 (McFadden pseudo-R^2 from
                # log-loss): D2 is unbounded below and blows up whenever the model is
                # confidently wrong on a counterfactual OOD split -- exactly the regime
                # these splits probe -- making the Shapley importances unstable across
                # trials. BAC matches the paper's "Shapley-decomposed accuracy" definition.
                m = 'BAC'
                shap = ground_truth_scores[f'_{m}_relevance']
                # A pathway with zero true effect has expected Shapley ~0, so finite-sample
                # noise can push it slightly negative; clip these noise terms to zero. Unlike
                # shifting by the minimum, clipping leaves the ratios of the genuinely
                # non-zero pathways unchanged.
                clipped = {k: max(v, 0.0) for k, v in shap.items()}
                total = sum(clipped.values())
                if total > 0:
                    relative_relevance = {k: v / total for k, v in clipped.items()}
                else:
                    # degenerate case: no pathway carries positive importance
                    relative_relevance = {k: 0.0 for k in clipped}
                ground_truth_scores['relative_relevance'] = relative_relevance
                
                # update the log_dict with the computed ground_truth_scores
                if self.verbose>0: print(f"[INFO][DeepRepVizBackend] Computed Ground truth (keys={list(ground_truth_scores.keys())})") 

                self.deeprepvizlogs[log_key]["checkpoints"][i][1]["ground_truth"] = ground_truth_scores


    ###############################         Metrics        #######################################

    def compute_metrics(self, 
                        log_keys, 
                        ckpt_filter="best", datasplit="all", 
                        metrics=["icon"], 
                        metrics_kwargs={'icon': dict(save_icon_vecs=True), 
                                        'lin_probe': dict(H_zero_mean=True,
                                                            H_scale='std', 
                                                            hyperparam_gridsearch=False),
                                        'svm_probe': dict(H_zero_mean=True,
                                                            H_scale='std', 
                                                            hyperparam_gridsearch=False)},
                        cov_cols_reg_fil="", # regex to run metrics only on a subset of the covariates columns, e.g. 'lbl_|con_|cov_'
                        _toybrains_simulation_kwargs=False, # dict(max_n_samples=1000, max_n_covariates=20)
                        ):
        """Compute the specified metric between the activations and the covariates/confounds from self.df_covs_raw
        Args:
            save_icon_vecs: bool, whether to save the vectors generated by icon in the dir where the logs were loaded from
            max_n_covariates: list of ints, the maximum number of covariates to be sampled for the metric computation. """

        ### select the covariates table
        df_covs = self.df_covs.copy()
        if cov_cols_reg_fil: # filter the covariates table by the provided regex
            df_covs = df_covs.filter(regex=cov_cols_reg_fil)  

        # if only a subset of the data is requested (Ex: train/test/holdout) then create a mask
        split_mask = np.ones(len(self.df_covs), dtype=bool)
        if datasplit != "all":
            split_mask = (df_covs.index.get_level_values(self.datasplit_col).map(lambda d: d in datasplit)) # datasplit can be a composite string "test-val" or "train-test"
            assert split_mask.any(), f"[ERROR][DeepRepVizBackend]  the datasplit '{datasplit}' is not present in the covs_table. \
Available datasplits are: {df_covs.index.get_level_values(self.datasplit_col).unique()}"
            # if self.verbose>1 and not split_mask.all(): print(f"[INFO][DeepRepVizBackend][compute_metrics] Selected n={np.array(split_mask).sum()}/{len(split_mask)} samples for datasplit='{datasplit}'.")
        # apply the split_mask to the df_covs
        df_covs_subset = df_covs[split_mask]
        if self.verbose>0: print(f"[INFO][DeepRepVizBackend][compute_metrics] Running compute_metrics() with | metrics={metrics} | n(samples)={len(df_covs_subset)} (datasplit={datasplit}) |  n(covariates)={len(df_covs.columns)} |")
        ### make tuples of the log_keys and ckpt_idx
        keys_and_tensors = []
        if isinstance(log_keys, str): 
            log_keys = [log_keys]

        # First use the ckpt_filter to determine which checkpoints indexes to use and 
        # then create a tuples list of all the checkpoints currently as (log_key, ckpt_idx)
        log_keys_and_ckpt_idxs = []
        for log_key in log_keys:
            # check if the requested log_keys are loaded and available in self.deeprepvizlogs
            assert log_key in self.deeprepvizlogs, f"the log_key {log_key} is not present in the loaded logs. Currently present logs are {list(self.deeprepvizlogs.keys())}. \
Please load the log first using the self.load_log() method."
            if ckpt_filter == "best": 
                log_keys_and_ckpt_idxs.append((log_key, 'best')) # self.get_ckpt() can automatically resolve 'best' to the best_ckpt_idx later
            else:
                for i, (ckpt_name, _) in enumerate(self.deeprepvizlogs[log_key]["checkpoints"]):
                    if re.match(ckpt_filter, ckpt_name):
                        log_keys_and_ckpt_idxs.append((log_key, i))
        
        

        for i, (log_key, ckpt_idx) in enumerate(log_keys_and_ckpt_idxs):
            # get the tensors for the log_key and ckpt_idx
            ckpt_i, ckpt_name, drv_tensors = self.get_ckpt(log_key, ckpt_idx)
            # collect the tensors with their keys 
            for act_name, tensors in drv_tensors.items():
                if act_name.startswith('acts_'):
                    act_tensor, grad_tensor = tensors
                    # Create a separate split mask for the tensors to select the requested datasplit
                    split_mask_tensors = np.ones(act_tensor.shape[0], dtype=bool)
                    if datasplit != "all":
                        split_mask_tensors = np.array([(ds.lower() in datasplit.lower()
                                                        ) for ds in self.deeprepvizlogs[log_key]["datasplit"]], # datasplit can be a composite string "test-val" or "train-test"
                                                        dtype=bool)
                        if self.verbose>1 and not split_mask_tensors.all(): print(f"[INFO][DeepRepVizBackend][compute_metrics] Selected n={split_mask_tensors.sum()}/{len(split_mask_tensors)} samples for datasplit='{datasplit}' from the tensors of log_key={log_key}.")
                    # apply the data subset mask to the tensors of activations and gradients
                    act_tensor = act_tensor[split_mask_tensors]
                    grad_tensor = grad_tensor[split_mask_tensors] if grad_tensor is not None else None
                    tensor_ids = np.array(self.deeprepvizlogs[log_key]["IDs"])[split_mask_tensors]
                    # resort the order of the data points in both tensors such that they match the order in df_covs_subset
                    resort_idxs = []
                    for id_ in df_covs_subset.index.get_level_values(self.ID_col):
                        idx_in_tensor = np.where(tensor_ids == id_)[0]
                        assert len(idx_in_tensor) == 1, f"[ERROR][DeepRepVizBackend][compute_metrics] The ID='{id_}' in the covariates table matched {len(idx_in_tensor)} datapoints in the tensors.h5 for log_key={log_key} and datasplit='{datasplit}'. \
Please make sure that the covariates table and the DeepRepViz logs have matching IDs and datasplits."
                        resort_idxs.append(idx_in_tensor[0])
                    resort_idxs = np.array(resort_idxs)
                    # resort only if the order has changed
                    if not np.all(resort_idxs == np.arange(len(resort_idxs))):
                        if self.verbose>1: print(f"[WARN][DeepRepVizBackend][compute_metrics] The order of the data points in the tensors for log_key={log_key} and datasplit='{datasplit}' is different from the order in the covariates table. Resorting the tensors to match the covariates table order...")
                        act_tensor = act_tensor[resort_idxs]
                        if grad_tensor is not None:
                            grad_tensor = grad_tensor[resort_idxs]

                    keys_and_tensors.append(((log_key, ckpt_i, ckpt_name, act_name), (act_tensor, grad_tensor)))
        
        # TODO Implement this warning message if overwriting an existing metric
        # if existing_metrics is not None and metric in existing_metrics:
        #     print(f"[WARN] the metric {metric} is already computed for ckpt_idx={ckpt_idx} from {log_key}. Overwriting...")

        # parallelly compute for all the requested log_keys and all the requested metrics
        compute_metric_kwargs = []
        layer_names_order = sorted(list(set([act_name for (_,_,_,act_name),_ in keys_and_tensors if 'layer' in act_name])))

        # Cache for the ToyBrains simulation's random sample-index draws, keyed by (log_key,
        # ckpt_name). Populated once per checkpoint (see below) and reused across every layer AND
        # every metric of that checkpoint, so all methods explain the same subsample instead of
        # each redrawing its own from the unseeded global RNG (which used to make the n=500/n-sweep
        # subsample a fresh, per-method, non-reproducible draw, unlike covs_priority_order which
        # was already shared this way).
        _toybrains_sample_cache = {}
        def _ckpt_seed(log_key, ckpt_name):
            return int(hashlib.md5(f"{log_key}::{ckpt_name}".encode()).hexdigest()[:8], 16)

        for (log_key, ckpt_i, ckpt_name, act_name), (act_tensor, grad_tensor) in keys_and_tensors:
            
            n_samples = len(act_tensor)
            n_covariates = len(df_covs_subset.columns)

            if _toybrains_simulation_kwargs:
                # if the user provides a dict of kwargs for the ToyBrains simulation then it
                # will be used to control the number of samples and covariates
                max_n_samples = _toybrains_simulation_kwargs.get('max_n_samples', 500)
                max_n_covariates = _toybrains_simulation_kwargs.get('max_n_covariates', 20)
                # first get the names of the $C^cons$ for the ToyBrains dataset
                # lazy import: only needed for toybrains ablation analysis
                TOYBRAINS_DIR = os.environ.get('TOYBRAINS_DIR') or os.path.abspath(join(dirname(__file__), '../../external/toybrains'))
                if TOYBRAINS_DIR not in sys.path: sys.path.append(TOYBRAINS_DIR)
                from utils.genutils_all import break_dataset_name
                n_cons, ldir, cons, _,_,_,_ = break_dataset_name(log_key.split('/')[1].split('__')[0])
                all_covs = df_covs_subset.columns.to_list()
                covs_causal = ['lbl_y'] + cons
                covs_other = [c for c in all_covs if c not in covs_causal]
                # Order the remaining covariates by the caller-supplied causal-role priority list
                # (confounders -> label_only -> encoded_only, deterministic;
                # then correlated_null -> independent_null, each seeded-shuffled -- see
                # gt_var_concepts.py::build_covs_priority_order() in experiments/sim_toybrains, which
                # is what actually builds this list). Every downstream branch below selects a
                # PREFIX of covs_other, so this ordering alone controls which concepts a given q
                # includes. Falls back to the old role-blind ascending-index sort when no priority
                # list is supplied (e.g. any other caller of compute_metrics() that doesn't pass
                # this key), so this is backward compatible.
                covs_priority_order = _toybrains_simulation_kwargs.get('covs_priority_order', None)
                if covs_priority_order:
                    _rank = {c: i for i, c in enumerate(covs_priority_order)}
                    # anything missing from the priority list (shouldn't happen) is appended at
                    # the end in the old ascending-index order, rather than silently dropped.
                    covs_other = sorted(covs_other, key=lambda x: _rank.get(x, len(_rank) + int(x.split('_')[1])))
                else:
                    covs_other = sorted(covs_other, key=lambda x: int(x.split('_')[1]))

                # Draw every random sample-index array ONCE per checkpoint (not per metric), from
                # a RandomState seeded deterministically by (log_key, ckpt_name), then reuse the
                # same arrays for all layers/methods of this checkpoint below -- mirrors how
                # covs_priority_order above is already computed once per checkpoint and shared.
                _cache_key = (log_key, ckpt_name)
                if _cache_key not in _toybrains_sample_cache:
                    _rng = np.random.RandomState(_ckpt_seed(log_key, ckpt_name))
                    _entry = {}
                    _default_n = 500 if isinstance(max_n_samples, (list, tuple)) else max_n_samples
                    _entry['default'] = (np.sort(_rng.choice(n_samples, _default_n, replace=False))
                                          if n_samples > _default_n else np.arange(n_samples))
                    # built unconditionally (matching the scalar-to-single-element-list coercion
                    # the Experiment-1 loop below applies to max_n_samples) so a lookup always
                    # succeeds whether max_n_samples started as a scalar or a list.
                    _max_n_list = max_n_samples if isinstance(max_n_samples, (list, tuple)) else [max_n_samples]
                    _entry['by_n'] = {}
                    for _n in sorted(_max_n_list):
                        _entry['by_n'][_n] = (np.sort(_rng.choice(n_samples, _n, replace=False))
                                               if _n <= n_samples else np.arange(n_samples))
                    _entry['anchor500'] = (np.sort(_rng.choice(n_samples, 500, replace=False))
                                            if n_samples > 500 else np.arange(n_samples))
                    _toybrains_sample_cache[_cache_key] = _entry
                _cached_samples = _toybrains_sample_cache[_cache_key]

            for metric in metrics:

                metric = metric.lower()
                # check if the requested metric is available
                metric_fn_name = f"compute_{metric}"
                try:
                    metric_fn = getattr(metrics_file, metric_fn_name)
                except AttributeError:
                    available_metric_fn_names = [fn_name.replace('compute_', '') for fn_name in dir(metrics_file) if fn_name.startswith("compute_")]
                    print(f"[ERROR][DeepRepVizBackend][compute_metrics] Function named '{metric_fn_name}' mapped for metric '{metric}' does not exist in the metrics module.\
    Skipping... \n Currently supported metric keywords are: {available_metric_fn_names}")
                    continue

                model_ckpt_path = log_key.replace('deeprepvizlog', 'checkpoints') + f"/{ckpt_name}.ckpt"

                metric_kwargs = copy(metrics_kwargs[metric]) if metric in metrics_kwargs else {}
                save_icon_vecs = metric_kwargs.get('save_icon_vecs', False)
                save_icon_vecs_at=''

                # if metric_kwargs has save_icon_vecs=True then dynamically replace it with save_icon_vecs_at={logdir}/{ckpt_name}/{act_name} 
                if metric=='icon' and save_icon_vecs: 
                    save_icon_vecs_at = join(log_key, ckpt_name, act_name.replace('acts_',''))
                    if not isdir(save_icon_vecs_at):
                        print(f"[WARN][DeepRepVizBackend][compute_metrics] the save_icon_vecs_at={save_icon_vecs_at} dir does not exist. Creating it...")
                        os.makedirs(save_icon_vecs_at, exist_ok=True)
                    metric_kwargs['save_icon_vecs'] = save_icon_vecs_at

                # if it is a probe metric then provide the path to save the CAV vectors
                if ('cav' in metric) or ('pattern' in metric):
                    metric_kwargs['grads'] = grad_tensor
                    # save_cav_vecs_at = join(log_key, ckpt_name, act_name.replace('acts_',''))
                    # metric_kwargs['save_cav_vecs'] = save_cav_vecs_at
                
                common_kwargs = dict(metric_fn=metric_fn, 
                                # for probes you need to specify the covariate is regression, classif_binary or classification
                                cov_pred_types=copy(self.cov_pred_type), 
                                # for con_scores and CAV_sensitivity scores you need to provide the model
                                model_ckpt_path=model_ckpt_path, layer_names_order=layer_names_order,
                                y_name=self.label_col,
                                verbose=self.verbose,
                                keys_to_return=(log_key, ckpt_i, act_name))

                if (not _toybrains_simulation_kwargs) or (
                    (not isinstance(max_n_samples, (list,tuple))) and (not isinstance(max_n_covariates, (list,tuple)))
                    ):
                    # dummy defaults when not doing toybrains simulation analysis
                    metric_name = metric
                    samples_rand_idx = np.arange(n_samples)
                    covs_sel_idx = np.arange(n_covariates)

                    if _toybrains_simulation_kwargs:
                        # sample n_samples from the act_tensor if its more than the max_n_samples provided --
                        # reused across every metric/layer of this checkpoint via _cached_samples (see above)
                        if n_samples > max_n_samples:
                            samples_rand_idx = _cached_samples['default']
                            # also filter the gradients tensor of only the selected samples
                            if ('grads' in metric_kwargs) and (metric_kwargs['grads'] is not None):
                                metric_kwargs['grads'] = grad_tensor[samples_rand_idx]
                            
                        # select the first n_covariates from the df_covs_subset if there are more than the required max_n_covariates
                        if n_covariates > max_n_covariates:
                            # select the first (max_n_covariates - len(cons)) covariates in the list of all remaining covariates
                            covs_other_sel = covs_other[:(max_n_covariates - len(cons))]
                            covs_sel_idx = sorted([all_covs.index(c) for c in (covs_causal + covs_other_sel)])
                            metric_name = f"{metric}-n{len(samples_rand_idx)}-q{len(covs_sel_idx)-1}"

                    # if max_n_samples and max_n_covariates are not lists then only create one experiment
                    compute_metric_kwargs.append(
                        common_kwargs | dict(
                            deeprepviz_ckpt_tensor=act_tensor[samples_rand_idx],
                            df_covs=df_covs_subset.iloc[samples_rand_idx, covs_sel_idx],
                            metric_name=metric_name,
                            metric_kwargs=metric_kwargs
                        )
                    )
                ###  if max_n_samples and max_n_covariates are provided as a list then do ablation / complexity analyses over different n and |C|
                elif _toybrains_simulation_kwargs and (
                    isinstance(max_n_samples, (list,tuple)) or isinstance(max_n_covariates, (list,tuple))):
                    ### Experiment 1: Check how metrics change with different samples
                    # test all combinations of n_samples provided by the user in the list max_n_samples
                    samples_rand_idx = np.arange(n_samples)
                    max_n_samples = max_n_samples if isinstance(max_n_samples, (list,tuple)) else [max_n_samples]
                    for n in max_n_samples:
                        metric_kwargs_i=copy(metric_kwargs)
                        # don't save the ICONs vectors during the experimental runs, even if save_icon_vecs=True
                        metric_kwargs_i.pop('save_icon_vecs', None)
                        covs_sel_idx = np.arange(n_covariates)
                        # HACK when doing complexity analysis with different n samples, force a fixed
                        # max(n_covariates) to reduce computation time of each run. This value MUST match
                        # DEFAULT_Q of experiments/sim_toybrains/05_show_results.ipynb -- the n-sweep
                        # plot filters TV rows by q_covs==DEFAULT_Q, so a mismatch here silently produces
                        # an empty/degenerate n-sweep plot rather than an error (same failure mode as the
                        # DEFAULT_N/500 HACK below, for Experiment 2's n-anchor). Was 20 (matching the old
                        # DEFAULT_Q=20) in earlier runs; it is 30 now.
                        max_n_covariates_default = 30 if isinstance(max_n_covariates, (list,tuple)) else max_n_covariates

                        if n_covariates>max_n_covariates_default:
                            covs_other_sel = covs_other[:(max_n_covariates_default - len(cons))]
                            covs_sel_idx = sorted([all_covs.index(c) for c in (covs_causal + covs_other_sel)])

                        if n <= n_samples:
                            samples_rand_idx = _cached_samples['by_n'][n]
                            # also select the gradients tensor of only the selected samples
                            if ('grads' in metric_kwargs) and (metric_kwargs['grads'] is not None):
                                metric_kwargs_i['grads'] = metric_kwargs['grads'][samples_rand_idx]

                        compute_metric_kwargs.append(
                            common_kwargs |
                                dict(deeprepviz_ckpt_tensor=act_tensor[samples_rand_idx], 
                                    df_covs=df_covs_subset.iloc[samples_rand_idx, covs_sel_idx],
                                    metric_name=f"{metric}-n{len(samples_rand_idx)}-q{len(covs_sel_idx)-1}",
                                    metric_kwargs=metric_kwargs_i)
                        )

                    ### Experiment 2: Check how metrics change with different number of covariates |C|
                    # HACK force the n_samples<=500 for computability of different |C| sizes. This
                    # value MUST match DEFAULT_N of experiments/sim_toybrains/05_show_results.ipynb -- the q-sweep plot
                    # filters TV rows by n_samples==DEFAULT_N, so a mismatch here silently produces
                    # an empty q-sweep plot rather than an error.
                    samples_rand_idx = np.arange(n_samples)
                    if n_samples>500:
                        samples_rand_idx = _cached_samples['anchor500']

                    max_n_covariates = max_n_covariates if isinstance(max_n_covariates, (list,tuple)) else [max_n_covariates]
                    for n_c in max_n_covariates:
                        covs_sel_idx = np.arange(n_covariates)
                        if n_c <= n_covariates:
                            # the confounder and the label column should always be kept
                            if n_c < len(cons): 
                                n_c = len(cons) # HACK FIX to avoid errors if user provides n_c < len(cons). The minimum can be len(cons)
                                covs_other_sel = []
                            else:
                                covs_other_sel = covs_other[:(n_c - len(cons))]
                            covs_sel_idx = sorted([all_covs.index(c) for c in (covs_causal + covs_other_sel)])

                        metric_kwargs_i=copy(metric_kwargs)
                        metric_kwargs_i.pop('save_icon_vecs', None)

                        compute_metric_kwargs.append(
                            common_kwargs | dict(
                                                deeprepviz_ckpt_tensor=act_tensor[samples_rand_idx],
                                                df_covs=df_covs_subset.iloc[samples_rand_idx, covs_sel_idx],
                                                metric_name=f"{metric}-n{len(samples_rand_idx)}-q{len(covs_sel_idx)-1}",
                                                metric_kwargs=metric_kwargs_i
                                                )
                        )

        start_time = datetime.now()
        if self.verbose>0:
            keys = [(l,c,a) for ((l,_,c,a),_) in keys_and_tensors]
            if len(keys) > 1:
                n_unique_trials, n_unique_ckpts, n_unique_layers =  [len(set(i)) for i in zip(*keys)]
                n_unique_ckpts = n_unique_ckpts//n_unique_trials
                
                print(f"[INFO][DeepRepVizBackend][compute_metrics][{str(start_time).split('.')[0]}s] Initiated Metrics computaton for:\
 \n\t{n_unique_trials} trials x \n\t{n_unique_ckpts} checkpoints x \n\t{n_unique_layers} layers x \n\t{len(metrics)} metrics")                
                n_exps_samples, n_exps_covs = 1, 1
                if _toybrains_simulation_kwargs:
                    n_exps_samples = len(max_n_samples) if isinstance(max_n_samples, (list,tuple)) else 1
                    n_exps_covs = len(max_n_covariates) if isinstance(max_n_covariates, (list,tuple)) else 1
                    print(f"Additionally for the Toybrains Simulation running:\
\n\t{n_exps_samples} n(sample_size) x \n\t{n_exps_covs} n(covariates) simulation experiments ")
                print(f"\t= resulting in a total of {len(keys_and_tensors)*n_exps_samples*n_exps_covs*len(metrics)} compute_metric() runs (n_jobs={self.n_jobs}).")

        ### Parallelly compute the metrics for all the requested log_keys and all the requested metrics
        metric_results = Parallel(n_jobs=self.n_jobs)(
            delayed(compute_metric)(**kwargs) \
                for kwargs in tqdm(compute_metric_kwargs)
        )
        if self.verbose>0: print(f"[INFO][DeepRepVizBackend][compute_metrics] n={len(compute_metric_kwargs)} parallel runs completed in Runtime:{str(datetime.now()-start_time).split('.')[0]}s ")

        # compute_metric returns a tuple (keys, metric_name , metric_results_dict)
        # but it can also return a list of such tuples, in which case we need to flatten the list 
        metric_results_flat = []
        for tup in metric_results:
            # ignore results that are None
            if tup is None: continue
            # check if it is a tuple (keys, metric_name, metric_results_dict)
            if len(tup) == 3 and isinstance(tup[-1], dict):
                metric_results_flat.append(tup)
            else:
                metric_results_flat.extend(tup)
                        
        # update the self.deeprepvizlogs with the newly computed metrics
        for (log_key, ckpt_i, act_name), metric_name, results_dict in metric_results_flat:
            if ('relevance' not in results_dict):
                warnings.warn(f"[WARN][DeepRepVizBackend][compute_metrics] The output of the metric '{metric_name}' is not in the expected format. \
It should be a dictionary with key 'relevance' but it has keys {list(results_dict.keys())}.")
            # add keys ["act_metrics"][act_name] to self.deeprepvizlogs if it doesn't exist yet
            if "act_metrics" not in self.deeprepvizlogs[log_key]["checkpoints"][ckpt_i][1]:
                self.deeprepvizlogs[log_key]["checkpoints"][ckpt_i][1]["act_metrics"] = {}
            if act_name not in self.deeprepvizlogs[log_key]["checkpoints"][ckpt_i][1]["act_metrics"]:
                self.deeprepvizlogs[log_key]["checkpoints"][ckpt_i][1]["act_metrics"][act_name] = {}
            # add metric_name key to self.deeprepvizlogs if it doesn't exist yet
            if metric not in self.deeprepvizlogs[log_key]["checkpoints"][ckpt_i][1]["act_metrics"][act_name]:
                self.deeprepvizlogs[log_key]["checkpoints"][ckpt_i][1]["act_metrics"][act_name][metric_name] = {}
            # append the new metric scores to the ["act_metrics"][act_name] of this deeprepvizlogs
            self.deeprepvizlogs[log_key]["checkpoints"][ckpt_i][1]["act_metrics"][act_name][metric_name] = results_dict

        if self.verbose>1:
            print(f"[INFO][DeepRepVizBackend][compute_metrics][Runtime:{str(datetime.now()-start_time).split('.')[0]}s] Computed following metrics :")
            for i, ((log_key, ckpt_i, act_name), metric_name, results_dict) in enumerate(metric_results_flat, 1):
                append_score = ''
                if 'relative_relevance' in results_dict and 'lbl_y' in results_dict['relative_relevance']: 
                    append_score += f"\n\t\t m(lbl_y)={results_dict['relative_relevance']['lbl_y']:.0%}"
                if 'relevance' in results_dict and 'unexplained' in results_dict['relevance']: 
                    append_score += f"\t\t m(unexplained)={results_dict['relevance']['unexplained']:.0%}"
                print(f"\t ({i}) m={metric_name} for |  {log_key} | ckpt_idx={ckpt_i} | act_name={act_name} | \
\n n(Covariates and label) = {len(results_dict['relevance'].keys())}" + append_score)

        return metric_results_flat

    ## TODO obsolete : adapt ckpt_data["acts"] to ckpt_data["acts_layeri"]
#     def convert_log_to_v1_table( 
#         self,
#         log_key,
#         unique_name="",
#         dim_reduct_method=PCA(n_components=3),
#         overwrite=False,
#     ):
#         """ckpts_dir: path to the 'deeprepvizlog' foldercontaining all the checkpoint folders"""
#         if not unique_name:
#             unique_name = "default"
#         # first save the ID and labels
#         assert (
#             log_key in self.deeprepvizlogs
#         ), f"the log_key {log_key} is not present in the loaded logs.\
#  Currently present logs are {list(self.deeprepvizlogs.keys())}. Please load the log first using the load_log() method."

#         v1_table_path = f"{log_key}/DeepRepViz-v1-{unique_name}.csv"
#         log_dict = self.deeprepvizlogs[log_key]
#         IDs = log_dict["IDs"]
#         labels = log_dict["labels"]
#         df = pd.DataFrame(index=IDs)
#         df["labels"] = labels
#         # next, append with covs_table
#         df.index.name = self.ID_col
#         df = df.join(self.df_covs, on=self.ID_col)
#         # change index name to what DeepRepViz v1 expects
#         df.index.name = "subjectID"
#         dfs = []
#         # for all checkpoints, save the preds, acts and metrics
#         for i, (ckpt_name, ckpt_data) in enumerate(tqdm(log_dict["checkpoints"])):
#             ckpt_name = f"{unique_name}-{ckpt_name}"
#             dfi = pd.DataFrame(index=IDs)
#             dfi.index.name = "subjectID"
#             # collect predicted logits and append
#             preds = [
#                 (pred_col, vals)
#                 for pred_col, vals in ckpt_data.items()
#                 if "preds" in pred_col
#             ]
#             for pred_col, pred_vals in preds:
#                 i = pred_col.replace("preds_", "")
#                 dfi[f"Pred_{ckpt_name}_class{i}-logits"] = pred_vals
#             # append activations
#             acts = ckpt_data["acts"]
#             if acts.shape[-1] == 3:
#                 acts_3D = acts
#             elif "acts_3D" in ckpt_data:
#                 acts_3D = ckpt_data["acts_3D"]
#             # if 3D activations are not computed yet, then compute them
#             else:
#                 assert (
#                     dim_reduct_method is not None
#                 ), "A dimensionality reduction method should be \
#     provided in arg 'dim_reduct_method' since the activations are more than 3 dimensions (ex: sklearn.decomposition.PCA(n_components=3) or sklearn.manifold.TSNE(n_components=3))."
#                 self.downsample_activations(
#                     method=dim_reduct_method, overwrite=overwrite
#                 )
#                 acts_3D = ckpt_data["acts_3D"]

#             assert (
#                 acts_3D.shape[-1] == 3
#             ), f"the dim_reduct_method should be configured to reduce the dimensions to 3 but it is currently {acts_3D.shape[-1]}"
#             for i, suffix in enumerate(
#                 ["X", "Y", "Z"]
#             ):  # TODO this is stupid, should be indexed by numbers and not letters
#                 dfi[f"Rep_{ckpt_name}_{suffix}"] = acts_3D[:, i]

#             # append meta data
#             for k, v in ckpt_data["metrics"].items():
#                 dfi[f"Meta_{ckpt_name}_Metric-{k}"] = [v] + [pd.NA] * (IDs.shape[0] - 1)

#             # append weights and biases  #TODO v1 isnt ready for this yet
#             # weights = [(col, vals) for col, vals in ckpt_data.items()  if 'weights' in col]
#             # biases = [(col, vals) for col, vals in ckpt_data.items()  if 'biases' in col]
#             # for k, (weight_col, weight_vals) in enumerate(weights):
#             #     weight_vals = weight_vals
#             #     i = (weight_col.replace('weights_',''))
#             #     # if bias is present then append it at the end of the weights
#             #     if len(biases)>0:
#             #         bias_val = biases[k][1]
#             #     if len(weight_vals) != 3:
#             #         weights_3D = dim_reduct_method.transform(np.array(weight_vals).reshape(1,-1)).squeeze().tolist()
#             #     else:
#             #         weights_3D = weight_vals

#             #     dfi[f'Vec_{ckpt_name}_-class{i}-Weights'] = weights_3D + [bias_val] + [pd.NA]*(IDs.shape[0]-len(weights_3D)-1)

#             dfs.append(dfi)

#         df = pd.concat([df, *dfs], axis=1)

#         # save
#         if overwrite or not isfile(v1_table_path):
#             df.to_csv(v1_table_path)
#         else:  # if the file already exists then throw a warning
#             warnings.warn(
#                 f"The file {v1_table_path} already exists. Skipping saving the table."
#             )
#         return df

    ###############################        write to deeprepvizlog files     #######################################

    def update_metametadata(self, datasplit_suffix=""):
        """Update the metametadata.json file
        with any newly computed metrics from self.deeprepvizlogs"""
        no_files_written = True
        
        for log_key, log_dict in self.deeprepvizlogs.items():
            for ckpt_name, results_new in log_dict["checkpoints"]:
                # read the metametadata.json file if it exists
                jsonfile = join(log_key, ckpt_name, f"metametadata{datasplit_suffix}.json")
                if os.path.exists(jsonfile):
                    with open(jsonfile, "r") as fp: results_old = json.load(fp)
                else:
                    results_old = {}

                write_file = False

                # first clean the values in self.deeprepvizlogs to make it json serializable 
                # Ex: replace np.nan, np.inf, convert np.float to python float etc.
                results_new = self._convert_np_to_python(results_new)

                # update the file only if something new has been computed in act_metrics
                if ('act_metrics' in results_new) and  (
                    ("act_metrics" not in results_old) or (
                    results_old["act_metrics"] != results_new["act_metrics"])):
                    write_file = True 
                    if "act_metrics" not in results_old: results_old["act_metrics"] = {} 
                    # iterate over each layer (act_name)
                    for act_name, act_metrics in results_new['act_metrics'].items():
                        # check which metrics are new and update them
                        if act_name not in results_old['act_metrics']: results_old['act_metrics'][act_name] = {}
                        for metric, metric_scores in results_new['act_metrics'][act_name].items():
                            results_old['act_metrics'][act_name][metric] = metric_scores 

                # update the file only if something new has been computed in ground_truth
                if ("ground_truth" in results_new):
                    if ('ground_truth' not in results_old) or (
                        results_old['ground_truth'] != results_new['ground_truth']):
                        write_file = True 
                        if "ground_truth" not in results_old: results_old["ground_truth"] = {}
                        for metric, metric_scores in results_new['ground_truth'].items():
                            results_old['ground_truth'][metric] = metric_scores

                if write_file:
                    print(f"[INFO][DeepRepVizBackend] !!! Writing newly computed metrics to {jsonfile} !!! ")
                    # retain the previous results in the jsonfile and append the new ones
                    # write one-by-one (stream writing) to avoid large memory requirements by json serializer
                    with open(jsonfile, "w") as fp:
                        fp.write("{\n")
                        for i, (key, value) in enumerate(results_old.items()):
                            if i > 0: fp.write(",\n")
                            fp.write(json.dumps(key))
                            fp.write(": ")
                            fp.write(json.dumps(value, indent=4))
                        fp.write("\n}")
                        no_files_written = False

        if no_files_written:
            print("[WARN][DeepRepVizBackend] No json file updates where made as nothing new was computed.")

    def clear_metametadata_metrics(self):
        """Clear all the metrics stored in the metametadata.json files
        for all the loaded deeprepvizlogs."""
        for log_key, log_dict in self.deeprepvizlogs.items():
            for ckpt_name, results_new in log_dict["checkpoints"]:
                # remove the act_metrics and ground_truth keys if present in the deeprepvizlogs object
                if "act_metrics" in results_new:
                    print(f"[INFO][DeepRepVizBackend] Clearing act_metrics from log_key={log_key}, ckpt_name={ckpt_name}")
                    results_new.pop("act_metrics")
                if "ground_truth" in results_new:
                    print(f"[INFO][DeepRepVizBackend] Clearing ground_truth from log_key={log_key}, ckpt_name={ckpt_name}")
                    results_new.pop("ground_truth")



    def _convert_np_to_python(self, ckpt_data):
            """Recursively clean the ckpt_data to make it JSON serializable by
            converting numpy types to python types, and replacing NaN and inf values
            with None."""

            def convert_value(val):
                if isinstance(val, dict):
                    return {k: convert_value(v) for k, v in val.items()}
                elif isinstance(val, np.ndarray):
                    return val.tolist()
                elif isinstance(val, (np.floating, float)):
                    return None if math.isnan(val) or math.isinf(val) else float(val)
                elif isinstance(val, (np.integer, int)):
                    return int(val)
                elif isinstance(val, (list, tuple)) and val and isinstance(val[0], (np.number, float, int)):
                    if isinstance(val[0], (np.integer, int)):
                        return [int(v) for v in val]
                    elif isinstance(val[0], (np.floating, float)):
                        return [None if math.isnan(v) or math.isinf(v) else float(v) for v in val]
                return val

            return convert_value(deepcopy(ckpt_data))


    def remove_from_metametadata(self, regex='.*'):
        """Go to the the metametadata.json file and delete the dict entries
        for which the keys match the regex.
        Args:
            regex: regex to match the keys to be deleted
        """
        for log_key, log_dict in self.deeprepvizlogs.items():
            for ckpt_name, ckpt_data in log_dict["checkpoints"]:
                # read the metametadata.json file
                jsonfile = join(log_key, ckpt_name, "metametadata.json")
                with open(jsonfile, "r") as fp: metametadata = json.load(fp)

                # remove the keys that match the regex
                for k in list(metametadata.keys()):
                    if re.match(regex, k):
                        print(f"[DeepRepVizBackend] Removing {k} from {jsonfile}")
                        metametadata.pop(k)

                # write the updated file
                with open(jsonfile, "w") as fp:
                    json.dump(metametadata, fp, indent=4)

    def _reorder_log_tensors(self, deeprepvizlog, df_covs):
        """ apply reordering to all the tensors and update the log_dict. 
        Do it once and save the reordered in self.deeprepvizlogs."""

        tensors_IDs         = np.array(deeprepvizlog["IDs"])
        tensors_datasplits  = np.array(deeprepvizlog["datasplit"])
        # collect ID and datasplit as tuples to match with df_cov.index (ID,datasplit tuples) 
        tensors_idx = np.array([f"{i},{ds}" for i, ds in zip(tensors_IDs, tensors_datasplits)])
        df_covs_idx = np.array([f"{i},{ds}" for i, ds in sorted(df_covs.index.values)]) # uniqueness has already been checked during init()

        reordering_tensor_ids = []
        drop_dfcov_ids = []
        for i, id_ds in enumerate(df_covs_idx):
            matched_idx = np.argwhere(id_ds == tensors_idx)
            # throw a warning if the id_ds is not found in tensors_idx
            if len(matched_idx)==0:
                # print(f"[WARN][DeepRepVizBackend] ID,datasplit '{id_ds}' in the covariates table is not present in the tensors. This datapoint will be ignored during metric computations.")
                drop_dfcov_ids.append(i)
            # assert len(matched_idx)==1, f"ID,datasplit '{id_ds}' in the covariates table is present {len(matched_idx)} times in the tensors." #TODO should we ignore these cases rather than throwing an error?
            else:
                reordering_tensor_ids.append(int(matched_idx[0][0]))
        reordering_tensor_ids = np.array(reordering_tensor_ids)
        # remove the drop_dfcov_ids from df_covs_idx
        if len(drop_dfcov_ids)>0:
            if self.verbose>0: print(f"[WARN][DeepRepVizBackend] Dropping {len(drop_dfcov_ids)}/{len(df_covs_idx)} datapoints from the covariates table, as they did not match any of the tensor datapoints.")
            # print the ids that were dropped from covariates table
            df_covs_idx = np.delete(df_covs_idx, drop_dfcov_ids)

        # only reorder them if the reordering_tensor_ids is not the same as the original index
        if np.any(reordering_tensor_ids != np.arange(len(reordering_tensor_ids))).any():
            assert len(tensors_idx) == len(df_covs_idx), \
f"The number of datapoints in the deeprepviz tensors ({len(tensors_idx)}) (IDs)\
does not match the number of datapoints extracted from the df_covs ({len(df_covs_idx)})."

            # apply reordering to all the tensors in the log_key
            deeprepvizlog["IDs"] = tensors_IDs[reordering_tensor_ids]
            deeprepvizlog["datasplit"] = tensors_datasplits[reordering_tensor_ids]

            for i, (ckpt_name, ckpt_data) in enumerate(deeprepvizlog["checkpoints"]):

                for act_name, act_vals in ckpt_data.items():
                    if act_name.startswith('acts_'):
                        tensors_reordered = []
                        for tensor in act_vals:
                            if tensor is not None: # at layer L, gradient tensor is None
                                tensors_reordered.append(tensor[reordering_tensor_ids])
                            else:
                                tensors_reordered.append(None)
                        deeprepvizlog["checkpoints"][i][1][act_name] = tensors_reordered

            if self.verbose>0: print(f"[INFO][DeepRepVizBackend] Reordered all tensors (activations and gradients) to match the order of the covariates table.")
    
        # Sanity check: Ensure that the reordering was successful and the IDs match between the confound table and the model results
        tensors_idx_new = ([f"{i},{ds}" for i, ds in zip(
            deeprepvizlog["IDs"], deeprepvizlog["datasplit"])])

        assert np.all(df_covs_idx == tensors_idx_new), "IDs do not match between the confound table and the model results."

        return deeprepvizlog