# print date and time
from datetime import datetime

# %%
# standard python packages
import os, sys
from os.path import abspath, join, dirname, isdir, exists, basename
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
import re

from runDeepRepVizBackend import run_compute_metrics

__file__ = os.path.curdir

# import ICON's utils
ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.DLpipe_utils import create_copies_for_debugmode

######################################################################################################
######################################################################################################

if __name__ == "__main__":
    # check if debug mode is requested using argparser
    parser = arg.ArgumentParser(description="Run DeepRepViz backend on all datasets with logs")    
    parser.add_argument("--verbose", '-v', type=int, default=1, help="Set verbosity level")
    parser.add_argument("--debug", '-d', action='store_true', help="Run in debug mode")
    parser.add_argument("--concepts_table", '-c' , type=str, default=None, help="Path to the concepts table CSV file")
    parser.add_argument("--dataset_filter", '-df', type=str, default="isic*", help="Filter for dataset names")
    parser.add_argument("--models_filter", '-mf', type=str, default="*", help="Filter for model names")
    parser.add_argument("--trials_filter", '-tf', type=str, default="trial_*", help="Filter for trial names")
    parser.add_argument("--use_datasplits", '-ud', type=str, nargs='+', default=['test'], help="Which datasplit to use for computing metrics among ['train', 'val', 'holdout']") 
    parser.add_argument("--ckpts_filter", '-cf', type=str, default='.*isic$', help="Checkpoints to load")
    parser.add_argument("--n_jobs", '-j', type=int, default=10, help="Number of parallel jobs to run")
    # accept a list of metrics as strings
    parser.add_argument("--metrics", '-m', type=str, nargs='+', default=['icon'], help="List of C-XAI metrics to compute on the activations / gradients. Supported metrics are: ['icon', 'coef', 'shap', 'r2_marginal', 'r2_conditional', 'probe_lin', 'probe_svm', 'con']")
    parser.add_argument("--save_icon_vecs", '-si', action='store_true', help="Save the icon vectors")
    parser.add_argument("--save_v1_table", '-sv1', action='store_true', help="Save the metrics in a table compatible with DeepRepViz v1 frontend")

    args = parser.parse_args()
    DEBUG = args.debug # Default is False
    VERBOSE = args.verbose # Default is False
    N_JOBS = args.n_jobs # Default is 10
    DRVLOG_DIR = "output/{}__{}/{}/deeprepvizlog/" # fixed query. Do not alter unless the output directory structure changes
    DATASET_FILTER = args.dataset_filter
    MODELS_FILTER = args.models_filter
    TRIALS_FILTER = args.trials_filter
    METRICS = [m.lower() for m in args.metrics] 
    ID_COL = 'image' # hardcoded for ISIC dataset
    DF_CONCEPTS = args.concepts_table
    # for m in METRICS:
    #     assert m in SUPPORTED_METRICS, f"Metric '{m}' is not supported. Supported metrics are: {SUPPORTED_METRICS}"
    # ensure that the ckpts filter is regex compatible
    ckpt_filter = args.ckpts_filter
    try:
        re.compile(ckpt_filter)
    except re.error:
        raise ValueError(f"Checkpoint filter '{ckpt_filter}' is not a valid regex pattern.")
        
    # get the list of pretrained model output folders and group them by their output_dir_name
    # DeepRepVizBackend object can be reused on all models trained on the same dataset, therefore
    # we group the output folders by their output_dir_name
    drv_log_dirs = sorted(list(set(glob(DRVLOG_DIR.format(DATASET_FILTER, MODELS_FILTER, TRIALS_FILTER)))))

    print(f"[INFO] Found {len(drv_log_dirs)} datasets with DeepRepViz logs with \
dataset filter='{DATASET_FILTER}'  model filter='{MODELS_FILTER}' trials filter='{TRIALS_FILTER}':")
    # randomly select atmost 2 datasets for debugging
    if DEBUG: 
        VERBOSE = 2
        drv_log_dirs = create_copies_for_debugmode(drv_log_dirs)
        if args.n_jobs==10: N_JOBS = 1 # if not explicitly specified in args, then run sequentially in debug mode
        args.save_icon_vecs = False
    pprint(drv_log_dirs)
    
    # run sequentially for now
    for drvlog_dir in tqdm(drv_log_dirs, desc="Running DeepRepViz Backend"):
        run_compute_metrics(
                drvlog_dir=drvlog_dir.rstrip('/'), # remove trailing slash if exists
                df_concepts=DF_CONCEPTS,
                ID_col=ID_COL,
                use_datasplits=args.use_datasplits,
                metrics=METRICS,
                ckpt_filter=ckpt_filter,
                save_icon_vecs=args.save_icon_vecs,
                save_v1_table=args.save_v1_table,
                debug=DEBUG, verbose=VERBOSE, n_jobs=N_JOBS)
    # # OR) Run parallelly the processing of datasets
    # joblib.Parallel(n_jobs=2)( # CODER HINT: at most run 5 datasets in parallel as each process is memory heavy
    #     joblib.delayed(run_compute_metrics)(
    #             drvlog_dir=drvlog_dir,
    #             df_concepts=DF_CONCEPTS,
    #             ID_col=ID_COL,
    #             use_datasplits=args.use_datasplits, 
    #             metrics=METRICS,
    #             ckpt_filter=ckpt_filter,
    #             save_icon_vecs=args.save_icon_vecs,
    #             debug=DEBUG, verbose=VERBOSE, n_jobs=N_JOBS)
    #             for drvlog_dir in tqdm(drv_log_dirs, desc="Parallel Running DeepRepViz Backend")
    #     )