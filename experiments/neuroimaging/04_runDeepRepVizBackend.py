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

__file__ = os.path.curdir

# import ICON's utils
ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.DLpipe_dataloaders import MRIDataloader
from icon_utils.DLpipe_utils import parse_output_dir, load_concepts_df, create_copies_for_debugmode


from icon_utils.deeprepviz.DeepRepVizBackend import DeepRepVizBackend

from runDeepRepVizBackend import run_compute_metrics
######################################################################################################
######################################################################################################

if __name__ == "__main__":
    # check if debug mode is requested using argparser
    parser = arg.ArgumentParser(description="Run DeepRepViz backend on all datasets with logs")    
    parser.add_argument("--verbose", '-v', type=int, default=1, help="Set verbosity level")
    parser.add_argument("--debug", '-d', action='store_true', help="Run in debug mode")
    parser.add_argument("--concepts_table", '-c' , type=str, default="dataset/concepts_n40k_confounds.csv", help="Path to the concepts table CSV file")
    parser.add_argument("--config_filter", '-cf', type=str, default="ukbb*", help="Glob matching config stems, e.g. 'ukbb-n8k*__SFCN*'")
    parser.add_argument("--trials_filter", '-tf', type=str, default="trial_*", help="Filter for trial names")
    parser.add_argument("--use_datasplits", '-ud', type=str, nargs='+', default=['holdout'], help="Which datasplit to use for computing metrics among ['train', 'val', 'holdout']")
    parser.add_argument("--ckpts_filter", '-ckf', type=str, default='best', help="Checkpoints to load")
    parser.add_argument("--n_jobs", '-j', type=int, default=10, help="Number of parallel jobs to run")
    # accept a list of metrics as strings
    parser.add_argument("--metrics", '-m', type=str, nargs='+', default=['icon'], help="List of metrics to compute")
    parser.add_argument("--save_icon_vecs", '-si', action='store_true', help="Save the icon vectors")
    parser.add_argument("--save_v1_table", '-sv1', action='store_true', help="Save the metrics in a table compatible with DeepRepViz v1 frontend")
    parser.add_argument("--output_suffix", '-os', type=str, default='', help="Suffix appended to the metametadata{suffix}.json filename, e.g. '_allfeatures'")
    parser.add_argument("--no_label_as_concept", '-nl', action='store_true', help="Exclude the label column from the ICON/lin_probe concept set (e.g. for brain-only runs without the outcome variable)")

    args = parser.parse_args()
    DEBUG = args.debug # Default is False
    VERBOSE = args.verbose # Default is False
    N_JOBS = args.n_jobs # Default is 10
    ID_COL = 'subjectID'  # default ID column name in the confounds table
    DF_CONCEPTS = args.concepts_table 
    DRVLOG_DIR = "output/{}/{}/deeprepvizlog/"
    CONFIG_FILTER = args.config_filter
    TRIALS_FILTER = args.trials_filter
    METRICS = [m.lower() for m in args.metrics] 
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
    drv_log_dirs = sorted(list(set(glob(DRVLOG_DIR.format(CONFIG_FILTER, TRIALS_FILTER)))))
    print(f"Found {len(drv_log_dirs)} datasets with DeepRepViz logs with config filter='{CONFIG_FILTER}' trials filter='{TRIALS_FILTER}':")
    # randomly select atmost 2 datasets for debugging
    if DEBUG: 
        VERBOSE = 2
        drv_log_dirs = create_copies_for_debugmode(drv_log_dirs)
        if args.n_jobs==10: N_JOBS = 1 # if not explicitly specified in args, then run sequentially in debug mode
        args.save_icon_vecs = False
    pprint(drv_log_dirs)

    # Parallelize the processing of datasets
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
    # run sequentially for now
    for drvlog_dir in tqdm(drv_log_dirs, desc="Running DeepRepViz Backend"):
        run_compute_metrics(
                drvlog_dir=drvlog_dir,
                df_concepts=DF_CONCEPTS,
                ID_col=ID_COL,
                use_datasplits=args.use_datasplits,
                metrics=METRICS,
                ckpt_filter=ckpt_filter,
                save_icon_vecs=args.save_icon_vecs,
                save_v1_table=args.save_v1_table,
                output_suffix=args.output_suffix,
                exclude_label_from_concepts=args.no_label_as_concept,
                debug=DEBUG, verbose=VERBOSE, n_jobs=N_JOBS)

######################################################################################################
# SUPPORTED_METRICS = [
#             'icon', 
#             'coef',
#             'shap',
#             'r2_marginal', 
#             'r2_conditional',
#             'probe_lin', 
#             'probe_svm', 
#             # 'dcor', 
#             # 'mi', 
#             'con',
#             ]
######################################################################################################
