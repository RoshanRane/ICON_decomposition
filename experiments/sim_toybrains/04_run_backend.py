"""Step 4: compute the concept-importance metrics (ICON + baselines) of one or more trained checkpoints.

Reads `output/{dataset}__{model}/{trial}/deeprepvizlog/{epoch}/` (activations/gradients from step 3) and the
`test_all` split of `dataset/{dataset}/` (concepts table), runs DeepRepVizBackend.compute_metrics() and merges
the results into `metametadata.json` (key `act_metrics`, plus `ground_truth` from compute_ood_scores()); with
--save_icon_vecs it also writes `layer*/tensors_icon.h5`. Run from the experiment directory; script_04-run-backend.sh
runs it twice per checkpoint (default setting, then the n/q sweep with --exp_ablation_n --exp_ablation_c).
Needs the ToyBrains library (v1.1.0) at $TOYBRAINS_DIR (default <repo>/external/toybrains), see README.md.
"""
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

# Paths below are resolved relative to the current working directory, which has to be this experiment
# directory (output/ and dataset/ are cwd-relative anyway; the SLURM launchers cd here), not relative to
# the location of this file.
__file__ = os.path.curdir
# import the ToyBrains library (v1.1.0): location from $TOYBRAINS_DIR, default <repo>/external/toybrains
# (its top-level package is called `utils`, hence TOYBRAINS_DIR is put on sys.path)
TOYBRAINS_DIR = os.environ.get('TOYBRAINS_DIR') or abspath(join(dirname(__file__), '../../external/toybrains'))
if TOYBRAINS_DIR not in sys.path: sys.path.append(TOYBRAINS_DIR)
# from utils.genutils_all import break_dataset_name
from utils.DLutils import * # ToyBrainsDataloader and all DL models
from gt_var_concepts import build_covs_priority_order
from gt_var_score_methods import ARCHITECTURES, TRIALS

ICON_DIR = abspath(join(dirname(__file__), '../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
from icon_utils.deeprepviz.DeepRepVizBackend import DeepRepVizBackend

#######################################################################################################
DRV_LOG_DIR = "output/{}__{}/{}/deeprepvizlog/" # fixed query. Do not alter unless the output directory structure changes
EXPERIMENT_ABLATION_N = [25, 50, 100, 250, 500, 1000, 2500, 5000]
# Low-q points (5, 10, 15) in steps of 5; from 20 the sweep switches to steps of 10 up to the
# full pool (100). q can go as low as len(confounders)=2 (see the "q < len(cons)" guard in
# DeepRepVizBackend.compute_metrics()'s q-selection).
EXPERIMENT_ABLATION_C = [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100]
ID_col = 'subjectID'
label_col = 'lbl_y'
datasplit_col = 'datasplit'

def run_compute_metrics(
                dataset_name, 
                label_col=label_col, ID_col=ID_col, 
                datasplit_col=datasplit_col, use_datasplit='test_all',
                metrics=['icon'],
                cov_cols='^(lbl_.*|cov_.*)', # exclude the latents brain*, shape*, vent* and include just covariates and labels
                n_jobs=-1, debug=False, verbose=1,
                max_n_samples=500, max_n_covariates=20,
                save_icon_vecs=False,
                create_v1_table=False,
                ood_only=False):
    """
    Parameters
    ----------
    dataset_name : str
        The unique ID of the dataset. It is used to query the dataset directory.
    label_col : str, optional
        The column name of the label_col in the dataset. The default is 'lbl_y'.
    ID_col : str, optional
        The column name of the subject ID in the dataset. The default is 'subjectID'.
    datasplit_col : str, optional
        The column name of the datasplit in the dataset. The default is 'datasplit'.
    use_datasplit : str, optional
        The datasplit to use for computing metrics. Default is 'test_all' (NOT 'all'): ToyBrains assigns
        subjectIDs independently per split (each split numbers its own images starting from 0), so they are
        not globally unique across splits -- DeepRepVizBackend.compute_metrics()'s per-datasplit ID
        resorting logic requires each requested ID to match exactly one tensor row, which 'all' (combining
        every split) violates. 'test_all' is the single i.i.d. held-out test split.
    metrics : list, optional
        The list of metrics to compute. The default is ['icon','dcor', 'mi', 'con', 'r2'].
    debug : bool, optional
        If True, print debug messages. The default is False.
    create_v1_table : bool, optional
        If True, create a table compatible with the DeepRepViz v1 frontend. The default is False.

    Returns
    -------
    None.
    """
    ### Load the data
    # find the dataset and check that there is only one dataset that matches with the query
    data_dir = glob("dataset/*{}*/".format(dataset_name))
    start_time = datetime.now()
    print(f"{'-'*100}\n[RUN COMPUTE METRICS][INFO]{str(start_time).split('.')[0]} Script started for '{data_dir}'\n{'-'*100}") 
    assert len(data_dir)==1, f"the query '{dataset_name}' should match 1 and only 1 dataset but it matched the following: {data_dir}."
    data_dir = data_dir[0]
    if verbose>0: print(f"[RUN METRICS Raw Data][INFO] Started on Dataset : {data_dir}")

    # list all the available datasplits and load two of them datasplits - train and test_all
    datasplits = sorted([d for d in os.listdir(data_dir) if \
    isdir(f"{data_dir}/{d}") and (
        'test' in d or 'train' in d) and not (
            # ignore COOD test datasplits 
            ('test_with_' in d) or (d=='test_none'))
    ]) 
    assert (use_datasplit in datasplits) or (use_datasplit=='all'), f"Datasplit '{use_datasplit}' not found in dataset '{dataset_name}'. Available datasplits are: {datasplits}"
    
    df_data = []
    for datasplit in datasplits:
        # load the data and confounds table
        data_table = glob(f"{data_dir}/{datasplit}/toybrains*.csv")
        assert len(data_table)==1, f"Found {len(data_table)} data tables for datasplit '{datasplit}' in dataset '{dataset_name}'. Expected 1 data table."
        df_data_i = pd.read_csv(data_table[0])
        df_data_i[datasplit_col] = datasplit
        df_data.append(df_data_i)
    df_data = pd.concat(df_data).reset_index(drop=True)

    # sanity checks: check if the ID_col and label_col names are valid
    assert ID_col in df_data.columns, f"ID_col={ID_col} is not present in the dataset's csv file. \
Available colnames = {df_data.columns.tolist()}"
    assert label_col in df_data.columns, f"label_col={label_col} is not present in the dataset's csv file. \
Available colnames = {df_data.columns.tolist()}"
    
    # HACK drop columns in the covs_table that start with 'probas_'. 
    # Also drop the unobservable generative latents 'brain*','shape*' or 'vent*' 
    df_data = df_data.drop(columns=[c for c in df_data.columns if (
        c.startswith('probas_') or c.startswith('cov_dummy_') # HACK cov_dummy is a bug, remove 
    )])

    # best_ckpt_by only chooses among the checkpoints stored in one deeprepvizlog/ folder (and writes
    # deeprepvizlog/best_checkpoint.json). 02_train.py keeps a single checkpoint per trial (the last
    # epoch) and 03 extracts exactly that one, so there is nothing to select from: the 'best' checkpoint is
    # always that one, and its test loss is NOT used to pick a model. The metric name only has to exist
    # in metametadata.json.
    drv_backend = DeepRepVizBackend(        
                    covs_table=df_data,
                    ID_col=ID_col, label_col=label_col, datasplit_col=datasplit_col,
                    best_ckpt_by="loss_test_all", best_ckpt_metric_should_be="min",
                    n_jobs=n_jobs,
                    verbose=verbose)

    # Make a list of all models (different model architecture or different runs/versions of the same model architecture)
    out_dirs = sorted([o for o in glob(DRV_LOG_DIR.format(
        dataset_name, MODELS_FILTER, TRIALS_FILTER)) if 'debug' not in o and '__RawData'
    not in o])
    if debug: print(f"Found following out_dirs for dataset with query ID '{dataset_name}': \n{out_dirs}")
    # trained on the current dataset
    if len(out_dirs)==0:
        print(f"[WARN] No output dirs found for dataset with query ID '{dataset_name}'. \
Exiting... something fishy???")
        return

    ### Load all the trained model out_dirs
    incomplete_logs = []
    for out_dir in out_dirs:
        try:
            drv_backend.load_log(out_dir)
        except Exception as e:
            print(f"[RUN COMPUTE METRICS][ERROR] drv_backend.load_log({out_dir}) failed with error:")
            print(traceback.format_exc())
            incomplete_logs.append(out_dir)
            continue
    # drop the logs that could not be loaded
    out_dirs = [o for o in out_dirs if o not in incomplete_logs]

    # the logs are loaded in drv_backend.deeprepvizlogs and can be printed
    if verbose>0: print(f"[RUN COMPUTE METRICS][INFO] Loaded {len(out_dirs)} DeepRepViz Log folders for dataset") 
    if verbose>1: drv_backend._pprint_deeprepvizlogs()

    # ### Compute metrics
    # compute OOD scores (ground_truth Shapley relevance) for all the loaded logs -- this only reads
    # already-logged per-split BAC/D2 training metrics, so it's cheap and doesn't need activations/step 3.
    drv_backend.compute_ood_scores()

    if ood_only:
        # only (re-)computing ground_truth (e.g. after a fix to compute_ood_scores()) -- skip the
        # expensive activation-based act_metrics computation below entirely.
        if debug:
            print("[RUN COMPUTE METRICS][DEBUG] In debug mode, not updating the metametadata.json file.")
        else:
            drv_backend.update_metametadata()
        print(f"{'-'*100}\n[RUN COMPUTE METRICS][INFO] Script finished for '{data_dir}' after {str(datetime.now()-start_time).split('.')[0]} sec (ood_only)\n{'-'*100}")
        return

    if debug:
        print("[RUN COMPUTE METRICS][DEBUG] In debug mode, running compute_metrics() only on the test_all split.")
        use_datasplit = 'test_all'

    # scenario_id recovers the same stem gt_var_concepts.py::SCENARIO_IDS uses (dataset_name is
    # "toybrains_n5000_{scenario_id}").
    scenario_id = dataset_name.replace('toybrains_n5000_', '')

    # build_covs_priority_order() is called ONCE PER CHECKPOINT (out_dir), each time with its own
    # deterministic seed derived from (arch, trial) -- not once per scenario with the same concept
    # subset reused for all 15 checkpoints of that scenario. This way the q-concept subset differs
    # between the model replicates, while staying fully reproducible: the same (scenario, arch, trial)
    # always maps to the same seed regardless of how the out_dirs are batched (single-checkpoint SLURM
    # array task vs. one big local run covering every arch/trial at once).
    #
    # compute_metrics() itself already loops over checkpoints internally (see
    # DeepRepVizBackend.py's `for log_key, ckpt_idx in log_keys_and_ckpt_idxs`), but only accepts
    # ONE shared covs_priority_order per call -- so to give each checkpoint its own priority
    # order we call it once per out_dir instead of once for the whole out_dirs list.
    all_results = []
    for out_dir in out_dirs:
        # out_dir looks like "output/{dataset_name}__{arch}/{trial}/deeprepvizlog/" -- parse arch
        # and trial back out the same way the __main__ block below derives dataset_name from it.
        _parts = out_dir.rstrip('/').split('/')
        _arch = _parts[-3].split('__', 1)[1]
        _trial = _parts[-2]
        _seed = 42 + 100 * ARCHITECTURES.index(_arch) + 10 * TRIALS.index(_trial)
        covs_priority_order = build_covs_priority_order(scenario_id, seed=_seed)

        # Compute it and store it in the metametadata.json file of this out_dir
        try:
            result = drv_backend.compute_metrics(
                                                log_keys=[out_dir],
                                                metrics=metrics,
                                                metrics_kwargs={'icon': dict(save_icon_vecs=save_icon_vecs),
                                                                'lin_probe': dict(H_zero_mean=False,
                                                                                  H_scale=None,
                                                                                  hyperparam_gridsearch=False),
                                                                'svm_probe': dict(H_zero_mean=True,
                                                                                  H_scale='std',
                                                                                  hyperparam_gridsearch=False),
                                                                'tcav': dict(H_zero_mean=True,
                                                                             H_scale='max',
                                                                             hyperparam_gridsearch=False),
                                                                'tcav_svm': dict(H_zero_mean=True,
                                                                                 H_scale='max',
                                                                                 hyperparam_gridsearch=False),
                                                                'tcav_pattern': dict(H_zero_mean=True,
                                                                                     H_scale='max',
                                                                                     hyperparam_gridsearch=False)},
                                                # NOTE: 'brcav' is not requested in this experiment: it returned an
                                                # exactly all-zero relevance vector for every checkpoint/layer/(n,q)
                                                # setting (270/270 rows at the default setting), so it carried no
                                                # information while costing a full gradient-based CAV fit per
                                                # checkpoint. compute_brcav() itself is left untouched in
                                                # icon_utils/deeprepviz/metrics.py. brcav-* keys stored in older
                                                # metametadata.json files are skipped at read time by
                                                # gt_var_score_methods.py / 06_export_grand_table.py rather than deleted.
                                                datasplit=use_datasplit,
                                                ckpt_filter='best', # Ask the backend to compute metrics only for the 'best' checkpoint
                                                cov_cols_reg_fil=cov_cols,
                                                _toybrains_simulation_kwargs=dict(max_n_samples=max_n_samples,
                                                                                  max_n_covariates=max_n_covariates,
                                                                                  covs_priority_order=covs_priority_order),
                                                )
        except Exception as e:
            print(f"[RUN COMPUTE METRICS][ERROR] For {out_dir} (seed={_seed}) unable to compute metrics={metrics} for datasplit={datasplit}")
            raise e
        all_results.append(result)

    # write the newly computed metrics to the metametadata.json file of the resp. output dir
    if debug: 
        print("[RUN COMPUTE METRICS][DEBUG] In debug mode, not updating the metametadata.json file.")
    else:
        drv_backend.update_metametadata()

    # you can also ask the backend to create a table compatible with the DeepRepViz v1 frontend for each log individually
    drv_backend.debug = False
    for i, out_dir in enumerate(out_dirs):
        if create_v1_table:
            df = drv_backend.convert_log_to_v1_table(log_key=out_dir, overwrite=False, 
                                                    unique_name=out_dir.split('/')[-4])
        # the computed metrics is also additionally returned as a dictionary
        # display(result)
        # results.append(result)
    # run_compute_metrics(dataset_names[0])
    print(f"{'-'*100}\n[RUN COMPUTE METRICS][INFO] Script finished for '{data_dir}' after {str(datetime.now()-start_time).split('.')[0]} sec\n{'-'*100}")


######################################################################################################
######################################################################################################

if __name__ == "__main__":
    # check if debug mode is requested using argparser
    parser = arg.ArgumentParser(description="Run DeepRepViz backend on all datasets with logs")    
    parser.add_argument("--verbose", '-v', type=int, default=1, help="Set verbosity level")
    parser.add_argument("--debug", '-d', action='store_true', help="Run in debug mode")
    parser.add_argument("--dataset_filter", '-df', type=str, default="toybrains_*", help="Filter for dataset names")
    parser.add_argument("--models_filter", '-mf', type=str, default="*", help="Filter for model names")
    parser.add_argument("--trials_filter", '-tf', type=str, default="trial_*", help="Filter for trial names")
    parser.add_argument("--save_icon_vecs", '-s', action='store_true', help="Save the icon vectors")
    parser.add_argument("--ood_only", action='store_true', help="Only (re-)compute ground_truth (compute_ood_scores()) and skip the expensive activation-based act_metrics computation -- e.g. after fixing a bug in compute_ood_scores() without needing to redo steps 1-3")
    parser.add_argument("--n_jobs", '-j', type=int, default=-1, help="Number of parallel jobs to run")
    # accept a list of metrics as strings
    parser.add_argument("--metrics", '-m', type=str, nargs='+', default=[], help="List of metrics to compute")
    # switch to run EXPERIMENT_ABLATION_N and EXPERIMENT_ABLATION_C
    parser.add_argument("--exp_ablation_n", '-en', action='store_true', help="Run the experiment ablation over sample sizes")
    parser.add_argument("--exp_ablation_c", '-ec', action='store_true', help="Run the experiment ablation over covariates size")

    args = parser.parse_args()
    DEBUG = args.debug # Default is False
    VERBOSE = args.verbose # Default is False
    N_JOBS = args.n_jobs # Default is 10
    DATASET_FILTER = args.dataset_filter
    MODELS_FILTER = args.models_filter
    TRIALS_FILTER = args.trials_filter
    METRICS = [m.lower() for m in args.metrics] 
    # for m in METRICS:
    #     assert m in SUPPORTED_METRICS, f"Metric '{m}' is not supported. Supported metrics are: {SUPPORTED_METRICS}"
    max_n_samples = EXPERIMENT_ABLATION_N if args.exp_ablation_n else 500
    max_n_covariates = EXPERIMENT_ABLATION_C if args.exp_ablation_c else 30  # = DEFAULT_Q of 05_show_results.ipynb

    # get the list of pretrained model output folders and group them by their dataset_name
    # DeepRepVizBackend object can be reused on all models trained on the same dataset, therefore
    # we group the output folders by their dataset_name
    dataset_names = set()
    for out_dir in glob(DRV_LOG_DIR.format(DATASET_FILTER, MODELS_FILTER, TRIALS_FILTER)):
        if '__RawData' not in out_dir: # ignore the RawData folders
            dataset_name = out_dir.rstrip('/').split('/')[-3].split('__')[0]
            dataset_names.add(dataset_name)
    dataset_names = sorted(list(dataset_names))

    print(f"Found {len(dataset_names)} datasets with DeepRepViz logs with \
dataset filter='{DATASET_FILTER}'  model filter='{MODELS_FILTER}' trials filter='{TRIALS_FILTER}':")
    # randomly select atmost 2 datasets for debugging
    if DEBUG: 
        VERBOSE = 2
        if len(dataset_names)>2:
            dataset_names = np.random.choice(dataset_names, 2, replace=False).tolist()
            print(f"runnning in DEBUG mode .. \nRandomly selecting only {len(dataset_names)} datasets:")
        if args.n_jobs==5: N_JOBS = 1 # if not explicitly specified in args, then run sequentially in debug mode
        args.save_icon_vecs = False
    pprint(dataset_names)

    # # Parallelize the processing of datasets
    # joblib.Parallel(n_jobs=2)( # CODERHINT: at most run 5 datasets in parallel as each process is memory heavy
    #     joblib.delayed()(
    # run sequentially for now
    for dataset_name in tqdm(dataset_names):
        run_compute_metrics(
            dataset_name,
            metrics=METRICS,
            save_icon_vecs=args.save_icon_vecs,
            max_n_samples=max_n_samples, max_n_covariates=max_n_covariates,
            debug=DEBUG, verbose=VERBOSE, n_jobs=N_JOBS,
            ood_only=args.ood_only)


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
