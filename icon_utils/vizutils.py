import os, sys
from glob import glob

import warnings
import io
from contextlib import redirect_stdout

import json
from os.path import isfile, join, abspath, dirname, basename
from copy import copy, deepcopy
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import seaborn as sns
import h5py
import re

# import ICON's utils
ICON_DIR = abspath(join(dirname(__file__), '../../'))
from icon_utils.DLpipe_utils import parse_output_dir

LBL_Y_MATH_NOTATION = r'$\mathbf{{y}}$'

##########################################################################################################################

def _parse_metadatafile(metadata_file):
    """Parse a DeepRepViz metadata file path into dataset, trial, and model fields."""
    metadata_path = Path(metadata_file).resolve()
    output_dir = metadata_path.parent.parent.parent
    parsed = {
        'metadata_file': str(metadata_path),
        'metadata_name': metadata_path.name,
        'metadata_dir_name': metadata_path.parent.name,
        'trial_name': metadata_path.parent.parent.name,
        'output_dir': str(output_dir),
        'output_dir_name': output_dir.name,
    }

    if 'toybrains' in str(metadata_path):
        parsed['experiment'] = 'toybrains'
        TOYBRAINS_DIR = os.environ.get('TOYBRAINS_DIR') or abspath(join(dirname(__file__), '../external/toybrains'))
        if TOYBRAINS_DIR not in sys.path:
            sys.path.insert(0, TOYBRAINS_DIR)
        from utils.genutils_all import break_dataset_name, _make_dataset_basename

        # NOTE: on-disk layout is output/{dataset}__{model}/{trial}/deeprepvizlog/{ckpt_name}/metametadata.json
        # -- that is one directory level deeper than the generic `output_dir` (=.../{trial}) computed above,
        # so the {dataset}__{model} directory itself needs one more parent hop here.
        output_dir = output_dir.parent
        parsed['output_dir'] = str(output_dir)
        parsed['output_dir_name'] = output_dir.name

        dataset_name, model_name = output_dir.name.split('__', 1)
        ncons, ldir, cons, cX, cY, Xy, err = break_dataset_name(dataset_name)
        parsed.update({
            'dataset_path': str(output_dir.parent),
            'dataset_name': dataset_name,
            # on-disk layout is .../{trial}/deeprepvizlog/{ckpt_name}/metametadata.json -- one level deeper
            # than the generic (non-toybrains) case above, so trial_name needs the same extra .parent hop
            # already applied to output_dir a few lines up (metadata_path.parent.parent.name lands on
            # 'deeprepvizlog' instead of the actual trial_N directory).
            'trial_name': metadata_path.parent.parent.parent.name,
            'label_name': 'lbl_y',
            'label_name_display': LBL_Y_MATH_NOTATION,
            'model_name': model_name,
            'model_name_suffix': '',
            'ncons': ncons,
            'ldir': ldir,
            'cons': cons,
            'cX': cX,
            'cY': cY,
            'Xy': Xy,
            'err': int(str(err).replace('err', '')) if isinstance(err, str) else err,
        })
    else:
        parsed['experiment'] = 'neuroimaging | melanoma'
        with io.StringIO() as buf, redirect_stdout(buf):
            dataset_path, output_dir_name, dataset_name, trial_name, label_name, model_name, model_name_suffix = parse_output_dir(str(output_dir))
        parsed.update({
            'dataset_path': dataset_path,
            'output_dir_name': output_dir_name,
            'dataset_name': dataset_name,
            'trial_name': trial_name,
            'label_name': label_name,
            'label_name_display': label_name,
            'model_name': model_name,
            'model_name_suffix': model_name_suffix,
        })

    return parsed

def load_deeprepvizlogs_relevance(metametadata_json):
    """Load the DeepRepViz metric log and extract the contribution ratios of all 
    available metrics."""
    try:
        results = []
        row_dict = {}

        parsed = _parse_metadatafile(metametadata_json)
        trial = parsed['trial_name']
        dataset_name = parsed['dataset_name']
        model_name = parsed['model_name']
        # from model name get the H_L-1 dimensionality and H_L-2 dimensionality
        model_name, h_penult_dim = model_name.split('_')
        h_antepenult_dim, h_penult_dim = [int(h) for h in h_penult_dim.split('-')]
        n_covs = parsed['ncons']
        ldir = parsed['ldir']
        cons = parsed['cons']
        cX = parsed['cX']
        cys = parsed['cY']
        Xy = parsed['Xy']
        err = parsed['err']
        for k in ['n_covs', 'ldir', 'cons', 'cX', 'Xy', 'err']:
            row_dict[("Dataset", k)] = locals()[k]
        # map cys dynamically to c1y, c2y, ...
        cys = {f'c{i+1}y': c for i, c in enumerate(cys)}
        for cy, val in cys.items():
            row_dict[("Dataset", cy)] = val
        row_dict[("Model", "model_name")] = model_name
        row_dict[("Model", "h_penult_dim")] = h_penult_dim
        row_dict[("Model", "h_antepenult_dim")] = h_antepenult_dim
        # row_dict[("Model", "ckpt_name")] = ckpt_name
        row_dict[("Model", "trial")] = trial

        metametadata = json.load(open(metametadata_json))
        # first load the train and test accuracy of the model
        model_acc = metametadata['metrics']
        for datasplit, score in model_acc.items():
            row_dict[("Model_accuracy", datasplit)] = score

        # rename ldir variable as ldir & the cons variables as con_1, con_2, ... con_n 
        var_renames = {ldir: 'y',  
                    'lbl_y': 'y'} # metrics do not have access to ldir variable and the ldir effect is captured with the lbl_y variable
        for con in cons:
            var_renames[con] = f'con_{cons.index(con)+1}'

        # get the ground truth ratios
        if 'ground_truth' not in metametadata:
            print(f"[WARN]{parsed['output_dir']} missing 'ground_truth'. Skipping...")
        else:
            for var, score_value in metametadata['ground_truth']['relative_relevance'].items():
                row_dict[(f'Ground truth', var_renames[var])] = score_value
        
        if 'act_metrics' not in metametadata:
            print(f"[WARN]{parsed['output_dir']} missing 'act_metrics'. Skipping...")
        else:
            for act_name, metrics_dict in metametadata['act_metrics'].items():
                row_dict_act_i = copy(row_dict)
                for metric, scores_dict in metrics_dict.items():
                    if metric.startswith('_'): # ignore meta info columns such as '_runtime'
                        continue
                    if 'relevance' in scores_dict:
                        scores_dict = scores_dict['relevance']
                    for score_name, score_value in scores_dict.items():
                        # rename only the 2 confounders and the direct/label latent but pass real covariate names (e.g. cov_15_cont) through unchanged
                        if score_name not in var_renames:
                            var_renames[score_name] = score_name

                        row_dict_act_i[(metric, var_renames[score_name])] = score_value

                # gt_var (layer-wise variance-based ground truth): present only for the newer
                # toybrains gt_var pipeline runs, so this is additive/guarded and never fires for
                # neuroimaging/melanoma or any older run without the 'gt_var' top-level key.
                # act_name is like 'acts_layer3' -- gt_var's by_layer dict is keyed 'layer3' etc.
                if 'gt_var' in metametadata:
                    layer_key = act_name.replace('acts_', '')
                    layer_gt_var = metametadata['gt_var'].get('by_layer', {}).get(layer_key)
                    if layer_gt_var is not None:
                        for score_name, score_value in layer_gt_var.items():
                            # same var_renames convention as gt-acc's relative_relevance above
                            # (ldir/vent_thick and lbl_y both -> 'y', confounders -> con_1/con_2)
                            # so GT_var columns line up with the existing GT_con_1/GT_con_2/GT_y
                            # naming and with every method's Imp(y) comparison.
                            renamed = var_renames.get(score_name, score_name)
                            row_dict_act_i[("GT_var", renamed)] = score_value

                # make results from each act_name a separate row
                row_dict_act_i[("Model", "act_name")] = act_name
                results.append(row_dict_act_i)

        return pd.DataFrame(results)

    except Exception as e:
        print(f"[ERROR] Could not load '{metametadata_json}'. Skipping...")
        # print the error trace
        import traceback
        traceback.print_exc()
        return None
    

##############################################################################################################



def show_metrics_from_json(
                    f,
                    show_metrics=None, show_metric_key='relevance',
                    dataset_name_filter='toybrains*' ,
                    trial_filter='trial_0', model_name_filter='*',
                    show_layers_filter='.*layer.*',
                    show_metric_settings='.*n1000-q25.*', 
                    show_n_top_covs=20, label_name='lbl_y',
                    plot=True,
                    verbose=1):
    """
    Analyze and plot metrics from metametadata.json files.

    Parameters:
    - show_metrics: List of metrics to display. If None then shows all metrics.
    - show_metric_key: Key to extract from the metrics (e.g., 'relative_relevance').
    - show_metric_settings: Regex pattern to filter metric settings.
    - show_n_top_covs: Number of top covariates to display.
    """
    # Sanity checks
    # assert show_metrics in ['icon', 'coef', 'shap', 'r2_marginal', 'r2_conditional',
    #             'probe_lin_acc', 'probe_svm_acc', 
    #             'probe_lin_cav', 'probe_svm_cav', 
    #             'pattern_cav', 
    #             'con_score', 'con_'
    #             'dcor', 
    #             'mi',
    #             ]
    assert (show_metric_key in ['_runtime']) or ('relevance' in show_metric_key)
            
    if verbose>0: print(f"{'-'*200}\nScanning {f} ...\n{'-'*200}")
    
    parsed = _parse_metadatafile(f)
    _experiment = parsed['experiment']
    dataset_name = parsed['dataset_name']
    trial_name = parsed['trial_name']
    label_name = parsed['label_name']
    model_name = parsed['model_name']
    model_name_suffix = parsed['model_name_suffix']
    if _experiment == 'toybrains':
        ncons = parsed['ncons']
        ldir = parsed['ldir']
        cons = parsed['cons']
        cX = parsed['cX']
        cy = parsed['cY']
        Xy = parsed['Xy']
        err = parsed['err']

    ### (1) Load the metametadata
    metametadata = json.load(open(f, 'r'))
    metadata_keys = list(metametadata.keys())
    if verbose>1: print("keys in metametadata:", metadata_keys)
    act_metrics_keys = list(metametadata['act_metrics'].keys())
    if verbose>1: print("keys in metametadata['act_metrics']:", act_metrics_keys)
    metrics_list_all = []
    for act in act_metrics_keys:
        metrics_list = [m for m in metametadata['act_metrics'][act].keys() if not m.startswith('_')]
        if verbose>1: print(f"keys in metametadata['act_metrics'][{act}]: {metrics_list}")
        if len(metrics_list) == 0: 
            print("[!!] No metrics found.")
        metrics_list_all.extend(metrics_list)
    metrics_list = sorted(list(set(metrics_list_all)))
    
    if _experiment == 'toybrains':
        metric_names, metric_settings = zip(*[k.split('-', 1) for k in metrics_list])
        metric_settings_unique = sorted(list(set(metric_settings)))
        if verbose>1: print("unique metric names:", sorted(list(set(metric_names))))
        if verbose>1: print("unique metric settings:", metric_settings_unique)
        if verbose>1: print("ground truth:", metametadata['ground_truth'])
        print("ground truth:", [f"{k} = {v:.0%}" for k, v in metametadata['ground_truth']['relative_relevance'].items()])

    ### (2) Select the metrics
    # if show_metrics is None then show all available metrics
    if show_metrics is None: show_metrics = sorted(metrics_list)
    # Collect the metric scores in a dataframe
    df_scores = []
    for act in act_metrics_keys:
        # Filter the act names based on the show_layers_filter
        if not re.match(show_layers_filter, act):
            continue
        for m in metametadata['act_metrics'][act].keys():
            for m_sel in show_metrics:
                if m_sel in m:
                    m_setting = m.replace(m_sel, '').strip('-')
                    if not re.match(show_metric_settings, m_setting):
                        continue
                    concept_scores = metametadata['act_metrics'][act][m]
                    show_metric_key_i = copy(show_metric_key)
                    # if show_metric_key == 'default': show_metric_key_i = _relevance_defaults(m_sel, available_keys=list(concept_scores.keys())) then decide the key dynamically based on the metric
                    if not show_metric_key_i.startswith('_'): # else {'runtime':concept_scores[show_metric_key_i]}
                        concept_scores_dict = concept_scores[show_metric_key_i] 
                        df_scores.append({'Layer': act.replace('acts_', ''), # remove 'acts_' prefix from layer name
                                        'Metric': m_sel,
                                        'm_setting': m_setting,
                                        **concept_scores_dict})  # Collect either raw scores, contribution ratios, or runtime
    df_scores = pd.DataFrame(df_scores)
    # (3) Sort the columns by metric, then by m_setting, then by Layer number (if available)
    df_scores = df_scores.set_index(['Metric', 'm_setting', 'Layer']).sort_index(ascending=False).T

    ### (3) Sort concepts order
    if plot:
        if _experiment == 'toybrains':
            covs_other = sorted([c for c in df_scores.index if c.startswith('cov_') and c not in cons])
            # Sort the covariates by their total contribution across all layers
            covs_other_sorted = df_scores.loc[covs_other].sum(axis=1).sort_values(ascending=False).index
            # Sort the C variables first with lbl_y, then the confounds, and the top 20 other covariates
            df_scores = df_scores.loc[[label_name, *cons, *covs_other_sorted], :].iloc[:show_n_top_covs, :]

        else:  
            # neuroimaging: Sort the concepts with the label first and then descending order of covariates
            label_col = [c for c in df_scores.index if label_name in c.lower()]
            assert len(label_col) == 1, f"Expected exactly one label column containing '{label_name}', but found {len(label_col)} \
    columns matching it from {df_scores.index.tolist()}."
            label_col = label_col[0]
            other_cols = []
            if 'independent' in df_scores.index: other_cols += ['independent'] 
            if 'unexplained' in df_scores.index: other_cols += ['unexplained'] 
            covs = [c for c in df_scores.index.sort_values(ascending=False) if c not in [label_col]+other_cols]
            # Sort the covariates by their average relevance across all layers
            covs_sorted = df_scores.loc[covs].mean(axis=1).sort_values(ascending=False).index

            df_scores = df_scores.loc[[label_col, *covs_sorted, *other_cols], :].iloc[:show_n_top_covs, :]
            # in neuroimaging drop the 'm_setting' index level
            df_scores = df_scores.droplevel('m_setting', axis=1)

    
        ### (4) Plot with seaborn
        sns.set_theme("poster", style='darkgrid')
        # make the df long form
        # display(df_scores)
        df_scores_plot = df_scores.melt(value_name='Relevance', ignore_index=False) 
        df_scores_plot = df_scores_plot.reset_index(names=['Concept']) 
        sns.catplot(kind="bar", data=df_scores_plot,
                    x="Relevance", y="Concept",  
                    hue="Layer", palette="Reds_r",
                    col="Metric", col_order=show_metrics,
                    sharey=True, sharex=False, height=15, aspect=1, 
                    # set the bar width high
                    width=1
                    )
        plt.show()

    return df_scores.style.format("{:.2%}", na_rep='').bar(align='zero')


##############################################################################################################
################################    PLOT RELEVANCE AND ENTANGLEMENT    ########################################
##############################################################################################################

# def _relevance_defaults(m, available_keys=[]):
#     if ('icon' in m) and ('relative_relevance' in available_keys):
#         return 'relative_relevance'  # relevance_cond_y
#     elif ('r2' in m) and ('relative_relevance' in available_keys):
#         return 'relative_relevance'
#     elif ('probe' in m) and ('_acc' in m) and ('relevance' in available_keys):
#         return 'relevance'
#     elif ('probe' in m) and ('_tcav' in m or '_br' in m) and ('relative_relevance' in available_keys):
#         return 'relevance'
#     else:
#         print(f"[WARN] No default key found for metric '{m}'. Available keys: {available_keys}. \
# Using 'relative_relevance' or the first available key as default.")
#         return 'relative_relevance' if 'relative_relevance' in available_keys else available_keys[0] if available_keys else 'default'

def _relativize_relevance(rel_scores):
    """Relativize the relevance scores to sum to 1."""
    # drop scores that are nan or null or None and drop scores with 'unexplained' key
    rel_scores = {k: v for k, v in rel_scores.items() if v is not None and not (isinstance(v, float) and np.isnan(v)) and k != 'unexplained'}
    total_relevance = sum(rel_scores.values())
    # Degenerate (non-positive) sum: no positive mass to distribute, so the renormalization
    # is undefined. Score as uniform 1/N rather than all-zero, matching the convention (and
    # rationale -- an all-zero/dropped row biases the reported result, see comment there) in
    # gt_var_score_methods.py:score_one_metric_setting(). Also covers total_relevance < 0,
    # which previously had no guard at all and would have silently flipped every concept's sign.
    if total_relevance <= 0 or not np.isfinite(total_relevance):
        return {k: 1.0 / len(rel_scores) for k in rel_scores.keys()} if rel_scores else {}
    return {k: v / total_relevance for k, v in rel_scores.items()}


def plot_relevance_entanglement_plots(
                        metametadata_file, verbose=1,
                        metric='icon-n1000-q20',
                        relativize_relevance=False,
                        show_entanglement_plots_at=[-2],
                        save_fig='', label_name='lbl_y',
                        title_suffix='',
                        exp_var_thresh=None,
                        remove_all_decorators=False,
                        selected_layer_raws=None,
                        legend_kwargs=None,
                        legend_cat_kwargs=None,
                        legacy_entanglement=False,
                        metric_notation_override=None,
                        entanglement_variable_order=None,
                        ax=None):
    """ Plots the ICON relative relevance scores across all layers of the model 
    Parameters:
    -----------
    metametadata_file : str
        File path to the JSON file metametadata.json containing Relevance scores and metadata.
    verbose : int, optional
        Verbosity level (default is 1). Controls the amount of information printed.
    Returns:
    --------
    abs_errors : dict
        Dictionary containing absolute errors between ground truth ratios and Relevance ratios.
    icon_ratios : dict
        Dictionary containing Relevance ratios for each layer.
    grd_truth_ratios : dict
        Dictionary containing ground truth ratios for each layer.
    Notes:
    ------
    - The function reads Relevance scores from the provided JSON file and optionally from a corresponding Raw Data file.
    - It computes and prints various metrics and ratios, and plots the Relevance variance decomposition if `plot_var_decomp` is True.
    - The function also computes and returns the absolute errors between ground truth ratios and Relevance ratios.
    """
    
    parsed = _parse_metadatafile(metametadata_file)
    _experiment = parsed['experiment']
    dataset_name = parsed['dataset_name']
    trial = parsed['trial_name']
    ckpt_dir = parsed['metadata_dir_name']
    model_name = parsed['model_name']
    metric_name = metric.split('-n')[0].upper() if _experiment == 'toybrains' else metric
    if _experiment == 'toybrains':
        ncons = parsed['ncons']
        ldir = parsed['ldir']
        cons = parsed['cons']
        cX = parsed['cX']
        cY = parsed['cY']
        Xy = parsed['Xy']
        err = parsed['err']

    # print(ncons, ldir, cons, cX, cY, Xy, err)
    if verbose>0: 
        print(f"{'-'*100}\nfile:\n{metametadata_file}\n{'-'*100}")
        print(f"Dataset : {dataset_name}")
        print(f"Model   : {model_name}")
        print(f"Trial   : {trial} | Checkpoint: {ckpt_dir}")
        print(f"Metric  : {metric_name} | Relativize Relevance?: {relativize_relevance}")
        if _experiment == 'toybrains': 
            print(f"           cons={cons} | cX={cX} | cY={cY} | Xy={Xy} | err={err} |")

    # collect the Relevance scores in a dictionary
    rel_scores = {}

    #### Load Images X (H_0 layer) relevances if available
    metametadata_file_rawdata = metametadata_file.replace(
        model_name, 'RawData').replace(
            trial, 'trial_dummy').replace(
                ckpt_dir, 'ckpt_dummy')
    if isfile(metametadata_file_rawdata):
        # print(f"Found Relevance computed on Raw Data at: {metametadata_file_rawdata}")
        with open(metametadata_file_rawdata, "r") as file:
            rawdata = json.load(file)
            for act_name, metrics in rawdata['act_metrics'].items():
                if selected_layer_raws is not None and act_name.replace('acts_', '') not in selected_layer_raws:
                    continue
                rel = metrics[metric]['relevance']
                # normalize the relevance scores to sum to 1, if relativize_relevance=True
                if relativize_relevance: rel = _relativize_relevance(rel)
                rel_scores.update({act_name: rel})

        # also add a dummy empty layer to symbolize intermediary layers from Raw Data X to H_l
        rel_scores.update({'...': np.nan})

    # Open and read a JSON file
    with open(metametadata_file, "r") as file:
        metametadata = json.load(file)
        if verbose>2: print(f"(Found keys in metametadata: {list(metametadata.keys())})")
    
    # get the BAC accuracy from metrics:
    if "metrics" in metametadata:
        if 'BAC_test_all' in metametadata['metrics']: # Toybrains
            acc = metametadata['metrics']['BAC_test_all']
            if verbose>0: print(f"Accuracy: {acc*100:.2f}%")
        elif 'BinaryAccuracy_holdout' in metametadata['metrics']: # Neuroimaging
            acc = metametadata['metrics']['BinaryAccuracy_holdout']
            if verbose>0: print(f"Accuracy: {acc*100:.2f}%")
        elif 'R2_holdout' in metametadata['metrics']: # Neuroimaging
            acc = metametadata['metrics']['R2_holdout']
            if verbose>0: print(f"R²: {acc:.2f}")
        elif 'MeanAbsoluteError_holdout' in metametadata['metrics']: # Neuroimaging
            acc = metametadata['metrics']['MeanAbsoluteError_holdout']
            if verbose>0: print(f"Mean Absolute Error: {acc:.2f}")
        elif 'MeanAbsoluteError_val' in metametadata['metrics']: # Neuroimaging
            acc = metametadata['metrics']['MeanAbsoluteError_val']
        else:
            acc = None
            if verbose>0: print(f"No accuracy found in metametadata['metrics']. Available keys: {list(metametadata['metrics'].keys())}")

    # Sanity check: ensure that relevance is available for the requested metrics
    if "act_metrics" in metametadata:
        act_metrics = metametadata['act_metrics']
        def _act_sort_key(item):
            m = re.search(r'layer(\d+)', item[0])
            return (0, int(m.group(1))) if m else (1, item[0])
        for act_name, metrics in sorted(act_metrics.items(), key=_act_sort_key): # sort the act_metrics by the layer name
            if selected_layer_raws is not None and act_name.replace('acts_', '') not in selected_layer_raws:
                continue
            # sanity checks
            assert metric in metrics, f"[ERROR] Metric '{metric}' not found in act_metrics at layer '{act_name}'.\
 Available metrics are: {list(metrics.keys())}"
            assert 'relevance' in metrics[metric], f"[ERROR] relevance not found in act_metrics for Metric '{metric}' at layer '{act_name}'."
            # # TCAV HACK : in TCAV also extract the p-values and force all non-significant relevances to 0
            # if metric_name.lower().startswith('tcav'):
            #     p_values = metametadata['act_metrics'][act_name][metric_name.replace('mean', 'p_values')]['relevance']
            #     signif_level = 0.05
            #     tcav_relevance = {}
            #     for cov_name, relevance in metrics[metric]['relevance'].items():
            #         p_val_cov = p_values.get(cov_name, 1.0)
            #         if p_val_cov < signif_level:
            #             tcav_relevance[cov_name] = relevance
            #         else:
            #             print(f"[INFO] TCAV relevance for covariate '{cov_name}' in layer '{act_name}' is not significant (p={p_val_cov:.3f} >= {signif_level}). Setting relevance to 0.")
            #             tcav_relevance[cov_name] = 0.0
            #     rel_scores.update({act_name: tcav_relevance})
            
            rel = metrics[metric]['relevance']
            # normalize the relevance scores to sum to 1, if relativize_relevance=True 
            if relativize_relevance: rel = _relativize_relevance(rel)
            rel_scores.update({act_name: rel})

    # get the ground truth ratios from metametadata:
    grd_truth_ratios_title = ''
    if _experiment == 'toybrains':
        grd_truth_ratios_title = 'Ground-truth \nRelevance:\n'
        if 'ground_truth' in metametadata:
            grd_truth_ratios = metametadata['ground_truth']['relative_relevance']
            # rename ldir to y for comparison with ICON scores
            grd_truth_ratios[LBL_Y_MATH_NOTATION] = grd_truth_ratios.pop(ldir)
            grd_truth_ratios = _map_cov_names_math(grd_truth_ratios)
            # convert the grd_truth_ratios to str to add to the figure title
            for k,v in sorted(grd_truth_ratios.items()):
                k = rf'$\bar{{r}}_{{\text{{true}}}}({k.replace('$','')})$' # math notation of ground truth relevance
                grd_truth_ratios_title += f'{k}={v*100:2.0f}%\n'
    
    # map the layer names to math notation
    rel_scores = {layer: _map_cov_names_math(scores_dict, experiment=_experiment) for layer, scores_dict in rel_scores.items()}    # convert the ICON scores dict to a dataframe
    df_relevances = pd.DataFrame(rel_scores).T
    assert not df_relevances.empty, f"No ICON relevance scores found in {metametadata_file}. Available metadata: {list(rel_scores.keys())}."
    
    # map the concept names and label names to math latex notation for Toybrains
    cons = [] if _experiment != 'toybrains' else _map_cov_names_math(cons, experiment='toybrains') 
    if _experiment == 'toybrains':
        label_cols_math = [LBL_Y_MATH_NOTATION]
    elif label_name == '*':
        label_cols_math = [c for c in df_relevances.columns if c.lower().startswith('lbl-')]
    else:
        label_cols_math = [c for c in df_relevances.columns if label_name.lower() in c.lower()]
    # print(f"Label name '{label_name}' matches the columns '{label_cols_math}' in the results file with columns: {df_relevances.columns.tolist()}")

    colormap = {}
    # metric_notation_override lets one call site (e.g. the ICON-with-unexplained figure, whose
    # symbol needs to read plain "Imp" instead of the usual r_{...} LaTeX) override the legend
    # wording without changing it for every other caller of this shared function.
    metric_notation = (metric_notation_override if metric_notation_override is not None else
                        rf'$r_{{\text{{{metric_name.lower().replace("_mean","").replace("lin_","")}}}}}$')
    title = rf'{metric_name.replace("_mean","").upper()} Relevance {metric_notation}' #if 'cond_y' not in show_relevance_type else r'ICON Conditional Relevance $r_{{\text{icon} | \mathbf{{y}} }}$'
    if title_suffix != '': title += '\n' + title_suffix
    legend_title = (fr"Variables with {metric_notation}>{exp_var_thresh:.0%} (in decreasing order of total {metric_notation}):"
                    if exp_var_thresh is not None else
                    fr"Variables (in decreasing order of total {metric_notation}):")
    if len(df_relevances)>0:
        # rename the layers to math notation for the paper
        rename_layers = _map_layer_names_math(df_relevances.reset_index(names='act_name'))
        
        if save_fig: os.makedirs(dirname(save_fig), exist_ok=True) 
        # plot the ICON variance decomposition using the raw ICON decomposition relevances
        colormap = _plot_relevance(df_relevances,
                                    lbls=label_cols_math, cons=cons,
                                    rename_layers=rename_layers,
                                    text=grd_truth_ratios_title,
                                    title=title,
                                    legend_title=legend_title,
                                    save_fig=save_fig,
                                    exp_var_thresh=exp_var_thresh,
                                    experiment=_experiment,
                                    remove_all_decorators=remove_all_decorators,
                                    legend_kwargs=legend_kwargs,
                                    legend_cat_kwargs=legend_cat_kwargs,
                                    ax=ax)

        # drop the dummy layer if it exists
        if '...' in df_relevances.index : 
            df_relevances = df_relevances.drop(index=['...'])
        
        for layer in show_entanglement_plots_at:
            if isinstance(layer, int):
                layer_name = df_relevances.index[layer]
            else:
                assert layer in df_relevances.index, f"Layer {layer} not found in the {metric_name} scores.\
    Available layers are: {df_relevances.index}. You can also set plot_salience_vectors as a list of indexes to this list."
                layer_name = layer
            
            h5_file = metametadata_file.replace('metametadata.json', f"{layer_name.replace('acts_','')}/tensors_icon.h5")
            with h5py.File(h5_file, 'r') as f:
                # Use y_rotations_ (not total_effects_/y_weights_): the latter's weight vector
                # v_{k,i} is only defined on the ORIGINAL, undeflated concept block C' for i=0.
                # For i>=1, PLS's NIPALS deflation means v_{k,i} is fit on the deflated residual
                # block C'^(i), so c~_i = C'^(i) v_i, NOT C' v_i as the entanglement story assumes.
                # y_rotations_ is exactly the object PLS defines to undo that: fit() sets
                # y_projected = y_centered @ y_rotations_ using the ORIGINAL (undeflated,
                # centered) Y, for every component. Verified empirically (SFCN, ISIC checkpoints):
                # y_rotations_ and (normalised) total_effects_ agree exactly for component 0
                # (cos=1.0, as expected since no deflation has happened yet) but diverge by up to
                # ~10 degrees (cos as low as 0.984) for components i>=1 -- a real, if modest,
                # difference, not noise.
                C_loadings  = f['y_rotations'][()]
                C_names_raw = f.attrs['yc_names']
                # 'icon_relevance' (paper Eq. 7, per-component: beta_i^2 * ||gamma_li||^2 *
                # Var(c~_i) / Var(H_l)) is the SAME convention the layer-wise relevance bar chart
                # above is built from (its cross-component sum == 1 - metametadata's 'unexplained'
                # for this layer). Using it as the ceiling (rather than 'var_exp_xk', which
                # additionally includes the inner-relation residual epsilon_i and disagreed with
                # the bar chart by up to ~8x) is what makes this entanglement plot's percentages
                # match the bar chart's. Requires tensors_icon.h5 generated with
                # icon_utils/deeprepviz/metrics.py after it started persisting icon_relevance --
                # regenerate with --save_icon_vecs if this key is missing.
                assert 'icon_relevance' in f, (
                    f"[ERROR] {h5_file} has no 'icon_relevance' dataset -- it was generated "
                    "before metrics.py::compute_icon started persisting per-component ICON "
                    "relevance (paper Eq. 7). Regenerate tensors_icon.h5 for this model with the "
                    "current metrics.py (--save_icon_vecs) before plotting entanglement.")
                H_vars      = f['icon_relevance'][()]

            # Invariant: the concepts fitted into ICON for this layer (yc_names, saved by
            # metrics.py::compute_icon at fit time) must be the same set the relevance bar chart
            # above was built from -- catches a stale/mismatched tensors_icon.h5 (e.g. regenerated
            # with a different --save_icon_vecs run / concepts table than the metametadata.json
            # it's being paired with).
            layer_concepts = set(metametadata['act_metrics'][layer_name][metric]['relevance'].keys()) - {'unexplained'}
            h5_concepts = set(C_names_raw.flatten().tolist())
            assert h5_concepts == layer_concepts, (
                f"[ERROR] tensors_icon.h5 concept set for layer '{layer_name}' does not match the "
                f"metametadata.json relevance concept set it is being paired with (file: {h5_file}).\n"
                f"  Only in tensors_icon.h5: {sorted(h5_concepts - layer_concepts)}\n"
                f"  Only in metametadata.json: {sorted(layer_concepts - h5_concepts)}\n"
                "This tensors_icon.h5 was likely regenerated with a different concepts table/run "
                "than the metametadata.json currently being read.")

            # Invariant: sum_i Imp(c~_{l,i}) + sigma^2_l == 1, per layer, including components
            # this plot itself will go on to discard (>4 truncation / exp_var_thresh) -- checked
            # here against the FULL per-component icon_relevance array (before any of that
            # dropping happens inside _plot_entanglement), against the SAME layer/metric's
            # 'unexplained' the bar chart above already displayed.
            sigma2_l = metametadata['act_metrics'][layer_name][metric]['relevance']['unexplained']
            assert abs(float(H_vars.sum()) + sigma2_l - 1.0) < 1e-6, (
                f"[ERROR] For layer '{layer_name}': sum(icon_relevance)={H_vars.sum():.6f} + "
                f"sigma2_l={sigma2_l:.6f} = {H_vars.sum() + sigma2_l:.6f} != 1. tensors_icon.h5's "
                "icon_relevance and metametadata.json's 'unexplained' should always satisfy this "
                "by construction (icon.py::compute_icon_relevance) -- a mismatch means the two "
                "files were computed from different fits/runs.")

            # map C_names to math notation
            C_names = _map_cov_names_math(C_names_raw.flatten().tolist())
            C_loadings = pd.DataFrame(C_loadings, index=C_names, columns=np.arange(len(H_vars)).tolist())
            layer_name_title = layer_name.title() if layer_name not in rename_layers else rename_layers[layer_name]
            
            # print(f"Salience vector for layer {layer_name}:")
            # display(C_loadings)
            entanglement_save_fig = save_fig
            if legacy_entanglement and save_fig:
                base, ext = os.path.splitext(save_fig)
                entanglement_save_fig = f"{base}_legacy{ext}"

            (_plot_entanglement_legacy if legacy_entanglement else _plot_entanglement)(
                            C_loadings, H_vars,
                            colormap=colormap,
                            title_suffix=f'\nLatent Rep. {layer_name_title}',
                            legend_title=legend_title,
                            exp_var_thresh=exp_var_thresh,
                            save_fig=entanglement_save_fig,
                            remove_all_decorators=remove_all_decorators,
                            variable_order=entanglement_variable_order)

########################################   RELEVANCE PLOT   ####################################################

def _save_legend_for_paper(metametadata_file,
                          metric='icon',
                          label_name='lbl',
                          relativize_relevance=True,
                          exp_var_thresh=0.01,
                          save_fig='results/isic_results_qual-legend.jpg',
                          frameon=True,
                          figsize=(12, 1.2), dpi=150):
    """Create and save a standalone grouped legend matching plot_relevance_entanglement_plots().

    Layout: bold category names in the topmost row (no swatches), colored concept items
    in 2 rows below.  Suitable for use as a shared legend in a LaTeX multi-panel figure
    via \\includegraphics.
    """
    import math
    from collections import OrderedDict

    # known category names that _map_cat_rename returns; everything else → 'Concepts'
    _named_categories = {
        'Outcome', 'Demographics', 'Socioeconomic Status',
        'Mental Health', 'Physical Health', 'Cognitive Tests', 'MRI Scanner Settings',
        'Brain', 'SubcortVol', 'Thickness', 'Area', 'CortVol',
        'Global', 'Ventricle', 'Brainstem', 'CC', 'DTI',
    }

    # --- load and process data (mirrors plot_relevance_entanglement_plots) ---
    parsed = _parse_metadatafile(metametadata_file)
    _experiment = parsed['experiment']

    with open(metametadata_file, 'r') as fh:
        metametadata = json.load(fh)

    rel_scores = {}
    for act_name, metrics_dict in sorted(metametadata['act_metrics'].items()):
        if metric not in metrics_dict:
            continue
        rel = metrics_dict[metric]['relevance']
        if relativize_relevance:
            rel = _relativize_relevance(rel)
        rel_scores[act_name] = rel

    rel_scores = {layer: _map_cov_names_math(scores_dict, experiment=_experiment)
                  for layer, scores_dict in rel_scores.items()}
    df = pd.DataFrame(rel_scores).T
    if df.empty:
        print("[WARN] No data found — cannot create legend.")
        return

    label_cols = [c for c in df.columns if label_name.lower() in c.lower()]
    df = df[_sort_col_order(df.columns.tolist(), lbls=label_cols, cons=[])]

    # --- build colormap (exact same logic as _plot_relevance for neuroimaging/melanoma) ---
    colormap = {}
    lbl_y_color = 'forestgreen'
    set3_colormap = [c for c in sns.color_palette("Set3", len(df.columns) * 2)
                     if not _is_greenish(c)]

    cats = sorted({_get_cat_key(c) for c in df.columns if '-' in c and c != 'unexplained'})
    cat_cmaps_names = ["tab:blue", "tab:red", "tab:olive", "tab:cyan", "maroon", "tab:pink", "purple"]
    cat_colors = {}
    for i, cat in enumerate(cats):
        n_covs = len([c for c in df.columns if _get_cat_key(c) == cat])
        cat_full = _map_cat_rename(cat)
        if cat_full == 'Outcome':
            cmap_name = lbl_y_color
        elif cat in BRAIN_SUBCAT_COLORS:
            cmap_name = BRAIN_SUBCAT_COLORS[cat]
        elif cat_full == 'Brain':
            cmap_name = 'tab:orange'
        else:
            cmap_name = cat_cmaps_names[i % len(cat_cmaps_names)]
        cat_colors[cat] = sns.light_palette(cmap_name, n_covs + 2)

    for c in df.columns:
        if c == 'unexplained':
            colormap[c] = 'black'
        elif '-' in c:
            colormap[c] = cat_colors[_get_cat_key(c)].pop()
        else:
            colormap[c] = set3_colormap.pop(0)

    # --- filter to concepts that cross the threshold in at least one layer ---
    # Outcome/label columns are always shown regardless of threshold (e.g. 'lbl-UNK' has n=0
    # positive cases and therefore ~0 relevance everywhere, but it is still one of the nine
    # outcome classes and should appear in the legend, matching the composition figure which
    # lists all outcome classes unconditionally).
    cols_shown = [c for c in df.columns
                  if c in label_cols or exp_var_thresh is None or (df[c].dropna() >= exp_var_thresh).any()]

    # --- group concepts by category ---
    groups = OrderedDict()
    for c in cols_shown:
        if '-' in c:
            mapped = _map_cat_rename(_get_cat_key(c))
            cat_full = mapped if mapped in _named_categories else 'Concepts'
        elif c == 'unexplained':
            cat_full = 'Unexplained'
        else:
            cat_full = 'Concepts'
        groups.setdefault(cat_full, []).append(
            (Line2D([0], [0], color=colormap[c], lw=6), _remove_cat_prefixes([c])[0])
        )

    # --- render: one legend block per group, placed side by side with title above items ---
    plt.style.use('seaborn-v0_8-white')

    n_groups = len(groups)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.patch.set_visible(False)  # exclude axes background from tight-bbox so right-side whitespace is cropped

    # Estimate each group's proportional width from label char count + fixed swatch overhead.
    # This keeps groups tight regardless of how short/long their labels are.
    SWATCH_CHARS = 5  # rough char-width equivalent per swatch + spacing
    char_weights = [
        sum(len(l) for _, l in items) + len(items) * SWATCH_CHARS
        for items in groups.values()
    ]
    total_weight = sum(char_weights)
    x_lefts = [sum(char_weights[:i]) / total_weight for i in range(n_groups)]

    group_items_list = list(groups.items())
    for i, (group_name, items) in enumerate(group_items_list):
        handles = [h for h, _ in items]
        labels  = [l for _, l in items]
        leg = ax.legend(
            handles, labels,
            title=rf'$\mathbf{{{group_name}}}$',
            loc='upper left' if i == 0 else 'upper right',
            ncols=math.ceil(len(items) / 2),  # 2 rows of items per group
            frameon=frameon, #handlelength=2,
            # bbox_to_anchor=(0, 1.0) if i == 0 else (0, 1.0),
            # columnspacing=0.6, handletextpad=0.4,
        )
        if i < n_groups - 1:
            ax.add_artist(leg)  # keep all but last; last stays as ax._legend
            
    if save_fig:
        os.makedirs(os.path.dirname(os.path.abspath(save_fig)), exist_ok=True)
        plt.savefig(save_fig, format='jpg', bbox_inches='tight', dpi=dpi)
        print(f"Saved legend to {save_fig}")
    plt.show()


import colorsys

# Fixed colour per brain morphometry sub-category (used in _plot_relevance and _save_legend_for_paper)
BRAIN_SUBCAT_COLORS = {
    'Brain-SubcortVol':  'tab:orange',
    'Brain-Thickness':   'tab:brown',
    'Brain-Area':        'tab:pink',
    'Brain-CortVol':     'goldenrod',
    'Brain-Global':      'tab:cyan',
    'Brain-Ventricle':   'tab:purple',
    'Brain-Brainstem':   'tab:olive',
    'Brain-CC':          'tab:gray',
    'Brain-DTI':         'tab:red',
}

def _is_greenish(rgb, hue_min=0.20, hue_max=0.45, min_saturation=0.2):
    """Check if color falls in green hue range (hue ~0.33 = pure green)"""
    h, l, s = colorsys.rgb_to_hls(*rgb)
    return hue_min <= h <= hue_max and s > min_saturation

def is_redish(rgb, hue_max_low=0.05, hue_min_high=0.95, min_saturation=0.2):
    """Check if color falls in red hue range (hue ~0 or ~1 = pure red)"""
    h, l, s = colorsys.rgb_to_hls(*rgb)
    return (h <= hue_max_low or h >= hue_min_high) and s > min_saturation # red hues wrap around at 0/1

def _sort_col_order(columns, lbls=[], cons=[]):
    """Sort the columns to have the label first, then any known confounders, and then the rest and finally the 'independent' and 'unexplained'"""
    new_col_order = [*sorted(lbls), 
                    *sorted(cons), 
                    *sorted([ck for ck in columns if (ck not in [*lbls, *cons, 'independent','unexplained'])])]
    # put 'independent' in the second last place if it exists
    if 'independent' in columns: new_col_order += ['independent']
    # put 'unexplained' in the end if it exists
    if 'unexplained' in columns: new_col_order += ['unexplained']
    return new_col_order

def _plot_relevance(df, cons=[],
                    lbls=[LBL_Y_MATH_NOTATION], title='ICON Relevance',
                    rename_layers={},
                    text='',
                    legend_title=rf"Concept and Outcome variables ($\mathbf{{C}}'$):",
                    save_fig=None,
                    exp_var_thresh=None,
                    experiment='toybrains',
                    remove_all_decorators=False,
                    legend_kwargs=None,
                    legend_cat_kwargs=None,
                    ax=None):
    plt.style.use('seaborn-v0_8-white')
    # sns.set("paper", style='white')
    df = df.copy()
    # plot a bar plot to plot_var_decomp the proportion of variance explained by each ICON component
    # sort the columns to have the label first, then any known confounders, and then the rest and finally the 'independent' and 'unexplained'
    new_col_order = _sort_col_order(df.columns.tolist(), 
                                    lbls=lbls, cons=cons)
    df = df[new_col_order]
    # set one 'Reds' colormap for the covariates that are confounds, one color for the unexplained, and one colormap for all other covariates
    colormap = {}
    unexp_color = 'black'
    indep_color = 'lightgrey'
    lbl_y_color = 'forestgreen'
    red_colormap = sns.color_palette("Reds", len(cons)*2)
    pastel_colormap = sns.color_palette("pastel", len(df.columns)*2)
    set3_colormap = list(sns.color_palette("Set3", len(df.columns)*2))
    grey_colormap = list(sns.color_palette("Greys", len(df.columns)))
    # exclude greens from the pastel and dark colormap as they clash with the lbl_y_color
    set3_colormap = [c for c in  set3_colormap if not _is_greenish(c)]
    pastel_colormap = [c for c in  pastel_colormap if not _is_greenish(c) and not is_redish(c)]
    
    # In Neuroimaging and melanoma experiments there are 'categories' of concepts. 
    # Define a colormap set for each category and plot an additional legend for the categories of concepts
    if experiment != 'toybrains': # neuroimaging | melanoma
        # use one colormap for each category of columns; use _get_cat_key so that
        # Brain-SubcortVol-*, Brain-Thickness-*, etc. each get their own colour band
        cats = sorted(list(set([_get_cat_key(c) for c in df.columns if ('-' in c) and (c not in ['unexplained'])])))
        cat_cmaps_names = ["tab:blue", "tab:red", "tab:olive", "tab:cyan", "maroon", "tab:pink", "purple"]
        # assign exact number of sub color spectrums as 2 times the number of concepts in the category
        cat_colors, cat_legend_labels = {}, {}
        for i, cat in enumerate(cats):
            cat_full_name = _map_cat_rename(cat)
            n_covs = len([c for c in df.columns if _get_cat_key(c) == cat])
            if cat_full_name == 'Outcome': # the color is fixed for the outcome category
                cmap_name_i = lbl_y_color
            elif cat in BRAIN_SUBCAT_COLORS:
                cmap_name_i = BRAIN_SUBCAT_COLORS[cat]
            elif cat_full_name == 'Brain':
                cmap_name_i = 'tab:orange'
            else:
                cmap_name_i = cat_cmaps_names[i % len(cat_cmaps_names)]

            cat_colors[cat] = sns.light_palette(cmap_name_i, n_covs+2)
            cat_legend_labels.update({f"{cat_full_name} (n={n_covs})": cmap_name_i})


    # For the standard columns like 'y' or 'unexplained' assign colors by a default assigning scheme
    for c in df.columns:
        if c=='unexplained':
            colormap[c] = unexp_color
        # elif c=='independent':
        #     colormap[c] = indep_color
        ### For toybrains
        elif (experiment == 'toybrains'):
            if c in lbls:
                colormap[c] = lbl_y_color
            elif (c.startswith(r'$\mathbf{{c}}_')):
                # Use red colormap for the confounders and pastel colormap for all other covariates
                if c in cons:
                    colormap[c] = red_colormap.pop()
                else:
                    colormap[c] = pastel_colormap.pop()
        ### for neuroimaging and melanoma
        elif ('neuroimaging' in experiment) or ('melanoma' in experiment):
            # if its a concept with a category then use colormap of that category
            if ('-' in c):
                cat = _get_cat_key(c)
                colormap[c] = cat_colors[cat].pop() # pop a color from that category colormap
            else:
                # for all other covariates use the pastel colormap
                colormap[c] =  set3_colormap.pop(0) # pop the first color so that the order is preserved
        # for all unassigned columns use the grey colormap (should not happen)
        else:
            colormap[c] = grey_colormap.pop()

    def _layer_plot_sort_key(layer_name):
        match = re.search(r'layer(\d+)', str(layer_name))
        if match:
            return (0, int(match.group(1)))
        return (1, str(layer_name))

    df = df.loc[sorted(df.index.tolist(), key=_layer_plot_sort_key)]

    # rename the layers to math notation
    df.index = df.index.map(rename_layers)

    # figsize=(5, len(df)//4 + 1) if experiment == 'toybrains' else (6, len(df)//4 + 4) # neuroimaging add more width for the category legend
    _standalone = ax is None
    if _standalone:
        fig, ax = plt.subplots(figsize=(5, len(df)//4 + 1))
    else:
        fig = ax.get_figure()
    df.plot.barh(ax=ax,
                stacked=True,
                color=colormap,
                title=None if remove_all_decorators else title, 
                legend=not remove_all_decorators, 
                width=0.9)
    # move the legend outside the plot
    ax.set_xlim(0, 1.01)

    # # create legend with all concepts for graphical abstract plot
    # # change current figure size to accomodate the bigger legend
    # fig.set_size_inches(10, 20)
    # handles_sorted, labels_sorted = ax.get_legend_handles_labels()
    # # in the labels remove the category from the name and use space instead of title case for word separation
    # labels_reformated = _remove_cat_prefixes(labels_sorted)
    # legend1 = ax.legend(handles_sorted, labels_reformated,
    #             loc='lower center', bbox_to_anchor=(0.,1),
    #             ncols=1, fancybox=True, # setting to True makes it invisible for some reason
    #             title=legend_title, alignment='left'
    #             )
    # plt.savefig('_temp.png', dpi=300, bbox_inches='tight')


    ### In the legend only show the variables that have exp_var >= threshold at any of the layers.
    # Outcome/label columns (`lbls`) are always kept regardless of threshold -- e.g. a rare class
    # like ISIC's 'UNK' (n=0 in some splits) would otherwise silently vanish from the legend even
    # though it is one of the outcome classes being decomposed, not a concept that failed to matter.
    handles, labels = ax.get_legend_handles_labels()
    for ck in df.columns:
        # if the maximum relevance of ck across any of the layers is above the threshold
        if (exp_var_thresh is not None and (df[ck].dropna() < exp_var_thresh).all()
                and (ck in labels) and (ck not in lbls)):
            idx = labels.index(ck)
            del handles[idx]
            del labels[idx]
    # also re-sort them in the decreasing order of their total relevance
    labels_sorted = sorted(labels, key=lambda x: df[x].sum() if x in df.columns else 0, reverse=True)
    handles_sorted = [handles[labels.index(l)] for l in labels_sorted]

    # add the legend with the variables that are above the threshold
    if remove_all_decorators:
        # save the filtered and sorted legend labels and handles in the ax.get_legend_handles_labels()
        ax.get_legend_handles_labels = lambda: (handles_sorted, labels_sorted)
        if ax.legend_ is not None:
            ax.legend_.remove()
    elif experiment == 'toybrains':
        ax.legend(handles_sorted, labels_sorted,
                    loc='lower right', 
                    bbox_to_anchor=(1.15, -0.6) if len(labels)<=4 else (1.05, -0.7),
                    ncols=4, fancybox=True, 
                    title=legend_title)
                    
    elif ('melanoma' in experiment) or ('neuroimaging' in experiment):
        _lkw = legend_kwargs or {}
        # if lower_legend_bbox is not provided in legend_kwargs, dynamically set it depends on the number of columns in the legend to avoid overlapping with the plot
        _lower_legend_ncols = _lkw.get('lower_legend_ncols', min(4, len(labels_sorted))) # default to 4 columns or the number of labels if less than 4
        _default_bbox = (0.6, -0.5 - 0.1 * (len(labels_sorted) // _lower_legend_ncols))
        _lower_legend_bbox  = _lkw.get('lower_legend_bbox', _default_bbox)

        # in the labels remove the category from the name and use space instead of title case for word separation
        labels_reformated = _remove_cat_prefixes(labels_sorted)
        legend1 = ax.legend(handles_sorted, labels_reformated,
                    loc=_lkw.get('lower_legend_loc', 'lower center'),
                    bbox_to_anchor=_lower_legend_bbox,
                    ncols=_lower_legend_ncols, fancybox=True,
                    title=legend_title, alignment='left',
                    **{k.replace('lower_legend_kwargs_', ''): v for k, v in _lkw.items() if k.startswith('lower_legend_kwargs_')}
                    )
        # add a secondary custom legend outside the plot to the right for the colormap categories
        _show_cat_legend   = _lkw.get('show_cat_legend', True)
        if _show_cat_legend:
            handles_cats, labels_cats = zip(*[
                (Line2D([0], [0], color=cmap, lw=6), cat)
                for cat, cmap in  cat_legend_labels.items()])

            legend2 = fig.legend(handles_cats, labels_cats,
                        loc=_lkw.get('cat_legend_loc', 'upper left'),
                        bbox_to_anchor=_lkw.get('cat_legend_bbox', (1.02, 1.2)),
                        bbox_transform=ax.transAxes,
                        ncols=_lkw.get('cat_legend_ncols', 1),fancybox=True,
                        title=_lkw.get('cat_legend_title', "Concept Categories:"),
                        alignment='left',
                        **{k.replace('cat_legend_kwargs_', ''): v for k, v in _lkw.items() if k.startswith('cat_legend_kwargs_')}
                        )

    if not remove_all_decorators:
        ax.set_ylabel("Latent Representations\n(Layer outputs)")
    else:
        ax.set_ylabel("")
    ax.grid(False)

    if _standalone:
        # add the text to the plot's right side if provided
        # if text:
        #     plt.figtext(0.92, 0.65, text,
        #                 horizontalalignment='left', verticalalignment='center',
        #                 fontsize=12, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        if save_fig:
            plt.savefig(save_fig, format='jpg', bbox_inches='tight', dpi=300)
            print(f"Saved ICON relevance plot to {save_fig}")
        plt.show()

    return colormap

##########################################      Entanglement Plot    ########################################

def _plot_entanglement(df_loadings, eigenvalues,
                        colormap=None,
                        exp_var_thresh=0.05,
                        legend_title='Concepts and outcome variables $\\mathbf{C}\'$',
                        title_suffix='',
                        save_fig='',
                        remove_all_decorators=False,
                        variable_order=None):
    """Simplified entanglement plot: one bar per ICON, stacked by each concept's
    v² (squared loading, scaled by the ICON's eigenvalue). A black outline caps
    each bar at the ICON's true total explained variance (r_icon), so bars are
    directly comparable across ICONs even when the shown concepts (those above
    exp_var_thresh) don't fully account for it. For the older grid/nested-rectangle
    version (which also visualizes cross-ICON entanglement), see _plot_entanglement_legacy().

    Parameters
    ----------
    df_loadings : pd.DataFrame, shape (n_concepts, n_components)
        The 'y_rotations' array saved in tensors_icon.h5. This is NOT the raw PLS weight vector
        v_{k,i} (y_weights_) and NOT icon.py's 'total_effects' (gamma_{k,i} = beta_i * v_{k,i}):
        both of those are only defined on the ORIGINAL, undeflated concept block C' for the
        FIRST component (i=0). For i>=1, NIPALS deflation means v_{k,i} is fit on the deflated
        residual block C'^(i) (c~_i = C'^(i) v_i), so its coefficients cannot be read directly as
        "this original concept's contribution to c~_i". y_rotations_ is the object PLS defines to
        undo that: icon.py's fit() sets y_projected = y_centered @ y_rotations_ using the
        ORIGINAL (undeflated, centered) Y for every component, so y_rotations_[:,i] are exactly
        the coefficients expressing c~_i as a linear combination of the original concepts.
        Measured on real checkpoints (SFCN, ISIC): y_rotations_ and normalised total_effects_
        agree exactly for component 0 (cos=1.0, no deflation has happened yet) but diverge by up
        to ~10 degrees (cos as low as 0.984) for components i>=1 -- real, if modest.
        y_rotations_ columns are also only approximately unit-norm (typically 1.00-1.03, not
        exactly 1 like y_weights_, since they come from a pseudo-inverse correction rather than a
        normalised power-method eigenvector), so this function still L2-normalises each column
        before squaring -- both to recover a proper "direction" vector and to remove the same
        beta_i-scale problem total_effects_ had (which previously overshot the eigenvalue ceiling
        below by 10-150x, silently clipping the largest segment in a stack -- frequently the true
        outcome/label concept, whose 'lbl-' prefix also sorted it last alphabetically -- off the
        top of the visible axes).
    eigenvalues : array-like, shape (n_components,)
        The per-component 'icon_relevance' array saved in tensors_icon.h5: Imp(c~_{l,i}) =
        beta_i^2 * ||gamma_li||^2 * Var(c~_i) / Var(H_l) (paper Eq. 7), i.e. the SAME convention
        the companion relevance bar chart is built from (icon.py::compute_icon_relevance sums
        this array across components to get 1 - metametadata's per-layer 'unexplained'). Ceilings
        drawn here therefore sum to 1 - sigma^2_l, NOT to 1, and are directly comparable to the
        bar chart's per-layer percentages for the same layer.
        NOTE: earlier versions of this function (and of tensors_icon.h5, before
        metrics.py::compute_icon started persisting 'icon_relevance') used 'var_exp_xk' here
        instead -- the fraction of Var(H_l) reconstructed from this component's X-side score,
        which additionally includes the inner-relation residual epsilon_i and disagreed with the
        bar chart by up to ~8x. Do not substitute 'var_exp_xk' back in here.
    variable_order : list of str, optional
        Fixed global concept order to stack/color variables in. Pass the SAME list across every
        panel of a multi-panel figure so a given concept always occupies the same stack position,
        making panels visually comparable. Any selected variable missing from the supplied order
        is appended at the end (by descending relevance). If not given, falls back to a
        relevance-descending order computed from this call's own data only (NOT guaranteed
        stable across separate calls/panels of the same figure).
    """
    fs = 14
    plt.style.use('seaborn-v0_8-whitegrid')

    # Never mutate a caller-supplied colormap dict in place: a `{}` default is one object shared
    # across every call in the process, and even an explicitly-passed dict (e.g. reused from the
    # companion relevance bar chart so concepts share colors across both plots) must not be
    # silently extended as a side effect the caller didn't ask for.
    colormap = {} if colormap is None else dict(colormap)

    df_raw = df_loadings.copy()
    eigenvalues = np.asarray(eigenvalues, dtype=float)

    # --- Recover a unit-norm "direction" vector on the original concepts from y_rotations_ ---
    col_norms = np.linalg.norm(df_raw.values, axis=0)
    degenerate = col_norms < 1e-12
    if degenerate.any() and np.any(eigenvalues[degenerate] > 1e-6):
        warnings.warn(
            f"[_plot_entanglement] Component(s) {np.where(degenerate)[0].tolist()} have all-zero "
            f"y_rotations but a non-negligible eigenvalue ({eigenvalues[degenerate]}) -- their "
            "loadings cannot be recovered by normalisation and will be drawn as fully "
            "unattributed ('other concepts').")
    safe_norms = np.where(degenerate, 1.0, col_norms)
    df = df_raw.abs() / safe_norms  # each non-degenerate column now sums-of-squares to 1
    recovered_norms = np.linalg.norm(df.values, axis=0)
    assert np.allclose(recovered_norms[~degenerate], 1.0, atol=1e-6), (
        f"[_plot_entanglement] Recovered loadings are not unit-norm after normalising "
        f"y_rotations columns (norms={recovered_norms}). Is df_loadings still the "
        "'y_rotations' array saved by metrics.py::compute_icon?")

    salience = np.sqrt(eigenvalues)

    # resort the ICONs by the decreasing order of their eigenvalues (salience)
    resort_idx = np.argsort(salience)[::-1]
    df = df.iloc[:, resort_idx]
    salience = salience[resort_idx]
    eigenvalues = eigenvalues[resort_idx]
    assert np.all(np.diff(salience) <= 1e-9), \
        "[_plot_entanglement] Components are not in non-increasing eigenvalue order after resort."

    # scale the (now unit-norm) loadings by salience: squaring gives v_i^2 * eigenvalue_i, whose
    # sum over ALL concepts is exactly eigenvalue_i (the bar's ceiling) -- see the stack-reaches-
    # ceiling assertion below, once the below-threshold "other concepts" remainder is added back.
    df = df.multiply(salience, axis=1)

    # plot a maximum of 4 components -- track what's dropped (instead of discarding silently)
    dropped_mass = 0.0
    n_dropped_components = 0
    if len(df.columns) > 4:
        dropped_mass += eigenvalues[4:].sum()
        n_dropped_components += len(df.columns) - 4
        df = df.iloc[:, :4]
        salience = salience[:4]
        eigenvalues = eigenvalues[:4]

    # drop ICON components that have explained variance < exp_var_thresh. eigenvalues is sliced
    # in lockstep with df/salience above and here (previously it was only ever resorted, never
    # truncated, so `eigenvalues[4:]` from a >4-component fit could silently be indexed again by
    # a stale, pre-truncation `arg_comps_to_drop` -- that happened to work only because of the
    # `i < len(df.columns)` guard silently discarding any out-of-range index instead of erroring).
    if exp_var_thresh is None:
        arg_comps_to_drop = []
    else:
        arg_comps_to_drop = np.where(eigenvalues < exp_var_thresh)[0].tolist()
    if len(arg_comps_to_drop) > 0:
        print(f"[INFO] Dropping ICON components {arg_comps_to_drop} as they explain < {exp_var_thresh:.0%} variance ({[f'ICON(c{i})={eigenvalues[i]:.2%}' for i in arg_comps_to_drop]}).")
        dropped_mass += eigenvalues[arg_comps_to_drop].sum()
        n_dropped_components += len(arg_comps_to_drop)
        df = df.drop(columns=df.columns[arg_comps_to_drop])
        salience = np.delete(salience, arg_comps_to_drop)
        eigenvalues = np.delete(eigenvalues, arg_comps_to_drop)
        if len(salience) == 0:
            print(f"[WARN] All components have explained variance < {exp_var_thresh:.0%}. No components to plot.")
            return

    # rename the components to math notation for the paper
    comps = [fr'ICON $\mathbf{{\tilde{{c}}}}_{i+1}$' for i in range(len(df.columns))]
    df = df.rename(columns=dict(zip(df.columns, comps)))
    comp_to_sal = {comp: sal.item() for comp, sal in zip(comps, salience)}
    variables = sorted(df.index.tolist())

    if len(colormap) == 0:
        # set one color per variable in df from a color palette
        colors_list = list(sns.color_palette("tab10", len(variables)))
        for var in variables:
            if var == LBL_Y_MATH_NOTATION:  # outcome variable
                colormap[var] = 'forestgreen'
            else:
                colormap[var] = colors_list.pop()

    # assign a fallback color to any variable the fixed-size palette loop above didn't cover
    for vi, var in enumerate(variables):
        if var not in colormap:
            colormap[var] = sns.color_palette("Set3", len(variables))[vi]

    # select only the variables that explain variance above the threshold in each ICON component:
    # sum of squares of the (now correctly unit-norm-derived) scaled loadings across the shown
    # components, per variable.
    var_relevance = {var: (df.loc[var, :] ** 2).sum() for var in variables}
    if exp_var_thresh is None:  # no threshold, select all variables
        vars_selected = list(variables)
    else:
        vars_selected = [v for v in variables if var_relevance[v] >= exp_var_thresh]

    # Stack (and legend) order by descending relevance -- matches what the legend states below,
    # unlike the previous alphabetical (and case-sensitive: 'lbl-' sorts after every upper-case
    # category prefix) order, which had no relation to the claimed ordering and, combined with
    # the total_effects overshoot above, tended to push the single most important concept in a
    # component to the very top of the stack -- exactly where it got clipped off the visible axes.
    if variable_order is not None:
        # caller-supplied global order: keeps a concept's stack position identical across every
        # panel of a multi-panel figure. Anything selected but missing from the supplied order is
        # appended at the end, by descending relevance, rather than silently dropped.
        order_rank = {v: i for i, v in enumerate(variable_order)}
        vars_selected = sorted(vars_selected, key=lambda v: (order_rank.get(v, len(order_rank)), -var_relevance[v]))
    else:
        vars_selected = sorted(vars_selected, key=lambda v: -var_relevance[v])

    # bar height per ICON = its true total explained variance (r_icon); this is the
    # authoritative value (matches the label text the old diagonal blocks used)
    eig_ceiling = np.array([comp_to_sal[c]**2 for c in comps])
    x_pos = np.arange(len(comps))
    bar_w = 0.6

    fig, ax = plt.subplots(figsize=(max(3, 1.8*len(comps)+1.5), 5))

    # stacked segments: each concept's v² * eigenvalue within each ICON
    bottom = np.zeros(len(comps))
    for var in vars_selected:
        heights = np.array([df[comp][var]**2 for comp in comps])
        ax.bar(x_pos, heights, bottom=bottom, width=bar_w,
               color=colormap[var], edgecolor='white', linewidth=1.0,
               label=var, zorder=3)
        bottom += heights

    # Below-threshold concepts within a shown component are real, quantified variance -- not
    # nothing -- so fill the remainder up to the ceiling with an explicit grey segment rather
    # than leaving unlabelled whitespace under the black outline.
    other_concepts_height = np.clip(eig_ceiling - bottom, 0, None)
    if other_concepts_height.max() > 1e-9:
        other_label = (f'other concepts (each < {exp_var_thresh:.0%})' if exp_var_thresh is not None
                       else 'other concepts (below display threshold)')
        ax.bar(x_pos, other_concepts_height, bottom=bottom, width=bar_w,
               color='lightgrey', edgecolor='white', linewidth=1.0, hatch='//',
               label=other_label, zorder=3)
        bottom += other_concepts_height

    # Invariant: every drawn stack must now reach exactly its ceiling.
    assert np.allclose(bottom, eig_ceiling, atol=1e-6), (
        f"[_plot_entanglement] Stack totals {bottom} do not reach their ceilings {eig_ceiling} "
        "after adding the 'other concepts' remainder -- loadings may no longer be unit-norm.")

    # Components dropped by the >4 truncation and/or the exp_var_thresh filter are real,
    # quantified variance too -- surface their pooled mass as one more bar (necessarily fully
    # aggregated: their per-concept breakdown was discarded, not just their totals) rather than
    # silently disappearing them.
    n_real_comps = len(comps)
    if n_dropped_components > 0:
        comps = comps + [f'+{n_dropped_components} more\nICON(s)']
        x_pos = np.arange(len(comps))
        eig_ceiling = np.append(eig_ceiling, dropped_mass)
        ax.bar(x_pos[-1:], eig_ceiling[-1:], width=bar_w,
               color='darkgrey', edgecolor='black', linewidth=1.5,
               label=f'{n_dropped_components} discarded low-eigenvalue component(s)', zorder=3)

    # bullet-chart style ceiling: always drawn, unfilled, up to the ICON's true
    # eigenvalue -- makes r_icon comparable across bars even when vars_selected
    # doesn't fully account for it (the gap is the unshown remainder)
    ax.bar(x_pos, eig_ceiling, width=bar_w, facecolor='none',
           edgecolor='black', linewidth=1.5, zorder=4)

    if not remove_all_decorators:
        for xi in range(len(comps)):
            label = (fr"$r(\mathbf{{\tilde{{c}}}}_{{{xi+1}}})$ = {eig_ceiling[xi]:.0%}" if xi < n_real_comps
                     else f"{eig_ceiling[xi]:.0%}")
            ax.text(x_pos[xi], eig_ceiling[xi] + 0.02*max(eig_ceiling.max(), 0.01),
                    label, ha='center', va='bottom', fontsize=fs)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(comps, fontsize=fs)
        if vars_selected:
            # The passed-in `legend_title` is built by the caller for the companion relevance
            # bar chart ("Variables with r_icon>X% ... in decreasing order of total r_icon") --
            # that criterion is per-concept-per-layer relevance, not this plot's actual selection
            # criterion (total scaled squared loading, summed across the *displayed* components
            # only). State the real criterion instead of reusing a claim this plot doesn't meet.
            own_legend_title = (
                f"Concepts shown (Σ v²·r_icon over displayed components ≥ {exp_var_thresh:.0%}):"
                if exp_var_thresh is not None else "Concepts shown (all):"
            )
            ax.legend(title=own_legend_title, loc='center left',
                      bbox_to_anchor=(1.02, 0.5), fontsize=fs-2, title_fontsize=fs-1)
        if title_suffix:
            fig.suptitle("Entanglements at" + title_suffix, x=0.125, y=1.02,
                          ha='left', va='bottom', fontsize=fs+6)
    else:
        ax.set_xticks([])

    ax.set_ylim(0, max(eig_ceiling.max(), 0.01) * 1.15)
    ax.set_ylabel('' if remove_all_decorators else r'Variance explained')
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    # save the figure if save_fig is provided
    if save_fig:
        base, _ext = os.path.splitext(save_fig)
        layer_name = title_suffix.lower().replace('\n','_').replace('$','').replace('{','').replace('}','').replace('\\','').replace('mathbf', '').replace(' ','_')
        save_fig_out = f"{base}_entanglement{layer_name}.svg"
        plt.savefig(save_fig_out, format='svg', bbox_inches='tight')
        print(f"Saved entanglement plot to {save_fig_out}")
    plt.show()


def _plot_entanglement_legacy(df_loadings, eigenvalues,
                        colormap={},
                        exp_var_thresh=0.05,
                        legend_title='Concepts and outcome variables $\\mathbf{C}\'$',
                        title_suffix='',
                        save_fig='',
                        remove_all_decorators=False,
                        variable_order=None):
    # NOTE: `variable_order` is accepted for signature-compatibility with the shared caller
    # (plot_relevance_entanglement_plots) but is not implemented in this legacy code path.
    fs = 14
    plt.style.use('seaborn-v0_8-whitegrid')
    # squared loadings scaled by exp. var (eigenvalues)
    df = df_loadings.copy() 
    salience = np.sqrt(eigenvalues)

    # resort the ICONs by the decreasing order of their eigenvalues (salience)
    resort_idx = np.argsort(salience)[::-1]
    df = df.iloc[:, resort_idx]
    salience = salience[resort_idx]
    eigenvalues = eigenvalues[resort_idx]
    # plot a maximum of 4 components
    if len(df.columns)>4:
        df = df.iloc[:, :4]
        salience = salience[:4]
    # take the absolute of the loadings and scale it by the salence
    df = df.abs().multiply(salience, axis=1)
    # drop ICON components that have explain variance < exp_var_thresh
    arg_comps_to_drop = np.where(eigenvalues < exp_var_thresh)[0]
    # only keep indexes that are in df.columns
    arg_comps_to_drop = [i.item() for i in arg_comps_to_drop if i < len(df.columns)]
    if len(arg_comps_to_drop)>0:
        print(f"[INFO] Dropping ICON components {arg_comps_to_drop} as they explain < {exp_var_thresh:.0%} variance ({[f'ICON(c{i})={eigenvalues[i]:.2%}' for i in arg_comps_to_drop]}).")

        df = df.drop(columns=df.columns[arg_comps_to_drop])
        salience = np.delete(salience, arg_comps_to_drop)
        if len(salience)==0:
            print(f"[WARN] All components have explain variance < {exp_var_thresh:.0%}. No components to plot.")
            return

    # rename the components to math notation for the paper
    comps = [fr'ICON $\mathbf{{\tilde{{c}}}}_{i+1}$' for i in range(len(df.columns))]
    df = df.rename(columns=dict(zip(df.columns, comps)))
    comp_to_sal = {comp: sal.item() for comp, sal in zip(comps, salience)} 
    variables = sorted(df.index.tolist())
    if len(colormap)==0:
        # set one color per variable in df from a color palette
        colors_list = list(sns.color_palette("tab10", len(variables)))
        for var in variables: 
            if var==LBL_Y_MATH_NOTATION: # outcome variable
                colormap[var] = 'forestgreen'
            else:
                colormap[var] = colors_list.pop()
    
    # assign a fallback color to any variable the fixed-size palette loop above didn't cover
    for vi, var in enumerate(variables):
        if var not in colormap: 
            colormap[var] = sns.color_palette("Set3", len(variables))[vi]
    # Set up the figure with gridspec, scaling its height and width by salience
    fig_width = 5*np.sum(salience)
    fig_height = 5*np.sum(salience)
    fig = plt.figure(figsize=(fig_width, fig_height))
    ratios = [comp_to_sal[c] for c in comps]
    # reverse the heights as the x_axis will be reversed such that the first component is at the bottom
    height_ratios = ratios[::-1].copy()
    width_ratios = ratios.copy()

    gs = gridspec.GridSpec(len(comps), len(comps), 
                            height_ratios = height_ratios, 
                            width_ratios  = width_ratios,
                            hspace=0.05, wspace=0.05)
    
    gs_arr = []
    for x in range(len(comps)):
        gs_arr.append([gs[x,y] for y in range(len(comps))])
    gs_arr = np.array(gs_arr)
    gs_arr = np.swapaxes(np.flip(gs_arr, axis=0),0,1)

    axes = np.empty((len(comps), len(comps)), dtype=object)
    axes[:] = None

    # select only the variables that explain variance above the threshold in each ICON component
    # check if the ratio ( area of concept / area of the ICON component ) is above the threshold
    vars_selected = set()
    for var in variables:
        if exp_var_thresh is None: # no threshold, select all variables
            vars_selected.add(var)
        else:
            var_relevance = (df.loc[var, :]**2).sum() # sum of squares of the loadings across components for the variable
            if (var_relevance  >= exp_var_thresh): # / (comp_to_sal[comp]**2))
                vars_selected.add(var)
                
    vars_selected = sorted(list(vars_selected))

    ### Plot the entanglement plot grids 
    for xi, pc_x in enumerate(comps):
        for yi, pc_y in enumerate(comps): # reverse the order of the gridspecs on the y axis, such that the first component is at the bottom
            if xi >= yi: #  # Only fill lower right triangle
                # swap x,y indexes in the gridspec as we want the comp0 to be the first column and not the first row
                sharex = axes[xi,0] 
                sharey = axes[0,yi] 
                ax = fig.add_subplot(gs_arr[xi, yi],
                                    sharex=sharex, sharey=sharey)
                axes[xi, yi] = ax
                # Get vectors for PC_x and PC_y
                x = df[pc_x]
                y = df[pc_y]
                alpha = 0.9

                # draw the rectangles in the diagonal plots
                for var in vars_selected:
                    # draw only if the variance explained by the variable is above the threshold in the diagonal plots
                    var_area = x[var]**2 + y[var]**2
                    # first draw the verticle and horizontal lines
                    x_max = x[var].max()
                    y_max = y[var].max()
                    ax.plot([0, x_max], [y_max, y_max],
                            color=colormap[var], alpha=alpha)
                    ax.plot([x_max, x_max], [0, y_max],
                            color=colormap[var], alpha=alpha)
                    # then fill the area with a low alpha
                    ax.fill_between([0, x_max], 0, y_max, 
                                    color=colormap[var], alpha=0.1)

                # force aspect ratio to be equal in X axis and Y axis
                # Labels
                ax.set_xlim(-0.01, comp_to_sal[pc_x])
                ax.set_ylim(-0.01, comp_to_sal[pc_y])
                # ax.set_aspect(1, adjustable='datalim')
                ax.set_xticks([])
                ax.set_yticks([])

                # Axis labels with variance explained
                if not remove_all_decorators:
                    if yi == 0:
                        ax.set_xlabel(f"{pc_x}\n"+fr"$r(\mathbf{{\tilde{{c}}}}_{xi+1})$ = {comp_to_sal[pc_x]**2:.0%}", fontsize=fs+2) # r_{{\text{{icon}}}}
                    if xi == yi:
                        ax.set_ylabel(f"{pc_y}\n"+fr"$r(\mathbf{{\tilde{{c}}}}_{yi+1})$ = {comp_to_sal[pc_y]**2:.0%}", fontsize=fs+2) # r_{{\text{{icon}}}}

    # Set the borders to a black color...
    for ax in axes.flatten():
        if ax is not None:
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
    # # Add legend for variable colors that cross the threshold
    # legend_patches = [plt.Line2D([0], [0],
    #                             color=colormap[var], markeredgecolor='grey',
    #                             lw=7, label=var) for i, var in enumerate(vars_selected)]
    # # add the legend at the first subplot (0,0)
    # fig.legend(handles=legend_patches, 
    #             loc="upper left", bbox_to_anchor=(0.1, 0.95),
    #             ncols=3, prop={"size": fs},
    #             title=legend_title.replace('(with','\n(with',1), fontsize=fs)
    # add title to the figure
    if title_suffix and not remove_all_decorators:
        fig.suptitle(f"Entanglements at" + title_suffix, 
                    x=0.125, y=0.92, ha='left', va='bottom',
                    fontsize=fs+6)
        plt.subplots_adjust(top=1)

    # save the figure if save_fig is provided
    if save_fig:
        # replace the 'relevance' in the save_fig with 'entanglement' and add the layer name without math notations
        layer_name = title_suffix.lower().replace('\n','_').replace('$','').replace('{','').replace('}','').replace('\\','').replace('mathbf', '').replace(' ','_')
        save_fig = save_fig.replace('.jpg', '_entanglement' + layer_name + '.svg')
        plt.savefig(save_fig, format='svg', bbox_inches='tight')
        print(f"Saved entanglement plot to {save_fig}")
    plt.show()


##########################################   GENERIC PRODUCTION ENTANGLEMENT FIGURE   ########################################

def _resolve_layer_name(metametadata, layer, metric):
    """Resolve an integer index or an exact act_name string to an act_name key present
    in metametadata['act_metrics'], using the same layer-number sort order used
    elsewhere in this module (plot_relevance_entanglement_plots, _map_layer_names_math)."""
    def _act_sort_key(name):
        m = re.search(r'layer(\d+)', name)
        return (0, int(m.group(1))) if m else (1, name)

    act_names = sorted(
        [a for a, m in metametadata['act_metrics'].items() if metric in m],
        key=_act_sort_key)
    if isinstance(layer, (int, np.integer)):
        assert -len(act_names) <= layer < len(act_names), (
            f"[plot_entanglement_figure] Layer index {layer} out of range for "
            f"{len(act_names)} available layers with metric '{metric}': {act_names}")
        return act_names[layer]
    assert layer in act_names, (
        f"[plot_entanglement_figure] Layer '{layer}' not found (with metric '{metric}'). "
        f"Available layers: {act_names}")
    return layer


def _load_entanglement_layer_data(metametadata_file, metametadata, layer_name, metric):
    """Load one layer's (C_loadings, eigenvalues, sigma2_l) triple from tensors_icon.h5,
    with the same invariant checks as plot_relevance_entanglement_plots (Part C):
    icon_relevance present, h5/metametadata concept sets match, sum(icon_relevance)+sigma2_l==1."""
    h5_file = metametadata_file.replace('metametadata.json', f"{layer_name.replace('acts_', '')}/tensors_icon.h5")
    with h5py.File(h5_file, 'r') as f:
        assert 'icon_relevance' in f, (
            f"[plot_entanglement_figure] {h5_file} has no 'icon_relevance' dataset -- "
            "regenerate tensors_icon.h5 with --save_icon_vecs using the current metrics.py.")
        C_loadings = f['y_rotations'][()]
        C_names_raw = f.attrs['yc_names']
        H_vars = f['icon_relevance'][()]

    layer_concepts = set(metametadata['act_metrics'][layer_name][metric]['relevance'].keys()) - {'unexplained'}
    h5_concepts = set(C_names_raw.flatten().tolist())
    assert h5_concepts == layer_concepts, (
        f"[plot_entanglement_figure] tensors_icon.h5 concept set for layer '{layer_name}' does not "
        f"match metametadata.json's (file: {h5_file}).\n"
        f"  Only in h5: {sorted(h5_concepts - layer_concepts)}\n"
        f"  Only in metametadata: {sorted(layer_concepts - h5_concepts)}")

    sigma2_l = metametadata['act_metrics'][layer_name][metric]['relevance']['unexplained']
    assert abs(float(H_vars.sum()) + sigma2_l - 1.0) < 1e-6, (
        f"[plot_entanglement_figure] For layer '{layer_name}': sum(icon_relevance)={H_vars.sum():.6f} "
        f"+ sigma2_l={sigma2_l:.6f} != 1.")

    C_names = C_names_raw.flatten().tolist()
    C_loadings = pd.DataFrame(C_loadings, index=C_names, columns=np.arange(len(H_vars)).tolist())
    return C_loadings, H_vars, sigma2_l


def _plot_entanglement_panel(ax, df_loadings, eigenvalues,
                              category_map, category_colors,
                              max_components=6, cumulative_cutoff=0.90,
                              concept_thresh=0.01, label_thresh=0.05,
                              panel_letter=None, edge_lw=0.4, fs=6):
    """Draw one panel (one layer) of stacked ICON-component bars, coloured by concept
    category, onto a pre-existing Axes. Returns a dict with everything the composing
    figure-level function needs to unify legends/ylims/captions across panels:
      {'ceiling': float, 'sigma2_l': float, 'legend_items': {concept: color},
       'dominant_vars': [concept_per_displayed_component], 'n_dropped': int,
       'dropped_mass': float, 'caption_numbers': {...}}
    """
    df_raw = df_loadings.copy()
    eigenvalues = np.asarray(eigenvalues, dtype=float)

    # --- recover unit-norm direction vectors from y_rotations (see _plot_entanglement) ---
    col_norms = np.linalg.norm(df_raw.values, axis=0)
    degenerate = col_norms < 1e-12
    if degenerate.any() and np.any(eigenvalues[degenerate] > 1e-6):
        warnings.warn(
            f"[plot_entanglement_figure] Component(s) {np.where(degenerate)[0].tolist()} have "
            "all-zero y_rotations but non-negligible eigenvalue -- drawn as fully unattributed.")
    safe_norms = np.where(degenerate, 1.0, col_norms)
    df = df_raw.abs() / safe_norms
    recovered_norms = np.linalg.norm(df.values, axis=0)
    assert np.allclose(recovered_norms[~degenerate], 1.0, atol=1e-6), (
        "[plot_entanglement_figure] Recovered loadings are not unit-norm -- is df_loadings still "
        "the 'y_rotations' array?")

    salience = np.sqrt(eigenvalues)
    resort_idx = np.argsort(salience)[::-1]
    df = df.iloc[:, resort_idx]
    salience = salience[resort_idx]
    eigenvalues = eigenvalues[resort_idx]
    assert np.all(np.diff(salience) <= 1e-9), (
        "[plot_entanglement_figure] Components are not in non-increasing eigenvalue order after resort.")

    total_explained = eigenvalues.sum()  # == 1 - sigma2_l for the full (untruncated) component set

    # truncate by whichever of {max_components, cumulative_cutoff} triggers first
    cum = np.cumsum(eigenvalues)
    if total_explained > 0:
        n_keep_cutoff = int(np.searchsorted(cum, cumulative_cutoff * total_explained) + 1)
    else:
        n_keep_cutoff = len(eigenvalues)
    n_keep = min(max_components, n_keep_cutoff, len(eigenvalues))

    dropped_mass = float(eigenvalues[n_keep:].sum())
    n_dropped = len(eigenvalues) - n_keep
    df = df.iloc[:, :n_keep]
    salience = salience[:n_keep]
    eigenvalues = eigenvalues[:n_keep]

    df = df.multiply(salience, axis=1)  # squaring a column now gives v^2 * eigenvalue_i

    comps = [fr'$\mathbf{{\tilde{{c}}}}_{{{i+1}}}$' for i in range(len(df.columns))]
    df = df.rename(columns=dict(zip(df.columns, comps)))
    comp_to_sal = {comp: sal.item() for comp, sal in zip(comps, salience)}
    variables = df.index.tolist()

    # colour purely by category -- no per-concept palette, no hardcoded names/counts
    colormap = {}
    for var in variables:
        cat = category_map.get(var, 'Other')
        assert cat in category_colors, (
            f"[plot_entanglement_figure] Concept '{var}' maps to category '{cat}' which has no "
            "entry in category_colors -- every category reachable via category_map (plus 'Other' "
            "if any concept is unmapped) must have an assigned color.")
        colormap[var] = category_colors[cat]

    var_relevance = {var: (df.loc[var, :] ** 2).sum() for var in variables}
    vars_selected = [v for v in variables if var_relevance[v] >= concept_thresh]
    vars_selected = sorted(vars_selected, key=lambda v: -var_relevance[v])

    eig_ceiling = np.array([comp_to_sal[c] ** 2 for c in comps])
    x_pos = np.arange(len(comps))
    bar_w = 0.65

    bottom = np.zeros(len(comps))
    dominant_vars = [None] * len(comps)
    for ci, comp in enumerate(comps):
        comp_heights = {v: df[comp][v] ** 2 for v in vars_selected}
        if comp_heights:
            dominant_vars[ci] = max(comp_heights, key=comp_heights.get)

    label_candidates = []  # (text_artist, its_bar_patch) -- pruned later once real pixel sizes are known
    for var in vars_selected:
        heights = np.array([df[comp][var] ** 2 for comp in comps])
        is_dominant = np.array([var == dominant_vars[ci] for ci in range(len(comps))])
        bars = ax.bar(x_pos, heights, bottom=bottom, width=bar_w,
                       color=colormap[var], edgecolor='white', linewidth=edge_lw, zorder=3)
        # bold dark outline on the segment that is the dominant (rank-1, i.e. pi_i) concept
        # within its own component's bar
        if is_dominant.any():
            ax.bar(x_pos[is_dominant], heights[is_dominant], bottom=bottom[is_dominant], width=bar_w,
                   facecolor='none', edgecolor='black', linewidth=1.0, zorder=5)
        for ci in range(len(comps)):
            frac_of_bar = heights[ci] / eig_ceiling[ci] if eig_ceiling[ci] > 0 else 0
            if frac_of_bar >= label_thresh:
                label_txt = _remove_cat_prefixes([var])[0]
                r, g, b = mcolors.to_rgb(colormap[var])
                luminance = 0.299 * r + 0.587 * g + 0.114 * b
                txt_color = 'white' if luminance < 0.5 else 'black'
                # rotated 90 deg so a label's constraining dimension (text length) runs
                # along the segment's own height, not across the fixed bar width -- long
                # concept names in a thin segment are dropped later (once actual pixel
                # sizes are known) rather than spilling horizontally over neighbours.
                txt = ax.text(x_pos[ci], bottom[ci] + heights[ci] / 2, label_txt, rotation=90,
                               ha='center', va='center', fontsize=fs - 1, color=txt_color, zorder=6)
                label_candidates.append((txt, bars.patches[ci]))
        bottom += heights

    other_height = np.clip(eig_ceiling - bottom, 0, None)
    if other_height.max() > 1e-9:
        ax.bar(x_pos, other_height, bottom=bottom, width=bar_w,
               color='lightgrey', edgecolor='white', linewidth=edge_lw, hatch='//', zorder=3)
        bottom += other_height

    assert np.allclose(bottom, eig_ceiling, atol=1e-6), (
        f"[plot_entanglement_figure] Panel stack totals {bottom} do not reach ceilings {eig_ceiling}.")

    n_real_comps = len(comps)
    if n_dropped > 0:
        comps = comps + [f'+{n_dropped}\nmore']
        x_pos = np.arange(len(comps))
        eig_ceiling = np.append(eig_ceiling, dropped_mass)
        ax.bar(x_pos[-1:], eig_ceiling[-1:], width=bar_w,
               color='darkgrey', edgecolor='black', linewidth=1.0, zorder=3)

    ax.bar(x_pos, eig_ceiling, width=bar_w, facecolor='none',
           edgecolor='black', linewidth=0.8, zorder=4)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(comps, fontsize=fs)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.grid(False)

    if panel_letter is not None:
        ax.text(-0.12, 1.02, panel_letter, transform=ax.transAxes,
                fontsize=fs + 2, fontweight='bold', ha='left', va='bottom')

    legend_items = {v: colormap[v] for v in vars_selected}
    caption_numbers = {
        'ceiling_per_component': dict(zip(comps[:n_real_comps], eig_ceiling[:n_real_comps].tolist())),
        'dominant_vars': dict(zip(comps[:n_real_comps], dominant_vars)),
        'n_dropped': n_dropped, 'dropped_mass': dropped_mass,
    }
    return {
        'ceiling': float(eig_ceiling.max()),
        'legend_items': legend_items,
        'caption_numbers': caption_numbers,
        'label_candidates': label_candidates,
    }


def _prune_overflowing_labels(fig, label_candidates, margin=0.9):
    """Remove any in-bar text label (rotated 90 deg, so its constraining dimension is
    its rendered HEIGHT in display space) whose rendered bounding box no longer fits
    within its own segment's bar patch, once the figure's final layout/ylim is known.
    Must be called after the figure's real size/ylim/tight_layout are all fixed and the
    canvas has been drawn at least once (renderer must exist)."""
    renderer = fig.canvas.get_renderer()
    for txt, patch in label_candidates:
        txt_bbox = txt.get_window_extent(renderer)
        patch_bbox = patch.get_window_extent(renderer)
        if txt_bbox.height > margin * patch_bbox.height or txt_bbox.width > margin * patch_bbox.width:
            txt.remove()


def plot_entanglement_figure(
        icon_results, layers, layer_labels,
        category_map, category_colors,
        metric='icon',
        panel_letters=True,
        max_components=6,
        cumulative_cutoff=0.90,
        concept_thresh=0.01,
        label_thresh=0.05,
        width_mm=180, height_mm=None,
        shared_ylim=True,
        outfile=None):
    """Generic, Nature-format, multi-panel entanglement figure: one panel per layer in
    `layers`, each panel a bar per (truncated) ICON component, stacked and coloured by
    concept CATEGORY (not per-concept), with a shared legend and shared y-limits.

    Nothing in this function is hardcoded to a particular experiment: concept names,
    category names/colors, layer count, and component count are all supplied by the
    caller. Each experiment gets a thin wrapper script that only supplies its own
    `category_map`/`category_colors`/layer selection (see experiments/*/entanglement_figure_*.py).

    Parameters
    ----------
    icon_results : str
        Path to a metametadata.json file (single model/checkpoint).
    layers : list
        One entry per panel: either an int index (into the layers containing `metric`,
        sorted by ascending layer number -- same convention as everywhere else in this
        module) or an exact act_name string (e.g. 'acts_layer19').
    layer_labels : list of str
        Caller-supplied display label per panel (e.g. r'$H_{L-1}$'); same length as `layers`.
    category_map : dict[str, str]
        concept name -> category key. Concepts absent from this dict are put in 'Other'.
    category_colors : dict[str, color]
        category key -> matplotlib colour. Must cover every category that category_map
        can produce for concepts that actually appear in the selected layers, plus
        'Other' if any concept is unmapped (checked per-panel, fails loudly otherwise).
    metric : str
    panel_letters : bool
        Draw lowercase bold panel letters (a, b, c, ...) top-left of each panel.
    max_components : int
        Hard cap on ICON components drawn per panel.
    cumulative_cutoff : float
        Stop showing components once their cumulative eigenvalue sum reaches this
        fraction of the layer's total explained variance (1 - sigma2_l). Combined with
        `max_components` (whichever triggers first); anything beyond is pooled into one
        "+N more" bar per panel (its mass, not per-concept breakdown, since that
        breakdown was never computed for the dropped components).
    concept_thresh : float
        Minimum total Sigma v^2*r_icon (summed over a panel's DISPLAYED components) for
        a concept to get its own coloured/labelled segment; below this it is pooled into
        a grey hatched "other concepts" segment (still counted, not silently dropped).
    label_thresh : float
        Minimum fraction of a single component's bar a segment must occupy to get a
        direct in-bar text label.
    width_mm, height_mm : float
        Target rendered size in millimetres. height_mm=None derives a height from the
        panel count (capped at 110mm, Nature's two-column figure height limit).
    shared_ylim : bool
        Use one y-axis range (0 to the max ceiling across all requested panels) for
        every panel in the figure.
    outfile : str or None
        Base output path WITHOUT extension, e.g. 'figures/fig_neuro_entanglement'. If
        given, saves:
          '{outfile}.pdf'                          (vector PDF)
          '{dirname(outfile)}/svg/{basename}.svg'   (matching SVG)
          '{outfile}.txt'                           (sidecar caption, one line/panel)

    Returns
    -------
    fig, axes, captions : matplotlib Figure, ndarray of Axes, list of str (one per panel)
    """
    assert len(layers) == len(layer_labels), (
        f"[plot_entanglement_figure] len(layers)={len(layers)} != len(layer_labels)={len(layer_labels)}")
    n_panels = len(layers)

    with open(icon_results, 'r') as fh:
        metametadata = json.load(fh)

    resolved_layer_names = [_resolve_layer_name(metametadata, layer, metric) for layer in layers]
    panel_data = [_load_entanglement_layer_data(icon_results, metametadata, ln, metric)
                  for ln in resolved_layer_names]

    # --- Nature formatting ---
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 6,
        'axes.labelsize': 7,
        'axes.titlesize': 7,
        'xtick.labelsize': 6,
        'ytick.labelsize': 6,
        'legend.fontsize': 6,
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })

    if height_mm is None:
        height_mm = min(110.0, width_mm / max(1, n_panels) * 1.1 + 25)
    fig_w_in, fig_h_in = width_mm / 25.4, height_mm / 25.4

    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w_in, fig_h_in))
    axes = np.atleast_1d(axes)

    panel_letters_seq = [chr(ord('a') + i) for i in range(n_panels)] if panel_letters else [None] * n_panels
    panel_results, captions = [], []
    for i, (ax, (C_loadings, H_vars, sigma2_l)) in enumerate(zip(axes, panel_data)):
        res = _plot_entanglement_panel(
            ax, C_loadings, H_vars, category_map, category_colors,
            max_components=max_components, cumulative_cutoff=cumulative_cutoff,
            concept_thresh=concept_thresh, label_thresh=label_thresh,
            panel_letter=panel_letters_seq[i])
        panel_results.append(res)
        ax.set_xlabel(layer_labels[i], fontsize=7)
        # sigma^2_l annotation
        ax.text(0.98, 0.98, fr'$\sigma^2_l$={sigma2_l:.0%}', transform=ax.transAxes,
                ha='right', va='top', fontsize=5)
        dom_str = '; '.join(f"{c}: {v}" for c, v in res['caption_numbers']['dominant_vars'].items())
        captions.append(
            f"({panel_letters_seq[i] or i}) layer={resolved_layer_names[i]} ({layer_labels[i]}): "
            f"sigma2_l={sigma2_l:.4f}; per-component ceilings="
            f"{ {k: round(v,4) for k,v in res['caption_numbers']['ceiling_per_component'].items()} }; "
            f"dominant concept per component: {dom_str}; "
            f"{res['caption_numbers']['n_dropped']} component(s) pooled "
            f"(mass={res['caption_numbers']['dropped_mass']:.4f}).")

    axes[0].set_ylabel('Variance explained')

    if shared_ylim:
        y_max = max(r['ceiling'] for r in panel_results) * 1.15
        for ax in axes:
            ax.set_ylim(0, max(y_max, 1e-3))
        assert len({round(ax.get_ylim()[1], 9) for ax in axes}) == 1, (
            "[plot_entanglement_figure] Panels do not share an identical y-axis limit "
            "despite shared_ylim=True.")

    # shared legend below all panels, concepts pooled across panels, coloured by category
    legend_items = {}
    for res in panel_results:
        legend_items.update(res['legend_items'])
    legend_order = sorted(legend_items.keys())
    handles = [Line2D([0], [0], marker='s', linestyle='', markerfacecolor=legend_items[v],
                       markeredgecolor='white', markersize=6) for v in legend_order]
    labels = _remove_cat_prefixes(legend_order)
    if handles:
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0),
                   ncols=min(6, len(handles)), frameon=False, fontsize=6)

    fig.tight_layout(rect=[0, 0.08, 1, 1])

    # --- Section 5 assertions ---
    assert n_panels == len(axes) == len(resolved_layer_names), (
        "[plot_entanglement_figure] Number of rendered panels does not match requested layers.")
    fig.canvas.draw()
    rendered_width_in = fig.get_size_inches()[0]
    rendered_width_mm = rendered_width_in * 25.4
    assert abs(rendered_width_mm - width_mm) < 1.0, (
        f"[plot_entanglement_figure] Rendered figure width {rendered_width_mm:.2f}mm deviates "
        f"from the requested {width_mm}mm by more than 1mm.")

    # Now that the figure's final size/ylim/layout are fixed and the canvas has been drawn
    # (real pixel geometry available), drop any in-bar label that doesn't actually fit its
    # segment -- checked with the true rendered bounding boxes, not a length heuristic.
    for res in panel_results:
        _prune_overflowing_labels(fig, res['label_candidates'])

    if outfile:
        os.makedirs(dirname(outfile) or '.', exist_ok=True)
        pdf_path = f"{outfile}.pdf"
        fig.savefig(pdf_path, format='pdf', bbox_inches=None)
        svg_dir = join(dirname(outfile), 'svg')
        os.makedirs(svg_dir, exist_ok=True)
        svg_path = join(svg_dir, f"{basename(outfile)}.svg")
        fig.savefig(svg_path, format='svg', bbox_inches=None)
        txt_path = f"{outfile}.txt"
        with open(txt_path, 'w') as fh:
            fh.write('\n'.join(captions) + '\n')
        print(f"Saved entanglement figure to {pdf_path}, {svg_path}, {txt_path}")

    return fig, axes, captions


def build_category_map_and_colors(concepts, label_color='forestgreen'):
    """Build a (category_map, category_colors) pair for neuroimaging/melanoma concepts,
    using the SAME category-key/name/colour conventions as _plot_relevance and
    _save_legend_for_paper (fig:neuro's legend), so a caller script's figures use
    identical category colours to the companion relevance bar chart. This is the one
    place experiment-specific category-naming lives; plot_entanglement_figure() itself
    takes the resulting dicts and has no knowledge of what produced them.

    Parameters
    ----------
    concepts : list of str
        Raw concept/outcome column names (e.g. from a layer's yc_names), whatever
        categories are present across the WHOLE figure (union across all its panels).
    label_color : color
        Colour for the 'Outcome' category (label columns, prefixed 'lbl-').

    Returns
    -------
    category_map : dict[str, str]   concept name -> category display name
    category_colors : dict[str, color]   category display name -> colour
    """
    cat_keys = sorted({_get_cat_key(c) for c in concepts if '-' in c})
    cat_cmaps_names = ["tab:blue", "tab:red", "tab:olive", "tab:cyan", "maroon", "tab:pink", "purple"]
    category_map, category_colors = {}, {}
    ci = 0
    for cat_key in cat_keys:
        cat_full = _map_cat_rename(cat_key)
        if cat_full == 'Outcome':
            color = label_color
        elif cat_key in BRAIN_SUBCAT_COLORS:
            color = BRAIN_SUBCAT_COLORS[cat_key]
        elif cat_full == 'Brain':
            color = 'tab:orange'
        else:
            color = cat_cmaps_names[ci % len(cat_cmaps_names)]
            ci += 1
        category_colors[cat_full] = color
        for c in concepts:
            if _get_cat_key(c) == cat_key:
                category_map[c] = cat_full

    # concepts with no '-' prefix (e.g. melanoma's dermoscopy-artifact concepts: 'ruler',
    # 'microscope', ...) don't carry a category key at all -- group them under one
    # dedicated 'Concepts' category (matching _save_legend_for_paper's naming for the same
    # case) rather than either giving each its own colour (defeats "colour by category")
    # or defaulting to 'Other'/lightgrey (which would visually collide with the
    # below-threshold grey hatched "other concepts" segment already used inside a panel).
    undashed = [c for c in concepts if '-' not in c]
    if undashed:
        color = cat_cmaps_names[ci % len(cat_cmaps_names)]
        category_colors['Concepts'] = color
        for c in undashed:
            category_map[c] = 'Concepts'

    category_colors.setdefault('Other', 'lightgrey')
    return category_map, category_colors


#######################          HELPERS for MATH NOTATION           ########################
# rename act_name to 'Model layers' and change to math notation H_{L} H_{L-1} H_{L-2} ... 
def _map_layer_names_math(df, layer_col='act_name'):
    unique_layers = df[layer_col].dropna().unique()
    unique_layer_idxs = [int(l_i) if str(l_i).isdigit() else None for l_i in pd.Series(unique_layers).str.extract(r'layer(\d+)')[0]]
    numeric_layer_idxs = [l_i for l_i in unique_layer_idxs if l_i is not None]
    max_layer_idx = max(numeric_layer_idxs) if numeric_layer_idxs else None
    layer_rename_map = {}
    for layer_name, l_i in zip(unique_layers, unique_layer_idxs):
        if l_i is not None:
            distance_from_last = max_layer_idx - l_i
            new_layer_name = r'$\mathbf{H}_{L}$' if distance_from_last == 0 else r'$\mathbf{H}_{L-' + str(distance_from_last) + '}$'

        # for all other layer names either retain the name as improve readability heuristically
        else:
            if 'image' in layer_name.lower() or 'input' in layer_name.lower() or layer_name.lower().endswith('_x'):
                new_layer_name = r'Images $\mathbf{X}$'
            elif '..' in layer_name.lower():
                new_layer_name = r'$\cdots$'
            else:
                new_layer_name = layer_name

        layer_rename_map[layer_name] = new_layer_name
    
    return layer_rename_map

def _remove_cat_prefixes(cov_names):
    '''in the labels remove the category from the name and use space instead of title case for word separation'''
    covs_renamed = []
    for cov_name in cov_names:
        cov_name = cov_name.split('-')[-1]
        covs_renamed.append(cov_name)
    return covs_renamed

def _get_cat_key(col: str) -> str:
    """Return the category key for a concept column name.

    For columns with 3+ dash-separated parts (e.g. 'Brain-SubcortVol-Thalamus'),
    use the first two parts as the category key so each brain sub-category gets
    its own colour band.  For 2-part columns (e.g. 'Dem-Sex'), use only the first part.
    """
    parts = col.split('-')
    if len(parts) >= 3:
        return f"{parts[0]}-{parts[1]}"
    return parts[0]


def _map_cat_rename(cat):
    cat = cat.lower()
    cat_rename_map = {
        'lbl': 'Outcome',
        'out': 'Outcome',
        'dem': 'Demographics',
        'ses': 'Socioeconomic Status',
        'mh' : 'Mental Health',
        'ph' : 'Physical Health',
        'cog': 'Cognitive Tests',
        'sca': 'MRI Scanner Settings',
        'dis': 'Disease Diagnosis',
        'brain': 'Brain',
        'brain-subcortvol':  'SubcortVol',
        'brain-thickness':   'Thickness',
        'brain-area':        'Area',
        'brain-cortvol':     'CortVol',
        'brain-global':      'Global',
        'brain-ventricle':   'Ventricle',
        'brain-brainstem':   'Brainstem',
        'brain-cc':          'CC',
        'brain-dti':         'DTI',
    }
    return cat_rename_map.get(cat, cat)

def _map_cov_names_math(covariates, experiment='toybrains'):

    def _map_toybrains_cov_name(k):
        assert isinstance(k, str), f"Expected covariate name as a string, but got {type(k)} for {k}."
        if k.startswith('cov_'):
                # convert covariate names to c_k format
                k_new = k.replace('cov_', r'$\mathbf{{c}}_{')
                # remove the datatype suffix of the covariate name
                k_new = k_new.split('_cont')[0]  # remove '_cont' 
                k_new = k_new.split('_cat')[0]   # remove '_cat'
                # replace the last underscore with a dollar sign for LaTeX math formatting
                k_new += '}$'
        elif k == 'lbl_y':  
            k_new = LBL_Y_MATH_NOTATION
        else: # 'unexplained', 'independent'
            k_new = k
        return k_new

    # def _map_neuroimaging_cov_name(k):
    #     """ Map the covariate names to their LaTeX math formating with ${category}_{name}$ for better readability in plots."""
    #     assert isinstance(k, str), f"Expected covariate name as a string, but got {type(k)} for {k}."
    #     # if '-' in k:
    #     #     # split the covariate name by '-' and map the first part to category and the second part to name
    #     #     category, name = k.split('-', 1) # ignore the category as that will be plotted in another separate legend
    #     #     k_new = f'${{{category}}}_{{{name}}}$'
    #     # else:
    #         # if category == 'lbl_y':
    #         #     return LBL_Y_MATH_NOTATION
    #         # elif category == 'independent':
    #         #     return 'independent'
    #         # else:
    #         # if no '-' in the covariate name, just return it as is
    #         k_new = k
    #     return k_new

    # Map the covariate names to their LaTeX math formating with $c_k$ for better readability in plots
    if isinstance(covariates, (list, tuple)):
        cov_rel_list_out = []
        for k in covariates:
            k_new = _map_toybrains_cov_name(k) if experiment == 'toybrains' else k # _map_neuroimaging_cov_name(k)
            cov_rel_list_out.append(k_new)
        return cov_rel_list_out

    elif isinstance(covariates, dict):
        # if cov_rel_dict is a dict, map the keys to their LaTeX math
        cov_rel_dict_out = {}
        for k in covariates.keys():
            k_new = _map_toybrains_cov_name(k) if experiment == 'toybrains' else k # _map_neuroimaging_cov_name(k)
            cov_rel_dict_out[k_new] = covariates[k]
        return cov_rel_dict_out
    else:
        # return without modifying
        # warnings.warn(f"Expected the covariates as a list or a dict, but got {type(covariates)}. Returning as is.")
        return covariates    

####################################       Relevance Plot    ###################################################
def _custom_colorblind_colormap():

    # 1. Get the 'colorblind' palette
    original_colorblind_palette = sns.color_palette('colorblind')


    # 2. Reorder the colors
    reordered_palette = list(original_colorblind_palette) # Create a mutable copy
    # move the light blue to the start
    reordered_palette.insert(0, reordered_palette.pop()) 
    reordered_palette[2], reordered_palette[8] = reordered_palette[8], reordered_palette[2]
    reordered_palette[3], reordered_palette[7] = reordered_palette[7], reordered_palette[3]
    reordered_palette.insert(3, reordered_palette.pop(6)) # Move the 6th color to the 3rd position
    reordered_palette.insert(4, reordered_palette.pop(6))
    reordered_palette[6], reordered_palette[7] = reordered_palette[7], reordered_palette[6]
    # Visualize the original palette
    # sns.palplot(original_colorblind_palette)
    # plt.title("Original 'colorblind' Palette")
    # plt.show()
    # sns.palplot(reordered_palette)
    # plt.title("Reordered 'colorblind' Palette")
    # plt.show()
    return reordered_palette

# def plot_metric_vs_ground_truth(
#                         metametadata_file, 
#                         cons, grd_truth_ratios, 
#                         metric_name='icon',
#                         verbose=1):

    #     ### Print Relevance contribution ratios in the final layer logit(\hat{y})
    #     ICCON_from_layer = df_icon_contribratios.index[ICCON_from_layer_idx]
    #     if verbose>0: print(f"{metric_name} var decomposition is derived from activation layer '{ICCON_from_layer}'")
    #     icon_ratios = {}
    #     icon_ratios['lbl_y'] = float(df_icon_contribratios.loc[ICCON_from_layer,'lbl_y'])
    #     for con in cons:
    #         icon_ratios[con] = float((df_icon_contribratios.loc[ICCON_from_layer, con]))
    #     ### compute the error ((ground truth ratio) - (Relevance scores ratio))
    #     # print(f"Total Relevance: {total_icon} = {df_icon_contribratios['lbl_y'].sum()} + {df_icon_contribratios[cons].sum().sum()}") 
    #     if verbose>1: 
    #         print(f"{metric_name} ratios : ", {k: round(v, 4) for k,v in sorted(icon_ratios.items())})
    #         print("Ground truth ratios   : ", {k: round(v, 4) for k,v in sorted(grd_truth_ratios.items())})

    #     abs_errors = {k: abs(grd_truth_ratios[k] - icon_ratios[k]) for k in grd_truth_ratios.keys()}
    #     if verbose>0: print("Absolute errors     : ", {k: round(v, 4) for k,v in abs_errors.items()})

    #     return abs_errors, icon_ratios, grd_truth_ratios
    # else:
    #     return {}, {}, {}
    