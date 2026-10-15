# License: Apache 2.0
import os, sys
from os.path import abspath, join, dirname, basename, isdir, isfile
# from scipy.special import expit, logit
# from scipy.spatial.distance import cosine
import time
import dcor
import time
from contextlib import contextmanager
@contextmanager
def timer(name):
    """Context manager to time code blocks"""
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"  [{name}] took {elapsed:.2f}s")

# from os.path import join, basename, dirname, normpath
# from glob import glob
import numpy as np
import statsmodels.api as sm
import pandas as pd

from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, ElasticNet
from sklearn.svm import LinearSVC, LinearSVR, SVC, SVR
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler
from sklearn.feature_selection import VarianceThreshold

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder

from sklearn.utils._testing import ignore_warnings
from sklearn.utils.multiclass import type_of_target
from sklearn.exceptions import ConvergenceWarning

from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

import torch
import pytorch_lightning as pl

import h5py
import json 

from joblib import Parallel, delayed

import warnings

from icon.icon import ICON

# Use SLURM_CPUS_PER_TASK when available so inner parallelism respects the allocation.
# Divide by outer n_jobs (typically = n_layers = 8) to avoid oversubscription.
_slurm_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
N_JOBS_MODEL_FITS = max(1, _slurm_cpus // 8)  # outer loop runs 8 layers in parallel
##################################################################################

def compute_metric(deeprepviz_ckpt_tensor,
                    df_covs, cov_pred_types,
                    metric_name, 
                    metric_fn,
                    layer_names_order=[], model_ckpt_path=None, verbose=0,
                    y_name='lbl_y',
                    metric_kwargs={},
                    keys_to_return=()
                    ):
    # compute_metric() function that can be parallelized 
    # i.e. it is standalone and no self attributes are used
    H_l = deeprepviz_ckpt_tensor
    YC = df_covs.values
    assert H_l.shape[0] == YC.shape[0], f"H_l.shape[0] (shape={H_l.shape}) != YC.shape[0] (shape={YC.shape})"
    YC_names = df_covs.columns.tolist()
    if verbose>0: 
        print(f"[INFO][DeepRepVizBackend][compute_metric({metric_name})] called with \
(H_l.shape={H_l.shape}, YC.shape={YC.shape})")
    metric_name = metric_name.lower()
    metric_kwargs['verbose'] = verbose # pass verbose to metric functions

    # metric specific tweaks
    if ("con" in metric_name and (("icon" not in metric_name) and ("conditional" not in metric_name))):
        # HACK for con metric only run on the penultimate layer only (act_name == H_{L-1})
        if len(layer_names_order)>0 and (keys_to_return[-1] != layer_names_order[-2]): 
            return
        y_pred_weights, y_pred_bias = _get_last_layer_weights(model_ckpt_path)
        metric_kwargs.update({
            "y_pred_weights": y_pred_weights,
            "y_pred_bias": y_pred_bias
            })

    if ("probe" in metric_name) or ("cav" in metric_name) or (
        "con" in metric_name and (("icon" not in metric_name) and ("conditional" not in metric_name))
        ) or ("mi" in metric_name) : 
        for name in YC_names:
            assert name in cov_pred_types, f"[ERROR][DeepRepVizBackend][compute_metric({metric_name})] \
pred_types for covariate '{name}' not found in {cov_pred_types}."
        metric_kwargs.update({"pred_types": cov_pred_types})
    
    if ("icon" in metric_name):
        metric_kwargs.update({"y_name": y_name})
        # print info that the ICON vectors are being saved
        if ('save_icon_vecs' in metric_kwargs) and (metric_kwargs['save_icon_vecs']!=False) and verbose>0:
            print(f"[INFO][DeepRepVizBackend][compute_metric({metric_name})]\
Saving the ICON vectors at {metric_kwargs['save_icon_vecs']}")

    start_time = time.time()
    # result is a dict of {yc_name: score, ...}
    results_dict = metric_fn(
                    H_l, YC=YC, 
                    YC_names=YC_names,
                    **metric_kwargs)
    runtime = time.time() - start_time
    if verbose>0:
        print(f"[INFO][DeepRepVizBackend][compute_metric({metric_name})] called with \
(H_l.shape={H_l.shape}, YC.shape={YC.shape}) \
finished computing in {int(runtime//60)}m:{int(runtime%60)}s")

    if isinstance(results_dict, dict):
        # add runtime to the results_dict
        results_dict['_runtime'] = runtime
        # results_dict = _add_relativized_relevance(results_dict)
        return keys_to_return, metric_name, results_dict
    # if the metric_fn returns multiple metric dicts (as tuples) instead of 1 dict
    # then flatten it and update the keys_to_return
    elif isinstance(results_dict, (list,tuple)):
        results_dict_list = []
        
        # HACK for toybrains simulation studies
        metric_name_prefix = metric_name
        metric_name_setting = ''
        if '-' in metric_name: 
            metric_name_prefix, metric_name_setting = metric_name.split('-', 1)
            metric_name_setting = '-'+metric_name_setting

        for metric_append, results_dict_i in results_dict:
            results_dict_i['_runtime'] = runtime
            # results_dict_i = _add_relativized_relevance(results_dict_i)
            # this is a HACK for con_score() that returns 3 metrics at once
            results_dict_list.append((keys_to_return, f'{metric_name_prefix}_{metric_append}{metric_name_setting}', results_dict_i))
        return results_dict_list
    else:
        raise ValueError(f"metric_fn={metric_fn} returned an unexpected result format ={results_dict}")


# def _add_relativized_relevance(results_dict):
#     # convert relevance values to relative relevance ratios for all metrics
#     relative_scores = {}
#     for k, v in results_dict.items():
#         if 'relevance' in k:
#             k_relative = f'relative_{k}'
#             relevance = results_dict[k]
#             # drop the key 'unexplained' if it exists
#             relevance = {k: v for k, v in relevance.items() if k.lower() != 'unexplained'} 
#             # convert the relevance values to relative relevance ratios
#             total = sum(relevance.values())
#             if total > 0:
#                 relative_scores[k_relative] = {k: v/total for k, v in relevance.items()}
#             else:
#                 relative_scores[k_relative] = {k: 0.0 for k in relevance.keys()}
#     # update the results_dict with the newly computed relative scores
#     results_dict.update(relative_scores)
#     return results_dict

##############################   ICON    ########################################

def compute_icon(H_l, YC, YC_names, y_name='lbl_y',
                save_per_comp_loadings=False,
                save_icon_vecs='',
                n_components_tol=None, max_components=None,
                max_iter=None, tol=None, **kwargs):
    ''' Operationalizes the ICON transform to generate a kind of feature importance scores for each covariate in YC called ICON contribution ratios

    The four ICON constructor hyperparameters are forwarded here so callers can reach them via
    `metrics_kwargs={'icon': dict(...)}`. Previously this function hard-coded `ICON(verbose=...)`,
    so `n_components_tol` and `max_components` were unreachable from any experiment script and
    silently stayed at their library defaults. That mattered: `n_components_tol=0.01` is applied to
    the *incremental* `var_exp_xy`, whose denominator ||X'Y||^2_F grows with the number of concepts,
    so the fixed 1% floor tightens as q grows and stops ICON at only 2-4 components for q=20-100
    (measured across 270 saved tensors_icon.h5). That leaves a rank-<=4 concept-mediated model being
    compared against the full-rank-q linear baselines.

    Passing None (the default for all four) leaves ICON's own default in place, so this signature
    change alone does not alter any stored number.
    '''
    results = {}
    # throw exception if there are nan values in YC
    nans_in_YC = np.isnan(YC).sum(axis=0)
    for ci_name, nans_in_ci in zip(YC_names, nans_in_YC):
        if nans_in_ci > 0:
            raise ValueError(f"Covariate '{ci_name}' contains {nans_in_ci} NaN values. Please remove or impute them before computing the ICON metric.")
    # only pass through what the caller explicitly set, so ICON's defaults stay authoritative
    icon_kwargs = {k: v for k, v in dict(n_components_tol=n_components_tol,
                                         max_components=max_components,
                                         max_iter=max_iter, tol=tol).items() if v is not None}
    icon_obj = ICON(verbose=kwargs.get('verbose', 0), **icon_kwargs)
    icon_obj.fit(H_l, y=YC)
    results["relevance"] = icon_obj.compute_icon_relevance(YC_names)
    print(f"[INFO][DeepRepVizBackend][compute_icon] ICON results: {results['relevance']}")
    
    # check that results have all YC_names + 1 more additional key 'unexplained'
    assert set(results["relevance"].keys()) == set(YC_names).union(set(['unexplained'])), \
        f"ICON relevance results keys {results['relevance'].keys()} do not match expected keys {set(YC_names).union(set(['unexplained']))}"
    # if requested, save the ICON scores (H_l projected onto the PLS space)
    if isdir(save_icon_vecs):
        h5_file = join(save_icon_vecs, 'tensors_icon.h5')
        with h5py.File(h5_file, 'w') as f:
            # save the projection of H_l onto the ICON basis vectors as 'act'
            X_icon = icon_obj.transform(H_l)
            f.create_dataset('acts', data=X_icon)
            # f.create_dataset('x_scores', data=icon_obj._x_scores)
            # f.create_dataset('y_scores', data=icon_obj._y_scores)
            f.create_dataset('total_effects', data=icon_obj.total_effects_)
            f.create_dataset('y_rotations', data=icon_obj.y_rotations_)
            f.create_dataset('x_rotations', data=icon_obj.x_rotations_)
            f.create_dataset('x_loadings', data=icon_obj.x_loadings_)
            f.create_dataset('y_loadings', data=icon_obj.y_loadings_)
            f.create_dataset('var_exp_xk', data=icon_obj.var_exp_x)
            f.create_dataset('var_exp_yk', data=icon_obj.var_exp_y)
            f.create_dataset('var_exp_xyk', data=icon_obj.var_exp_xy)
            # Per-component relevance (paper Eq. 7: beta_i^2 * ||gamma_li||^2 * Var(c~_i) / Var(H_l)),
            # i.e. the same quantity compute_icon_relevance() sums across components to build
            # 'unexplained' in results["relevance"] above -- persisted per-component (rather than
            # only its cross-component sum) so plotting code can use it as the entanglement plot's
            # ceiling and get numbers that agree with the layer-wise relevance bar chart. This is
            # NOT the same as var_exp_xk (which includes the inner-relation residual epsilon_i).
            f.create_dataset('icon_relevance', data=icon_obj.icon_relevance_)
            # save the yc_names as the attributes of the h5 file
            f.attrs['yc_names'] = YC_names

    return results

#####################################     coef & SHAP       #######################################


def _standardize_H(H_l):
    """Dimension-wise standardization of the representation.

    The ground truth these metrics are scored against is defined on a dimension-wise standardized
    H (gt_var_stats.standardize_self, the STD convention, which mirrors what icon.py's PLS fit
    does internally via _center_scale_xy). The regression-family metrics below used to fit on raw
    H_l, so part of their measured error was a preprocessing mismatch rather than a difference in
    method. Applying it here puts coef/shap/r2_marginal/r2_conditional on the same footing as ICON,
    the probe/CAV family, and the ground truth itself.

    A side effect worth knowing: with every dimension at unit variance, r2_score's
    'variance_weighted' and 'uniform_average' multioutput conventions coincide exactly, which
    removes a latent inconsistency in compute_r2_conditional (see its own note).
    """
    H = np.asarray(H_l, dtype=np.float64)
    H = H.reshape(len(H), -1)
    return StandardScaler().fit_transform(H)


def compute_coef(H_l, YC, YC_names, **kwargs):
    """
    Computes the linear decomposition of the input data H_l with respect to the covariates YC
    using the standardized coefficients of the linear regression model.
    
    Parameters:
    - H_l: array-like of shape (n_samples,), the target variable (σ⁻¹(ŷ)).
    - YC: array-like of shape (n_samples, n_covariates), the predictors.
    - YC_names: list of str, names of the covariates (must match columns in YC).
    
    Returns:
    - results: dict of covariate names and their respective importance ratios.
    """
    results = {}

    # Standardize predictors
    scaler = StandardScaler()
    YC_scaled = scaler.fit_transform(YC)
    # Standardize the representation dimension-wise too, matching the convention the ground truth
    # is defined on (gt_var_stats.standardize_self / icon.py's _center_scale_xy). Without it the
    # summed |beta| below is dominated by whichever activation dimensions have the largest scale,
    # which is an artifact of the layer's arbitrary output scaling rather than concept relevance.
    H_l = _standardize_H(H_l)

    # Fit full linear model
    model = LinearRegression()
    model.fit(X=YC_scaled, y=H_l)
    # Coefficient-based contributions
    abs_coefs = np.abs(model.coef_)
    # if H_l is more than 1D then sum the absolute coefficients across all dimensions
    if H_l.ndim > 1 and abs_coefs.ndim > 1:
        abs_coefs = np.sum(abs_coefs, axis=0)

    results['relevance'] = dict(zip(YC_names, abs_coefs.tolist()))
    # # Normalize coefficients using their sum
    # assert abs_coefs.ndim == 1, f"abs_coefs.shape={abs_coefs.shape} should finally be reduced 1D to compute contribution ratios"
    # coef_total = np.sum(abs_coefs)
    # coef_ratios = abs_coefs / coef_total if coef_total != 0 : np.zeros_like(abs_coefs)
    # # print(f'[DDD] H_l.shape={H_l.shape} YC.shape={YC.shape} \t\t model.coef_.shape={model.coef_.shape}, abs_coefs.shape={abs_coefs.shape}  coef_total={coef_total} \t abs_coefs={abs_coefs}')

    # # Compose results
    # results['relative_relevance'] = dict(zip(YC_names, coef_ratios))
    return results



def _lmg_sufficient_stats(C, H):
    """Sufficient statistics for the multivariate R^2 game.

    With A = C'C, B = C'H and M = BB', the variance explained by any coalition S is
        ||H_hat_S||_F^2 = tr(A_SS^-1 M_SS),
    where H_hat_S is the projection of H onto the columns of C indexed by S. A and M are both
    q x q, so the game depends on the representation ONLY through M: every coalition evaluation
    after this point is O(|S|^3) with no dependence on n or p, and nothing larger than q x q is
    ever materialised (which is also what keeps the 8192-dim layers cheap).
    """
    A = C.T @ C
    B = C.T @ H
    M = B @ B.T
    total = float((H ** 2).sum())
    q = A.shape[0]
    # numerical guard only -- C can be rank-deficient at small n or with duplicated concepts
    A = A + (1e-8 * np.trace(A) / q) * np.eye(q)
    return A, M, total


def compute_shap(H_l, YC, YC_names, n_perm=1000, seed=0, **kwargs):
    """Shapley (LMG) decomposition of the multivariate R^2 game.

    Returns each concept's average marginal contribution to the share of total representation
    variance explained, averaged over random orderings of the concepts. This is Grömping's LMG
    ("lmg" / Shapley regression) generalised from a scalar response to the p-dimensional
    representation H_l, i.e. the genuine average-over-orderings decomposition that fairly
    redistributes variance shared between correlated concepts. Sum over concepts equals the R^2
    of the full model (Shapley efficiency), and 'unexplained' = 1 - R^2_full closes the budget.

    NOTE: this REPLACES a previous implementation built on shap.LinearExplainer. For a
    linear model the interventional Shapley value has the exact closed form
    phi_k(x) = beta_k (x_k - E[x_k]), so with standardized predictors that implementation reduced
    to E|x_k| * sum_j |beta_jk| -- the L1 norm of the same coefficient column that compute_coef
    already reports, times a per-concept constant fixed by the concept's marginal shape. It
    therefore never averaged over orderings and never redistributed shared variance, despite
    being described as an LMG decomposition. Measured on a production checkpoint, the old metric
    sat at TV distance 0.033 from compute_coef (i.e. effectively the same baseline); this
    implementation sits at 0.330.

    Estimator: Monte-Carlo over `n_perm` random orderings, drawn in antithetic pairs (each
    permutation and its reverse) which halves the variance at no extra cost. Each ordering is
    walked with a rank-one Schur update of A_S^-1, making a full permutation O(q^3) rather than
    the O(q^4) of a solve-per-step loop -- this is what keeps the q=100 ablation setting to
    ~2 seconds instead of minutes.

    Parameters:
    - H_l: array-like of shape (n_samples, n_units), the representation.
    - YC: array-like of shape (n_samples, n_covariates), the concepts/predictors.
    - YC_names: list of str, names of the covariates (must match columns in YC).
    - n_perm: int, number of random orderings sampled (rounded down to an even number).
    - seed: int, seed for the ordering sampler.

    Returns:
    - results: dict with key 'relevance' mapping each covariate name to its Shapley share of
      total representation variance, plus an 'unexplained' key holding 1 - R^2_full.
    """
    results = {}

    # Standardize predictors AND the representation. H_l is standardized dimension-wise to match
    # the convention the ground truth is defined on (gt_var_stats.standardize_self, the same rule
    # icon.py's _center_scale_xy applies) -- without it the Frobenius-norm game is dominated by
    # whichever activation dimensions happen to have the largest scale.
    YC_scaled = StandardScaler().fit_transform(YC)
    H = StandardScaler().fit_transform(np.asarray(H_l, dtype=np.float64).reshape(len(H_l), -1))

    A, M, total = _lmg_sufficient_stats(YC_scaled, H)
    q = A.shape[1]

    rng = np.random.default_rng(seed)
    phi = np.zeros(q)
    n_pairs = max(1, int(n_perm) // 2)

    for _ in range(n_pairs):
        base = rng.permutation(q)
        # antithetic pair: each ordering and its reverse
        for perm in (base, base[::-1]):
            idx = []
            A_inv = np.zeros((0, 0))
            for k in perm:
                k = int(k)
                if not idx:
                    alpha = A[k, k]
                    delta = M[k, k] / alpha
                    A_inv = np.array([[1.0 / alpha]])
                else:
                    a = A[np.ix_(idx, [k])][:, 0]
                    m = M[np.ix_(idx, [k])][:, 0]
                    u = A_inv @ a
                    s = A[k, k] - a @ u          # Schur complement
                    M_S = M[np.ix_(idx, idx)]
                    delta = (u @ M_S @ u - 2.0 * (u @ m) + M[k, k]) / s
                    # bordered rank-one update of the inverse for the grown coalition
                    A_inv = np.block([[A_inv + np.outer(u, u) / s, (-u / s).reshape(-1, 1)],
                                      [(-u / s).reshape(1, -1), np.array([[1.0 / s]])]])
                phi[k] += delta
                idx.append(k)

    phi /= (n_pairs * 2)
    phi /= total  # shares of total representation variance

    relevance = dict(zip(YC_names, phi.tolist()))
    # Shapley efficiency: the shares sum to R^2 of the full model, so the remainder is the share
    # of representation variance no linear combination of the supplied concepts explains.
    relevance['unexplained'] = float(1.0 - phi.sum())
    results['relevance'] = relevance

    return results


#######################################     R² decompositions       #######################################

def compute_r2_conditional(H_l, YC, YC_names, **kwargs):
    """
    Computes the linear decomposition of the input data H_l with respect to the covariates YC
    using R²-based decomposition by subtracting the variance explained by a full model H_l ~ YC with
    the variance explained by a model without a particular covariate H_l ~ YC/c_k .
    r2_drop(c_k) = r2_full - r2_full/c_k 

    Parameters:
    - H_l: array-like of shape (n_samples,), the target variable (σ⁻¹(ŷ)).
    - YC: array-like of shape (n_samples, n_covariates), the predictors.
    - YC_names: list of str, names of the covariates (must match columns in YC).
    
    Returns:
    - results: dict of covariate names and their respective importance ratios.
    """
    results = {}

    # Standardize predictors
    scaler = StandardScaler()
    YC_scaled = scaler.fit_transform(YC)
    # Standardize the representation dimension-wise (see _standardize_H). Beyond matching the
    # ground truth's convention, this makes the two r2_score calls below directly comparable:
    # full_r2 uses the default 'uniform_average' while the reduced models use
    # 'variance_weighted', and on raw H with heterogeneous per-dimension scales those two
    # aggregations disagree enough that full_r2 - reduced_r2 goes negative for EVERY covariate,
    # gets clipped to 0, and the metric returns an all-zero (degenerate) profile. That was
    # happening on 17.4% of stored default-setting rows. At unit variance per dimension the two
    # conventions coincide identically, so the subtraction is well-posed.
    H_l = _standardize_H(H_l)

    # Fit full linear model
    model = LinearRegression()
    model.fit(YC_scaled, H_l)
    full_r2 = r2_score(H_l, model.predict(YC_scaled))

    # R²-based decomposition
    r2_drops = []
    for i in range(YC_scaled.shape[1]):
        YC_reduced = np.delete(YC_scaled, i, axis=1)
        model_reduced = LinearRegression()
        model_reduced.fit(YC_reduced, H_l)
        reduced_r2 = r2_score(H_l, model_reduced.predict(YC_reduced), 
                                multioutput='variance_weighted',
                                force_finite=True)
        r2_drop = full_r2 - reduced_r2
        if  r2_drop < 0: r2_drop=0
        r2_drops.append(r2_drop)
    # save the R² decomposition as the raw results
    results['relevance'] = dict(zip(YC_names, r2_drops))
    return results


def compute_r2_marginal(H_l, YC, YC_names, **kwargs):
    """
    Computes the linear decomposition of the input data H_l with respect to the covariates YC
    using R²-based decomposition by subtracting the variance explained by a model H_l ~ \beta_1.c_k + \beta_0 with
    the variance explained by a null model H_l ~ \beta_0.
    r2_gain(c_k) = r2(c_k + int) - r2(int)

    Parameters:
    - H_l: array-like of shape (n_samples,), the target variable (σ⁻¹(ŷ)).
    - YC: array-like of shape (n_samples, n_covariates), the predictors.
    - YC_names: list of str, names of the covariates (must match columns in YC).
    
    Returns:
    - results: dict of covariate names and their respective importance ratios.
    """
    results = {}

    # Standardize predictors
    scaler = StandardScaler()
    YC_scaled = scaler.fit_transform(YC)
    # Standardize the representation dimension-wise (see _standardize_H), matching the ground
    # truth's convention and the sibling regression metrics. null_r2 is 0 either way here (an
    # intercept-only fit predicts the per-dimension mean), so this changes the per-covariate
    # gains rather than the baseline.
    H_l = _standardize_H(H_l)

    # Fit null linear model with just the intercept
    model = LinearRegression(fit_intercept=False)
    dummy_intercept = np.ones((YC_scaled.shape[0], 1))
    model.fit(dummy_intercept, H_l)
    H_l_pred = model.predict(dummy_intercept)
    null_r2 = r2_score(H_l, H_l_pred)

    # R²-based decomposition
    r2_gains = []
    for i in range(YC_scaled.shape[1]):
        YC_i = YC_scaled[:, i].reshape(-1, 1)
        model_gained = LinearRegression(fit_intercept=True)
        model_gained.fit(YC_i, H_l, )
        H_l_pred_i = model_gained.predict(YC_i)
        r2 = r2_score(H_l, H_l_pred_i, 
                      multioutput='variance_weighted',
                      force_finite=True)
        r2_gain = r2 - null_r2
        # if r2_gain is negative then set it to 0
        if r2_gain>0:
            r2_gains.append(r2_gain)
        else:
            r2_gains.append(0)
    # save the R² decomposition as the raw relevance results
    results['relevance'] = dict(zip(YC_names, r2_gains))
    return results




###############################    distance Correlation & Mutual Information     ###########################################

def compute_dcor(H_l, YC, YC_names, **kwargs):
    results = {}
    # for each covariate in YC compute the distance correlation with H_l separately
    for y, y_name in zip(YC.T, YC_names):
        y = y.reshape(-1, 1)
        assert (H_l.shape[0] == y.shape[0]), f"the shape of the activations and covariates should be (N, D) and (N, 1)\
    respectively but they are {H_l.shape} and {y.shape} respectively"
        dcor_score = dcor.distance_correlation_sqr(H_l, y)
        results[y_name] = float(dcor_score)
    return {'relevance': results}


def compute_mi(H_l, YC, YC_names, pred_types, **kwargs):
    results = {}
    for y, y_name in zip(YC.T, YC_names):
        pred_type = pred_types[y_name]
        if pred_type in ["classif_binary", "classif"]:
            mi = mutual_info_classif(H_l, y.ravel())
        else:
            mi = mutual_info_regression(H_l, y.ravel())
        # print(YC_names, mi, np.max(mi), np.mean(mi), np.median(mi), np.min(mi))
        # TODO find another metric that gives a single value of MI rather than 1 value per feature
        results[y_name] = float(np.mean(mi))
    return {'relevance': results}

###########################################################################################################
#######################################       Probes      #################################################

@ignore_warnings(category=ConvergenceWarning)
def compute_lin_probe(H_l, YC, YC_names, 
                      pred_types, **kwargs):
    """ Fit a linear probe model f_p : H_l -> c_k 
    for each covariate c_k in YC and return the accuracy of the probe model."""
    return _compute_probe('lr', H_l, YC, YC_names, pred_types, **kwargs)


@ignore_warnings(category=ConvergenceWarning)
def compute_svm_probe(H_l, YC, YC_names, 
                      pred_types, **kwargs):
    """ Fit a linear SVM probe model f_p : H_l -> c_k
    for each covariate c_k in YC and return the accuracy of the probe model."""
    return _compute_probe('svm', H_l, YC, YC_names, pred_types, **kwargs)

# adapted from https://github.com/frederikpahde/medical-ai-safety/tree/main
@ignore_warnings(category=ConvergenceWarning)
def _compute_probe(model_type, H_l, YC, YC_names,
                    pred_types, n_jobs=None, **kwargs):
    """ Fit a probe model f_p : H_l -> c_k for each covariate c_k in YC and return the accuracy of the probe."""
    if n_jobs is None: n_jobs = N_JOBS_MODEL_FITS
    # Pre-fit scaler+PCA once on the full H_l (target-independent) to avoid re-fitting per covariate × fold.
    # We use the full data here for the transformer fit (slightly optimistic but avoids 17×3=51 redundant SVDs per layer).
    # Probe VarianceThreshold first to get the actual post-VT feature count before setting n_components.
    n_feat_after_vt = int(VarianceThreshold(threshold=1e-8).fit(H_l).get_support().sum())
    n_pca = max(1, min(256, n_feat_after_vt - 1, H_l.shape[0] - 1))
    svd_solver = 'randomized' if n_pca < n_feat_after_vt else 'full'
    pretransform = Pipeline([
        ('var',        VarianceThreshold(threshold=1e-8)),
        ('scaler_std', StandardScaler(with_mean=kwargs.get('H_zero_mean', True),
                                      with_std=(kwargs.get('H_scale', 'std') == 'std'))),
        ('pca',        PCA(n_components=n_pca, svd_solver=svd_solver)),
    ])
    H_l_reduced = pretransform.fit_transform(H_l)
    # for each c_k covariate in YC fit a model f_p : H_l -> c_k parallely
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_probe)(H_l_reduced, ck, ck_name,
                            model_type=model_type,
                            pred_type=pred_types[ck_name],
                            skip_pretransform=True,   # PCA/scaler already applied above
                            **kwargs
                            ) for ck, ck_name in zip(YC.T, YC_names))
    # collect the accuracies into a dict
    return {'relevance': dict(results)}


@ignore_warnings(category=ConvergenceWarning)
def _fit_probe(
            H_l, ck, ck_name,
            model_type="lr",
            pred_type="classif_binary",
            H_zero_mean=True,
            H_scale='std',
            hyperparam_gridsearch=False,
            n_cv_folds=3,
            skip_pretransform=False,  # set True when caller has already applied scaler+PCA
            **kwargs
            ):
    # sanity check for arguments
    model_type = model_type.lower()
    supported_model_types = ['lr', 'svm']
    assert model_type in supported_model_types, f"\
Currently supported model types are {supported_model_types} but given {model_type}."
    pred_type = pred_type.lower()
    assert pred_type in ['classif_binary', 'classif', 'regression'], f"\
Currently supported pred_types are ['classif_binary', 'classif', 'regression'] but given {pred_type}."
    assert H_scale in ['std', 'max', ''] or H_scale is None, f"Supported H_scale are 'std' or '' (no scaling) but requested '{H_scale}'."
    # sanity check for data shapes
    ck = ck.reshape(-1,)
    assert (H_l.shape[0] == ck.shape[0]), f"the shape of the activations and covariates should be (N, D) and (N, 1)\
    respectively but they are {H_l.shape} and {ck.shape} respectively"
    if np.unique(ck).size <= 1:
        # if ck has only one unique value then return 0 accuracy
        print(f"[ERROR][_fit_probe] Covariate '{ck_name}' has only one unique value. Returning accuracy 0.")
        return ck_name, 0.0

    ### Select the right Model and hyperparameters
    hyperparam_search = [10**i for i in [-1,0,1,2]]

    if model_type=='lr':
        if 'classif' in pred_type:
            # regularization strength C heuristic: C = 10 * n_samples / n_features # For 1k / 100k = 0.1
            C_heuristic = max(0.001, 10*H_l.shape[0] / H_l.shape[1])
            # lbfgs: faster than saga for dense data with n<10k; supports multiclass natively
            model = LogisticRegression(fit_intercept=True, max_iter=1000, C=C_heuristic, solver='lbfgs',
                                        n_jobs=1)
            cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=0)
            if hyperparam_gridsearch: param_grid = {"C": hyperparam_search}
        elif 'regression' in pred_type:
            alpha_heuristic = min(1000, H_l.shape[1] / (10*H_l.shape[0])) # heuristic for alpha = n_features / (10 * n_samples) capped at 1000 # For 4k / 1k = 100
            model = Ridge(fit_intercept=True, solver='auto', alpha=alpha_heuristic) # solver 'lsqr' is more stable for ill-conditioned problems than the default 'auto'
            cv = KFold(n_splits=n_cv_folds, shuffle=True, random_state=0)
            if hyperparam_gridsearch: param_grid = {"alpha": hyperparam_search}

    elif model_type=='svm': # TODO test on real-world data
        if 'classif' in pred_type:
            model = LinearSVC(random_state=0, fit_intercept=True, max_iter=200)
            cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=0)
            if hyperparam_gridsearch: param_grid = {"C": hyperparam_search}
        elif 'regression' in pred_type:
            model = LinearSVR(random_state=0, fit_intercept=True)
            cv = KFold(n_splits=n_cv_folds, shuffle=True, random_state=0)
            if hyperparam_gridsearch: param_grid = {"C": hyperparam_search}

    else:
        raise NotImplementedError()
    
    # create a sklearn pipeline
    pipeline_steps = []
    if not skip_pretransform:
        # (a) drop features with zero variance or constant values
        pipeline_steps.append(('var', VarianceThreshold(threshold=1e-8)))
        # (b) standardize the inputs
        pipeline_steps.append(('scaler_std', StandardScaler(with_mean=H_zero_mean, with_std=(H_scale=='std'))))
        if H_scale=='max':
            pipeline_steps.append(('scaler_max', MaxAbsScaler()))
        # (c) apply PCA to reduce dimensionality; probe VT output shape to set n_components safely
        n_feat_after_vt = int(VarianceThreshold(threshold=1e-8).fit(H_l).get_support().sum())
        if n_feat_after_vt == 0:
            # at very small n_samples a whole activation layer can appear constant over the subsample
            # (no feature survives the variance threshold) -- the 'var' pipeline step would otherwise
            # raise ValueError("No feature in X meets the variance threshold"); there's nothing to probe.
            print(f"[WARN][_fit_probe] No feature in H_l (shape={H_l.shape}) has variance above 1e-8 -- \
covariate '{ck_name}' is unprobeable at this sample size. Returning accuracy 0.")
            return ck_name, 0.0
        n_pca = min(256, n_feat_after_vt - 1, H_l.shape[0] - 1)
        svd_solver = 'randomized' if n_pca < n_feat_after_vt else 'full'
        pipeline_steps.append(('pca', PCA(n_components=n_pca, svd_solver=svd_solver)))
    # (d) finally add the model
    pipeline_steps.append(('model', model))
    pipeline = Pipeline(steps=pipeline_steps)
    
    ### Fit the model with N-fold CV  # print(f'[D] _fit_probe(model_type={model_type}, pred_type={pred_type}) coefs.shape={coefs.shape} intercept.shape={intercept.shape}')
    # Single-class guard: classifier probes are undefined when only one class is present
    if pred_type in ('classif_binary', 'classif') and len(np.unique(ck)) < 2:
        return [0.0]
    # Cross-validation loop (done here manually to allow custom scorer)
    scores = []  # Store metric for each fold
    for train_idx, val_idx in cv.split(H_l, ck):
        Hl_train, Hl_val = H_l[train_idx], H_l[val_idx]
        ck_train, ck_val = ck[train_idx], ck[val_idx]
        # Fit
        with warnings.catch_warnings(action="ignore"):
            if len(np.unique(ck_train)) < 2:  # skip folds with single class
                scores.append(0.0)
                continue
            if (not skip_pretransform) and Hl_train.var(axis=0).max() < 1e-8:
                # no feature has any variance within this fold's training subset -- can happen at small n
                # where a CV fold ends up with very few samples, even if the full H_l passed the earlier
                # variance check. The pipeline's VarianceThreshold(threshold=1e-8) step would otherwise
                # raise ValueError("No feature in X meets the variance threshold"), so skip this fold instead.
                scores.append(0.0)
                continue
            if hyperparam_gridsearch: # TODO test this
                gs = GridSearchCV(clf, param_grid, cv=n_cv_folds, n_jobs=n_cv_folds)
                gs.fit(Hl_train, ck_train)
                clf = gs.best_estimator_
            else:
                clf = pipeline.fit(Hl_train, ck_train)

        # Compute metric on validation fold
        ck_pred = clf.predict(Hl_val)
        if pred_type == 'regression': # compute R² accuracy
            score_fold = r2_score(ck_val, ck_pred, force_finite=True)
        elif pred_type in ['classif_binary', 'classif']: # compute cohen's kappa score
            score_fold = cohen_kappa_score(ck_val, ck_pred)
        else:
            raise ValueError(f"Unsupported pred_type: {pred_type}. Supported types are ['classif_binary', 'classif', 'regression'].")
        # force negative accuracies (for R² scores it means overfitting and for kappa it means worse than random) to zero  
        if score_fold < 0.: score_fold = 0.0
        scores.append(score_fold)

    # Average across folds
    acc = np.mean(scores)
    acc_std = np.std(scores)  

    return ck_name, acc

#####################################         CAV Scores         ################################################
@ignore_warnings(category=ConvergenceWarning)
def compute_tcav(H_l, YC, YC_names, 
                pred_types, 
                grads, save_cav_vecs='',
                **kwargs):
    """ Fit a linear probe model f_p : H_l -> c_k 
    for each covariate c_k in YC and return the accuracy of the probe model."""
    return fit_tcav('lr', H_l, YC, YC_names, pred_types, grads=grads, save_cav_vecs=save_cav_vecs, **kwargs)
def compute_tcav_svm(H_l, YC, YC_names, 
                pred_types, 
                grads, save_cav_vecs='',
                **kwargs):
    """ Fit a linear SVM probe model f_p : H_l -> c_k
    for each covariate c_k in YC and return the accuracy of the probe model."""
    return fit_tcav('svm', H_l, YC, YC_names, pred_types, grads=grads, save_cav_vecs=save_cav_vecs, **kwargs)
def compute_tcav_pattern(H_l, YC, YC_names, 
                pred_types, 
                grads, save_cav_vecs='',
                **kwargs):
    """ Use covar/var(y) f_p : H_l -> c_k for each covariate c_k in YC and return the accuracy of the probe model."""
    return fit_tcav('pattern', H_l, YC, YC_names, pred_types, grads=grads, save_cav_vecs=save_cav_vecs, **kwargs)


def fit_tcav(model_type, 
            H_l, YC, 
            YC_names, pred_types, 
            grads, #tcav_significance=0.05,
            n_cav_permutes=20, save_cav_vecs='',
            **kwargs):
    """ Fit a probe model f_p : H_l -> c_k for each covariate c_k in YC and compute the TCAV using the CAV vectors"""
    # print(f"[DEBUG][fit_tcav] Called with H_l.shape={H_l.shape}, YC.shape={YC.shape}, grads.shape={grads.shape}, n_cav_permutes={n_cav_permutes}")
    if grads is None: # Grads = [n x p] matrix
        raise ValueError("To compute TCAV, the gradients of the output w.r.t. the layer activations must be provided as 'grads' argument.")
    # check that the splits are not larger than the number of samples/100, to ensure enough samples per split
    n_samples = H_l.shape[0]
    if n_cav_permutes > n_samples:
        print(f"[WARN][fit_tcav] Requested n_cav_permutes={n_cav_permutes} is too large for the number of samples={n_samples}. \
Reducing n_cav_permutes to n_samples={n_samples//100} to ensure there's atleast 100 samples per split.")
        n_cav_permutes = max(2, n_samples // 100)
    # for each ck create 'n_cav_permutes' sample subsets randomly
    cav_runs = []
    for ck, ck_name in zip(YC.T, YC_names):
        # create 'n_cav_permutes' independent random splits of the data 
        # use stratified sampling on the outcome
        # if outcome is continuous then create bins for stratification

        H_l_masked = H_l.copy()
        # bin whenever the *actual* subsample looks continuous to sklearn, not only when pred_types[ck_name]
        # says 'regression' -- pred_types is a fixed per-covariate label computed once, but StratifiedKFold
        # below needs a binary/multiclass target, and e.g. a many-valued 'cont' covariate subsampled down to
        # a handful of unique values can still fail type_of_target()=='continuous' checks either way
        if pred_types[ck_name] == 'regression' or type_of_target(ck) not in ('binary', 'multiclass'):
            # if continuous then make it classif_binary using extreme values
            # First make bin it into 3 quantile bins and then drop the middle quantile and use only the extreme quantiles as classes
            ck_bins = pd.qcut(ck, q=3, duplicates='drop', labels=False)
            # drop the middle quantile
            mask = (ck_bins != 1)
            ck_bins = ck_bins[mask]
            ck = ck[mask]
            H_l_masked = H_l_masked[mask]
            # change to binary labels 0 and 1
            ck = (ck_bins > 1).astype(int)
            pred_types[ck_name] = 'classif_binary'
        
        # ['classif_binary', 'classif']
        ck_strata = ck
        # cap n_cav_permutes to this covariate's smallest class size: class balance varies per covariate,
        # so the n_samples-based check above (which only guards the *total* sample count) is not enough --
        # e.g. at n=25 total samples a 20-way StratifiedKFold can still fail if one class has <20 members.
        min_class_count = np.min(np.unique(ck_strata, return_counts=True)[1])
        if min_class_count < 2:
            # StratifiedKFold needs >=2 splits and >=1 sample per class per split, i.e. >=2 members in the
            # smallest class -- below that there's no valid split, so skip this covariate at this sample size
            print(f"[WARN][fit_tcav] Covariate '{ck_name}' has a class with only {min_class_count} member(s) \
at n_samples={H_l_masked.shape[0]}. Skipping TCAV for this covariate at this sample size.")
            continue
        n_cav_permutes_ck = max(2, min(n_cav_permutes, min_class_count))
        skf = StratifiedKFold(n_splits=n_cav_permutes_ck, shuffle=True, random_state=0)
        for i, (_, subsample_idxs) in enumerate(skf.split(X=H_l_masked, y=ck_strata)):
            # print(f"[DEBUG][fit_tcav] cav{i} ({ck_name}): {len(subsample_idxs)} samples")
            cav_runs.append({
                'H_l': H_l_masked[subsample_idxs], 'ck': ck_strata[subsample_idxs],
                'ck_name': ck_name,
                'model_type': model_type, 'pred_type':  pred_types[ck_name],
                'H_zero_mean': kwargs.get('H_zero_mean', True),
                'H_scale': kwargs.get('H_scale', 'std'),
                'hyperparam_gridsearch': kwargs.get('hyperparam_gridsearch', False),
                'keys_to_return': (i),
            })

    # for each ck covariate in YC fit 'n_cav_permutes' models f_p : H_l -> c_k parallely on different independent splits
    results = Parallel(n_jobs=N_JOBS_MODEL_FITS)(
        delayed(_fit_one_cav)(**cav_run) for cav_run in cav_runs)

    # collect the CAV vectors into a dict of ck_name -> list of CAV vectors
    cavs_dict = {}
    accs_dict = {}
    for ck_name, _, cav, acc in results:
        if ck_name not in cavs_dict:
            cavs_dict[ck_name] = []
            accs_dict[ck_name] = []
        cavs_dict[ck_name].append(cav)
        accs_dict[ck_name].append(acc)

    tcav_means, tcav_pvals, ck_names = [], [], []
    for ck_name, cavs in cavs_dict.items():
        # print(f"[DEBUG][fit_tcav] Aggregating TCAV for '{ck_name}', num_cavs={len(cavs)}")
        tcavqs = []

        for i,cav in enumerate(cavs):
            ##### MAX: renormalize the cavs
            # cav = cav / (np.linalg.norm(cav, axis=-1, keepdims=True) + 1e-8)
            # (1) Sensitivity scores = grad (Δ y_hat(xi) / Δ H_l(xi)) * CAV # TCAV assumes
            sens_scores = np.dot(grads, cav.T).squeeze() # shape (n_samples, ) for binary or (n_samples, n_classes) for multiclass
            # NO sign realignment here -- see the history note below. The CAV's direction is
            # already well defined for every model_type: sklearn sorts `classes_` ascending, so
            # LogisticRegression/LinearSVC `coef_` points toward the HIGHER concept value, i.e.
            # the CAV means "increasing c_k" by construction, exactly as pattern-CAV does. Taking
            # the plain positive-fraction of the directional derivative is then the textbook
            # TCAV_Q, and it is centred on 0.5 for a concept with no real relationship.
            #
            # HISTORY (two successive bugs, both fixed -- do not reintroduce either):
            #  1. Originally this computed tcavq_pos AND tcavq_neg and took max(...), which maps
            #     BOTH a unanimously-positive and a unanimously-negative fold to exactly 1.0, so
            #     every concept scored 1.0 regardless of relevance.
            #  2. The first fix replaced that with `if np.mean(sens_scores) < 0: sens_scores =
            #     -sens_scores` before scoring. That is a POST-HOC SIGN SELECTION: it chooses the
            #     flip using the same sample it then measures, so the measured positive-fraction
            #     is pushed onto the majority side by construction and can only land above 0.5.
            #     Measured on the 22 by-construction-null (independent_null) concepts across all
            #     90 checkpoints -- 945 checkpoint-concept pairs, whose true TCAV_Q is 0.5 -- it
            #     gave mean 0.781 / 0.847 / 1.000 at layer3/4/5 with ZERO values at or below 0.5.
            # (2) TCAV_Q = (sens_scores > 0) / n
            tcavq = np.sum(sens_scores > 0.0, axis=0) / len(sens_scores)
                
            # print(f"[DEBUG][fit_tcav] sens
            tcavqs.append(tcavq)
            # print(f"[DEBUG][fit_tcav] tcavq (cav{i} ({ck_name}))={tcavq}, acc={accs_dict[ck_name][i]}")

        # HACK Handle multiclass case: choose the class with the highest TCAVQ and only report further stats on this one class
        if tcavqs[0].ndim >= 1: 
            # average across cavs first
            tcavqs_mean = np.mean(tcavqs, axis=0)  # shape (n_classes, )
            cls_best = np.argmax(tcavqs_mean)
            tcavqs = [tcavq[cls_best] for tcavq in tcavqs]
            # print(f"[DEBUG][fit_tcav] Multiclass detected for '{ck_name}'. Reporting TCAV for class {cls_best} with highest mean TCAVQ={tcavqs_mean[cls_best]:.4f}")
        # (3) Compute TCAV statistic using a 2-sided T-test against 0.5 ##### The concept can also be negatively relevant
        t_stat, p_val = ttest_1samp(tcavqs, popmean=0.5, alternative='two-sided') 
        # print(f"[DEBUG][fit_tcav] TCAVQ mean (({ck_name}))={np.mean(tcavqs):.4f}, p_val={p_val:.4f}")
        # store the CAV results
        tcav_means.append(np.mean(tcavqs))
        tcav_pvals.append(p_val)
        ck_names.append(ck_name)
     

    # Correct tcav_pvals to control the false discovery rate from multiple comparison with |YC| variables using Bonferroni correction (at p < α/m with m = 2)
    _, tcav_pvals_corr, _, _ = multipletests(tcav_pvals, alpha=0.001, method='bonferroni')
    tcav_pvals_corr = dict(zip(ck_names, tcav_pvals_corr.tolist()))
    # print(f"[DEBUG][fit_tcav]TCAVQ mean scaled ={tcav_means}, tcav_pvals_corr={tcav_pvals_corr}")
    
    # Rescale the TCAVQ means to [0,1], where 0.5 (chance sign-agreement) = no relevance and
    # either extreme (0.0 or 1.0) = full relevance. The measure is the SYMMETRIC deviation from
    # chance, |q - 0.5| / 0.5, not the one-sided (clip(q, 0.5, 1) - 0.5) / 0.5 used previously.
    #
    # THE SAME RESCALE IS USED FOR ALL THREE model_types, INCLUDING 'pattern'. This was checked
    # rather than assumed (round-3 B3): pattern-CAV's direction is fixed by cov(H_l, c_k) and the
    # lr/svm filter's by sklearn's ascending `classes_`, so both are sign-DETERMINED -- but
    # neither is sign-RESOLVED in the sense that would justify a one-sided measure. Measured raw
    # TCAV_Q over 1920 (fold x concept x checkpoint) values on real data:
    #     model_type  role               mean q   frac q>0.5
    #     lr          independent_null   0.489    0.48
    #     lr          confounder         0.765    0.81
    #     pattern     independent_null   0.484    0.48
    #     pattern     confounder         0.788    0.79
    # Both straddle 0.5 for real concepts (~20% of confounder folds fall BELOW 0.5, because
    # whether raising a concept raises or lowers the model output is a property of the concept,
    # not of the CAV estimator). A one-sided measure would map those folds to 0 for both methods
    # alike. There is therefore no principled basis for treating pattern-CAV differently, and it
    # is not treated differently. Cost of this choice, reported rather than tuned away:
    # tcav_pattern_mean's TVD worsened by 0.02-0.04 relative to the old one-sided clip.
    # Now that the CAV's sign is left alone (see fit_tcav's sensitivity loop above), a concept
    # whose increase DEcreases the model output scores q < 0.5 -- that is real relevance in the
    # negative direction, and the old one-sided clip mapped every such concept to exactly 0, i.e.
    # a false "irrelevant". The ground truth these are scored against is a variance share, which
    # is non-negative and direction-agnostic, so the symmetric magnitude is the correct match.
    # (The one-sided clip was only self-consistent while the sample-dependent sign flip above
    # guaranteed q >= 0.5; removing that flip without this change would bias against negatively
    # associated concepts.)
    tcav_means_scaled = [(np.abs(v - 0.5) / 0.5).item() for v in tcav_means]
    tcav_means = dict(zip(ck_names, tcav_means_scaled))

    ### Finally save CAVs if requested 
    if isdir(save_cav_vecs):
        cav_json_file = join(save_cav_vecs, f'cavs_{model_type}.json')
        # read existing results if available
        cav_vecs_out = {}
        if isfile(cav_json_file):
            try:
                with open(cav_json_file, 'r') as f:
                    cav_vecs_out = json.load(f)
            except json.JSONDecodeError:
                pass
        # update the new CAVs with the n(samples)-q(c_covariates) key
        cav_vecs_out[f'n{len(H_l)}-q{len(YC_names)-1}'] = { # convert each cav to list for json serialization{
            ck_name: [cav.tolist() for cav in cavs] for ck_name, cavs in cavs_dict.items()}

        # save the CAVs in the json file
        with open(cav_json_file, 'w') as f:
            json.dump(cav_vecs_out, f, indent=0)

    return [('mean', {'relevance': tcav_means}),
            ('p_values', {'relevance': tcav_pvals_corr})]



@ignore_warnings(category=ConvergenceWarning)
def _fit_one_cav(
            H_l, ck, ck_name,
            model_type="lr", pred_type="classif_binary",
            H_zero_mean=True, H_scale='std', hyperparam_gridsearch=False,
            keys_to_return=(0),
    ):
    # sanity check for arguments
    model_type = model_type.lower()
    supported_model_types = ['lr', 'svm', 'pattern']
    assert model_type in supported_model_types, f"\
[ERROR][_fit_one_cav] Currently supported model types for CAV computation are {supported_model_types} but given '{model_type}'."
    pred_type = pred_type.lower()
    assert pred_type in ['classif_binary', 'classif', 'regression'], f"\
[ERROR][_fit_one_cav] Currently supported pred_types are ['classif_binary', 'classif', 'regression'] but given {pred_type}."
    assert H_scale in ['std', 'max', ''] or H_scale is None, f"Supported H_scale are 'std' or '' (no scaling) but requested '{H_scale}'."
    # sanity check for data shapes
    ck = ck.reshape(-1,)
    assert (H_l.shape[0] == ck.shape[0]), f"[ERROR][_fit_one_cav] the shape of the activations and covariates should be (N, D) and (N, 1) \
    respectively but they are {H_l.shape} and {ck.shape} respectively"
    if np.unique(ck).size <= 1:
        print(f"[WARN][_fit_one_cav] the covariate '{ck_name}' has only one unique value {np.unique(ck)}. Cannot fit a model, returning zeros.")
        return ck_name, keys_to_return, np.zeros((1, H_l.shape[1])), 0.0
    if model_type != 'pattern' and H_l.var(axis=0).max() < 1e-8:
        # no feature has any variance in this H_l (can happen at small n / small q ablation-sweep
        # subsamples, even when the full activation layer isn't constant) -- the pipeline's
        # VarianceThreshold(threshold=1e-8) step would otherwise raise
        # ValueError("No feature in X meets the variance threshold"); mirrors the analogous guard
        # in _fit_probe() (same file) for the same underlying small-n edge case.
        print(f"[WARN][_fit_one_cav] No feature in H_l (shape={H_l.shape}) has variance above 1e-8 -- \
covariate '{ck_name}' is unprobeable at this sample size. Returning zeros.")
        return ck_name, keys_to_return, np.zeros((1, H_l.shape[1])), 0.0
        
    # if ck is string class labels then convert to integer labels
    if ck.dtype.type is np.str_ or ck.dtype.type is np.object_:
        le = LabelEncoder()
        ck = le.fit_transform(ck)

    # assert pred_type != 'regression', "Only classification CAVs are currently supported. First convert the continuous covariate into discrete (extreme) classes"
    ### Select the right Model and hyperparameters
    hyperparam_search = [10**i for i in [-1,0,1,2]]

    if model_type=='lr':
        if 'classif' in pred_type:
            model = LogisticRegression(fit_intercept=True, max_iter=200, C=1.0, solver='liblinear') 
            if hyperparam_gridsearch: param_grid = {"C": hyperparam_search}
        elif 'regression' in pred_type: # for BR CAV
            model = ElasticNet(fit_intercept=True, alpha=1.0) 
            if hyperparam_gridsearch: param_grid = {"alpha": hyperparam_search}

    elif model_type=='svm': # TODO test on real-world data
        if 'classif' in pred_type:
            model = LinearSVC(random_state=0, fit_intercept=True, max_iter=200)
            if hyperparam_gridsearch: param_grid = {"C": hyperparam_search}
        elif 'regression' in pred_type: # for BR CAV
            model = LinearSVR(random_state=0, fit_intercept=True)
            if hyperparam_gridsearch: param_grid = {"C": hyperparam_search}

    elif model_type=='pattern':
        pattern_cav = _fit_one_pattern_cav(H_l, ck, pred_type=pred_type)
        cav = pattern_cav
        acc = None
    else:
        raise NotImplementedError()
    
    if model_type != 'pattern':
        # create a sklearn pipeline 
        pipeline_steps = []
        # (a) drop features with zero variance or constant values 
        pipeline_steps.append(('var', VarianceThreshold(threshold=1e-8)))
        # (a) standardize the inputs  
        pipeline_steps.append(('scaler_std', StandardScaler(with_mean=H_zero_mean, with_std=(H_scale.lower()=='std'))))
        if H_scale=='max':
            pipeline_steps.append(('scaler_max', MaxAbsScaler()))
        # (d) finally add the model
        pipeline_steps.append(('model', model))
        pipeline = Pipeline(steps=pipeline_steps)

        ### Compute the CAV vector as the unit vector of the weights 
        # Refit on the full dataset to store weights for CAV
        if hyperparam_gridsearch: # TODO test this
            gs = GridSearchCV(clf, param_grid, cv=3, n_jobs=3)
            gs.fit(H_l, ck)
            clf = gs.best_estimator_
        else:
            clf = pipeline.fit(H_l, ck)
        # also compute the training accuracy for BR CAV
        ck_pred = clf.predict(H_l)
        if pred_type == 'regression': # compute R² accuracy
            acc = r2_score(ck, ck_pred, force_finite=True)
        elif pred_type in ['classif_binary', 'classif']: # compute cohen's kappa score
            acc = cohen_kappa_score(ck, ck_pred)
        # print(f"[DEBUG][_fit_one_cav] Fitted CAV model for covariate '{ck_name}' with accuracy={acc*100:.0f}% (chance={1/len(np.unique(ck))*100:.0f}%) on trained data.")

        coefs = np.array(clf.named_steps['model'].coef_) # without the intercept
        # intercept = np.array(clf.named_steps['model'].intercept_).squeeze().reshape(-1,1)
        if coefs.ndim < 2: coefs = coefs.reshape(1, -1)
        var_sel_features = clf.named_steps['var'].get_support()
        if not np.all(var_sel_features):
            coefs_padded = np.zeros((coefs.shape[0], H_l.shape[1]))
            coefs_padded[:, var_sel_features] = coefs
            coefs = coefs_padded

        ### scale the decision vector back to the original H_l space for CAV 
        # get the scaler used in the pipeline to preprocess H_l
        if H_scale=='max':
            scaler = clf.named_steps['scaler_max'].scale_ 
        elif H_scale=='std':
            scaler = clf.named_steps['scaler_std'].scale_ 
        else:
            scaler = np.ones_like(coefs)
        # add dropped features
        if not np.all(var_sel_features) and (scaler.shape[0] < H_l.shape[1]):
            scaler_padded = np.ones(H_l.shape[1])
            scaler_padded[var_sel_features] = scaler
            scaler = scaler_padded
        # HACK to avoid division by zero. If scaler is very small or zero then set it to 1
        if np.any(scaler < 1e-8): scaler[scaler < 1e-8] = 1 
        cav = _unit_vector(coefs / scaler)  # rescaled and move to the original H_l space

    return ck_name, keys_to_return, cav, acc


def _fit_one_pattern_cav(H_l, ck, 
                    pred_type="classif_binary"):
    """ Compute the pattern CAV as covar(H_l, ck) / var(ck) """
    if pred_type not in ['classif_binary', 'classif']:
        raise NotImplementedError("Pattern CAV is currently only implemented for classification covariates.")

    # for multiclass ck, compute the pattern CAV for each class separately
    if pred_type == 'classif':
        classes = np.unique(ck)
        cavs = []
        for cls in classes:
            ck_binary = (ck == cls).astype(float)
            cav_cls = _fit_one_pattern_cav(H_l, ck_binary, pred_type='classif_binary')
            cavs.append(cav_cls)
        cav = np.vstack(cavs)  # shape: (n_classes, p)
        return cav

    ck = ck.reshape(-1, 1)
    # Center the input and the output mandatorily
    H_centered = H_l - H_l.mean(axis=0)
    ck_centered = ck - ck.mean()
    # Compute covariance vector (one value per feature)
    covar = (H_centered.T @ ck_centered) / (H_l.shape[0] - 1)  # shape: (p,)
    var_ck = np.var(ck, axis=0)  # shape: (1,)
    coefs = (covar / var_ck + 1e-8)  # shape: (p,)
    assert coefs.shape == (H_l.shape[-1],1), f"coefs.shape={coefs.shape} should be 1D of shape (p,1) after computing the covariance vector."
    # the CAV is the unit vector in the direction of the coefficients
    cav = _unit_vector(coefs)
    
    return cav.T

#####################################         brcav         ####################################################

def compute_brcav(H_l, YC, YC_names, 
                pred_types, 
                grads, save_cav_vecs='',
                **kwargs):
    return fit_brcav('lr', H_l, YC, YC_names, pred_types=pred_types, grads=grads, save_cav_vecs=save_cav_vecs, **kwargs)


def fit_brcav(model_type, 
            H_l, YC, 
            YC_names, pred_types, 
            grads, save_cav_vecs='',
            **kwargs):
    """ Fit a probe model f_p : H_l -> c_k for each covariate c_k in YC and compute the TCAV using the CAV vectors"""
    # print(f"[DEBUG][fit_tcav] Called with H_l.shape={H_l.shape}, YC.shape={YC.shape}, grads.shape={grads.shape}, n_cav_permutes={n_cav_permutes}")
    if grads is None: # Grads = [n x p] matrix
        raise ValueError("To compute TCAV, the gradients of the output w.r.t. the layer activations must be provided as 'grads' argument.")
    # check that the splits are not larger than the number of samples/100, to ensure enough samples per split
    n_samples = H_l.shape[0]
    # for each ck create 'n_cav_permutes' sample subsets randomly
    cav_runs = []
    for ck, ck_name in zip(YC.T, YC_names):
        cav_runs.append({
            'H_l': H_l, 'ck': ck, # run on the full data for BR CAV
            'ck_name': ck_name,
            'model_type': model_type, 'pred_type':  "regression", # always run regression for BR CAV
            'H_zero_mean': kwargs.get('H_zero_mean', True),
            'H_scale': kwargs.get('H_scale', 'std'),
            'hyperparam_gridsearch': kwargs.get('hyperparam_gridsearch', False),
        })

    # for each ck covariate in YC fit 'n_cav_permutes' models f_p : H_l -> c_k parallely on different independent splits
    results = Parallel(n_jobs=N_JOBS_MODEL_FITS)(
        delayed(_fit_one_cav)(**cav_run) for cav_run in cav_runs)

    brcavs = {}
    for ck_name, _, cav, acc in results:
        # (1) Sensitivity scores = grad (Δ y_hat(xi) / Δ H_l(xi)) * CAV # TCAV assumes 
        sens_scores = np.dot(grads, cav.T).squeeze() # shape (n_samples, ) for binary or (n_samples, n_classes) for multiclass
        # (2) Bidirectional relavance =  R^2 * (mean(sens_scores) / std(sens_scores)) src: https://arxiv.org/pdf/1904.04520 
        brcav = np.clip(acc, 0, 1) * (sens_scores.mean(axis=0) / (sens_scores.std(axis=0) + 1e-8))

        # HACK Handle multiclass case: choose the class with the highest TCAVQ and only report further stats on this one class
        if brcav.ndim >= 1: 
            # average across cavs first
            brcav_mean = np.mean(brcav, axis=0)  # shape (n_classes, )
            cls_best = np.argmax(brcav_mean)
            brcav = brcav[cls_best]
        brcavs[ck_name] = brcav
        
     
    # Rescale the brcav means to [0,1] from arbitrary range where 0 = no relevance and higher values = more relevance
    brcav_values = np.array(list(brcavs.values()))
    brcav_min, brcav_max = brcav_values.min(), brcav_values.max()
    brcav_rescaled = {ck_name: ((v - brcav_min) / (brcav_max - brcav_min + 1e-8)).item() for ck_name, v in brcavs.items()}

    ### Finally save CAVs if requested 
    if isdir(save_cav_vecs):
        cav_json_file = join(save_cav_vecs, f'brcavs_{model_type}.json')
        # read existing results if available
        cav_vecs_out = {}
        if isfile(cav_json_file):
            try:
                with open(cav_json_file, 'r') as f:
                    cav_vecs_out = json.load(f)
            except json.JSONDecodeError:
                pass
        # update the new CAVs with the n(samples)-q(c_covariates) key
        cav_vecs_out[f'n{len(H_l)}-q{len(YC_names)-1}'] = { # convert each cav to list for json serialization{
            ck_name: [cav.tolist()] for ck_name, _, cav, _ in results}

        # save the CAVs in the json file
        with open(cav_json_file, 'w') as f:
            json.dump(cav_vecs_out, f, indent=0)

    return {'relevance': brcav_rescaled}


#####################################         Con Score         ################################################

@ignore_warnings(category=ConvergenceWarning)
def _fit_probe_return_weights(H_l, ck, pred_type='classif_binary', H_zero_mean=True, H_scale='std'):
    """Fit a linear probe H_l -> ck on the full dataset and return (weights, bias, acc).
    Unlike _fit_probe (which uses CV and discards model internals), this returns the
    coefficients in the original H_l space — required by con_score for cosine-similarity computation."""
    ck = ck.reshape(-1,)

    pipeline_steps = [
        ('var', VarianceThreshold(threshold=1e-8)),
        ('scaler_std', StandardScaler(with_mean=H_zero_mean, with_std=(H_scale == 'std'))),
    ]
    if H_scale == 'max':
        pipeline_steps.append(('scaler_max', MaxAbsScaler()))

    if 'classif' in pred_type:
        C_heuristic = max(0.001, 10 * H_l.shape[0] / H_l.shape[1])
        model = LogisticRegression(fit_intercept=True, max_iter=200, C=C_heuristic, solver='saga')
    else:
        alpha_heuristic = min(1000, H_l.shape[1] / (10 * H_l.shape[0]))
        model = Ridge(fit_intercept=True, solver='auto', alpha=alpha_heuristic)

    pipeline_steps.append(('model', model))
    pipeline = Pipeline(steps=pipeline_steps)

    with warnings.catch_warnings(action="ignore"):
        clf = pipeline.fit(H_l, ck)

    ck_pred = clf.predict(H_l)
    if 'classif' in pred_type:
        acc = max(0.0, cohen_kappa_score(ck, ck_pred))
    else:
        acc = max(0.0, r2_score(ck, ck_pred, force_finite=True))

    coefs = np.array(clf.named_steps['model'].coef_)
    bias = np.array(clf.named_steps['model'].intercept_)
    if coefs.ndim < 2:
        coefs = coefs.reshape(1, -1)

    # Pad back any features dropped by VarianceThreshold
    var_sel = clf.named_steps['var'].get_support()
    if not np.all(var_sel):
        coefs_full = np.zeros((coefs.shape[0], H_l.shape[1]))
        coefs_full[:, var_sel] = coefs
        coefs = coefs_full

    # Recover weights in original H_l space by undoing the scaler
    scaler_key = 'scaler_max' if H_scale == 'max' else 'scaler_std'
    scaler = clf.named_steps[scaler_key].scale_
    if not np.all(var_sel) and scaler.shape[0] < H_l.shape[1]:
        scaler_full = np.ones(H_l.shape[1])
        scaler_full[var_sel] = scaler
        scaler = scaler_full
    scaler[scaler < 1e-8] = 1.0

    return coefs / scaler, bias, acc


@ignore_warnings(category=ConvergenceWarning)
def con_score(
    H_l,
    conf,
    y_pred_weights,
    y_pred_bias,
    pred_type="classif",
    pseudo_r2_type="mz",
    use_statsmodels=False,
    return_everything=False,
):
    """
    pred_type: can be either ['classif', 'classif_binary', 'regression']. Defines if
        H_l->conf should be modelled using LogisticRegression or LinearRegression.
    y_pred_bias: If set to None it is assumed that the model was trained without a bias
    pseudo_r2_type: which algorithm to use to calculate the pseudo R2 (or D2).
        Currently supported are ['mz', 'mcf'] that implement McKelvey & Zavoina's R2 and McFadden's adjusted R2 resp.
        See https://stats.oarc.ucla.edu/other/mult-pkg/faq/general/faq-what-are-pseudo-r-squareds/
        only applicable when pred_type='classif' or 'classif_binary'
    use_statsmodels: use statsmodels package to fit H_l->conf instead of sklearn models
    """
    # prepare
    pred_type = pred_type.lower()
    assert pseudo_r2_type in ["mz","mcf"], f"\
Currently supported value for pseudo_r2_type are ['mz', 'mcf'] but given {pseudo_r2_type}."
    # join ck_pred bias with weights
    if y_pred_bias is not None:
        # reshape to 2D arrays before concatenating
        y_pred_bias = y_pred_bias.reshape(-1, 1)
        if y_pred_weights.ndim < 2:
            y_pred_weights = y_pred_weights.reshape(1, -1)
        # concatenate on the last axis
        y_pred_weights = np.concatenate([y_pred_weights, y_pred_bias], axis=-1)
        if use_statsmodels:
            X_int = sm.add_constant(H_l, prepend=False)

    # Perform H_l->conf model fit and retrieve weights for cosine-similarity computation
    c_pred_weights, c_pred_bias, r2 = _fit_probe_return_weights(H_l, conf,
                                                                  pred_type=pred_type,
                                                                  H_zero_mean=True, H_scale='std')

    # append the bias to the weights if the model last layer has a bias too (for dim match when computing cosine similarity)
    if y_pred_bias is not None:
        c_pred_weights = np.concatenate([c_pred_weights, c_pred_bias], axis=-1)

    # if y is multiclass then iterate over the each class of y and return all scores as a list
    con_scores_yi = []
    for yi in range(y_pred_weights.shape[0]):  # if y_pred_weights.shape[0]>1:
        y_pred_weights_yi = y_pred_weights[yi, :]
        con_score, cos_teta = _con_score(r2, c_pred_weights, y_pred_weights_yi)
        con_scores_yi.append(con_score)

        if len(con_scores_yi) == 1:
            con_score = con_scores_yi[0]  # if y_pred_weights.shape[0]==1
        else:
            con_score = con_scores_yi  # if y_pred_weights.shape[0]>1

    if return_everything:
        return con_score, (r2, cos_teta)
    else:
        return con_score



def compute_con(H_l, YC, YC_names, pred_types, 
                y_pred_weights, y_pred_bias, **kwargs):

    results_con = {}
    # results_r2 = {}
    # results_cos_teta = {}
    # for each covariate in YC compute the con_score with H_l separately
    for y, y_name in zip(YC.T, YC_names):
        con, (r2, cos_teta) = con_score(
            H_l, y,
            y_pred_weights=y_pred_weights,
            y_pred_bias=y_pred_bias,
            pred_type=pred_types[y_name],
            return_everything=True
        )
        results_con[y_name] = float(con)
        # results_r2['relevance'][y_name] = float(r2)
        # results_cos_teta['relevance'][y_name] = float(cos_teta)

    return {'relevance': results_con} #, ('r2', results_r2), ('costeta', results_cos_teta)

def _compute_d2(pseudo_r2_type, c_pred_weights, H_l, conf, force_finite=False):
    if pseudo_r2_type == "mcf":
        score = mcfadden_adjusted_rsquare(c_pred_weights.T, H_l, conf)
    elif pseudo_r2_type == "mz":
        score = mz_rsquare(c_pred_weights.T, H_l, conf)
    else:
        raise ValueError(
            f"pseudo_r2_type={pseudo_r2_type} is invalid. Currently supported types are ['mz', 'mcf']"
        )
    if force_finite: score = np.clip(score, 0.0, 1.0)
    
    return score

def _unit_vector(vector):
    # ensure float64 for stability
    vector = np.asarray(vector, dtype=np.float64)  
    # Rescale to avoid overflow/underflow
    abs_max = np.max(np.abs(vector))
    if abs_max == 0: return np.zeros_like(vector)

    scaled = vector / abs_max
    # Compute the norm
    norm = np.linalg.norm(scaled)
    # too small then treat as zero vector
    if norm < np.finfo(float).eps: 
        return np.zeros_like(vector)
    # Undo scaling
    return scaled / norm


def _get_cos_teta(v1, v2):
    # scipy.spatial.distance
    v1_u = _unit_vector(v1)
    v2_u = _unit_vector(v2)
    return np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)


def _con_score(r2, c_pred_weights, y_pred_weights):
    if c_pred_weights.shape[0] == 1:
        c_pred_weights = c_pred_weights.squeeze()
        y_pred_weights = y_pred_weights.squeeze()
        assert (c_pred_weights.shape == y_pred_weights.shape
        ), f"c_pred_weights.shape {c_pred_weights.shape} != y_pred_weights.shape {y_pred_weights.shape}"
        cos_teta_abs = abs(_get_cos_teta(c_pred_weights, y_pred_weights))
    # HACK if ck is multiclass, then compute cosine similarity for each class separately and return the highest one
    else:
        cos_teta_ci = []
        for ci in range(c_pred_weights.shape[0]):
            c_pred_weights_ci = c_pred_weights[ci, :].squeeze()
            y_pred_weights = y_pred_weights.squeeze()
            assert (c_pred_weights_ci.shape == y_pred_weights.shape
            ), f"c_pred_weights[class=={ci}].shape {c_pred_weights_ci.shape} != y_pred_weights.shape {y_pred_weights.shape}"
            cos_teta_ci = abs(_get_cos_teta(c_pred_weights_ci, y_pred_weights))
        cos_teta_abs = np.max(cos_teta_ci).item()

    con_score = r2 * cos_teta_abs
    con_score = 0.0 if con_score < 0 else con_score
    return con_score, cos_teta_abs

############################################      Helpers    ################################################
##################################      Helper : DL model extractors    #####################################

def _get_last_layer_weights(checkpoint_path: str):
    # TEMP HACK REMOVE
    checkpoint_filename = basename(checkpoint_path)
    if '=' not in checkpoint_filename: 
        epoch, step = checkpoint_filename.split('-step')
        epoch = int(epoch.replace('epoch',''))
        step = int(step.replace('.ckpt',''))
        checkpoint_path = join(dirname(checkpoint_path), f"epoch={epoch}-step={step}.ckpt")
    # Load the checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    # Get the state dictionary
    state_dict = checkpoint["state_dict"]   
    # Extract the last layer's weights and biases
    last_layer_weights = None
    last_layer_biases = None
    for key in reversed(state_dict.keys()):
        if "weight" in key:
            last_layer_weights = state_dict[key]
            bias_key = key.replace("weight", "bias")
            if bias_key in state_dict:
                last_layer_biases = state_dict[bias_key]
            break
    
    return last_layer_weights, last_layer_biases




#########################      HELPERS : D^2 metric     ################################

def full_log_likelihood(w, H_l, YC):
    score = np.dot(H_l, w).reshape(1, H_l.shape[0])
    return np.sum(-np.log(1 + np.exp(score))) + np.sum(YC * score)


def null_log_likelihood(w, H_l, YC):
    z = np.array(
        [w if i == 0 else 0.0 for i, w in enumerate(w.reshape(1, H_l.shape[1])[0])]
    ).reshape(H_l.shape[1], 1)
    score = np.dot(H_l, z).reshape(1, H_l.shape[0])
    return np.sum(-np.log(1 + np.exp(score))) + np.sum(YC * score)


# def mcfadden_rsquare(w, H_l, YC):
#     return 1.0 - (full_log_likelihood(w, H_l, YC) / null_log_likelihood(w, H_l, YC))


def mcfadden_adjusted_rsquare(w, H_l, c):
    k = float(H_l.shape[1])
    return 1.0 - ((full_log_likelihood(w, H_l, c) - k) / null_log_likelihood(w, H_l, c))


# McKelvey-&-Zavoina-R^2
def mz_rsquare(w, H_l, c):
    # if weights have intercept then add additional column to H_l
    if H_l.shape[-1] + 1 == w.shape[0]:
        H_l = np.append(H_l, np.zeros(shape=(H_l.shape[0], 1)), axis=-1)
    # print('[D] mz_rsquare: H_l.shape=', H_l.shape, ' w.shape=', w.shape, ' c.shape=', c.shape)
    logits = np.dot(H_l, w).reshape(1, H_l.shape[0])
    return np.var(logits) / (np.var(logits) + (np.power(np.pi, 2.0) / 3.0))
