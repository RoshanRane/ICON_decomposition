"""
ICON (Independent canonical CONcepts): a modified Partial Least Squares (PLS) that decomposes the variance of a layer's
representation X into the contributions of multiple, possibly correlated, concepts Y (Rane et al., arXiv:2608.26083).
Notations are borrowed from https://scikit-learn.org/stable/modules/cross_decomposition.html#cross-decomposition 
"""
# Author: Roshan Rane
# License: Apache 2.0. The NIPALS loop in ICON.fit(), the rotations and the pinv2 shim below follow scikit-learn's
# cross_decomposition/_pls.py (BSD-3-Clause, Copyright (c) the scikit-learn developers); see NOTICE.

import numpy as np
from sklearn.cross_decomposition._pls import (
    _PLS,
    _get_first_singular_vectors_power_method, 
    _center_scale_xy, _svd_flip_1d
) 

import warnings
from sklearn import __version__ as _sklearn_version
from sklearn.utils import check_array, check_consistent_length
from sklearn.utils.validation import validate_data
from sklearn.utils.fixes import parse_version, sp_version
from sklearn.decomposition import PCA

# ICON subclasses private scikit-learn internals (_PLS and helpers), so the scikit-learn version is part of its contract.
if not (parse_version("1.7") <= parse_version(_sklearn_version) < parse_version("1.9")):
    warnings.warn(f"ICON was tested with scikit-learn 1.7-1.8 (found {_sklearn_version}); it relies on private scikit-learn internals.")

if sp_version >= parse_version("1.7"):
    # Starting in scipy 1.7 pinv2 was deprecated in favor of pinv.
    # pinv now uses the svd to compute the pseudo-inverse.
    from scipy.linalg import pinv as pinv2
else:
    from scipy.linalg import pinv2

###############################################################################################

class ICON(_PLS):
    """Extension of Partial Least Squares (PLS) that decomposes the variance of a layer's representation X (n, p) into
    the contributions of the concepts in Y (n, q), which should contain the outcome and all other concepts jointly.
    Use fit(X, Y) and then compute_icon_relevance(Y_names), which returns each concept's share of the variance of X
    plus an 'unexplained' share; all shares sum to 1.
    Notations are borrowed from https://scikit-learn.org/stable/modules/cross_decomposition.html#cross-decomposition 
    """
    def __init__(
        self,
        n_components_tol=0.01, # a new ICON component is kept only if it explains at least this fraction of the X-Y covariance
        max_components=10, # maximum number of components to stop at
        max_iter=500, tol=1e-06, # args for PLS class
        verbose=0,
    ):  
        self.max_components = max_components 
        self.n_components_tol = n_components_tol
        self.verbose = verbose

        super().__init__(
            n_components=self.max_components, 
            deflation_mode = "canonical",  # For ICON we fix the deflation mode to canonical as it generates orthogonal and interpretable components also in Y spaces
            mode="A", algorithm="nipals", scale=True,
            max_iter=max_iter, tol=tol, copy=True)
        
        self._reset_icon_globals()
        
    def _reset_icon_globals(self):
        # init other globals 
        self.x_weights_ = None
        self.y_weights_ = None
        self.x_loadings_ = None
        self.y_loadings_ = None
        self.x_rotations_ = None
        self.y_rotations_ = None
        self.coef_ = None
        self.intercept_ = None
        self._x_mean = None
        self._y_mean = None
        self._x_std = None
        self._y_std = None
        self.var_exp_x = []
        self.var_exp_y = []
        self.var_exp_xy = []
        self._total_var_x = None
        self._total_var_y = None
        self._total_var_xy = None
        self._nipals_n_iter_ = []
        self.n_components_out = 0
        self._y_centered = None # save also the centered Y matrix for relevance computation
        # NEW: Total effects γ_{k,i} = β_i * v_{k,i}
        self.total_effects_ = None
        self.inner_coefficients_ = None  # β_i for each ICON component
        self.icon_relevance_ = None  # per-component Eq. 7 relevance, set by compute_icon_relevance()



    def _validate_nans_infs(self, X, name='X'):
        """Check for NaNs/Infs in input data."""
        # NaN/Inf checks
        if np.any(np.isnan(X)) or np.any(np.isinf(X)):
            nan_indices_x = np.argwhere(np.isnan(X))
            inf_indices_x = np.argwhere(np.isinf(X))
            for row, col in nan_indices_x:
                print(f"Input matrix '{name}' contains NaN at row {row}, column {col}.")
            for row, col in inf_indices_x:
                print(f"Input matrix '{name}' contains Inf at row {row}, column {col}.")
            raise ValueError(f"Input matrix '{name}' contains NaN or Inf values. Please remove or impute them before fitting the model.")

    def _drop_constant_features(self, X, also_pca=False, name='X'):
        """Drop constant features from either the matrix X or Y."""
        p_ori = np.array(X.shape[1:]).prod().item()
        # (1) Drop constant features using Variance thresholding
        cols_dropped = None
        if np.any(np.std(X, axis=0) < 1e-12):
            cols_dropped = np.where(np.std(X, axis=0) < 1e-12)[0]
            print(f"[ICON][WARN] Dropping {len(cols_dropped)}/{X.shape[1]} constant features from matrix '{name}'...")
            X = np.delete(X, cols_dropped, axis=1)
        # (2) PCA reduction for extremely high-dimensional data
        pca_reduced = 0
        if also_pca:
            # only apply PCA if original dimensionality (after dropping constants) is still extremely high (>100k) to fit within memory
            p_remaining = p_ori - (len(cols_dropped) if cols_dropped is not None else 0)
            if p_remaining > 100000:
                n_pca_out = 100000
                print(f"[ICON][INFO] Running PCA on high-dimensional matrix '{name}' (n_features={p_ori}) to cap at {n_pca_out} dims ...")
                X_reshaped = X.reshape(X.shape[0], -1)
                pca = PCA(n_components=n_pca_out, svd_solver='auto', whiten=False)
                X_pca = pca.fit_transform(X_reshaped)
                pca_reduced = p_remaining - X_pca.shape[1]
                print(f"[ICON][INFO] PCA: {X.shape} -> {X_pca.shape}, variance retained: {pca.explained_variance_ratio_.sum():.4f}")
                X = X_pca

        return X, cols_dropped, pca_reduced



    def fit(self, X, y=None):        
        """Fit the ICON decomposition to the multivariate representations X and multivariate concepts Y."""
        self._reset_icon_globals()
        # Basic argument validation and normalization
        Y = y
        if Y.ndim == 1:
            self._predict_1d = True
            Y = Y.reshape(-1, 1)
        else:
            self._predict_1d = False

        check_consistent_length(X, Y)
        n = X.shape[0]

        X = validate_data(self, X, dtype=np.float64, copy=self.copy, ensure_min_samples=2)
        Y = check_array(Y, input_name="Y", dtype=np.float64, copy=self.copy, ensure_2d=False)
        # check for NaNs/ Infs
        self._validate_nans_infs(X, name='X')
        self._validate_nans_infs(Y, name='Y')
        # flatten X if it is more than 2D
        if X.ndim > 2: 
            print(f"[ICON][WARN] Input X has more than 2 dimensions (shape={X.shape}). Flattening to 2D for processing.")
            X = X.reshape(X.shape[0], -1)

        ### Drop features from X and Y that are constant across samples. This will reduce dimensionality and speed up computation without loss of information.
        # First store the original feature size of X and Y
        p_ori = X.shape[1]
        q_ori = Y.shape[1]
        X, x_cols_dropped, x_pca_reduced = self._drop_constant_features(X, also_pca=True, name='X')
        Y, y_cols_dropped, _ = self._drop_constant_features(Y, also_pca=False, name='Y')
        # store the new feature sizes after dropping
        n = X.shape[0]
        p = X.shape[1]
        q = Y.shape[1]

        # Ensure the n_components are lower than the rank upper bound  
        # different deflation modes of PLS have different rank limits (https://scikit-learn.org/stable/modules/cross_decomposition.html#plsregression)
        rank_upper_bound = min(n, p, q) if (self.deflation_mode == "regression") else min(n,p)  
        max_components = self.max_components if self.max_components < rank_upper_bound else rank_upper_bound
        norm_y_weights = (self.deflation_mode == "canonical")

        ### Center & scale the data matrices before decomposition
        # first store the original
        Xc, Yc, self._x_mean, self._y_mean, self._x_std, self._y_std = _center_scale_xy(X, Y, scale=True)
        # save the centered X and Y matrix for later relevance computation
        x_centered = Xc.copy()  
        y_centered = Yc.copy() 

        # Store the total variances of X, Y and Covar(X.T, Y) needed later by variance computation _update_var_exp()
        self._total_var_x = np.sum(Xc ** 2)
        self._total_var_y = np.sum(Yc ** 2)
        covar_xy = np.dot(Xc.T, Yc) / (n - 1)
        self._total_var_xy = np.sum(covar_xy ** 2)

        # Lists to store explained variance fractions at each iteration
        self.var_exp_x = []
        self.var_exp_y = []
        self.var_exp_xy = []
        # Lists to store other latents at each iteration
        singular_vec_x = [] # u in sklearn
        singular_vec_y = [] # v in sklearn
        latent_vec_x = []   # epsilon in sklearn
        latent_vec_y = []   # omega in sklearn
        project_vec_x = []  # gamma in sklearn
        project_vec_y = []  # delta in sklearn
        self._nipals_n_iter_ = []

        ### NIPALS algorithm to extract components one by one
        x_eps, y_eps = 0.0001, 0.0001 # numerical stability thresholds
        self.n_components_out = 0
        for c in range(max_components):
            # Early stop if the improvement in variance is below threshold 
            if (c > 0) and (
                (self.var_exp_xy[-1]) < self.n_components_tol):
                if self.verbose > 0:
                    print(f"[INFO][ICON] Stopping at {c-1} components as the last component improved Covariance explained by the {c}th component = {(self.var_exp_xy[-1]):.0%} is below the threshold of {self.n_components_tol:.0%}.")
                # store the new 'optimal' number of n_components
                self.n_components_out = c-1
                # drop the last component results as it did not improve enough
                singular_vec_x = singular_vec_x[:-1]
                singular_vec_y = singular_vec_y[:-1]
                latent_vec_x = latent_vec_x[:-1]
                latent_vec_y = latent_vec_y[:-1]
                project_vec_x = project_vec_x[:-1]
                project_vec_y = project_vec_y[:-1]
                self.var_exp_x = self.var_exp_x[:-1]
                self.var_exp_y = self.var_exp_y[:-1]
                self.var_exp_xy = self.var_exp_xy[:-1]
                break
            else:
                # Force features that are all close to zero with zeros for numerical stability
                Xc[:, np.all(np.abs(Xc) < x_eps, axis=0)] = 0.0
                Yc[:, np.all(np.abs(Yc) < y_eps, axis=0)] = 0.0
                # Get the first left and right singular vectors of the X.T.dot(Y) cross-covariance matrix.
                try:
                    (singular_vec_xc, singular_vec_yc, n_iter_
                    ) = _get_first_singular_vectors_power_method(
                        Xc, Yc,
                        mode=self.mode, max_iter=self.max_iter, tol=self.tol,
                        norm_y_weights=norm_y_weights,
                    )
                except StopIteration as e:
                    if str(e).lower() != "y residual is constant":
                        raise
                    warnings.warn(f"Y residual is constant at iteration {c}")
                    break

                self._nipals_n_iter_.append(n_iter_)
                # inplace sign flip for consistency across solvers, archs, and CVs
                _svd_flip_1d(singular_vec_xc, singular_vec_yc)
                # force very small values to zero for numerical stability
                singular_vec_xc[np.abs(singular_vec_xc) < x_eps] = 0.0
                singular_vec_yc[np.abs(singular_vec_yc) < y_eps] = 0.0

                # compute scores, i.e. the projections of X and Y
                latent_vec_xk = np.dot(Xc, singular_vec_xc)
                if norm_y_weights:
                    y_ss = 1
                else:
                    y_ss = np.dot(singular_vec_yc, singular_vec_yc)
                latent_vec_yk = np.dot(Yc, singular_vec_yc) / y_ss

                # regress Xc on x_score (in other words, project Xc to the latent space)
                project_vec_xk = np.dot(latent_vec_xk, Xc) / np.dot(latent_vec_xk, latent_vec_xk)
                Xk_hat = np.outer(latent_vec_xk, project_vec_xk)
                assert Xc.shape == Xk_hat.shape, f"the shape of Xc and Xk_hat should be the same but they are {Xc.shape} and {Xk_hat.shape}"

                if self.deflation_mode == "canonical":
                    # regress Yc on y_score (in other words, project Yc to the latent space of Yc)
                    project_vec_yk = np.dot(latent_vec_yk, Yc) / np.dot(latent_vec_yk, latent_vec_yk)
                    yk_hat = np.outer(latent_vec_yk, project_vec_yk)
                if self.deflation_mode == "regression":
                    # regress Yc on x_score (in other words, project Yc to the latent space of Xc)
                    project_vec_yk = np.dot(latent_vec_xk, Yc) / np.dot(latent_vec_xk, latent_vec_xk)
                    yk_hat = np.outer(latent_vec_xk, project_vec_yk)
                assert Yc.shape == yk_hat.shape, f"the shape of Yc and yk_hat should be the same but they are {Yc.shape} and {yk_hat.shape}"

                # save all the intermediory vector spaces
                singular_vec_x.append(singular_vec_xc)
                singular_vec_y.append(singular_vec_yc)
                latent_vec_x.append(latent_vec_xk)
                latent_vec_y.append(latent_vec_yk)
                project_vec_x.append(project_vec_xk)
                project_vec_y.append(project_vec_yk)

                # Compute variance explained up to this component c and update self.var_exp_x, self.var_exp_y, self.var_exp_xy
                self._update_var_exp(x_scores=np.array(latent_vec_x).T, 
                                    y_scores=np.array(latent_vec_y).T, 
                                    x_loadings=np.array(project_vec_x).T, 
                                    y_loadings=np.array(project_vec_y).T)

                if self.verbose > 0:
                    print(f"[INFO][ICON] Fitted {c+1}th component. Variance explained: \
X={[f'{v:.0%}' for v in self.var_exp_x]}, Y={[f'{v:.0%}' for v in self.var_exp_y]}, Covar(X,Y)={[f'{v:.0%}' for v in self.var_exp_xy]}")
                
                ### Deflation: subtract rank-one approx to obtain Xc+1 and Yc+1
                # Update for next iteration: set the residuals as the new Xc and Yc for the next iteration
                # regress out the predictions from Xc and Yc to get the residuals 
                Xc = Xc - Xk_hat
                Yc = Yc - yk_hat
                self.n_components_out += 1

        assert self.n_components_out>0, "ICON fitting failed to find even one component."
        # MOD use the same naming convention as sklearn._pls for the vectors to be compatible with the sklearn API.
        self.x_weights_ = np.array(singular_vec_x).T # W shape (p, c)
        self.y_weights_ = np.array(singular_vec_y).T # V shape (q, c)
        self._x_scores = np.array(latent_vec_x).T    # Epsilon shape (n, c)
        self._y_scores = np.array(latent_vec_y).T    # Omega shape (n, c)
        self.x_loadings_ = np.array(project_vec_x).T # Gamma shape (p, c)
        self.y_loadings_ = np.array(project_vec_y).T # Delta shape (q, c)
            
        ### Compute transformation matrices (rotations_). 
        # X is approximated as Xc . Gamma.T + X_(R+1)
        if self.x_loadings_.size and self.x_weights_.size: 
            self.x_rotations_ = self.x_weights_ @ pinv2(self.x_loadings_.T @ self.x_weights_, check_finite=False)
        else:
            raise RuntimeError(f"After convergence (n_components_out={self.n_components_out}) the shapes of x_loadings_={self.x_loadings_.shape} & x_weights_={self.x_weights_.shape}\
. This cannot be possible. Abandoning...")
        # Similarly, Y was approximated as Omega . Delta.T + y_(R+1)
        if self.y_loadings_.size and self.y_weights_.size:
            self.y_rotations_ = self.y_weights_ @ pinv2(self.y_loadings_.T @ self.y_weights_, check_finite=False)
        else:
            raise RuntimeError(f"After convergence (n_components_out={self.n_components_out}) the shapes of y_loadings_={self.y_loadings_.shape} & y_weights_={self.y_weights_.shape}\
. This cannot be possible. Abandoning...")

        # Compute the final ICON projections of X and Y for later use in relevance computation
        self.x_projected = x_centered @ self.x_rotations_
        self.y_projected = y_centered @ self.y_rotations_
        self._y_centered = y_centered

        ### NEW: Compute total effects γ_{k,i} = β_i * v_{k,i}
        # β_i is the inner regression coefficient: β_i = Cov(h̃_li, c̃_i) / Var(c̃_i)
        self._compute_total_effects()
        
        if self.verbose > 0:
            print(f"[INFO][ICON] Inner coefficients (β): {[f'{b:.4f}' for b in self.inner_coefficients_]}")
            print(f"[INFO][ICON] Total effects (γ = β * v) computed. Shape: {self.total_effects_.shape}")
            # Print total effects for each component
            for i in range(self.n_components_out):
                gamma_i = self.total_effects_[:, i]
                nonzero_idx = np.where(np.abs(gamma_i) > 0.01)[0]
                if len(nonzero_idx) > 0:
                    effects_str = ", ".join([f"c{j}:{gamma_i[j]:.3f}" for j in nonzero_idx])
                    print(f"[INFO][ICON]   ICON {i+1} total effects: {effects_str}")

        # Restore dropped columns and PCA dimensions
        self._restore_dropped_columns(x_cols_dropped, y_cols_dropped, x_pca_reduced, p_ori, q_ori)
    
        # Sanity check for all matrix shapes
        self._check_all_matrix_shapes(n=n, p=p_ori, q=q_ori, c=self.n_components_out)

        coef_ = np.dot(self.x_rotations_, self.y_loadings_.T)  # shape (p, c)
        # rescale coefficients to original data scale
        self.coef_ = (coef_ * self._y_std).T / (self._x_std + 1e-10) # shape (q, p)
        self.intercept_ = self._y_mean - (self.coef_ @ self._x_mean)  # shape (q,)
        self._n_features_out = self.x_rotations_.shape[1]


        return self


    def _compute_total_effects(self):
        """
        Compute total effects γ_{k,i} = β_i * v_{k,i} for each concept k and ICON component i.
        
        In PLS, the inner relation is: h̃_li ≈ β_i * c̃_i
        where β_i = Cov(h̃_li, c̃_i) / Var(c̃_i)
        
        The total effect of concept c_k on h̃_li is then:
        γ_{k,i} = β_i * v_{k,i}
        
        where v_{k,i} are the PLS weight vectors (y_weights_) that define the ICON as
        c̃_i = C' v_i. We use y_weights_ (not y_loadings_) because the weights are the 
        direct output of the PLS optimization and define each concept's contribution to 
        forming the ICON.
        """
        n_components = self.n_components_out
        q = self.y_weights_.shape[0]
        
        self.inner_coefficients_ = np.zeros(n_components)
        self.total_effects_ = np.zeros((q, n_components))
        
        for i in range(n_components):
            # Get the ICON scores
            h_li = self.x_projected[:, i]  # shape (n,)
            c_i = self.y_projected[:, i]   # shape (n,)
            
            # Center for covariance computation
            h_li_centered = h_li - h_li.mean()
            c_i_centered = c_i - c_i.mean()
            
            # Compute inner coefficient: β_i = Cov(h̃_li, c̃_i) / Var(c̃_i)
            var_c_i = np.dot(c_i_centered, c_i_centered)
            if var_c_i > 1e-10:
                beta_i = np.dot(h_li_centered, c_i_centered) / var_c_i
            else:
                beta_i = 0.0
            
            self.inner_coefficients_[i] = beta_i
            
            # Compute total effects: γ_{k,i} = β_i * v_{k,i}
            # y_weights_ are the PLS weight vectors that define the ICON composition
            self.total_effects_[:, i] = beta_i * self.y_weights_[:, i]


    def _update_var_exp(self,
                        x_scores, y_scores,
                        x_loadings, y_loadings):
        """reset previous variance updates and recompute from scratch everytime a new component is added to prevent the deflation errors from accumulating"""
        n_samples, n_components = x_scores.shape
        self.var_exp_x = []
        self.var_exp_y = []
        self.var_exp_xy = []
        for c in range(n_components):
            X_reconstructed = x_scores[:, :c+1] @ x_loadings[:, :c+1].T
            y_reconstructed = y_scores[:, :c+1] @ y_loadings[:, :c+1].T
            var_x = np.sum(X_reconstructed**2) / self._total_var_x
            var_y = np.sum(y_reconstructed**2) / self._total_var_y
            # Sum of squared pairwise score covariances: each diagonal entry h̃_k.T @ c̃_k / (n-1)
            # approximates the k-th PLS singular value; their squared sum is bounded by
            # _total_var_xy by the Eckart-Young theorem, keeping var_xy in [0, 1].
            pairwise_covs = np.diag(x_scores[:, :c+1].T @ y_scores[:, :c+1]) / (n_samples - 1)
            var_xy = np.sum(pairwise_covs ** 2) / self._total_var_xy
            # compute incremental variance explained
            cum_var_exp_x = np.array(self.var_exp_x).sum()
            self.var_exp_x.append(var_x.item() - cum_var_exp_x)
            cum_var_exp_y = np.array(self.var_exp_y).sum()
            self.var_exp_y.append(var_y.item() - cum_var_exp_y)
            cum_var_exp_xy = np.array(self.var_exp_xy).sum()
            self.var_exp_xy.append(var_xy.item() - cum_var_exp_xy)
        


    def _restore_dropped_columns(self, x_cols_dropped, y_cols_dropped, pca_reduced, p_ori, q_ori):
        """if any columns in X or Y matrix were dropped due to being constant, then add 0 coefficients at
         their corresponding index in the rotation, weights, scores and loading matrices"""
        # Pad for PCA reduction
        if pca_reduced > 0:
            self.x_weights_ = np.pad(self.x_weights_, ((0, pca_reduced), (0, 0)), 'constant')
            self.x_loadings_ = np.pad(self.x_loadings_, ((0, pca_reduced), (0, 0)), 'constant')
            self.x_rotations_ = np.pad(self.x_rotations_, ((0, pca_reduced), (0, 0)), 'constant')
            self._x_mean = np.pad(self._x_mean, (0, pca_reduced), 'constant')
            self._x_std = np.pad(self._x_std, (0, pca_reduced), 'constant')
            
        # Restore dropped columns
        if x_cols_dropped is not None:
            orig_x_weights_ = np.zeros((p_ori, self.n_components_out), dtype=self.x_weights_.dtype)
            orig_x_weights_[np.delete(np.arange(p_ori), x_cols_dropped), :] = self.x_weights_
            self.x_weights_ = orig_x_weights_
            
            orig_x_loadings_ = np.zeros((p_ori, self.n_components_out), dtype=self.x_loadings_.dtype)
            orig_x_loadings_[np.delete(np.arange(p_ori), x_cols_dropped), :] = self.x_loadings_
            self.x_loadings_ = orig_x_loadings_
            
            orig_x_rotations_ = np.zeros((p_ori, self.x_rotations_.shape[1]), dtype=self.x_rotations_.dtype)
            orig_x_rotations_[np.delete(np.arange(p_ori), x_cols_dropped), :] = self.x_rotations_
            self.x_rotations_ = orig_x_rotations_
            
            orig_x_mean = np.zeros(p_ori, dtype=self._x_mean.dtype)
            orig_x_mean[np.delete(np.arange(p_ori), x_cols_dropped)] = self._x_mean
            self._x_mean = orig_x_mean
            
            orig_x_std = np.zeros(p_ori, dtype=self._x_std.dtype)
            orig_x_std[np.delete(np.arange(p_ori), x_cols_dropped)] = self._x_std
            self._x_std = orig_x_std
                
        if y_cols_dropped is not None:
            orig_y_weights_ = np.zeros((q_ori, self.n_components_out), dtype=self.y_weights_.dtype)
            orig_y_weights_[np.delete(np.arange(q_ori), y_cols_dropped), :] = self.y_weights_
            self.y_weights_ = orig_y_weights_
            
            orig_y_loadings_ = np.zeros((q_ori, self.n_components_out), dtype=self.y_loadings_.dtype)
            orig_y_loadings_[np.delete(np.arange(q_ori), y_cols_dropped), :] = self.y_loadings_
            self.y_loadings_ = orig_y_loadings_
            
            orig_y_rotations_ = np.zeros((q_ori, self.y_rotations_.shape[1]), dtype=self.y_rotations_.dtype)
            orig_y_rotations_[np.delete(np.arange(q_ori), y_cols_dropped), :] = self.y_rotations_
            self.y_rotations_ = orig_y_rotations_
            
            orig_y_mean = np.zeros(q_ori, dtype=self._y_mean.dtype)
            orig_y_mean[np.delete(np.arange(q_ori), y_cols_dropped)] = self._y_mean
            self._y_mean = orig_y_mean
            
            orig_y_std = np.zeros(q_ori, dtype=self._y_std.dtype)
            orig_y_std[np.delete(np.arange(q_ori), y_cols_dropped)] = self._y_std
            self._y_std = orig_y_std

            y_centered_ = np.zeros((self._y_centered.shape[0], q_ori), dtype=self._y_centered.dtype)
            y_centered_[:, np.delete(np.arange(q_ori), y_cols_dropped)] = self._y_centered
            self._y_centered = y_centered_

            # Also restore total_effects_
            orig_total_effects_ = np.zeros((q_ori, self.n_components_out), dtype=self.total_effects_.dtype)
            orig_total_effects_[np.delete(np.arange(q_ori), y_cols_dropped), :] = self.total_effects_
            self.total_effects_ = orig_total_effects_

    
    def _check_all_matrix_shapes(self,n,p,q,c):
        """Check that all learned matrices have expected shapes."""
        assert self.x_weights_.shape == (p, c), f"x_weights_ shape mismatch: expected {(p, c)}, got {self.x_weights_.shape}"
        assert self.y_weights_.shape == (q, c), f"y_weights_ shape mismatch: expected {(q, c)}, got {self.y_weights_.shape}"
        assert self.x_loadings_.shape == (p, c), f"x_loadings_ shape mismatch: expected {(p, c)}, got {self.x_loadings_.shape}"
        assert self.y_loadings_.shape == (q, c), f"y_loadings_ shape mismatch: expected {(q, c)}, got {self.y_loadings_.shape}"
        assert self.x_rotations_.shape == (p, c), f"x_rotations_ shape mismatch: expected {(p, c)}, got {self.x_rotations_.shape}"
        assert self.y_rotations_.shape == (q, c), f"y_rotations_ shape mismatch: expected {(q, c)}, got {self.y_rotations_.shape}"

        assert self.x_projected.shape == (n, c), f"x_projected shape mismatch: expected {(n, c)}, got {self.x_projected.shape}"
        assert self.y_projected.shape == (n, c), f"y_projected shape mismatch: expected {(n, c)}, got {self.y_projected.shape}"
        
        # NEW: Check total_effects_ shape
        assert self.total_effects_.shape == (q, c), f"total_effects_ shape mismatch: expected {(q, c)}, got {self.total_effects_.shape}"
    


    def compute_icon_relevance(self, Y_names):
        """ Assign concept relevance using Type I sequential sum of squares within each ICON.
        
        Within each ICON component:
        (a) Rank concepts by squared total effects (γ² = β² * v²) in descending order,
            where v are the PLS weight vectors (y_weights_) that define the ICON.
        (b) Sequentially regress h̃_li on the ranked concepts, computing incremental R².
        (c) Scale each concept's incremental R² by ||γ_li||² * Var(h̃_li) / Var(H_l).

        ICON relevance r(c̃_li) is therefore the sum of its concepts' Type I increments:
            r(c̃_li) = ||γ_li||² * Var(h̃_li) * R²(h̃_li ~ C') / Var(H_l)
        where C' are the concepts entered for that ICON. Since the increments are allocated
        directly (not renormalized), sum_j relevance(c_j) + unexplained == 1.

        Returns:
            relevance_dict: dict
                A dictionary mapping each variable name in Y_names to its relevance score (float) 
                and an additional key 'unexplained' for the unexplained variance in X.
        """
        # Sanity checks: (a) fit() has been called (b) total_effects_ exists (c) Y_names length matches Y dimensions
        assert hasattr(self, 'total_effects_') and self.total_effects_ is not None, \
            "ICON model is not fitted yet. Please call fit(X,Y) before computing relevance."
        
        # Use squared total effects (γ² = β² * v²) for ranking — uses y_weights_ via _compute_total_effects
        gamma_sq = self.total_effects_ ** 2  # shape (q, n_components_out)

        # Force negligible values to zero to reduce iterations over noise, using a threshold
        # relative to each component's own scale (its max per-concept gamma^2).
        rel_threshold = 1e-4 * np.maximum(gamma_sq.max(axis=0, keepdims=True), 1e-300)
        gamma_sq[gamma_sq < rel_threshold] = 0.
        
        assert len(Y_names) == gamma_sq.shape[0], \
            f"Length of Y_names ({len(Y_names)}) does not match number of variables in Y ({gamma_sq.shape[0]}) used to fit ICON."
        
        ### Compute concept relevance using Type I SS
        ### Within each ICON:
        ### (a) Rank concepts by squared total effects (γ²)
        ### (b) Sequentially regress h̃_li on the ranked concepts (unweighted)
        ### (c) Scale the increments by ||γ_li||² * Var(h̃_li) / Var(H_l)
        contribs = np.zeros_like(gamma_sq)
        # Per-ICON scale ||γ_li||² * Var(h̃_li) / Var(H_l) (unnormalized SS, consistent with _total_var_x)
        scale = np.zeros(self.n_components_out)

        for k in range(self.n_components_out):

            if self.verbose > 1:
                print(f"[INFO][ICON] Computing relevance for ICON component {k}.")

            # Get ICON activation vector h̃_lk
            xk_scores = self.x_projected[:, k].copy()
            xk_scores = xk_scores - xk_scores.mean()
            norm_xk_sq = np.dot(xk_scores, xk_scores)
            scale[k] = np.sum(self.x_loadings_[:, k] ** 2) * norm_xk_sq / self._total_var_x

            # Rank concepts by squared total effects (γ²) in descending order
            ranking = np.argsort(-gamma_sq[:, k])
            residualize_by = []

            for j in ranking:
                # Stop if this concept has negligible total effect
                if gamma_sq[j, k] <= 0: 
                    break
                
                # Get the (unweighted) centered concept vector
                cj = self._y_centered[:, j].copy()
                cj = cj - cj.mean()
                
                # Residualize by all previously entered concepts (Type I SS)
                for prev_c in residualize_by:
                    if np.dot(prev_c, prev_c) > 1e-10:
                        beta_prev = np.dot(prev_c, cj) / np.dot(prev_c, prev_c)
                        cj = cj - beta_prev * prev_c
                
                # Add to the list of variables to residualize by in next iterations
                residualize_by.append(cj)
                
                # Compute incremental R² between xk_scores and residualized cj
                # This is the Type I sequential sum of squares contribution
                if norm_xk_sq < 1e-10: 
                    r2 = 0.0
                else:
                    correlation = np.dot(xk_scores, cj)
                    norm_cj_sq = np.dot(cj, cj)
                    
                    if norm_cj_sq < 1e-10:
                        r2 = 0.0
                    else:
                        # R² = (correlation)² / (||cj||² * ||xk||²)
                        r2 = (correlation ** 2) / (norm_cj_sq * norm_xk_sq)
                
                contribs[j, k] = r2
                
                if self.verbose > 1: 
                    print(f"[INFO][ICON]  - c_k= {Y_names[j]:<25}\t γ²={gamma_sq[j, k]:.4f} --> Type I R^2={r2:.4f}")
                
                # Skip concepts with no incremental contribution (collinear with already-entered
                # concepts). Under heavy collinearity (e.g. hundreds of correlated brain regions)
                # the gamma^2 ranking order does not guarantee monotonically decreasing residual R^2,
                # so a single zero here does not mean all later-ranked concepts are also zero.
                if round(r2, 6) == 0:
                    if self.verbose > 1:
                        print(f"[INFO][ICON]    Skipping c_k={Y_names[j]:<25} as marginal R^2 is zero (collinear with already-entered concepts).")
                    continue
            
        # Allocate the Type I increments
        concept_relevance = contribs * scale
        # ICON relevance r(c̃_li) = ||γ_li||² * Var(h̃_li) * R²(h̃_li ~ C') / Var(H_l)
        icon_relevance = concept_relevance.sum(axis=0)
        # Stash the per-component relevance as an attribute so users can access also the raw unaggregated, per-component breakdown if needed (e.g. entanglement plot's ceiling) 
        self.icon_relevance_ = icon_relevance.copy()
        # Accumulate the variance explained by each variable in Y over all the ICON components
        concept_relevance = concept_relevance.sum(axis=-1)

        assert concept_relevance.ndim == 1, \
            f"concept_relevance.shape={concept_relevance.shape} should be 1D after summing over the ICON components."
        
        # Save the decomposition of the total variances explained as the 'relevance'
        relevance_dict = dict(zip(Y_names, concept_relevance.tolist()))
        
        # Also append the unexplained variance in X as an additional column 'unexplained'
        relevance_dict["unexplained"] = 1. - icon_relevance.sum()
        
        return relevance_dict
