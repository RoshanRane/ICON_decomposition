# Core numerics of the variance-based ground truth (gt_var) of Experiment 1: the first-order index
# (bias-corrected correlation ratio) of a concept with respect to a layer's activations, and the
# standardisation of activations that mirrors icon.py. Library module (no inputs/outputs of its own), used
# by gt_var_full_grid_1a.py and gt_var_concepts.py. Deliberately does not import icon.py or metrics.py --
# the ground truth is computed independently of ICON.
import numpy as np


def eta2_eps2(H, groups):
    """First-order index (share of the layer's total variance that the concept's states explain) for one concept `z` at one layer.
    H: (n, p) raw or standardized activations. groups: (n,) array of z's discrete states.
    Returns eta2 (uncorrected) and eps2 (bias-corrected), plus the raw sums-of-squares and
    per-group stats.
    tr(SS_.) is implemented directly as a summed (not per-dim-averaged) sum of squares --
    dividing by tr(SS_total) later cancels any n/n-1 convention, so RAW sums of squares are
    used throughout rather than pre-normalized variances.
    """
    H = np.asarray(H, dtype=np.float64)
    groups = np.asarray(groups)
    n = H.shape[0]
    grand_mean = H.mean(axis=0)
    ss_total = float(((H - grand_mean) ** 2).sum())

    uniq, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    k = len(uniq)
    group_means = np.zeros((k, H.shape[1]), dtype=np.float64)
    ss_within = 0.0
    for gi in range(k):
        mask = inverse == gi
        gm = H[mask].mean(axis=0)
        group_means[gi] = gm
        ss_within += float(((H[mask] - gm) ** 2).sum())
    ss_between = ss_total - ss_within

    eta2 = ss_between / ss_total if ss_total > 0 else np.nan
    if n > k and ss_total > 0:
        ms_within = ss_within / (n - k)
        eps2 = (ss_between - (k - 1) * ms_within) / ss_total
    else:
        ms_within = np.nan
        eps2 = np.nan

    return dict(
        eta2=eta2, eps2=eps2, k=k, n=n,
        ss_total=ss_total, ss_between=ss_between, ss_within=ss_within, ms_within=ms_within,
        group_means=group_means, group_counts=counts, group_labels=uniq,
    )


def standardize_self(H, eps=0.0):
    """STD convention: standardize each dim using mean/sd estimated on H itself.
    For D^test-all this IS the reference dataset, so 'estimated once on D^test-all' is trivially
    satisfied here. Matches icon.py's actual standardization rule EXACTLY -- ICON's PLS fit calls
    sklearn.cross_decomposition._pls._center_scale_xy(X, y, scale=True), which uses ddof=1 (not
    ddof=0) and replaces any exactly-zero std with 1.0 (i.e. centers but does not scale a
    zero-variance dimension, rather than dropping it) -- reproduced here bit-for-bit rather than
    the pilot's earlier ddof=0/keep_mask approximation (verified numerically near-identical in
    practice, max relative difference ~1e-4 at n=5000 -- but this now matches exactly, not just
    approximately, and 0 dead/zero-variance dimensions were found in any of the 90 production
    models' layers on test_all, so the zero-std branch is currently untested against real data,
    only against the rule itself)."""
    H = np.asarray(H, dtype=np.float64)
    mu = H.mean(axis=0)
    sigma = H.std(axis=0, ddof=1)
    sigma = np.where(sigma <= eps, 1.0, sigma)  # eps=0.0 default: only exact zeros are floored, matching icon.py
    out = (H - mu) / sigma
    return out, dict(mu=mu, sigma=sigma)


def var_summary(H):
    """The (dataset, layer)-level summary fields that don't depend on any single concept.
    Recomputable denominator/recentring info for downstream reuse."""
    H = np.asarray(H, dtype=np.float64)
    var_per_dim = H.var(axis=0, ddof=0)
    return dict(
        var_per_dim=var_per_dim,
        mean_per_dim=H.mean(axis=0),
        tr_cov=float(var_per_dim.sum()),
        n=H.shape[0],
    )
