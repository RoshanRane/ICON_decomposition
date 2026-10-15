"""Resample the null concepts of every scenario so that ~60 of the 82 'unrelated' concepts correlate with a
real image-encoded parent (r in {0.2, 0.4, 0.6}) while their true causal importance stays exactly 0.
Run once per freshly generated dataset, after 01_prepare_data.py and before 04_run_backend.py (see README.md).

Only `dataset/toybrains_n5000_<scenario>/test_all/toybrains_n5000_<scenario>.csv` is touched -- the only concept
table any C-XAI method or ground-truth computation ever reads (`use_datasplit='test_all'` in
04_run_backend.py; `load_test_all_covariates()` in gt_var_full_grid_1a.py). Images, labels, models and
activations are untouched.

Values are resampled via a rank-preserving Gaussian-copula remap (marginal distribution exactly
preserved -- a permutation of the original values), calibrated per concept by bisecting the latent
correlation `rho` against a FIXED noise draw so the achieved Pearson r (on the same label-encoded
scalars the C-XAI methods actually see) lands within +/-0.03 of the target.

The unrelated concepts that fall inside the default q=20 window must span all 4 r-levels. Their number
varies by scenario (11, 12 or 14: the 6 scenarios fall into 3 generation batches with different
encoded_only/unrelated identity, see gt_var_concepts.py) -- handled generically here as "however many actually
fall in the default q20 window for this scenario", round-robin'd across the 4 r-levels as evenly as integer
division allows.

Inputs: the test_all table of every scenario (+ configs/<scenario>_test_all.py through
gt_var_concepts.derive_concept_roles).
Outputs, DESTRUCTIVE: (1) the test_all table is overwritten in place; the original is kept once as
`<table>_pre_resample.csv.bak` (never overwritten; the former name `_pre_route_a.csv.bak` is treated the same; gt_var_concepts.py reads this file to derive the
roles from the pre-resampling data); (2) figures/toybrains_concept-roles.csv (parent, target and achieved r of
every null concept) is overwritten. Running it again on an already-resampled dataset resamples the
resampled values again, so keep the released files if you want the paper's numbers.
Reproducibility: the allocation of concepts to r-levels and parents is seeded (MASTER_SEED), but the random
draw of each concept's remap is seeded with Python's `hash((scenario, concept))`, which differs between
Python processes unless PYTHONHASHSEED is fixed -- re-running therefore gives different (equally valid)
resampled values; the released roles CSV is the log of the run used in the paper.
Options: --scenario_id (one scenario), --no_backup, --dry_run.
"""
import sys, json, warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="pyarrow")
from os.path import join, dirname, abspath
from glob import glob
from collections import Counter, defaultdict
from itertools import cycle

import numpy as np
import pandas as pd
from scipy.stats import norm

_HERE = dirname(abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gt_var_concepts import SCENARIO_IDS, derive_concept_roles

FIGURES_DIR = join(_HERE, "figures")
R_LEVELS = [0.0, 0.2, 0.4, 0.6]
R_TARGETS = {0.0: 22, 0.2: 20, 0.4: 20, 0.6: 20}
CONFOUNDER_FRAC_PER_LEVEL = 0.3  # ~6/20 confounder-parented, ~14/20 encoded-only-parented
TOL = 0.03
MASTER_SEED = 20260731  # fixed seed of the allocation of concepts to r-levels and parents


def q20_window(df_full, roles):
    """Reproduces the fixed ("legacy") q=20 selection that DeepRepVizBackend.compute_metrics() used before
    the per-checkpoint q-sweep order of gt_var_concepts.build_covs_priority_order() was introduced: lbl_y +
    the 2 confounders + the numerically lowest-indexed remaining covariates (covs_other[:18])."""
    confounders = [c for c, r in roles.items() if r == "confounder"]
    all_covs = [c for c in df_full.columns if c.startswith("cov_")]
    covs_causal = ["lbl_y"] + confounders
    covs_other = sorted([c for c in all_covs if c not in covs_causal], key=lambda x: int(x.split("_")[1]))
    return set(covs_causal + covs_other[:18])


def encode_scalar(series):
    """The 'raw scalar' a C-XAI method actually sees: numeric as-is, categorical via sorted-label
    integer codes (matches DeepRepVizBackend._preprocess_covs_table()'s LabelEncoder, which assigns
    codes 0..k-1 in sorted-label order -- deterministic, same encoding regardless of who computes it)."""
    if not pd.api.types.is_numeric_dtype(series):
        return pd.Categorical(series, categories=sorted(series.unique())).codes.astype(np.float64)
    return series.values.astype(np.float64)


def rank_preserving_remap(parent_vals, child_vals, target_r, rng, tol=TOL, rho_max=0.999, max_iter=40):
    """Bisects the latent correlation `rho` so the achieved Pearson r of the remapped child against
    the parent matches `target_r` within `tol`. Returns (new_child_vals, achieved_r, rho, feasible).
    `new_child_vals` is a permutation of `child_vals` in the ORIGINAL dtype/labels (marginal exactly
    preserved) -- Pearson r itself is computed on label-encoded scalars (the same encoding the C-XAI
    methods actually see), via a parallel sort so encoded and raw values stay index-aligned."""
    n = len(parent_vals)
    parent_series, child_series = pd.Series(parent_vals), pd.Series(child_vals)
    parent_enc = encode_scalar(parent_series)
    child_enc = encode_scalar(child_series)

    z_j = norm.ppf(parent_series.rank(method="average").values / (n + 1))
    eps = rng.standard_normal(n)  # SAME draw for every rho this call

    enc_order = np.argsort(child_enc, kind="stable")
    child_raw_sorted = child_series.values[enc_order]   # original dtype/labels, ascending by encoded value
    child_enc_sorted = child_enc[enc_order]

    def achieved(rho):
        z_k = rho * z_j + np.sqrt(max(0.0, 1 - rho ** 2)) * eps
        order = np.argsort(np.argsort(z_k, kind="stable"), kind="stable")
        new_child_raw = child_raw_sorted[order]
        new_child_enc = child_enc_sorted[order]
        r = np.corrcoef(new_child_enc, parent_enc)[0, 1]
        return new_child_raw, r

    _, r_at_max = achieved(rho_max)
    if abs(r_at_max) < abs(target_r) - tol:
        return None, r_at_max, rho_max, False  # infeasible even at rho_max

    lo, hi = 0.0, rho_max
    new_child, r_hi = achieved(hi)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        new_child, r_mid = achieved(mid)
        if abs(r_mid - target_r) <= tol:
            return new_child, r_mid, mid, True
        if r_mid < target_r:
            lo = mid
        else:
            hi = mid
    return new_child, r_mid, mid, abs(r_mid - target_r) <= tol


def allocate_r_levels(constrained, free, rng):
    """Round-robins `constrained` across the 4 r-levels as evenly as possible, then fills each
    level's remaining budget (out of R_TARGETS) from a seeded-shuffled `free` pool."""
    constrained = sorted(constrained)
    rng.shuffle(constrained)
    assign = {c: R_LEVELS[i % 4] for i, c in enumerate(constrained)}

    used = Counter(assign.values())
    free = sorted(free)
    rng.shuffle(free)
    idx = 0
    for r in R_LEVELS:
        need = R_TARGETS[r] - used.get(r, 0)
        assert need >= 0, f"r-level {r} over-budget from constrained concepts alone ({used.get(r,0)} > {R_TARGETS[r]})"
        for c in free[idx:idx + need]:
            assign[c] = r
        idx += need
    assert idx == len(free), f"allocation didn't consume all free concepts: {idx} != {len(free)}"
    return assign


def allocate_parents(r_assign, confounders, encoded_only, constrained_set, rng):
    """For each nonzero r-level, splits its members ~30/70 confounder/encoded-only-parented, then
    round-robins parents within each type so every parent gets a roughly even number of children.

    Diversity is guaranteed at TWO scales, since the constraint is about the constrained
    (default-q20) subset specifically, not just the level as a whole: (a) the level overall gets
    >=1 of each type when it has >=2 members (as before), AND (b) the level's constrained-subset
    members alone get >=1 of each type whenever that subset has >=2 members -- otherwise the free
    (non-q20) members could absorb the whole level's diversity budget and leave a q20 level
    homogeneous by chance (observed empirically: a 2-member constrained subset at one level got
    image_edge for both, 0 confounder, before this fix)."""
    parent_of = {}
    by_level = defaultdict(list)
    for c, r in r_assign.items():
        if r > 0:
            by_level[r].append(c)

    conf_cycle, enc_cycle = cycle(sorted(confounders)), cycle(sorted(encoded_only))
    for r, concepts in by_level.items():
        concepts = sorted(concepts)
        n = len(concepts)
        n_conf = round(n * CONFOUNDER_FRAC_PER_LEVEL)
        if n >= 2:
            n_conf = max(1, min(n_conf, n - 1))

        level_constrained = sorted(c for c in concepts if c in constrained_set)
        level_free = sorted(c for c in concepts if c not in constrained_set)
        rng.shuffle(level_constrained)
        rng.shuffle(level_free)

        type_of = {}
        if len(level_constrained) >= 2:
            type_of[level_constrained[0]] = "confounder"
            type_of[level_constrained[1]] = "encoded_only"
            remaining = level_constrained[2:] + level_free
        else:
            remaining = level_constrained + level_free

        n_conf_so_far = sum(1 for t in type_of.values() if t == "confounder")
        for c in remaining:
            if n_conf_so_far < n_conf:
                type_of[c] = "confounder"
                n_conf_so_far += 1
            else:
                type_of[c] = "encoded_only"

        for c in concepts:
            parent_of[c] = next(conf_cycle) if type_of[c] == "confounder" else next(enc_cycle)
    return parent_of


def resample_scenario(sid, seed, backup=True):
    scenario_full = f"toybrains_n5000_{sid}"
    ds_dir = join(_HERE, "dataset", scenario_full, "test_all")
    csv_path = glob(join(ds_dir, "toybrains*.csv"))[0]
    df = pd.read_csv(csv_path)
    roles = derive_concept_roles(sid, df_test_all=df)

    # "unrelated" (all null-role concepts, whether or not a PRIOR run already correlated some of
    # them) is the full pool this script allocates over -- derive_concept_roles() only returns
    # 'correlated_null' once toybrains_concept-roles.csv already has rows for a concept
    # (i.e. after this script has run for it at least once), so on a first pass every one of them
    # shows up as 'independent_null' and both must be pooled together here to get the true 82.
    unrelated = sorted([c for c, r in roles.items() if r in ("correlated_null", "independent_null")])
    confounders = sorted([c for c, r in roles.items() if r == "confounder"])
    image_edge = sorted([c for c, r in roles.items() if r == "encoded_only"])
    parents_all = confounders + image_edge

    q20 = q20_window(df, roles)
    constrained = [c for c in unrelated if c in q20]
    free = [c for c in unrelated if c not in q20]
    print(f"[{sid[-20:]}] unrelated={len(unrelated)}, in default q20={len(constrained)}, "
          f"free={len(free)}, parent pool={len(parents_all)} ({len(confounders)} confounder + {len(image_edge)} encoded-only)")

    rng_alloc = np.random.default_rng(seed)
    r_assign = allocate_r_levels(constrained, free, rng_alloc)
    parent_of = allocate_parents(r_assign, confounders, image_edge, set(constrained), rng_alloc)

    level_counts = Counter(r_assign.values())
    print(f"[{sid[-20:]}] r-level allocation: { {r: level_counts.get(r,0) for r in R_LEVELS} }")

    df_new = df.copy()
    rows = []
    for c in unrelated:
        r_target = r_assign[c]
        if r_target == 0.0:
            rows.append(dict(scenario=sid, concept=c, role="independent_null", parent_name=None,
                              parent_role=None, target_r=0.0, achieved_r=np.nan,
                              in_default_q20=(c in q20), reassigned_from_parent=None))
            continue

        parent = parent_of[c]
        parent_role = roles[parent]
        parent_vals = df[parent].values
        child_vals_encoded_order = df[c].values  # original order, values will be permuted
        seed_ck = abs(hash((sid, c))) % (2 ** 31)
        rng_c = np.random.default_rng(seed_ck)

        new_vals, achieved_r, rho, feasible = rank_preserving_remap(
            parent_vals, child_vals_encoded_order, r_target, rng_c)

        reassigned_from = None
        if not feasible:
            # try every remaining encoded-only parent (higher state count first) before giving up
            candidates = sorted(image_edge, key=lambda p: -df[p].nunique())
            for alt_parent in candidates:
                if alt_parent == parent:
                    continue
                new_vals, achieved_r, rho, feasible = rank_preserving_remap(
                    df[alt_parent].values, child_vals_encoded_order, r_target, rng_c)
                if feasible:
                    reassigned_from = parent
                    parent, parent_role = alt_parent, roles[alt_parent]
                    break

        if feasible:
            df_new[c] = new_vals
        else:
            print(f"[WARN] {sid[-20:]}/{c}: target r={r_target} infeasible even after reassignment "
                  f"(best achieved={achieved_r:.3f} with parent={parent}) -- leaving UNCHANGED")
            achieved_r = np.nan

        rows.append(dict(scenario=sid, concept=c, role="correlated_null", parent_name=parent,
                          parent_role=parent_role, target_r=r_target, achieved_r=achieved_r,
                          in_default_q20=(c in q20), reassigned_from_parent=reassigned_from))

    if backup:
        bak_path = csv_path.replace(".csv", "_pre_resample.csv.bak")
        legacy_bak_path = csv_path.replace(".csv", "_pre_route_a.csv.bak")  # name used by earlier runs / the paper's data
        if __import__("os").path.exists(legacy_bak_path):
            bak_path = legacy_bak_path
        if not __import__("os").path.exists(bak_path):
            df.to_csv(bak_path, index=False)
            print(f"[{sid[-20:]}] backup written: {bak_path}")
        else:
            print(f"[{sid[-20:]}] backup already exists, not overwriting: {bak_path}")

    df_new.to_csv(csv_path, index=False)
    print(f"[{sid[-20:]}] resampled test_all written: {csv_path}")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario_id", default=None, help="Pilot mode: only this scenario (full SCENARIO_IDS entry).")
    ap.add_argument("--no_backup", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="Compute the assignment but do not write CSVs.")
    args = ap.parse_args()

    scenarios = [args.scenario_id] if args.scenario_id else SCENARIO_IDS
    assert all(s in SCENARIO_IDS for s in scenarios), f"unknown scenario_id(s): {scenarios}"

    all_assignments = []
    for sid in scenarios:
        if args.dry_run:
            # dry run still needs to write CSVs to compute achieved_r honestly (remap must be
            # applied to test it), so run into a throwaway copy instead of skipping entirely
            scenario_full = f"toybrains_n5000_{sid}"
            csv_path = glob(join(_HERE, "dataset", scenario_full, "test_all", "toybrains*.csv"))[0]
            import shutil, tempfile, os
            tmp_copy = csv_path + ".dry_run_tmp"
            shutil.copy(csv_path, tmp_copy)
            try:
                df = pd.read_csv(csv_path)
                assign_df = resample_scenario(sid, seed=MASTER_SEED, backup=False)
            finally:
                shutil.move(tmp_copy, csv_path)  # restore original, discard the dry-run write
            print(f"[{sid[-20:]}] DRY RUN -- original test_all restored, no permanent changes")
        else:
            assign_df = resample_scenario(sid, seed=MASTER_SEED, backup=not args.no_backup)
        all_assignments.append(assign_df)

    df_assign = pd.concat(all_assignments, ignore_index=True)
    out_path = join(FIGURES_DIR, "toybrains_concept-roles.csv")
    if args.scenario_id:
        # pilot mode: merge into any existing assignment table rather than clobbering other scenarios
        if __import__("os").path.exists(out_path):
            prior = pd.read_csv(out_path)
            prior = prior[prior["scenario"] != args.scenario_id]
            df_assign = pd.concat([prior, df_assign], ignore_index=True)
    df_assign.to_csv(out_path, index=False)
    print(f"[write] {out_path} ({len(df_assign)} rows)")

    achieved = df_assign[df_assign["target_r"] > 0].dropna(subset=["achieved_r"])
    gap = (achieved["achieved_r"] - achieved["target_r"]).abs()
    print(f"[sanity] {len(achieved)}/{(df_assign['target_r']>0).sum()} correlated-null concepts resampled successfully; "
          f"max |achieved-target| = {gap.max():.4f}, mean = {gap.mean():.4f}")
    n_infeasible = (df_assign["target_r"] > 0).sum() - len(achieved)
    if n_infeasible:
        print(f"[WARN] {n_infeasible} concept(s) left unchanged (infeasible even after reassignment)")
