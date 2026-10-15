"""
Ground-truth chain, step 1 (see README.md): first-order variance indices (eps2/eta2) of every concept at
every layer, for the full 6 scenarios x 5 architectures x 3 trials = 90-model grid.

Purpose: eps2_std(z) = bias-corrected share of the variance of layer l's (standardized) activations that
the states of concept z explain, on the test_all split. gt_var_assemble_1d_primary.py turns these into the
ground-truth importance. STD (activations standardized per dimension, matching icon.py's per-fit
centering/scaling) is the primary convention; RAW is kept as a secondary column for a robustness check.
No new GPU work: the activations come from step 3.

Inputs (relative to the experiment directory): output/<scenario>__<arch>/<trial>/checkpoints/*.ckpt (only
its file name is used) and deeprepvizlog/<epoch>/{data.csv, layer{3,4,5}/tensors.h5};
dataset/toybrains_n5000_<scenario>/test_all/toybrains*.csv (the resampled table, via
gt_var_concepts.derive_concept_roles for the roles).
Outputs: figures/gt_var_full_grid_1a_results.parquet, or with --scenario_id one
figures/gt_var_full_grid_1a_results__<scenario>.parquet per scenario (script_full_grid_1a_array.sh runs the
six scenarios in parallel; combine_full_grid_1a.py then merges them).
"""
import sys, os, json, time
from os.path import join, dirname, abspath, exists
from glob import glob

import numpy as np
import pandas as pd
import h5py

_HERE = dirname(abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gt_var_stats import eta2_eps2, standardize_self
from gt_var_concepts import SCENARIO_IDS, derive_concept_roles

ARCHITECTURES = ["SimpleCNN_512-128", "SimpleCNN_1024-256", "SimpleCNN_2048-512",
                 "SimpleCNN_4096-1024", "SimpleCNN_8192-2048"]
TRIALS = ["trial_0", "trial_1", "trial_2"]
LAYERS = ("layer3", "layer4", "layer5")
LAYER_ALIAS = {"layer3": "H_{L-2}", "layer4": "H_{L-1}", "layer5": "H_L"}
FIGURES_DIR = join(_HERE, "figures")


def resolve_checkpoint_epoch_dir(scenario_full, arch, trial):
    ckpt_glob = join(_HERE, "output", f"{scenario_full}__{arch}", trial, "checkpoints", "*.ckpt")
    ckpts = sorted(glob(ckpt_glob))
    if not ckpts:
        return None, None
    ckpt = ckpts[0]
    epoch_str = ckpt.split("/")[-1].replace(".ckpt", "")
    epoch_dir = join(_HERE, "output", f"{scenario_full}__{arch}", trial, "deeprepvizlog", epoch_str)
    return ckpt, epoch_dir


def load_test_all_covariates(scenario_full, ids):
    ds_dir = join(_HERE, "dataset", scenario_full, "test_all")
    matches = glob(join(ds_dir, "toybrains*.csv"))
    assert len(matches) == 1, f"Expected 1 toybrains csv under {ds_dir}, found {len(matches)}"
    df = pd.read_csv(matches[0]).set_index("subjectID")
    missing = set(ids) - set(df.index)
    assert not missing, f"{scenario_full}: {len(missing)} test_all IDs missing from covariate table"
    return df.loc[ids]


def dims_from_arch(arch):
    # 'SimpleCNN_4096-1024' -> (antepenult=4096, penult=1024)
    dims = arch.replace("SimpleCNN_", "").split("-")
    return int(dims[0]), int(dims[1])


def run_one(scenario_id, arch, trial, roles_cache):
    scenario_full = f"toybrains_n5000_{scenario_id}"
    ckpt, epoch_dir = resolve_checkpoint_epoch_dir(scenario_full, arch, trial)
    if ckpt is None:
        print(f"[skip] {scenario_id[-20:]}/{arch}/{trial}: no checkpoint found")
        return []

    data_csv = pd.read_csv(join(epoch_dir, "data.csv"))
    mask = (data_csv["datasplit"] == "test_all").values
    ids = data_csv.loc[mask, "IDs"].values
    n_test_all = mask.sum()
    if n_test_all == 0:
        print(f"[skip] {scenario_id[-20:]}/{arch}/{trial}: no test_all rows")
        return []

    cov_df = load_test_all_covariates(scenario_full, ids)
    if scenario_id not in roles_cache:
        roles_cache[scenario_id] = derive_concept_roles(scenario_id, df_test_all=cov_df)
    roles = roles_cache[scenario_id]
    concepts = [c for c in roles if c in cov_df.columns]
    antepenult_dim, penult_dim = dims_from_arch(arch)

    rows = []
    for layer in LAYERS:
        with h5py.File(join(epoch_dir, layer, "tensors.h5"), "r") as f:
            H_raw = f["acts"][:][mask]
        H_std, _ = standardize_self(H_raw)

        for concept in concepts:
            groups = cov_df[concept].values
            res_raw = eta2_eps2(H_raw, groups)
            res_std = eta2_eps2(H_std, groups)
            rows.append(dict(
                scenario=scenario_id, arch=arch, trial=trial,
                h_antepenult_dim=antepenult_dim, h_penult_dim=penult_dim,
                layer=layer, layer_alias=LAYER_ALIAS[layer],
                concept=concept, role=roles[concept], k_z=res_raw["k"], n=res_raw["n"],
                eta2_raw=res_raw["eta2"], eps2_raw=res_raw["eps2"],
                eta2_std=res_std["eta2"], eps2_std=res_std["eps2"],
            ))
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario_id", default=None,
                     help="Restrict to one scenario (for SLURM array parallelization -- see "
                          "script_full_grid_1a_array.sh). Writes a per-scenario parquet instead "
                          "of the combined file; combine_full_grid_1a.py merges them afterward.")
    args = ap.parse_args()

    scenarios = [args.scenario_id] if args.scenario_id else SCENARIO_IDS
    assert all(s in SCENARIO_IDS for s in scenarios), f"unknown scenario_id(s): {scenarios}"

    t0 = time.time()
    all_rows = []
    roles_cache = {}
    n_done, n_skip = 0, 0
    for scenario_id in scenarios:
        for arch in ARCHITECTURES:
            for trial in TRIALS:
                rows = run_one(scenario_id, arch, trial, roles_cache)
                if rows:
                    all_rows.extend(rows)
                    n_done += 1
                else:
                    n_skip += 1
        print(f"[full_grid_1a] {scenario_id[-20:]} done ({time.time()-t0:.0f}s elapsed)")

    df = pd.DataFrame(all_rows)
    if args.scenario_id:
        out_path = join(FIGURES_DIR, f"gt_var_full_grid_1a_results__{args.scenario_id[-20:]}.parquet")
    else:
        out_path = join(FIGURES_DIR, "gt_var_full_grid_1a_results.parquet")
    df.to_parquet(out_path, index=False)
    print(f"[write] {out_path} ({len(df)} rows, {n_done} model-scenario combos done, {n_skip} skipped)")
    print(f"[full_grid_1a] total time: {time.time()-t0:.0f}s")
