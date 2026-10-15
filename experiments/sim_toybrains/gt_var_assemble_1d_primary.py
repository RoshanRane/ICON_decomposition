"""
Ground-truth chain, step 3 (see README.md): assemble the primary ground truth `gt_var` of every checkpoint.

The PRIMARY ground truth is the marginal, bias-corrected correlation ratio measured on test_all (STD
convention), for EVERY concept including l_d, c1, c2 -- not the Shapley/coalition decomposition of the
per-OOD-split balanced accuracies (stored under `ground_truth` in metametadata.json, used only as a
robustness check).

gt_var(z) = eps2_std(z), for every concept z EXCEPT lbl_y (encoded_only + label_only + null concepts +
confounders + direct, ~101 concepts). lbl_y is stored separately (gt_var_y_own) but EXCLUDED from the
sum/unexplained calculation -- y has no causal edge into any image attribute (it's a sink node), so its
marginal association with H_l is entirely attributable to l_d/c1/c2's own contributions re-expressed
through the label channel; summing it in would double-count that quantity.

unexplained = 1 - sum(all summed concepts). vent_thick's own value is what methods' Imp(y) gets
scored against (l_d-for-y substitution) -- this is applied explicitly at TV-scoring time
(gt_var_score_methods.py), not baked into this assembly or into vizutils.py's loader.

Concepts with role in {label_only, correlated_null, independent_null}
(gt_var_concepts.zero_by_construction()) have no causal edge into the image, so their gt_var is fixed at
exactly 0 here rather than the estimated eps2_std -- summed/unexplained above already reflects this. The raw
estimated eps2_std remains available, unmodified, in gt_var_full_grid_1a_results.parquet (e.g. to compare the
observational eps2 of the correlated_null concepts with achieved_r^2 * gr(parent)).

Inputs: figures/gt_var_full_grid_1a_results.parquet (combine_full_grid_1a.py); every checkpoint's
output/<scenario>__<arch>/<trial>/deeprepvizlog/<epoch>/metametadata.json, which must already contain the
`ground_truth` key (written by 04_run_backend.py).
Outputs: figures/gt_var_full_grid_1d_primary.parquet, and the `gt_var` key of every metametadata.json
(schema_version 0.3.0, plus the git commit of this repository and the time of the run), written with the same
read-modify-write pattern as the other steps: `ground_truth`/`act_metrics`/`metrics` are never touched.
Do not run it concurrently with step 4 (04_run_backend.py): both rewrite the whole metametadata.json.
"""
import sys, os, json, subprocess
from os.path import join, dirname, abspath, exists
from glob import glob
from datetime import datetime, timezone

import numpy as np
import pandas as pd

_HERE = dirname(abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gt_var_concepts import SCENARIO_IDS, zero_by_construction

ARCHITECTURES = ["SimpleCNN_512-128", "SimpleCNN_1024-256", "SimpleCNN_2048-512",
                 "SimpleCNN_4096-1024", "SimpleCNN_8192-2048"]
TRIALS = ["trial_0", "trial_1", "trial_2"]
LAYERS = ("layer3", "layer4", "layer5")
LAYER_ALIAS = {"layer3": "H_{L-2}", "layer4": "H_{L-1}", "layer5": "H_L"}
FIGURES_DIR = join(_HERE, "figures")
SCHEMA_VERSION = "0.3.0"  # 0.3.0: primary ground truth is the pure marginal (STD) index for every
                          # concept including l_d/c1/c2 (0.2.0 mixed in the Shapley decomposition)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_HERE,
                                        stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def resolve_epoch_dir(scenario_full, arch, trial):
    ckpts = sorted(glob(join(_HERE, "output", f"{scenario_full}__{arch}", trial, "checkpoints", "*.ckpt")))
    if not ckpts:
        return None
    ckpt = ckpts[0]
    epoch_str = ckpt.split("/")[-1].replace(".ckpt", "")
    return join(_HERE, "output", f"{scenario_full}__{arch}", trial, "deeprepvizlog", epoch_str)


def assemble_one(scenario_id, arch, trial, df_1a):
    sub = df_1a[(df_1a["scenario"] == scenario_id) & (df_1a["arch"] == arch) & (df_1a["trial"] == trial)]
    if len(sub) == 0:
        return []

    rows = []
    for layer in LAYERS:
        sub_l = sub[sub["layer"] == layer]
        y_row = sub_l[sub_l["concept"] == "lbl_y"]
        gt_var_y_own = float(y_row["eps2_std"].iloc[0]) if len(y_row) else np.nan

        summed = sub_l[sub_l["concept"] != "lbl_y"].copy()
        # Roles with no causal edge into the image (label_only, correlated_null,
        # independent_null) get gt_var=0 BY CONSTRUCTION -- read off the generative graph, not
        # estimated -- regardless of the real (but noisy, and for correlated_null concepts
        # collinearity-inflated) eps2_std sitting in df_1a. That raw estimated value is still
        # available unmodified in gt_var_full_grid_1a_results.parquet as a diagnostic
        # (compared there against achieved_r^2 * gr(parent)); it just doesn't feed `gt_var` here.
        is_zeroed = summed["role"].map(zero_by_construction)
        summed["gt_var_value"] = np.where(is_zeroed, 0.0, summed["eps2_std"])
        explained_sum = summed["gt_var_value"].sum()
        unexplained = 1.0 - explained_sum

        for _, r in summed.iterrows():
            rows.append(dict(scenario=scenario_id, arch=arch, trial=trial, layer=layer,
                              layer_alias=LAYER_ALIAS[layer], concept=r["concept"], role=r["role"],
                              source=("zero_by_construction" if zero_by_construction(r["role"])
                                      else "eps2_std_marginal"),
                              gt_var=r["gt_var_value"]))
        rows.append(dict(scenario=scenario_id, arch=arch, trial=trial, layer=layer,
                          layer_alias=LAYER_ALIAS[layer], concept="unexplained", role="residual",
                          source="1 - sum(explained, excl. y)", gt_var=unexplained))
        rows.append(dict(scenario=scenario_id, arch=arch, trial=trial, layer=layer,
                          layer_alias=LAYER_ALIAS[layer], concept="lbl_y_own", role="y_diagnostic_only",
                          source="eps2_std_marginal (NOT in sum/unexplained -- diagnostic only, see module docstring)",
                          gt_var=gt_var_y_own))
    return rows


if __name__ == "__main__":
    df_1a = pd.read_parquet(join(FIGURES_DIR, "gt_var_full_grid_1a_results.parquet"))

    all_rows = []
    n_done, n_skip = 0, 0
    for scenario_id in SCENARIO_IDS:
        for arch in ARCHITECTURES:
            for trial in TRIALS:
                rows = assemble_one(scenario_id, arch, trial, df_1a)
                if rows:
                    all_rows.extend(rows)
                    n_done += 1
                else:
                    n_skip += 1
        print(f"[assemble_1d_primary] {scenario_id[-20:]} done")

    df = pd.DataFrame(all_rows)
    out_path = join(FIGURES_DIR, "gt_var_full_grid_1d_primary.parquet")
    df.to_parquet(out_path, index=False)
    print(f"[write] {out_path} ({len(df)} rows, {n_done} model combos assembled, {n_skip} skipped)")

    generated_at = datetime.now(timezone.utc).isoformat()
    commit = _git_commit()
    n_written, n_missing_gt = 0, 0
    for scenario_id in SCENARIO_IDS:
        scenario_full = f"toybrains_n5000_{scenario_id}"
        for arch in ARCHITECTURES:
            for trial in TRIALS:
                sub = df[(df["scenario"] == scenario_id) & (df["arch"] == arch) & (df["trial"] == trial)]
                if len(sub) == 0:
                    continue
                epoch_dir = resolve_epoch_dir(scenario_full, arch, trial)
                if epoch_dir is None:
                    continue
                meta_path = join(epoch_dir, "metametadata.json")
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                if "ground_truth" not in meta:
                    print(f"[SKIP] {meta_path}: no existing 'ground_truth' key")
                    n_missing_gt += 1
                    continue

                gt_var_block = {"schema_version": SCHEMA_VERSION, "commit": commit,
                                 "generated_at": generated_at, "by_layer": {}}
                for layer in LAYERS:
                    layer_sub = sub[sub["layer"] == layer]
                    gt_var_block["by_layer"][layer] = {r["concept"]: r["gt_var"] for _, r in layer_sub.iterrows()}

                meta["gt_var"] = gt_var_block  # OVERWRITES the old Shapley-mixed 'gt_var' block with
                                                # the new pure-marginal primary definition; never
                                                # touches 'ground_truth'/'act_metrics'/'metrics'
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)
                n_written += 1
    print(f"[metametadata] wrote primary 'gt_var' key to {n_written} checkpoints, {n_missing_gt} skipped")
