"""
Re-score every C-XAI method against the primary (marginal, STD, per-concept) ground truth, emitting
TV^l_m + role-wise decomposition, across every (metric, n, q, layer, scenario, arch, trial) combination
already computed in the pipeline.

Inputs: output/*/trial_*/deeprepvizlog/<epoch>/metametadata.json (keys `act_metrics` from 04_run_backend.py
and `gt_var` from gt_var_assemble_1d_primary.py) and figures/toybrains_concept-roles.csv + the dataset
tables (through gt_var_concepts.derive_concept_roles()). Output (when run as a script):
figures/gt_var_TV_scores.parquet; the notebook 05_show_results.ipynb imports run_one() from here instead.

TV^l_m = 0.5 * sum_{z in Q} |Imp_m(z) - gr_Q(z)|

  - Q = exactly the concepts a given metric setting reports (excludes 'unexplained', which has no
    gt_var equivalent).
  - Imp_m(z): the method's own score for z, RENORMALIZED to sum to 1 over Q (same relativization
    05_show_results.ipynb applies).
  - gr_Q(z): gt_var's per-concept marginal value for z, RESTRICTED to Q and RENORMALIZED to sum to
    1 over Q (i.e. gr_Q(unexplained) = 1 - sum_Q gr(z) is not left unattributed). Renormalizing
    is required so TV is compared between two proper simplices over the same support and stays
    bounded in [0,1].
  - Whenever 'lbl_y' is in Q, its ground-truth target is gt_var['vent_thick'] (l_d), NOT gt_var's own
    lbl_y value (stored separately as 'lbl_y_own', a diagnostic-only quantity, see
    gt_var_assemble_1d_primary.py): l_d is unobservable and y is its proxy, so every method's Imp(y)
    is scored against gr(l_d) by construction, not against gr(y).

Role-wise decomposition: TV is a sum over z in Q, so it partitions exactly by z's role. Buckets
(6-way taxonomy of gt_var_concepts.py): tv_confounder, tv_encoded_only, tv_label_only, tv_correlated_null,
tv_independent_null, tv_outcome (the l_d-substituted channel -- vent_thick itself is never a
reported concept, since l_d is unobservable by construction, so this bucket is the only place
l_d's proxy cost shows up). tv_direct is never populated for the same reason and is omitted.
correlated_null/independent_null is the split of the 82 concepts without any causal edge, made by
gt_var_resample_nulls.py: mass on tv_correlated_null is a collinearity-driven false positive
(the concept was resampled to correlate with a real parent); mass on tv_independent_null
is ordinary estimator noise/overfitting on a concept with no such correlation.

Writes gt_var_TV_scores.parquet (long form, one row per scenario/arch/trial/layer/metric/n/q).
"""
import sys, os, json, time
from os.path import join, dirname, abspath
from glob import glob

import numpy as np
import pandas as pd

_HERE = dirname(abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gt_var_concepts import SCENARIO_IDS, derive_concept_roles

ARCHITECTURES = ["SimpleCNN_512-128", "SimpleCNN_1024-256", "SimpleCNN_2048-512",
                 "SimpleCNN_4096-1024", "SimpleCNN_8192-2048"]
TRIALS = ["trial_0", "trial_1", "trial_2"]
LAYERS = ("layer3", "layer4", "layer5")
LAYER_ALIAS = {"layer3": "H_{L-2}", "layer4": "H_{L-1}", "layer5": "H_L"}
FIGURES_DIR = join(_HERE, "figures")

ROLE_BUCKETS = ("outcome", "confounder", "encoded_only", "label_only", "correlated_null", "independent_null")


def resolve_epoch_dir(scenario_full, arch, trial):
    """deeprepvizlog/<epoch> folder of the checkpoint of (scenario, arch, trial), or None.
    The epoch name comes from the checkpoint file (checkpoints/<epoch>.ckpt) when it exists. Without the
    (large) checkpoints -- figures-only reproduction from the released metametadata.json files -- the
    deeprepvizlog/epoch=* folder is used instead (the only one per trial; if there are several,
    the one named in deeprepvizlog/best_checkpoint.json)."""
    trial_dir = join(_HERE, "output", f"{scenario_full}__{arch}", trial)
    ckpts = sorted(glob(join(trial_dir, "checkpoints", "*.ckpt")))
    if ckpts:
        epoch_str = ckpts[0].split("/")[-1].replace(".ckpt", "")
        return join(trial_dir, "deeprepvizlog", epoch_str)
    drv_dir = join(trial_dir, "deeprepvizlog")
    epoch_dirs = sorted(d for d in glob(join(drv_dir, "epoch=*")) if os.path.isdir(d))
    if len(epoch_dirs) > 1 and os.path.isfile(join(drv_dir, "best_checkpoint.json")):
        with open(join(drv_dir, "best_checkpoint.json")) as f:
            best = join(drv_dir, json.load(f).get("ckpt_name", ""))
        if best in epoch_dirs:
            return best
    return epoch_dirs[0] if epoch_dirs else None


def concept_role(concept, roles, l_d_name="vent_thick"):
    """z's scoring-role bucket. 'lbl_y' always scores as 'outcome' (the l_d-proxy channel)
    regardless of its own gt_var role tag; every other concept uses its derive_concept_roles()
    role."""
    if concept == "lbl_y":
        return "outcome"
    return roles.get(concept)


def score_one_metric_setting(scores_dict, gt_var_layer, roles, l_d_name="vent_thick",
                              return_concepts=False):
    """scores_dict: {concept: raw_score} for one (metric, n, q, layer). Returns
    (TV, {role: tv_role}, n_concepts, degenerate) or None if too few concepts / degenerate
    ground truth. `degenerate` is True when the method produced a non-informative output and was
    scored as uniform -- see the block below.

    return_concepts=True additionally appends a 5th element, {concept: 0.5*abs_diff} (each
    concept's own contribution to TV, summing back to tv_total) -- off by default so every
    existing caller's 4-tuple unpacking (run_one(), _score_tv()) is unaffected."""
    concepts = [c for c in scores_dict.keys() if c != "unexplained"]
    if len(concepts) < 2:
        return None
    if any(scores_dict[c] is None for c in concepts):
        # degenerate for this (metric, n, q) -- e.g. svm_probe at very small n can leave one
        # concept's score as None (zero variance in that sample draw); treated like any other
        # unscoreable setting rather than crashing np.array(..., dtype=float64) below.
        return None

    raw_imp = np.array([scores_dict[c] for c in concepts], dtype=np.float64)
    imp_sum = raw_imp.sum()
    imp_l1 = np.abs(raw_imp).sum()
    # ---- degenerate method output: score as UNIFORM, never drop -------------------------------
    # A non-positive (or negligible-relative-to-L1) sum means the method's renormalization is not
    # defined: there is no positive mass to distribute. Previously such rows returned None, i.e.
    # the checkpoint was EXCLUDED from that method's mean. That is selection on the outcome --
    # the exclusion is decided by the method's own output, and since a degenerate output would
    # score badly, dropping it biases the reported error DOWNWARD. Measured effect before this
    # change: r2_conditional was scored on only 50/90 checkpoints at H_{L-1}.
    #
    # TVD compares two probability vectors over the supplied set. A method that has produced no
    # information has no basis for preferring any concept, and the distribution representing "no
    # information" over a finite set is the uniform one. So score 1/|C'| for every concept and
    # keep the row. This is applied to EVERY metric identically -- no method is special-cased --
    # and flagged via the returned `degenerate` boolean so the rate stays auditable.
    degenerate = (not np.isfinite(imp_sum)) or imp_sum <= 0 or (imp_l1 > 0 and imp_sum < 0.01 * imp_l1)
    if degenerate:
        imp = np.full(len(concepts), 1.0 / len(concepts), dtype=np.float64)
    else:
        imp = raw_imp / imp_sum  # renormalize method's own score to sum to 1 over Q

    gr_raw = []
    for c in concepts:
        target_key = l_d_name if c == "lbl_y" else c
        gr_raw.append(gt_var_layer.get(target_key, np.nan))
    gr_raw = np.array(gr_raw, dtype=np.float64)
    if np.any(np.isnan(gr_raw)):
        return None
    gr_sum = gr_raw.sum()
    if not np.isfinite(gr_sum) or gr_sum <= 0:
        return None
    gr = gr_raw / gr_sum  # renormalize ground truth to sum to 1 over the SAME Q

    abs_diff = np.abs(imp - gr)
    tv_total = 0.5 * abs_diff.sum()
    # Safety net retained for a DIFFERENT failure than the one handled above: TV is bounded in
    # [0,1] only when `imp` is a proper simplex. A metric with signed per-concept scores can pass
    # the sum check yet still contain entries outside [0,1] (a large negative paired with an even
    # larger positive), which inflates TV without bound. With the *_noclip metrics removed
    # every remaining metric is non-negative, so this should now never fire -- it is kept as an
    # assertion-in-effect rather than an expected code path, and scored as uniform (not dropped)
    # for the same anti-selection reason as above.
    if tv_total > 1.0 + 1e-6:
        imp = np.full(len(concepts), 1.0 / len(concepts), dtype=np.float64)
        abs_diff = np.abs(imp - gr)
        tv_total = 0.5 * abs_diff.sum()
        degenerate = True

    tv_by_role = {b: 0.0 for b in ROLE_BUCKETS}
    for c, d in zip(concepts, abs_diff):
        role = concept_role(c, roles)
        if role in tv_by_role:
            tv_by_role[role] += 0.5 * d
        # concepts with an unrecognized/missing role (shouldn't happen) are still counted in
        # tv_total above but skipped from the role breakdown -- breakdown buckets should sum to
        # tv_total; any gap here is a signal to investigate, not silently absorbed.

    if return_concepts:
        return tv_total, tv_by_role, len(concepts), degenerate, dict(zip(concepts, 0.5 * abs_diff))
    return tv_total, tv_by_role, len(concepts), degenerate


def run_one(scenario_id, arch, trial, roles_cache):
    scenario_full = f"toybrains_n5000_{scenario_id}"
    epoch_dir = resolve_epoch_dir(scenario_full, arch, trial)
    if epoch_dir is None:
        return []
    meta_path = join(epoch_dir, "metametadata.json")
    with open(meta_path) as f:
        meta = json.load(f)
    if "gt_var" not in meta or "act_metrics" not in meta:
        return []

    if scenario_id not in roles_cache:
        roles_cache[scenario_id] = derive_concept_roles(scenario_id)
    roles = roles_cache[scenario_id]

    rows = []
    for layer in LAYERS:
        gt_var_layer = meta["gt_var"]["by_layer"].get(layer)
        if gt_var_layer is None:
            continue
        act = meta["act_metrics"].get(f"acts_{layer}", {})
        for metric_setting, payload in act.items():
            if metric_setting.startswith("_"):
                continue
            if "p_value" in metric_setting:
                continue  # p-values, not importance scores -- matches 05_show_results.ipynb cell 8's own filter
            if "relevance" not in payload:
                continue
            parts = metric_setting.split("-")
            if len(parts) != 3:
                continue
            metric_name, n_str, q_str = parts
            if not (n_str.startswith("n") and q_str.startswith("q")):
                continue
            if metric_name.endswith("_noclip"):
                continue  # the unclipped R^2 variants are retired (stored keys are ignored)
            if metric_name == "brcav":
                continue  # exactly all-zero (100% degenerate) on every checkpoint/layer/setting, so
                          # it carried no information. Not requested by 04_run_backend.py any more;
                          # this skip only ignores brcav-* keys still stored in older metametadata.json.
            result = score_one_metric_setting(payload["relevance"], gt_var_layer, roles)
            if result is None:
                continue
            tv_total, tv_by_role, n_concepts, degenerate = result
            row = dict(scenario=scenario_id, arch=arch, trial=trial, layer=layer,
                       layer_alias=LAYER_ALIAS[layer], metric=metric_name,
                       n_samples=int(n_str[1:]), q_covs=int(q_str[1:]),
                       TV=tv_total, n_concepts_scored=n_concepts, degenerate=degenerate)
            for b in ROLE_BUCKETS:
                row[f"tv_{b}"] = tv_by_role[b]
            rows.append(row)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    all_rows = []
    roles_cache = {}
    n_done, n_skip = 0, 0
    for scenario_id in SCENARIO_IDS:
        for arch in ARCHITECTURES:
            for trial in TRIALS:
                rows = run_one(scenario_id, arch, trial, roles_cache)
                if rows:
                    all_rows.extend(rows)
                    n_done += 1
                else:
                    n_skip += 1
        print(f"[score_methods] {scenario_id[-20:]} done ({time.time()-t0:.0f}s elapsed)")

    df = pd.DataFrame(all_rows)
    out_path = join(FIGURES_DIR, "gt_var_TV_scores.parquet")
    df.to_parquet(out_path, index=False)
    print(f"[write] {out_path} ({len(df)} rows, {n_done} model combos, {n_skip} skipped)")
    print(f"[score_methods] metrics found: {sorted(df['metric'].unique())}")
    print(f"[score_methods] total time: {time.time()-t0:.0f}s")

    # sanity: role buckets should sum to TV_total (within float tolerance)
    role_sum = df[[f"tv_{b}" for b in ROLE_BUCKETS]].sum(axis=1)
    gap = (df["TV"] - role_sum).abs()
    print(f"[sanity] max |TV - sum(role buckets)| = {gap.max():.2e} (should be ~0)")
