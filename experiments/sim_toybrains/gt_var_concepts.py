# Concept roles of every ToyBrains scenario, and the concept-selection order of the q-sweep.
#
# The roles are derived DATA-DRIVEN from D^test-all itself, not from the RULES_COV_TO_GEN /
# COV_TO_LATENTS / COV_TO_LABEL text of any config file. The 6-role taxonomy is
#   outcome / confounder / encoded_only / label_only / correlated_null / independent_null
# (plus 'direct' = the true-signal latent vent_thick). 'encoded_only' = a concept with an edge into the
# image only, 'outcome' = lbl_y. The 82 concepts without any causal edge into the image or the outcome are
# split into 'correlated_null' (~60, resampled by gt_var_resample_nulls.py to correlate with a real parent at
# r in {0.2, 0.4, 0.6}) and 'independent_null' (the rest, left untouched). Both null roles have TRUE
# importance 0 by construction (see zero_by_construction() below) -- they differ only in whether a method
# can be fooled by collinearity with a real parent (correlated_null) or not (independent_null).
# (Display names with hyphens, e.g. "encoded-only", live in the presentation layer of the notebook;
# the role strings here use underscores.)
#
# Why data-driven: for the scenario c1y065_c2y070_Xy050 (S5) the declared image_edge/unrelated split of
# its config file was found to be stale relative to the generated data (checked by an independent
# cross-check and an exhaustive covariate-genvar association scan); the other 5 scenarios' configs match
# their data. Rather than trust a text file that can silently drift from what was generated,
# encoded_only vs null is determined empirically, every time, from the actual covariate/genvar table.
#
# The confounder / direct / label_only / outcome roles are NOT re-derived this way: their identity is fixed
# by the design of this experiment (cov_1_cat2/cov_2_cont are always the 2 confounders, vent_thick is
# always the direct pathway, cov_3/4/5_cont are always label_only for the "err3" scenarios, lbl_y is the
# label); only COV_TO_LATENTS (i.e. encoded_only) had drifted in S5.
#
# Inputs (paths relative to this directory): configs/<scenario>_test_all.py;
#   dataset/toybrains_n5000_<scenario>/test_all/toybrains*.csv and, if present, its copy from before the
#   null resampling (toybrains*_pre_resample.csv.bak, written by gt_var_resample_nulls.py; the former name _pre_route_a.csv.bak is also read);
#   figures/toybrains_concept-roles.csv (the resampling log written by gt_var_resample_nulls.py).
# Outputs: none -- library module, imported by 04_run_backend.py, the gt_var_* scripts and 05_show_results.ipynb.
import importlib.util
from os.path import join, dirname, abspath, exists
from glob import glob

import numpy as np
import pandas as pd

_HERE = dirname(abspath(__file__))

# The 6 base scenario config stems S1-S6 (see README.md).
SCENARIO_IDS = [
    "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y050_c2y078_Xy085_err3",  # S1
    "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y050_c2y090_Xy078_err3",  # S2
    "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y055_c2y090_Xy080_err3",  # S3
    "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y067_c2y050_Xy075_err3",  # S4
    "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y065_c2y070_Xy050_err3",  # S5
    "con2_vent-thick_cov-1-cat2_cov-2-cont_cX099_c1y065_c2y085_Xy065_err3",  # S6
]

# Fixed-by-design roles, identical across every scenario in this experiment (see module docstring).
FIXED_CONFOUNDERS = {"cov_1_cat2", "cov_2_cont"}
FIXED_DIRECT = {"vent_thick"}
FIXED_LABEL_ONLY = {"cov_3_cont", "cov_4_cont", "cov_5_cont"}  # "err3" convention
FIXED_Y = {"lbl_y"}

GENVARS = ["brain-int_border", "brain-int_fill", "brain-vol_radmajor", "brain-vol_radminor",
           "brain_thick", "shape-botl_int", "shape-botl_vol", "shape-botr_int", "shape-botr_vol",
           "shape-midl_int", "shape-midl_vol", "shape-midr_int", "shape-midr_vol",
           "shape-top_int", "shape-top_vol", "vent_thick"]

N_IMAGE_EDGE = 13

# Roles whose true gr is 0 BY CONSTRUCTION (read off the generative graph, never estimated).
# 'direct' is deliberately excluded even though it has no image edge INTO anything
# else (it IS the image edge) -- vent_thick's own gr is a real, estimated, nonzero quantity.
ZERO_BY_CONSTRUCTION_ROLES = {"label_only", "correlated_null", "independent_null"}


def zero_by_construction(role):
    """True iff `role` has no causal path into the image, so its ground-truth gr is fixed at 0
    rather than estimated. Used by gt_var_assemble_1d_primary.py (assembly-time gr override) so the
    by-construction-zero group is defined in exactly one place."""
    return role in ZERO_BY_CONSTRUCTION_ROLES


def _confound_correlated_concepts(scenario_id, n_per_confounder=3, seed=42):
    """The correlated_null concepts whose resampled parent is a CONFOUNDER (not an encoded_only
    concept) -- n_per_confounder (default 3) RANDOMLY sampled per confounder out of that
    confounder's candidates (9 each, at target_r in {0.2,0.4,0.6}), grouped by confounder in
    ascending confounder-index order. Used by build_covs_priority_order() to place "the concepts
    correlated with each confounder" right after the confounders themselves, before any other concept.

    A random sample of 3 per confounder (rather than the single lowest-covariate-index child), since a
    single deterministic pick isn't representative of that confounder's correlated concepts as a
    group. Seeded and deterministic per scenario_id (same seed=42 convention as the rest of this
    module), so re-running produces the same picks.

    Returns [] if the assignment table doesn't exist yet (mirrors
    _load_resampling_assignment()'s lazy/optional behavior)."""
    path = join(_HERE, "figures", "toybrains_concept-roles.csv")
    if not exists(path):
        return []
    df = pd.read_csv(path)
    sub = df[(df["scenario"] == scenario_id) & (df["parent_role"] == "confounder")].copy()
    if sub.empty:
        return []
    sub["_parent_idx"] = sub["parent_name"].str.split("_").str[1].astype(int)
    picks = []
    for parent_idx, group in sorted(sub.groupby("_parent_idx"), key=lambda kv: kv[0]):
        candidates = group["concept"].tolist()
        rng = np.random.RandomState(seed + parent_idx)  # distinct, still deterministic, per confounder
        rng.shuffle(candidates)
        picks.extend(candidates[:n_per_confounder])
    return picks


def _load_resampling_assignment():
    """{(scenario_id, concept): target_r} from gt_var_resample_nulls.py's output, used
    to split 'unrelated' into 'correlated_null' (target_r > 0) vs 'independent_null' (target_r==0
    or concept absent from the table entirely, e.g. before gt_var_resample_nulls.py has ever been
    run). Lazy/optional on purpose -- derive_concept_roles() must keep working (all 82 unrelated
    concepts then count as 'independent_null') even before the assignment table exists."""
    path = join(_HERE, "figures", "toybrains_concept-roles.csv")
    if not exists(path):
        return {}
    df = pd.read_csv(path)
    return {(row["scenario"], row["concept"]): row["target_r"] for _, row in df.iterrows()}


def load_config_module(scenario_id):
    path = join(_HERE, "configs", f"{scenario_id}.py")
    spec = importlib.util.spec_from_file_location(f"cfg_{scenario_id}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_test_all_table(scenario_id):
    matches = glob(join(_HERE, "dataset", f"toybrains_n5000_{scenario_id}", "test_all", "toybrains*.csv"))
    matches = [m for m in matches if not m.endswith(".bak")]
    assert len(matches) == 1, f"Expected 1 test_all table for {scenario_id}, found {matches}"
    return pd.read_csv(matches[0])


def _load_role_derivation_table(scenario_id):
    """The table used ONLY to empirically determine encoded_only vs the null roles (via genvar
    association). ALWAYS the data from BEFORE the null resampling when a backup exists, even after
    test_all itself has been resampled: resampling only permutes a null's values (its true causal
    role never changes), but a resampled correlated_null's spurious INDUCED association with its
    parent's own real genvar edge blurs/corrupts the empirical top-13 encoded_only cut if the LIVE
    (post-resampling) table were used here instead -- observed directly: the rank13/rank14 eps2
    boundary ratio dropped from a clean >3 separation to 2.14 on the first resampled scenario
    before this fix. Intentionally ignores whatever `df_test_all` a caller may have passed to
    derive_concept_roles() (e.g. gt_var_full_grid_1a.py's per-checkpoint, already-resampled
    cov_df) for this one sub-computation."""
    test_all_dir = join(_HERE, "dataset", f"toybrains_n5000_{scenario_id}", "test_all")
    matches = glob(join(test_all_dir, "toybrains*_pre_resample.csv.bak")) or glob(join(test_all_dir, "toybrains*_pre_route_a.csv.bak"))
    if matches:
        assert len(matches) == 1, f"Expected 1 pre-resampling backup for {scenario_id}, found {matches}"
        return pd.read_csv(matches[0])
    return _load_test_all_table(scenario_id)


def _best_genvar_association(df, covariate, genvars=GENVARS):
    """Bias-corrected eps2 of each genvar (as a 1-D 'outcome') grouped by `covariate`'s state;
    returns the max across all genvars. Reuses the same eta2_eps2 estimator as 1a (gt_var_stats)
    so cardinality bias (many-state covariates inflating a naive association score) is corrected
    the same way everywhere -- a raw crosstab chi-like statistic is NOT safe to compare across
    covariates with different state counts."""
    from gt_var_stats import eta2_eps2
    groups = df[covariate].values
    best = -np.inf
    for g in genvars:
        H = df[[g]].values.astype(np.float64) if pd.api.types.is_numeric_dtype(df[g]) else \
            pd.Categorical(df[g]).codes.reshape(-1, 1).astype(np.float64)
        res = eta2_eps2(H, groups)
        if res["eps2"] > best:
            best = res["eps2"]
    return best


def derive_concept_roles(scenario_id, df_test_all=None):
    """Returns {concept_name: role}, role in {'outcome','confounder','direct','encoded_only',
    'label_only','correlated_null','independent_null'}. encoded_only/correlated_null/
    independent_null are determined empirically/from the resampling assignment of
    gt_var_resample_nulls.py (see module docstring); everything else is fixed by this experiment's design.

    Hard assertion (fail loudly): exactly 2 confounder, 13 encoded_only, 3 label_only, 1 direct,
    1 outcome, and all fixed-role names must actually exist in this scenario's COVARS. The
    correlated_null/independent_null split of the remaining 82 has no fixed expected count (it
    depends on gt_var_resample_nulls.py's per-scenario allocation, itself derived from how many of
    those 82 land in the default q20 window) -- checked instead against the assignment table's own
    row count for this scenario when available.
    """
    cfg = load_config_module(f"{scenario_id}_test_all")
    covars = set(cfg.COVARS.keys()) - {"lbl_y"}

    for name, fixed_set in [("confounder", FIXED_CONFOUNDERS), ("label_only", FIXED_LABEL_ONLY)]:
        missing = fixed_set - covars
        assert not missing, f"{scenario_id}: fixed {name} covariate(s) {missing} not found in COVARS"

    # NOTE: role derivation (encoded_only vs null) intentionally does NOT use `df_test_all` --
    # see _load_role_derivation_table()'s docstring for why it must always read the
    # pre-resampling data instead. `df_test_all` is accepted for backward-compatible call sites
    # (e.g. gt_var_full_grid_1a.py passes its own already-loaded, possibly-resampled cov_df) but
    # is otherwise unused by this function.
    role_derivation_table = _load_role_derivation_table(scenario_id)

    candidates = covars - FIXED_CONFOUNDERS - FIXED_LABEL_ONLY
    scores = {c: _best_genvar_association(role_derivation_table, c) for c in candidates}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    encoded_only = {c for c, s in ranked[:N_IMAGE_EDGE]}
    unrelated = candidates - encoded_only

    # sanity: the score gap between the last selected and first rejected should be large --
    # otherwise the top-13 cut isn't a clean empirical decision and needs a human look.
    if len(ranked) > N_IMAGE_EDGE:
        boundary_ratio = (ranked[N_IMAGE_EDGE - 1][1] + 1e-6) / (ranked[N_IMAGE_EDGE][1] + 1e-6)
        assert boundary_ratio > 3, (
            f"{scenario_id}: no clean encoded_only/unrelated separation -- rank 13 eps2="
            f"{ranked[N_IMAGE_EDGE-1][1]:.4f}, rank 14 eps2={ranked[N_IMAGE_EDGE][1]:.4f} "
            f"(ratio {boundary_ratio:.2f}, expected >3). Needs manual inspection."
        )

    resampling_assignment = _load_resampling_assignment()
    correlated_null = {c for c in unrelated if resampling_assignment.get((scenario_id, c), 0.0) > 0}
    independent_null = unrelated - correlated_null

    roles = {"lbl_y": "outcome"}
    for c in FIXED_CONFOUNDERS:
        roles[c] = "confounder"
    for c in FIXED_DIRECT:
        roles[c] = "direct"
    for c in FIXED_LABEL_ONLY:
        roles[c] = "label_only"
    for c in encoded_only:
        roles[c] = "encoded_only"
    for c in correlated_null:
        roles[c] = "correlated_null"
    for c in independent_null:
        roles[c] = "independent_null"

    from collections import Counter
    counts = Counter(roles.values())
    expected = {"confounder": 2, "encoded_only": 13, "label_only": 3, "direct": 1, "outcome": 1}
    for role, exp_n in expected.items():
        actual_n = counts.get(role, 0)
        assert actual_n == exp_n, (
            f"{scenario_id}: expected exactly {exp_n} '{role}' concept(s), found {actual_n}. "
            f"Full role counts: {dict(counts)}"
        )
    assert counts.get("correlated_null", 0) + counts.get("independent_null", 0) == len(unrelated), (
        f"{scenario_id}: correlated_null + independent_null ({counts.get('correlated_null',0)}+"
        f"{counts.get('independent_null',0)}) != total unrelated ({len(unrelated)})"
    )
    return roles


def _sorted_by_index(names):
    """Deterministic, reproducible ordering within a fixed-by-design role tier: ascending by the
    covariate's own embedded index number (cov_3, cov_4, cov_5, ...), never shuffled."""
    return sorted(names, key=lambda x: int(x.split('_')[1]))


def _stratified_interleave(role_lists):
    """Merge several already-shuffled {role_name: [concepts]} lists into one, emitting at every
    step the next item from whichever role currently has the lowest (placed_so_far + 1) / total
    ratio -- a standard proportional/"stride" scheduler (Cochran-style proportional allocation).
    Guarantees every PREFIX of the merged list is a representative sample of the roles supplied
    so far, instead of one role's items all appearing before another's (replaces an earlier
    sequential-block tail, see build_covs_priority_order()).
    """
    counts = {r: 0 for r in role_lists}
    totals = {r: len(lst) for r, lst in role_lists.items() if lst}
    out = []
    while counts != totals:
        r = min((r for r in totals if counts[r] < totals[r]),
                 key=lambda r: (counts[r] + 1) / totals[r])
        out.append(role_lists[r][counts[r]])
        counts[r] += 1
    return out


def build_covs_priority_order(scenario_id, seed=42):
    """The q-sweep concept-selection priority order:
      1. confounders (2, deterministic ascending-index order)
      2. confound-correlated concepts (6 = 3 per confounder, RANDOMLY sampled out of each
         confounder's 9 candidates -- see _confound_correlated_concepts())
      3. label_only ("encoded in outcome", 3) -- ALWAYS included at this fixed early position,
         deterministic ascending-index order
      4. a PROPORTIONAL STRATIFIED INTERLEAVE of the remaining three roles -- encoded_only (13),
         the remaining correlated_null (60 - 6 = 54), and independent_null (22), each
         independently shuffled (seed, seed+1, seed+2) then merged via _stratified_interleave()
         so every prefix of this tail keeps roughly their 13:54:22 proportions.
    `DeepRepVizBackend.compute_metrics()` always keeps the outcome + confounders and then fills
    the remaining q-2 slots by taking a PREFIX of this list -- so independent_null and the broader
    correlated_null pool are both represented from q=15-ish onward, in proportion to their
    full-pool share. At q=20 (9 tail slots after the 11 deterministic ones) this yields ~1
    encoded_only, ~5-6 correlated_null, ~2 independent_null per checkpoint.

    An earlier version of the order (confounders -> confound-correlated -> label_only -> ONE shuffled
    {encoded_only, correlated_null} block -> independent_null appended last) was replaced: its
    sequential blocks made every q<81 sample zero independent_null concepts and gave a handful of
    correlated_null concepts wildly uneven checkpoint coverage depending on shuffle luck.

    Seeded and deterministic per (scenario_id, seed); callers pass a distinct seed per
    (scenario, arch, trial) checkpoint (see 04_run_backend.py) so each of the 90 checkpoints gets
    its own independently-drawn tail, rather than one order reused for all 15 checkpoints of a
    scenario.
    """
    roles = derive_concept_roles(scenario_id)
    by_role = {}
    for c, r in roles.items():
        by_role.setdefault(r, []).append(c)

    confounders = _sorted_by_index(by_role.get("confounder", []))

    confound_correlated = _confound_correlated_concepts(scenario_id)
    confound_correlated = [c for c in confound_correlated if c in roles]  # safety

    label_only = _sorted_by_index(by_role.get("label_only", []))

    remaining_correlated_null = [c for c in by_role.get("correlated_null", [])
                                  if c not in confound_correlated]
    encoded_only = list(by_role.get("encoded_only", []))
    independent_null = list(by_role.get("independent_null", []))

    np.random.RandomState(seed).shuffle(encoded_only)
    np.random.RandomState(seed + 1).shuffle(remaining_correlated_null)
    np.random.RandomState(seed + 2).shuffle(independent_null)

    tail = _stratified_interleave({
        "encoded_only": encoded_only,
        "correlated_null": remaining_correlated_null,
        "independent_null": independent_null,
    })

    return confounders + confound_correlated + label_only + tail
