"""Per-concept metadata table of one representative scenario (encoded_only/correlated_null/independent_null
identity is scenario-specific, but the schema is uniform). One row per concept:

name, type, n_states, role (6-way), parent_name, parent_role, target_r, achieved_r,
in_legacy_q20_window

`in_legacy_q20_window` marks the fixed, hardcoded q=20 selection below (lbl_y + 2 confounders + the 18
lowest-indexed other covariates); it does not track the q=30 default of 05_show_results.ipynb, which measures
the q=DEFAULT_Q membership directly from metametadata.json instead. build_inventory() is called by that
notebook; run as a script, this module writes figures/toybrains_concept_inventory.csv.

Inputs: dataset/toybrains_n5000_<scenario>/test_all/toybrains*.csv, configs/<scenario>_test_all.py and
figures/toybrains_concept-roles.csv (through gt_var_concepts.derive_concept_roles).
Output: figures/toybrains_concept_inventory.csv. Run from the experiment directory.

There is deliberately no `true_gr` (ground-truth importance) column: it is strongly layer-dependent
(encoded-only importance falls ~40x from H_{L-2} to H_L) and scenario-dependent (l_d ranges 0.0007-0.657
across scenarios), so a single scalar per concept would disagree with the settings table somewhere. Concept
IDENTITY (role, parent, target_r) belongs here; IMPORTANCE belongs in the settings table, where the layer is
explicit.
"""
import sys, re, warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="pyarrow")
from os.path import join, dirname, abspath, exists
from glob import glob

import numpy as np
import pandas as pd

_HERE = dirname(abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gt_var_concepts import SCENARIO_IDS, derive_concept_roles

FIGURES_DIR = join(_HERE, "figures")


def q20_window(df_covs, roles):
    """Reproduces the fixed ("legacy") q=20 selection of DeepRepVizBackend.compute_metrics() (same as
    gt_var_resample_nulls.py::q20_window). Applies to every role, not only the null-resampled concepts --
    confounders/label_only/some encoded_only concepts are also inside the default window purely by numeric
    index."""
    confounders = [c for c, r in roles.items() if r == "confounder"]
    all_covs = [c for c in df_covs.columns if c.startswith("cov_")]
    covs_causal = ["lbl_y"] + confounders
    covs_other = sorted([c for c in all_covs if c not in covs_causal], key=lambda x: int(x.split("_")[1]))
    return set(covs_causal + covs_other[:18])


def build_inventory(scenario_id=SCENARIO_IDS[0]):
    scenario_full = f"toybrains_n5000_{scenario_id}"
    live = [m for m in glob(join(_HERE, "dataset", scenario_full, "test_all", "toybrains*.csv")) if not m.endswith(".bak")]
    df_full = pd.read_csv(live[0])
    concept_cols = [c for c in df_full.columns if re.match(r"^(lbl_|cov_)", c) or c == "vent_thick"]
    df_covs = df_full[concept_cols]
    roles = derive_concept_roles(scenario_id, df_test_all=df_full)
    roles["lbl_y"] = "outcome"
    q20_set = q20_window(df_covs, roles)

    assign_path = join(FIGURES_DIR, "toybrains_concept-roles.csv")
    assign = pd.read_csv(assign_path) if exists(assign_path) else pd.DataFrame(
        columns=["scenario", "concept", "parent_name", "parent_role", "target_r", "achieved_r", "in_legacy_q20_window"])
    assign_sc = assign[assign["scenario"] == scenario_id].set_index("concept")

    rows = []
    for c in concept_cols:
        n_states = df_covs[c].nunique()
        typ = "categorical" if not pd.api.types.is_numeric_dtype(df_covs[c]) else "continuous"
        role = roles.get(c, "???")
        a = assign_sc.loc[c] if c in assign_sc.index else None
        rows.append(dict(
            name=c, type=typ, n_states=n_states, role=role,
            parent_name=(a["parent_name"] if a is not None else None),
            parent_role=(a["parent_role"] if a is not None else None),
            target_r=(a["target_r"] if a is not None else np.nan),
            achieved_r=(a["achieved_r"] if a is not None else np.nan),
            in_legacy_q20_window=(c in q20_set),
        ))
    return pd.DataFrame(rows).sort_values("name"), scenario_id


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario_id", default=SCENARIO_IDS[0])
    args = ap.parse_args()

    tbl, sid = build_inventory(args.scenario_id)
    out_path = join(FIGURES_DIR, "toybrains_concept_inventory.csv")
    tbl.to_csv(out_path, index=False)
    print(f"[write] {out_path} ({len(tbl)} concepts, representative scenario={sid[-20:]})")
    print(tbl["role"].value_counts())
    print()
    print("'true_gr' column intentionally NOT emitted -- see module docstring. Per-concept\n"
          "importance is layer- and scenario-dependent; quote the settings table instead.")
