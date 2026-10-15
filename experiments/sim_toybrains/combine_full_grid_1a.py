"""Ground-truth chain, step 2 (see README.md): merge the per-scenario parquet files.

Inputs: figures/gt_var_full_grid_1a_results__<scenario>.parquet (6 files, written by
gt_var_full_grid_1a.py --scenario_id, run in parallel via script_full_grid_1a_array.sh).
Output: figures/gt_var_full_grid_1a_results.parquet, the combined file that
gt_var_assemble_1d_primary.py reads. Run from the experiment directory: `python combine_full_grid_1a.py`.
"""
import sys, warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="pyarrow")
from os.path import join, dirname, abspath
from glob import glob

import pandas as pd

_HERE = dirname(abspath(__file__))
sys.path.insert(0, _HERE)
from gt_var_concepts import SCENARIO_IDS

FIGURES_DIR = join(_HERE, "figures")

if __name__ == "__main__":
    parts = []
    missing = []
    for sid in SCENARIO_IDS:
        matches = glob(join(FIGURES_DIR, f"gt_var_full_grid_1a_results__{sid[-20:]}.parquet"))
        if not matches:
            missing.append(sid)
            continue
        parts.append(pd.read_parquet(matches[0]))

    assert not missing, f"missing per-scenario output for: {[s[-20:] for s in missing]}"

    df = pd.concat(parts, ignore_index=True)
    out_path = join(FIGURES_DIR, "gt_var_full_grid_1a_results.parquet")
    df.to_parquet(out_path, index=False)
    print(f"[write] {out_path} ({len(df)} rows, {df['scenario'].nunique()} scenarios)")
