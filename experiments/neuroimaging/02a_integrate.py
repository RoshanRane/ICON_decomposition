"""
Integrate Optuna hyperparameter tuning results back into the config file.

Usage
-----
    python 02a_integrate.py configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py

Reads  configs/_optuna_hptune/{config_stem}/best_params.json
and patches the lr and weight_decay values in the config file in-place.
"""

import argparse
import json
import re
import sys
from os.path import abspath, basename, dirname, isfile, join


def integrate(config_path: str) -> None:
    config_path = abspath(config_path)
    if not isfile(config_path):
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)

    config_stem  = basename(config_path).replace('.py', '')
    config_dir   = dirname(config_path)
    params_path  = join(config_dir, '_optuna_hptune', config_stem, 'best_params.json')

    if not isfile(params_path):
        print(f"[ERROR] best_params.json not found: {params_path}")
        print("        Run 02a_hparam_tune.py first, then call this script.")
        sys.exit(1)

    with open(params_path) as f:
        best = json.load(f)

    print(f"[INTEGRATE] Config     : {config_path}")
    print(f"[INTEGRATE] Best params: {best}")

    text = open(config_path).read()
    original = text

    text = re.sub(r'\blr=[\d.e+\-]+',           f'lr={best["lr"]}',           text)
    text = re.sub(r'\bweight_decay=[\d.e+\-]+',  f'weight_decay={best["weight_decay"]}', text)

    if text == original:
        print("[INTEGRATE] No changes — lr/weight_decay patterns not found in config.")
        return

    # Show diff
    orig_lines = original.splitlines()
    new_lines  = text.splitlines()
    for i, (o, n) in enumerate(zip(orig_lines, new_lines), 1):
        if o != n:
            print(f"  line {i}:  - {o.strip()}")
            print(f"  line {i}:  + {n.strip()}")

    with open(config_path, 'w') as f:
        f.write(text)
    print(f"[INTEGRATE] Config updated: {config_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', help='Path to config file, e.g. configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py')
    args = parser.parse_args()
    integrate(args.config)
