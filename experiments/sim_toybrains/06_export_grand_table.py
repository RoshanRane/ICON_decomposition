#!/usr/bin/env python
"""
06_export_grand_table.py -- standalone export of a normalized "grand table" of every
(checkpoint, layer, metric, n/q setting, concept) importance score, read directly from each
checkpoint's own metametadata.json (the single source of truth -- nothing here is cached from an
older run). Optional step 6 of the pipeline (see README.md); 05_show_results.ipynb does not read these tables.

Inputs: output/<scenario>__<arch>/<trial>/deeprepvizlog/<epoch>/metametadata.json of the 90 checkpoints.
Outputs (figures/, or figures/_debugmode/ with -d): a normalized set of 5 files (a flat table would repeat
the per-checkpoint and per-(checkpoint,layer,concept) scalars on every one of ~1.2M rows):

  toybrains_results_grand_table.parquet              -- long-form fact table (~1M rows, 7 cols)
      checkpoint_id, Layer, Metric, settings_n, settings_q, Concept_name, Importance
      Importance is the method's relevance score for Concept_name, RENORMALIZED to sum to 1 over
      every concept the (metric, n, q) setting reported (excludes 'unexplained') -- the same
      relativization 05_show_results.ipynb / gt_var_score_methods.py apply, so this column is
      directly TVD-comparable. Rows whose raw scores summed to <=0 are dropped, not NaN-filled
      (an edge-case n/q setting can still hit this; 'brcav', which used to be the main example, is
      now skipped outright -- see the retirement note below).

  toybrains_results_grand_table_checkpoints.csv       -- 1 row per trained checkpoint (90)
      checkpoint_id, scenario_id (FK -> scenarios table), arch, trial, epoch_dir,
      H_antepenult_dim, H_penult_dim, BAC_test_all, GT_con_1, GT_con_2, GT_y
      (GT_con_1/2/y = the BAC-Shapley ground truth, metametadata.json's
      ground_truth.relative_relevance -- checkpoint-specific, NOT scenario-constant, since it's
      computed from that specific trained model's own BAC scores.)

  toybrains_results_grand_table_scenarios.csv         -- 1 row per DAG scenario (6)
      scenario_id, scenario_label (S1-S6 in the order of gt_var_concepts.SCENARIO_IDS), scenario_name,
      c1y, c2y, Xy (the configured effect sizes, as percent ints), null_pathway (whichever of
      con_1/con_2/y has beta=0 by construction, i.e. c1y/c2y/Xy == 50; 'none' if none do)

  toybrains_results_grand_table_gtvar.parquet         -- 1 row per (checkpoint, layer, concept)
      checkpoint_id, Layer, Concept_name, GT_var_score -- the layer-wise variance-based ground
      truth (metametadata.json's 'gt_var' key), concept-renamed with the SAME convention as the
      fact table (cov_1_cat2->con_1, cov_2_cont->con_2, vent_thick->y) so it joins directly onto
      it via merge(on=['checkpoint_id', 'Layer', 'Concept_name']). 'lbl_y_own' (diagnostic-only,
      see gt_var_assemble_1d_primary.py) and 'unexplained' are kept under their own names, not
      renamed -- there is no fact-table concept called either.

  toybrains_results_grand_table_icon_unexplained.parquet -- 1 row per (checkpoint, layer, metric,
      n, q): checkpoint_id, Layer, Metric, settings_n, settings_q, unexplained_raw -- the raw (NOT
      renormalized -- there is nothing to renormalize against) 'unexplained' fraction. This is not
      a concept, so it can never appear as a Concept_name row in the fact table above; exported
      here instead of being dropped.

      This is not ICON-only: 'shap' (a genuine Shapley/LMG decomposition of the R^2 game) reports
      1 - R^2_full as its own unexplained share, which falls straight out of Shapley efficiency.
      The filename is kept; the 'Metric' column distinguishes the sources. (ICON is the only
      *C-XAI* method that reports an unexplained fraction.)

NOT EXPORTED -- 'brcav': its relevance dict was exactly all-zero for every checkpoint, layer, and n/q
setting (900/900 (checkpoint,layer,setting) triples summed to 0.0; 270/270 rows degenerate at the
default setting), so it never contributed a fact-table row while costing a full gradient-based CAV fit
per checkpoint. 04_run_backend.py does not request it, and it is skipped explicitly on read here and in
gt_var_score_methods.py. `compute_brcav()` itself is left intact in
icon_utils/deeprepviz/metrics.py. Stored `brcav-*` keys in existing metametadata.json files are skipped
rather than deleted (same treatment as the retired `*_noclip` variants).

Usage:
    python 06_export_grand_table.py           # full run, all 90 checkpoints -> figures/
    python 06_export_grand_table.py -d         # debug: first 2 checkpoints -> figures/_debugmode/
"""
import argparse
import json
import os
import re
import sys
from os.path import abspath, dirname, join, relpath

import numpy as np
import pandas as pd

_HERE = dirname(abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gt_var_concepts import SCENARIO_IDS
from gt_var_score_methods import ARCHITECTURES, TRIALS, resolve_epoch_dir

# Fixed-by-design roles, identical across every scenario in this experiment (see
# gt_var_concepts.py's module docstring): cov_1_cat2/cov_2_cont are always the 2 confounders,
# vent_thick is always the (unobservable) direct pathway, and metrics only ever see its observed
# proxy 'lbl_y' -- both renamed to 'y', matching icon_utils/vizutils.py's var_renames convention
# so this table's Concept_name values agree with every other table/plot in this experiment.
CONCEPT_RENAME = {'cov_1_cat2': 'con_1', 'cov_2_cont': 'con_2', 'vent_thick': 'y', 'lbl_y': 'y'}


def rename_concept(name):
    return CONCEPT_RENAME.get(name, name)


def parse_arch_dims(arch):
    """'SimpleCNN_512-128' -> (antepenult_dim=512, penult_dim=128)."""
    _, dims = arch.split('_')
    antepenult, penult = (int(x) for x in dims.split('-'))
    return antepenult, penult


def parse_scenario_settings(scenario_stub):
    """Configured c1y/c2y/Xy (percent ints) + which pathway is null (beta=0, i.e. its y-effect
    == 50%) from a SCENARIO_IDS stub, e.g. '..._c1y067_c2y050_Xy075_err3' -> (67, 50, 75, 'con_2')."""
    m = re.search(r'c1y(\d+)_c2y(\d+)_Xy(\d+)', scenario_stub)
    c1y, c2y, Xy = (int(m.group(i)) for i in (1, 2, 3))
    null_pathway = ('con_1' if c1y == 50 else
                     'con_2' if c2y == 50 else
                     'y' if Xy == 50 else
                     'none')
    return c1y, c2y, Xy, null_pathway


def iter_checkpoint_specs():
    """Every (scenario_id, scenario_stub, scenario_full, arch, trial) in the canonical 6x5x3 grid,
    in a fixed, deterministic order -- so checkpoint_id assignment is stable across reruns."""
    for scenario_id, scenario_stub in enumerate(SCENARIO_IDS, start=1):
        scenario_full = f'toybrains_n5000_{scenario_stub}'
        for arch in ARCHITECTURES:
            for trial in TRIALS:
                yield scenario_id, scenario_stub, scenario_full, arch, trial


def build_scenario_table():
    rows = []
    for scenario_id, scenario_stub in enumerate(SCENARIO_IDS, start=1):
        c1y, c2y, Xy, null_pathway = parse_scenario_settings(scenario_stub)
        rows.append(dict(scenario_id=scenario_id, scenario_label=f'S{scenario_id}',
                          scenario_name=scenario_stub, c1y=c1y, c2y=c2y, Xy=Xy,
                          null_pathway=null_pathway))
    return pd.DataFrame(rows)


def process_checkpoint(scenario_id, scenario_full, arch, trial, checkpoint_id):
    """Reads one checkpoint's metametadata.json and returns
    (checkpoint_row, gtvar_rows, unexplained_rows, fact_rows), or None if no checkpoint exists yet
    for this (scenario, arch, trial)."""
    epoch_dir = resolve_epoch_dir(scenario_full, arch, trial)
    if epoch_dir is None:
        print(f"[WARN] no trained checkpoint found for {scenario_full}__{arch}/{trial}, skipping")
        return None
    meta_path = join(epoch_dir, 'metametadata.json')
    with open(meta_path) as f:
        meta = json.load(f)

    antepenult, penult = parse_arch_dims(arch)
    rr = meta.get('ground_truth', {}).get('relative_relevance', {})
    checkpoint_row = dict(
        checkpoint_id=checkpoint_id, scenario_id=scenario_id, arch=arch, trial=trial,
        epoch_dir=relpath(epoch_dir, _HERE),
        H_antepenult_dim=antepenult, H_penult_dim=penult,
        BAC_test_all=meta.get('metrics', {}).get('BAC_test_all'),
        GT_con_1=rr.get('cov_1_cat2', 0.0), GT_con_2=rr.get('cov_2_cont', 0.0),
        GT_y=rr.get('vent_thick', 0.0))

    gtvar_rows = []
    for layer, concepts in meta.get('gt_var', {}).get('by_layer', {}).items():
        for concept, val in concepts.items():
            gtvar_rows.append((checkpoint_id, layer, rename_concept(concept), val))

    unexp_rows = []
    fact_rows = []
    for act_name, metrics_dict in meta.get('act_metrics', {}).items():
        layer = act_name.replace('acts_', '')
        for setting_name, payload in metrics_dict.items():
            m = re.match(r'^(.+)-n(\d+)-q(\d+)$', setting_name)
            if not m:
                print(f"[WARN] unrecognized act_metrics key {setting_name!r} in {meta_path}, skipping")
                continue
            metric_name, n_str, q_str = m.groups()
            if metric_name.endswith('p_values'):
                continue  # significance values, not importance scores (tcav/tcav_svm/tcav_pattern)
            if metric_name == 'brcav':
                continue  # not exported, see the 'brcav' note in the module docstring
            rel = payload.get('relevance')
            if not rel:
                continue
            n_val, q_val = int(n_str), int(q_str)

            if 'unexplained' in rel:
                unexp_rows.append((checkpoint_id, layer, metric_name, n_val, q_val,
                                   rel['unexplained']))

            concept_scores = {c: v for c, v in rel.items() if c != 'unexplained'}
            if not concept_scores or any(v is None for v in concept_scores.values()):
                continue  # degenerate for this (metric, n, q) -- e.g. svm_probe at very small n
                          # can leave one concept's score as None (zero variance in that sample
                          # draw); treated as degenerate like any other unusable setting below
            total = sum(concept_scores.values())
            if not np.isfinite(total) or total <= 0:
                continue  # degenerate for this (metric, n, q) -- an edge-case n/q setting
            for concept, v in concept_scores.items():
                fact_rows.append((checkpoint_id, layer, metric_name, n_val, q_val,
                                   rename_concept(concept), v / total))

    return checkpoint_row, gtvar_rows, unexp_rows, fact_rows


def main(debug=False):
    specs = list(iter_checkpoint_specs())
    if debug:
        specs = specs[:2]
        print(f"[DEBUG] limiting to the first {len(specs)} checkpoints")

    scenario_df = build_scenario_table()

    checkpoint_rows, gtvar_rows, unexp_rows, fact_rows = [], [], [], []
    for scenario_id, scenario_stub, scenario_full, arch, trial in specs:
        result = process_checkpoint(scenario_id, scenario_full, arch, trial, len(checkpoint_rows))
        if result is None:
            continue
        checkpoint_row, ck_gtvar, ck_unexp, ck_fact = result
        checkpoint_rows.append(checkpoint_row)
        gtvar_rows.extend(ck_gtvar)
        unexp_rows.extend(ck_unexp)
        fact_rows.extend(ck_fact)
        print(f"[{len(checkpoint_rows)}/{len(specs)}] {scenario_full}__{arch}/{trial}: "
              f"{len(ck_fact)} fact rows, {len(ck_gtvar)} gt_var rows")

    checkpoint_df = pd.DataFrame(checkpoint_rows)

    fact_df = pd.DataFrame(fact_rows, columns=['checkpoint_id', 'Layer', 'Metric', 'settings_n',
                                                'settings_q', 'Concept_name', 'Importance'])
    fact_df['checkpoint_id'] = fact_df['checkpoint_id'].astype('int16')
    fact_df['settings_n'] = fact_df['settings_n'].astype('int32')
    fact_df['settings_q'] = fact_df['settings_q'].astype('int16')
    fact_df['Importance'] = fact_df['Importance'].astype('float32')
    for c in ['Layer', 'Metric', 'Concept_name']:
        fact_df[c] = fact_df[c].astype('category')

    gtvar_df = pd.DataFrame(gtvar_rows, columns=['checkpoint_id', 'Layer', 'Concept_name', 'GT_var_score'])
    gtvar_df['checkpoint_id'] = gtvar_df['checkpoint_id'].astype('int16')
    gtvar_df['GT_var_score'] = gtvar_df['GT_var_score'].astype('float32')
    for c in ['Layer', 'Concept_name']:
        gtvar_df[c] = gtvar_df[c].astype('category')

    unexp_df = pd.DataFrame(unexp_rows, columns=['checkpoint_id', 'Layer', 'Metric',
                                                  'settings_n', 'settings_q', 'unexplained_raw'])
    unexp_df['checkpoint_id'] = unexp_df['checkpoint_id'].astype('int16')
    unexp_df['settings_n'] = unexp_df['settings_n'].astype('int32')
    unexp_df['settings_q'] = unexp_df['settings_q'].astype('int16')
    unexp_df['unexplained_raw'] = unexp_df['unexplained_raw'].astype('float32')
    for c in ['Layer', 'Metric']:
        unexp_df[c] = unexp_df[c].astype('category')

    figdir = join(_HERE, 'figures', '_debugmode') if debug else join(_HERE, 'figures')
    os.makedirs(figdir, exist_ok=True)

    outputs = [
        ('scenarios',   scenario_df,   join(figdir, 'toybrains_results_grand_table_scenarios.csv')),
        ('checkpoints', checkpoint_df, join(figdir, 'toybrains_results_grand_table_checkpoints.csv')),
        ('fact table',  fact_df,       join(figdir, 'toybrains_results_grand_table.parquet')),
        ('gt_var',      gtvar_df,      join(figdir, 'toybrains_results_grand_table_gtvar.parquet')),
        ('icon unexplained', unexp_df, join(figdir, 'toybrains_results_grand_table_icon_unexplained.parquet')),
    ]
    for name, df, path in outputs:
        if path.endswith('.csv'):
            df.to_csv(path, index=False)
        else:
            df.to_parquet(path, index=False)

    print("\n" + "=" * 80)
    total_mb = 0.0
    for name, df, path in outputs:
        size_mb = os.path.getsize(path) / 1e6
        total_mb += size_mb
        print(f"  {name:20s} {len(df):>9,d} rows  {size_mb:7.2f} MB  -> {relpath(path, _HERE)}")
    print(f"  {'TOTAL':20s} {'':>9s}       {total_mb:7.2f} MB")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-d', '--debug', action='store_true',
                         help='process only the first 2 checkpoints, write to figures/_debugmode/ '
                              'instead of figures/ (does not touch the real output)')
    args = parser.parse_args()
    main(debug=args.debug)
