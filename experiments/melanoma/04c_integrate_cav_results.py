#!/usr/bin/env python3
"""
Integrate TCAV results from 04b_extract_cavs.py into metametadata JSON files.

Reads:
    output/isic_y-lbl-NV__vgg16/trial_0/deeprepvizlog/{ckpt_name}/_fhhi/tcav_results.json

Writes/updates:
    output/isic_y-lbl-NV__vgg16/trial_0/deeprepvizlog/{ckpt_name}/metametadata_*.json

Usage (run from experiments/melanoma/; script_04c-integrate-cav.sh does this):
    python 04c_integrate_cav_results.py -cf configs/isic_vgg16_cxai.json
    # or with an explicit layer mapping instead of the config file:
    python 04c_integrate_cav_results.py \\
        --layer-map features.30=acts_layer14 classifier.1=acts_layer16 \\
                    classifier.4=acts_layer17 classifier.6=acts_layer18

Transformations applied:
    - tcav_<cav type>, e.g. tcav_signal, tcav_logistic (and their subset-y / subset-yhat variants):
        relevance = |score - 0.5|   (centres at 0, ignores direction)
    - mean-sensitivity_*: no transformation
    - subset-y-{N} / subset-yhat-{N} keys: class index stripped from key name
    - _attacked-class: per-label class index saved as a sibling entry per layer
    - _layer_name_mapping: the TCAV→acts layer mapping saved at top level
"""

import json
import glob
import os
import re
import argparse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_metric_key(key: str) -> str:
    """Strip class indices from subset suffixes.

    Examples:
        tcav_svm_subset-y-0    -> tcav_svm_subset-y
        tcav_svm_subset-yhat-0 -> tcav_svm_subset-yhat
    """
    key = re.sub(r'(subset-y)-\d+', r'\1', key)
    key = re.sub(r'(subset-yhat)-\d+', r'\1', key)
    return key


def transform_relevance(norm_key: str, value: float) -> float:
    """Apply |score - 0.5| for tcav_* metrics; leave mean-sensitivity_* as-is."""
    if norm_key.startswith('tcav_'):
        return abs(value - 0.5)
    return value


def extract_attacked_class(label_metrics: dict) -> int | None:
    """Return the class index encoded in subset-y-{N} keys for this label."""
    for key in label_metrics:
        m = re.search(r'subset-y-(\d+)$', key)
        if m:
            return int(m.group(1))
    return None


def resolve_metametadata_path(ckpt_dir: str, metametadata_name: str) -> str:
    """Resolve the target metametadata filename for a checkpoint directory.

    Keep the historical unsuffixed file name for the common single-datasplit test
    case, and only add a suffix for other datasplit names.
    """
    if metametadata_name == 'test':
        return os.path.join(ckpt_dir, 'metametadata.json')
    return os.path.join(ckpt_dir, f'metametadata_{metametadata_name}.json')


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def tcav_to_act_metrics(tcav_data: dict, layer_map: dict) -> dict:
    """Convert tcav_results.json structure to act_metrics structure.

    Returns a dict ready to be merged into metametadata['act_metrics'].
    """
    act_metrics = {}

    for tcav_layer, labels_data in tcav_data.items():
        if tcav_layer not in layer_map:
            print(f"  WARNING: layer '{tcav_layer}' not in --layer-map, skipping.")
            continue

        acts_layer = layer_map[tcav_layer]
        layer_result = {}       # metric_name -> {relevance: {lbl: val}, stderr: {lbl: val}}
        attacked_classes = {}   # lbl -> class_index

        for label, raw_metrics in labels_data.items():

            # Collect attacked class index for this label
            cls_idx = extract_attacked_class(raw_metrics)
            if cls_idx is not None:
                attacked_classes[label] = cls_idx

            # Separate values from stderr entries
            metric_values = {}   # norm_key -> value
            metric_stderrs = {}  # norm_key -> stderr

            for raw_key, value in raw_metrics.items():
                if raw_key.endswith('_stderr'):
                    base_key = raw_key[: -len('_stderr')]
                    norm_key = normalize_metric_key(base_key)
                    metric_stderrs[norm_key] = value
                else:
                    norm_key = normalize_metric_key(raw_key)
                    metric_values[norm_key] = value

            # Accumulate into per-metric relevance / stderr dicts
            for norm_key, value in metric_values.items():
                if value is None:
                    continue  # skip metrics with no result (e.g. empty subset)
                if norm_key not in layer_result:
                    layer_result[norm_key] = {'relevance': {}, 'stderr': {}}
                layer_result[norm_key]['relevance'][label] = transform_relevance(norm_key, value)
                stderr_val = metric_stderrs.get(norm_key)
                if stderr_val is not None:
                    layer_result[norm_key]['stderr'][label] = stderr_val

        layer_result['_attacked-class'] = attacked_classes
        act_metrics[acts_layer] = layer_result

    return act_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Integrate TCAV results into metametadata JSON files.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--layer-map', nargs='+', default=None,
        metavar='TCAV_LAYER=ACTS_LAYER',
        help=(
            'Mapping from TCAV layer names to metametadata layer names. '
            'Example: features.30=acts_layer14 classifier.1=acts_layer16. '
            'If omitted, derived from layernames_renaming in --config-file.'
        ),
    )
    parser.add_argument(
        '-cf', '--config-file', type=str,
        default='configs/isic_vgg16_cxai.json',
        help='Path to config JSON file (used to derive --layer-map when not provided).',
    )
    parser.add_argument(
        '--base-dir',
        default='output/isic_y-lbl-NV__vgg16/trial_0/deeprepvizlog',
        help='Base directory containing checkpoint subdirectories (default: %(default)s).',
    )
    parser.add_argument(
        '--tcav-subdir', default='_fhhi',
        help='Subdirectory within each checkpoint containing tcav_results.json (default: %(default)s).',
    )
    parser.add_argument(
        '--metametadata-name', default='test',
        help=(
            'Suffix used when creating a new metametadata file, '
            'i.e. metametadata_{name}.json (default: %(default)s).'
        ),
    )
    args = parser.parse_args()

    # --- Parse or derive layer map ---
    layer_map = {}
    if args.layer_map:
        for mapping in args.layer_map:
            if '=' not in mapping:
                parser.error(
                    f"Invalid --layer-map entry '{mapping}': expected format TCAV_LAYER=ACTS_LAYER"
                )
            tcav_layer, acts_layer = mapping.split('=', 1)
            layer_map[tcav_layer.strip()] = acts_layer.strip()
        print("Layer mapping (from --layer-map):")
    else:
        if not os.path.isfile(args.config_file):
            parser.error(
                f"--layer-map not provided and config file not found: {args.config_file}"
            )
        with open(args.config_file) as f:
            cfg = json.load(f)
        renaming = cfg.get('layernames_renaming', {})
        if not renaming:
            parser.error(
                f"--layer-map not provided and 'layernames_renaming' is missing/empty in {args.config_file}"
            )
        layer_map = {k: f"acts_{v}" for k, v in renaming.items()}
        print(f"Layer mapping (derived from {args.config_file}):")

    for k, v in layer_map.items():
        print(f"  {k}  ->  {v}")

    # --- Discover TCAV result files ---
    pattern = os.path.join(args.base_dir, '*', args.tcav_subdir, 'tcav_results.json')
    tcav_files = sorted(glob.glob(pattern))

    if not tcav_files:
        print(f"\nNo TCAV result files found matching pattern:\n  {pattern}")
        return

    print(f"\nFound {len(tcav_files)} TCAV result file(s).\n")

    # --- Process each checkpoint ---
    for tcav_path in tcav_files:
        ckpt_dir = os.path.dirname(os.path.dirname(tcav_path))
        ckpt_name = os.path.basename(ckpt_dir)
        print(f"Processing: {ckpt_name}")

        # Load TCAV results
        with open(tcav_path) as f:
            tcav_data = json.load(f)

        # Convert to act_metrics structure
        new_act_metrics = tcav_to_act_metrics(tcav_data, layer_map)
        if not new_act_metrics:
            print("  No layers converted (check --layer-map), skipping.\n")
            continue

        # Find existing metametadata file(s). Prefer the legacy unsuffixed file,
        # then fall back to any suffixed file that already exists.
        meta_files = []
        meta_path_unsuffixed = os.path.join(ckpt_dir, 'metametadata.json')
        if os.path.isfile(meta_path_unsuffixed):
            meta_files.append(meta_path_unsuffixed)
        meta_files.extend(sorted(glob.glob(os.path.join(ckpt_dir, 'metametadata_*.json'))))
        meta_files = sorted(dict.fromkeys(meta_files))

        if meta_files:
            meta_path = meta_files[0]
            if len(meta_files) > 1:
                print(f"  Multiple metametadata files found; updating: {os.path.basename(meta_path)}")
                
            with open(meta_path) as f:
                meta = json.load(f)
            print(f"  Updating: {os.path.basename(meta_path)}")
        else:
            meta_path = resolve_metametadata_path(ckpt_dir, args.metametadata_name)
            print(f"  No metametadata found; creating: {os.path.basename(meta_path)}")
            meta = {}

        # Merge into act_metrics (per-layer update, not full overwrite)
        if 'act_metrics' not in meta:
            meta['act_metrics'] = {}

        for acts_layer, layer_data in new_act_metrics.items():
            if acts_layer not in meta['act_metrics']:
                meta['act_metrics'][acts_layer] = {}
            meta['act_metrics'][acts_layer].update(layer_data)

        # Save the layer-name mapping as top-level metadata
        meta['_layer_name_mapping'] = layer_map

        # Write back
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=4)

        print(f"  Saved.\n")

    print(f"Done. Processed {len(tcav_files)} checkpoint(s).")


if __name__ == '__main__':
    main()
