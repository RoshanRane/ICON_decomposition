import json
from glob import glob
from os.path import basename, dirname


def _parse_output_dir(path: str, exp: str = 'neuroimaging') -> tuple:
    """Parse an output path following {h5_name}__{MODEL_NAME}__{LABEL}[__{suffix}] convention.

    Accepts any level within the output hierarchy: trial dir, checkpoints/,
    deeprepvizlog/, or a file within those.

    Returns:
        (dataset_name, model_name, label_name, suffix)
        where suffix is '' if no extra component is present.
    """
    path = path.rstrip('/')
    # Walk up to the trial-level directory
    _b = basename(path)
    _pb = basename(dirname(path))
    if 'trial' in _b:
        trial_dir = path
    elif _b in ('checkpoints', 'deeprepvizlog'):
        trial_dir = dirname(path)
    elif _pb in ('checkpoints', 'deeprepvizlog'):
        trial_dir = dirname(dirname(path))
    else:
        raise ValueError(
            f"Cannot locate trial dir from '{path}'. "
            "Expected a path containing 'trial_N/checkpoints' or 'trial_N/deeprepvizlog'."
        )
    folder = basename(dirname(trial_dir))  # e.g. ukbb-n8k_alc-sex-r23__SFCN__alc__debugmode
    parts = folder.split('__')
    if len(parts) >= 3:
        # new convention: {dataset}__{model}__{label}[__{suffix}]
        dataset_name = parts[0]
        model_name   = parts[1]
        label_name   = parts[2]
        suffix       = parts[3] if len(parts) > 3 else ''
    elif len(parts) == 2 and '_y-' in parts[0]:
        # old convention: {dataset}_y-{label}__{model}  e.g. ukbb-n10k_age_y-age__SFCN
        dataset_name, label_name = parts[0].rsplit('_y-', 1)
        model_name   = parts[1]
        suffix       = ''
    else:
        raise ValueError(
            f"Output folder '{folder}' must follow "
            "{h5_name}__{MODEL_NAME}__{LABEL}[__{suffix}] format."
        )
    return dataset_name, model_name, label_name, suffix


def _resolve_best_ckpt_name(trial_outdir):
    meta_paths = glob(f'{trial_outdir}/deeprepvizlog/*/metametadata.json')
    best_loss, best_name = float('inf'), None
    for mp in meta_paths:
        with open(mp) as f:
            loss_holdout = json.load(f).get('metrics', {}).get('loss_holdout')
        if loss_holdout is not None and loss_holdout < best_loss:
            best_loss, best_name = loss_holdout, basename(dirname(mp))
    assert best_name is not None, f"No checkpoint with a 'loss_holdout' metric under {trial_outdir}"
    return best_name, best_loss