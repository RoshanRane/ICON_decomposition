"""
Refactored TCAV computation script for ICON melanoma experiments.

Architecture (replaces the old per-(layer, artifact) GPU parallel approach):
  Phase 1 [(1) fit_CAVs] Compute all CAVs in parallel using saved activations (CPU workers, no model needed).
             n(layers) x n(cav_types) x n(artifacts) x n(subset_modes) jobs.
  Phase 2 Extract gradients for all samples at all layers in ONE GPU pass
             (all output classes, single forward + n_classes backward passes per batch).
  Phase 3 Save gradient tensors to per-layer HDF5 files in data.csv sample order.
  Phase 4 Compute TCAV from saved gradients for all CAVs (CPU, fast, all samples at once).
  Phase 5 Save results and clean up.
"""

import logging
from argparse import ArgumentParser
from glob import glob
from copy import copy, deepcopy
import multiprocessing
import gc
import os
import sys
import re
import json
import warnings
from os.path import abspath, join, dirname, basename
from pprint import pprint

import numpy as np
import pandas as pd
import h5py
import torch
from tqdm import tqdm

# ── medical-ai-safety paths (pinned fork; FHHI_REPO is set by experiments/_env.sh, see README) ──
CURDIR   = dirname(abspath(__file__))
FHHI_REPO = abspath(os.environ.get("FHHI_REPO") or join(CURDIR, "../../external/medical-ai-safety"))
assert os.path.exists(FHHI_REPO + "/README.md"), (
    "Path to the medical-ai-safety repository is incorrect or the repository is not found. Set FHHI_REPO."
)
if FHHI_REPO not in sys.path:
    sys.path.append(FHHI_REPO)

from utils.metrics import compute_tcav_metrics_batch, aggregate_tcav_metrics
from datasets import load_dataset
from models import get_fn_model_loader
from utils.helper import load_config

torch.random.manual_seed(0)   # seeds torch only; the 'signal' / 'logistic' CAV fits used in the paper draw no random numbers

# ── Constants ──────────────────────────────────────────────────────────────────
VALID_MINIMIZE_DISTRACTOR_SUBSETS = ["all", "y", "yhat"]


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_concepts_table(
    concepts_table_path,
    artifact_names_filter=".*",
    concepts_table_id_col="image",
    concepts_table_meta_columns=("datasplit",),
):
    """Load concepts table CSV and return {artifact: [image_id, ...]} for matching artifacts.

    Args:
        concepts_table_path (str): Path to the concepts_table.csv file.
        artifact_names_filter (str): Regex to filter concept column names.
        concepts_table_id_col (str): Column name for image IDs.
        concepts_table_meta_columns (sequence): Non-concept columns to skip.
    Returns:
        dict: {artifact_name: [image_id, ...]} only for artifacts with ≥1 positive sample.
    """
    df = pd.read_csv(concepts_table_path)
    assert concepts_table_id_col in df.columns, (
        f"concepts_table must have an '{concepts_table_id_col}' column. "
        f"Found: {list(df.columns)}"
    )
    meta_cols = set(concepts_table_meta_columns) | {concepts_table_id_col}
    concept_cols = [c for c in df.columns if c not in meta_cols]
    print(
        f"[INFO] Loaded concepts table '{concepts_table_path}': "
        f"{len(df)} samples, {len(concept_cols)} concept columns"
    )

    concepts_sample_ids = {}
    for col in concept_cols:
        if not re.match(artifact_names_filter, col):
            continue
        sample_ids = df.loc[df[col] == True, concepts_table_id_col].tolist()
        concepts_sample_ids[col] = sample_ids

    drop = [c for c, ids in concepts_sample_ids.items() if not ids]
    for c in drop:
        print(f"[WARN] Concept '{c}' has 0 positive samples - excluding from analysis.")
        del concepts_sample_ids[c]

    for c, ids in concepts_sample_ids.items():
        print(f"[INFO]   '{c}': {len(ids)} positive samples")

    return concepts_sample_ids


def _get_split_name(precomputed_acts_path):
    """Infer split name from the activation metadata filename (e.g. 'test-val')."""
    act_files = glob(f"{precomputed_acts_path}/class_all_*_meta.pth")
    assert len(act_files) == 1, (
        f"Expected exactly one *_meta.pth in '{precomputed_acts_path}', found: {act_files}"
    )
    return basename(act_files[0]).replace("_meta.pth", "").split("class_all_")[-1]


def _get_module_by_name(model, name):
    """Walk dotted module path to get a submodule (supports integer indices)."""
    cur = model
    for part in name.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 - CAV COMPUTATION  (CPU-parallel, no GPU, no model loading)
# ══════════════════════════════════════════════════════════════════════════════

def _worker_init():
    """Limit per-worker thread count to avoid overloading the server."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "2"


def _worker_compute_single_cav(args):
    """CPU worker: fit one CAV from saved activations.

    No model loading required - reads directly from the pre-computed HDF5.

    Returns:
        (layer, cav_type, artifact, subset_mode, cav_tensor_or_None)
    """
    (
        layer, cav_type, artifact, subset_mode,
        precomputed_acts_path, split_name,
        artifact_img_ids_set, cav_scope_classes, cav_mode, n_classes,
        save_cav_path, fhhi_repo,
    ) = args

    # ── path setup (spawn workers start fresh) ──────────────────────────────
    if fhhi_repo not in sys.path:
        sys.path.insert(0, fhhi_repo)

    import torch, numpy as np, h5py
    from utils.cav import compute_cav

    path_h5   = f"{precomputed_acts_path}/class_all_{split_name}.hdf5"
    path_meta = f"{precomputed_acts_path}/class_all_{split_name}_meta.pth"

    if not os.path.exists(path_h5):
        print(f"[WARN][(1) fit_CAVs] Activation HDF5 not found: {path_h5}. Skipping CAV for "
              f"layer={layer}, cav_type={cav_type}, artifact={artifact}, subset={subset_mode}")
        return (layer, cav_type, artifact, subset_mode, None)

    # ── load activations ──────────────────────────────────────────────────────
    with h5py.File(path_h5, "r") as f:
        if layer not in f:
            print(f"[WARN][(1) fit_CAVs] Layer '{layer}' not in HDF5 '{path_h5}'. Skipping.")
            return (layer, cav_type, artifact, subset_mode, None)
        acts = torch.tensor(np.array(f[layer]["act"]))   # (N, ...)

    meta          = torch.load(path_meta, weights_only=False)
    sample_ids    = np.array(meta["samples_names"])
    true_class    = np.array(meta["labels"])
    pred_class    = np.array(meta["output"])

    # ── spatial pooling ────────────────────────────────────────────────────────
    if "max" in cav_mode and acts.dim() > 2:
        acts = acts.flatten(start_dim=2).max(2).values
        acts = torch.clamp(acts, min=0.0)
    elif "mean" in cav_mode and acts.dim() > 2:
        acts = acts.mean(dim=(2, 3))
    else:   # "flatten" (default for this config)
        acts = acts.flatten(start_dim=1)

    # ── subset by class ────────────────────────────────────────────────────────
    if subset_mode == "all":
        acts_sub    = acts
        ids_sub     = sample_ids
    else:
        scope = cav_scope_classes if cav_scope_classes else list(range(n_classes))
        mask  = np.zeros(len(sample_ids), dtype=bool)
        for cls in scope:
            mask |= (true_class == cls) if subset_mode == "y" else (pred_class == cls)
        acts_sub = acts[mask]
        ids_sub  = sample_ids[mask]

    print(
        f"[INFO][(1) fit_CAVs] Using {len(ids_sub)}/{len(sample_ids)} samples "
        f"(subset='{subset_mode}') for '{artifact}' @ layer '{layer}'"
    )

    # ── binary targets ─────────────────────────────────────────────────────────
    targets = np.array([sid in artifact_img_ids_set for sid in ids_sub], dtype=int)

    if len(np.unique(targets)) < 2:
        print(
            f"[WARN][(1) fit_CAVs] Cannot fit CAV for '{artifact}' @ '{layer}' subset='{subset_mode}': "
            f"only one class present (n_pos={targets.sum()}, n={len(targets)}). Skipping."
        )
        return (layer, cav_type, artifact, subset_mode, None)

    # ── fit CAV ────────────────────────────────────────────────────────────────
    X   = acts_sub.detach().cpu().numpy()
    y   = targets
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")   # suppress sklearn convergence warnings here
        cav = compute_cav(X, y, cav_type=cav_type)   # (1, n_features) torch.Tensor

    # ── optional save ──────────────────────────────────────────────────────────
    if save_cav_path is not None:
        os.makedirs(os.path.dirname(save_cav_path), exist_ok=True)
        torch.save(cav, save_cav_path)
        print(f"[INFO][(1) fit_CAVs] Saved CAV {basename(save_cav_path.replace('.pth', ''))} at location: {save_cav_path}")

    return (layer, cav_type, artifact, subset_mode, cav)


def compute_and_save_all_cavs(
    config, layer_names, layer_names_drv,
    cav_types, artifact_names, concepts_sample_ids,
    subset_modes, ckpt_dir, save_cavs=[],
):
    """Compute all CAVs in parallel using CPU workers.

    Returns:
        dict: {(layer, cav_type, artifact, subset_mode): cav_tensor (1, n_features)}
    """
    precomputed_acts_path = (
        f"{config['dir_precomputed_data']}/global_relevances_and_activations"
        f"/{config['dataset_name']}/{config['model_name']}"
    )
    split_name = _get_split_name(precomputed_acts_path)
    cav_mode   = config.get("cav_mode", "cavs_max")
    n_classes  = config["n_classes"]
    cav_scope  = config.get("cav_scope", {})

    # ── build job list ─────────────────────────────────────────────────────────
    jobs = []
    for layer in layer_names:
        layer_drv = layer_names_drv.get(layer, layer)
        for cav_type in cav_types:
            for artifact in artifact_names:
                art_ids_set       = set(concepts_sample_ids[artifact])
                scope_classes     = cav_scope.get(artifact, None)
                subset_modes_copy = copy(subset_modes)
                # HACK When the artifact is a label and the subset_mode is does not have an explicit 'all' case then change add an 'all' subset modes to avoid completely skipping the label concept
                if (artifact.startswith('lbl-')) and ('all' not in subset_modes_copy):
                    print(f"[WARN][(1) fit_CAVs] Artifact '{artifact}' seems to be a label concept. For labels, we can only fit CAV when subset_modes='all' (all samples in the data) so that we have sufficient negative cases.\
Forcefully changing the subset_mode for this artifact to 'all'")
                    subset_modes_copy = ["all"]
                for subset_mode in subset_modes_copy:
                    # HACK Skip combinations where the artifact is a label and the subset_mode is not 'all'
                    if (scope_classes is None and (not artifact.startswith('lbl-'))) or ((artifact.startswith('lbl-')) and (subset_mode != "all")):
                        print(f"[WARN][(1) fit_CAVs] Skipping CAV for artifact '{artifact}' with subset_mode='{subset_mode}'.")
                        continue
                    cav_path = None
                    if artifact in save_cavs:
                        cav_path = os.path.join(
                            ckpt_dir, layer_drv, "cav_vectors",
                            f"{cav_type}_{artifact}_{subset_mode}.pth",
                        )
                    jobs.append((
                        layer, cav_type, artifact, subset_mode,
                        precomputed_acts_path, split_name,
                        art_ids_set, scope_classes, cav_mode, n_classes,
                        cav_path, FHHI_REPO,
                    ))

    n_cpu     = multiprocessing.cpu_count()
    n_workers = min(len(jobs), max(1, n_cpu // 2), 24)
    print(
        f"[INFO][(1) fit_CAVs] Computing {len(jobs)} CAVs "
        f"({len(layer_names)} layers x {len(cav_types)} types x "
        f"{len(artifact_names)} artifacts x {len(subset_modes)} subsets) ")

    cavs = {}
    ctx  = multiprocessing.get_context("spawn")
    with ctx.Pool(n_workers, initializer=_worker_init) as pool:
        results = list(tqdm(pool.imap(_worker_compute_single_cav, jobs), total=len(jobs), 
        desc=f"[INFO][(1) fit_CAVs] Computing CAVs parallelly with {n_workers}/{n_cpu} CPU workers:"))

    for layer, cav_type, artifact, subset_mode, cav in results:
        if cav is not None:
            cavs[(layer, cav_type, artifact, subset_mode)] = cav

    n_ok = len(cavs)
    print(f"[INFO][(1) fit_CAVs] Successfully computed {n_ok}/{len(jobs)} CAVs.")
    return cavs


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 + 3 - GRADIENT EXTRACTION  (GPU, single pass) + HDF5 SAVING
# ══════════════════════════════════════════════════════════════════════════════

def extract_and_save_gradients(
    config, ckpt_file, dataset,
    sample_ids_ordered, layer_names, layer_names_drv,
    n_classes, device, batch_size=4,
    true_label_by_id=None, pred_label_by_id=None,
):
    """Extract gradients for all samples x all layers x all output classes in one pass.

    Gradients are written **incrementally** to per-layer HDF5 files so that the
    full gradient tensor never needs to reside entirely in RAM.

    The order of rows in each HDF5 dataset matches the order of IDs in data.csv
    (i.e. the ``sample_ids_ordered`` argument).

    Args:
        config: experiment config dict (with updated dir_precomputed_data).
        ckpt_file: path to model checkpoint.
        dataset: loaded dataset (full, not subset).
        sample_ids_ordered: list of image IDs in data.csv order.
        layer_names: list of layer names to hook.
        layer_names_drv: dict mapping layer name → deeprepvizlog folder name.
        n_classes: number of output classes.
        device: torch device string.
        batch_size: samples per forward/backward batch.
        true_label_by_id: dict {image_id: true_label} from activation metadata.
        pred_label_by_id: dict {image_id: predicted_label} from activation metadata.

    Returns:
        dict: {layer_name: grad_h5_path}
    """
    ckpt_dir   = os.path.dirname(config["dir_precomputed_data"])  # one up from _fhhi
    model_name = config["model_name"]

    # ── load model ─────────────────────────────────────────────────────────────
    model = get_fn_model_loader(model_name=model_name)(
        n_class=n_classes, ckpt_path=ckpt_file, device=device
    ).to(device).eval()

    # Disable parameter gradients (we differentiate w.r.t. input activations)
    for p in model.parameters():
        p.requires_grad_(False)

    # ── map image_id → full-dataset index ──────────────────────────────────────
    all_ids     = dataset.get_all_ids()
    all_ids_map = {sid: i for i, sid in enumerate(all_ids)}

    valid_ids = [sid for sid in sample_ids_ordered if sid in all_ids_map]
    n_samples = len(valid_ids)
    if n_samples < len(sample_ids_ordered):
        print(
            f"[WARN][2.get_grads()] {len(sample_ids_ordered) - n_samples} IDs in data.csv not found "
            f"in dataset - skipping them. Processing {n_samples} samples."
        )

    # ── get activation shapes from saved HDF5 ─────────────────────────────────
    precomputed_acts_path = (
        f"{config['dir_precomputed_data']}/global_relevances_and_activations"
        f"/{config['dataset_name']}/{model_name}"
    )
    split_name  = _get_split_name(precomputed_acts_path)
    acts_h5_path = f"{precomputed_acts_path}/class_all_{split_name}.hdf5"
    with h5py.File(acts_h5_path, "r") as f:
        act_shapes = {
            layer: tuple(f[layer]["act"].shape[1:])
            for layer in layer_names if layer in f
        }

    # ── pre-allocate HDF5 gradient files ───────────────────────────────────────
    h5_files    = {}
    h5_datasets = {}   # {layer: {class_idx: h5 dataset}}
    grad_h5_paths = {}

    for layer in layer_names:
        if layer not in act_shapes:
            print(f"[WARN] Layer '{layer}' absent from activation HDF5 - skipping.")
            continue
        layer_drv = layer_names_drv.get(layer, layer)
        h5_path   = os.path.join(ckpt_dir, layer_drv, "gradients.h5")
        os.makedirs(os.path.dirname(h5_path), exist_ok=True)

        shape = act_shapes[layer]   # e.g. (512, 7, 7) or (4096,)
        f     = h5py.File(h5_path, "w")
        h5_files[layer]    = f
        h5_datasets[layer] = {}
        for cls in range(n_classes):
            h5_datasets[layer][cls] = f.create_dataset(
                f"class_{cls}",
                shape=(n_samples,) + shape,
                dtype=np.float32,
            )
        grad_h5_paths[layer] = h5_path

    # ── register forward hooks (non-detached → stays in computation graph) ─────
    layer_acts = {}
    handles    = []

    def _make_hook(name):
        def _hook(module, inp, out):
            layer_acts[name] = out   # keep in graph - do NOT detach
        return _hook

    for layer in layer_names:
        if layer not in h5_datasets:
            continue
        try:
            m = _get_module_by_name(model, layer)
            handles.append(m.register_forward_hook(_make_hook(layer)))
        except (AttributeError, IndexError, TypeError) as exc:
            print(f"[WARN] Cannot register hook for layer '{layer}': {exc}")

    # ── sanity-check counters ──────────────────────────────────────────────────
    n_true_mismatch = 0
    n_pred_mismatch = 0

    # ── main gradient-extraction loop ─────────────────────────────────────────
    print(
        f"[INFO][2.get_grads()] Extracting gradients: {n_samples} samples x "
        f"{len(h5_datasets)} layers x {n_classes} classes "
        f"(batch_size={batch_size}) on {device} …"
    )

    for batch_start in tqdm(
        range(0, n_samples, batch_size),
        desc="[INFO][2.get_grads()] Gradient extraction",
        miniters=max(1, (n_samples // batch_size) // 20), mininterval=0, maxinterval=60*10,
    ):
        batch_ids = valid_ids[batch_start : batch_start + batch_size]
        b         = len(batch_ids)

        layer_acts.clear()

        # load batch
        xs, ys = [], []
        for sid in batch_ids:
            x_i, y_i = dataset[all_ids_map[sid]]
            xs.append(x_i)
            ys.append(int(y_i))
        x_batch = torch.stack(xs).to(device)

        with torch.enable_grad():
            # need input requires_grad so intermediate activations are tracked
            x_batch.requires_grad_(True)

            # forward pass - hooks fill layer_acts
            y_hat       = model(x_batch)                          # (b, n_classes)
            pred_classes = y_hat.argmax(dim=1).detach().cpu().tolist()

            # ── sanity checks ───────────────────────────────────────────────────
            for i, sid in enumerate(batch_ids):
                if true_label_by_id and sid in true_label_by_id:
                    exp_true = int(true_label_by_id[sid])
                    if ys[i] != exp_true:
                        print(
                            f"[ERROR][2.get_grads()] True label mismatch for '{sid}': "
                            f"model_dataset={ys[i]}, saved_activations={exp_true}"
                        )
                        n_true_mismatch += 1
                if pred_label_by_id and sid in pred_label_by_id:
                    exp_pred = int(pred_label_by_id[sid])
                    if pred_classes[i] != exp_pred:
                        n_pred_mismatch += 1

            # ── compute gradients for every output class ────────────────────────
            captured_layers = [l for l in layer_names if l in layer_acts]
            captured_acts   = [layer_acts[l] for l in captured_layers]

            for cls in range(n_classes):
                retain = cls < (n_classes - 1)
                try:
                    grads = torch.autograd.grad(
                        outputs=y_hat[:, cls].sum(),
                        inputs=captured_acts,
                        retain_graph=retain,
                        create_graph=False,
                        allow_unused=True,
                    )
                except RuntimeError as exc:
                    print(f"[ERROR] autograd.grad failed for class {cls}: {exc}")
                    continue

                for layer_name, grad in zip(captured_layers, grads):
                    if grad is None:
                        print(
                            f"[WARN] None gradient for layer '{layer_name}', class {cls} "
                            f"HDF5 rows {batch_start} to {batch_start+b} left as zeros."
                        )
                        continue
                    g = grad.detach().cpu()
                    # CNN activation was spatially avg-pooled by the 03_* script and reduced from (b, C, H, W) → (b, C)
                    # apply the same reduction to the gradient before writing
                    if g.dim() > 2 and len(act_shapes.get(layer_name, ())) == 1:
                        g = g.mean(dim=(2, 3))   # (b, C, H, W) → (b, C)
                    h5_datasets[layer_name][cls][batch_start : batch_start + b] = g.numpy()

            model.zero_grad()
            del y_hat

        del x_batch
        if (batch_start // batch_size) % 50 == 0:
            torch.cuda.empty_cache()

    # ── cleanup ────────────────────────────────────────────────────────────────
    for h in handles:
        h.remove()
    del model
    torch.cuda.empty_cache()
    gc.collect()

    # ── close HDF5 files ───────────────────────────────────────────────────────
    for layer, f in h5_files.items():
        f.close()
        layer_drv = layer_names_drv.get(layer, layer)
        print(f"[INFO] Saved gradients → {grad_h5_paths[layer]}")

    # ── final sanity-check summary ─────────────────────────────────────────────
    if n_true_mismatch:
        print(
            f"[WARN] True label mismatch for {n_true_mismatch}/{n_samples} samples. "
            f"Check dataset / activation consistency."
        )
    else:
        print(f"[INFO] True-label sanity check passed for all {n_samples} samples.")

    if n_pred_mismatch:
        print(
            f"[WARN] Predicted-label mismatch for {n_pred_mismatch}/{n_samples} samples. "
            f"(Possible source: GPU precision, different random seed, etc.)"
        )

    return grad_h5_paths, list(valid_ids)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 - TCAV COMPUTATION  (CPU, from saved gradients + CAVs)
# ══════════════════════════════════════════════════════════════════════════════

def _load_gradients_from_h5(grad_h5_paths, layer_names, output_classes):
    """Load gradient arrays for the requested output classes from HDF5 files.

    Returns:
        dict: {layer_name: {class_idx: np.ndarray (n_samples, ...)}}
    """
    gradients = {}
    for layer in layer_names:
        if layer not in grad_h5_paths:
            continue
        h5_path = grad_h5_paths[layer]
        if not os.path.exists(h5_path):
            print(f"[WARN] Gradient file missing: {h5_path}")
            continue
        gradients[layer] = {}
        with h5py.File(h5_path, "r") as f:
            for cls in output_classes:
                key = f"class_{cls}"
                if key in f:
                    gradients[layer][cls] = f[key][:]   # load into RAM
                else:
                    print(f"[WARN] Key '{key}' not found in {h5_path}")
    return gradients


def compute_tcav_from_gradients(
    gradients, cavs, config,
    layer_names, artifact_names, cav_types, subset_modes,
    sample_ids, true_label_by_id,
):
    """Compute TCAV metrics from pre-computed gradients and CAVs.

    TCAV is always evaluated on the samples whose true label is in cav_scope
    for the artifact (i.e. the same subset as subset_mode='y'), regardless of
    which subset_mode was used to train the CAV.

    Args:
        sample_ids: ordered list of image IDs corresponding to gradient HDF5 rows.
        true_label_by_id: dict {image_id: true_label}.

    Returns:
        dict: {layer: {artifact: {metric_key: float_or_None}}}
    """
    cav_scope     = config.get("cav_scope", {})
    results       = {}
    sample_ids = np.array(sample_ids)

    for layer in layer_names:
        if layer not in gradients:
            print(f"[WARN][] No gradients for layer '{layer}'. Skipping TCAV.")
            continue
        results[layer] = {}

        for artifact in artifact_names:
            # determine which output class and which samples to use for TCAV
            scope_classes = cav_scope.get(artifact, None)
            output_class  = int(scope_classes[0]) if scope_classes else 0

            if output_class not in gradients[layer]:
                print(
                    f"[WARN][3.TCAV()] No gradients for class {output_class} @ layer '{layer}'. "
                    f"Skipping artifact '{artifact}'."
                )
                continue

            grads = gradients[layer][output_class]          # (n_samples, ...)

            # ── filter to cav_scope samples (by true label) ────────────────────
            if scope_classes is not None:
                mask = np.array(
                    [true_label_by_id.get(sid, -1) in scope_classes for sid in sample_ids],
                    dtype=bool,
                )
                grads_scoped = grads[mask]
            else:
                grads_scoped = grads
            grads = torch.tensor(grads_scoped, dtype=torch.float32)

            all_results = {}

            for cav_type in cav_types:
                for subset_mode in subset_modes:
                    # the default subset_mode is 'y'. Dont use a suffix for this case.
                    subset_suffix = "" if subset_mode == "y" else f"_subset-{subset_mode}"

                    cav_key = (layer, cav_type, artifact, subset_mode)
                    # HACK for label artifacts, we can only fit CAV with subset_mode='all' (see above), so we need to look for the CAV under the 'all' subset_mode key
                    if (artifact.startswith('lbl-')) and (subset_mode != "all"):
                        cav_key = (layer, cav_type, artifact, "all")
                        print(f"[WARN][3.TCAV()] Artifact '{artifact}' seems to be a label concept. For labels, we can only fit CAV with subset_modes='all' Therefore using this CAV as a filler.") 
                    
                    if cav_key not in cavs:
                        print(f"[WARN][3.TCAV()] No CAV for {cav_key}. Setting corresponding metrics to None.")
                        
                        for metric in ("tcav", "mean-sensitivity"):
                            all_results[f"{metric}_{cav_type}{subset_suffix}"]        = None
                            all_results[f"{metric}_{cav_type}{subset_suffix}_stderr"] = None
                        continue

                    cav = cavs[cav_key]   # (1, n_features) torch.Tensor

                    # compute TCAV on the cav_scope-filtered samples
                    batch_metrics = compute_tcav_metrics_batch(grads, cav)
                    agg = aggregate_tcav_metrics(
                        batch_metrics["TCAV_pos"],
                        batch_metrics["TCAV_neg"],
                        [batch_metrics["TCAV_sensitivity"]],
                    )

                    all_results[f"tcav_{cav_type}{subset_suffix}"]               = round(float(agg["tcav_score"]),             4)
                    all_results[f"tcav_{cav_type}{subset_suffix}_stderr"]        = round(float(agg["tcav_score_stderr"]),      6)
                    all_results[f"mean-sensitivity_{cav_type}{subset_suffix}"]   = round(float(agg["mean_sensitivity"]),       4)
                    all_results[f"mean-sensitivity_{cav_type}{subset_suffix}_stderr"] = round(float(agg["mean_sensitivity_stderr"]), 6)

                    print(
                        f"[INFO][3.TCAV()] TCAV layer='{layer}' artifact='{artifact}' "
                        f"cav='{cav_type}' subset='{subset_mode}' "
                        f"(output_class={output_class}): "
                        f"tcav={agg['tcav_score']:.4f} "
                        f"mean_sens={agg['mean_sensitivity']:.4f} "
                        f"(n_samples={len(grads)})"
                    )

            results[layer][artifact] = all_results

    return results


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════════

def measure_quality_cav(
    config,
    ckpt_file,
    artifact_names_filter,
    before_correction=True,
    cav_types=None,
    minimize_distractors_subsets=None,
    devices=None,
    concepts_table=None,
    save_cavs=[],
    grad_batch_size=4,
):
    """Orchestrate the full TCAV pipeline for one checkpoint.

    Args:
        config: experiment config dict.
        ckpt_file: path to model checkpoint (.pth).
        artifact_names_filter: regex to filter artifact names.
        before_correction: suffix flag for result keys (always True here).
        cav_types: list of CAV types, e.g. ['signal', 'logistic'].
        minimize_distractors_subsets: list of subset modes ['all', 'y', 'yhat'].
        devices: list of CUDA device indices (uses device[0] for gradient extraction).
        concepts_table: path to concepts_table.csv.
        save_cavs: list of artifact names for which to persist CAV vectors to disk.
        grad_batch_size: batch size for gradient extraction.

    Returns:
        dict: final results {layer: {artifact_key: {metric: value}}}
    """
    if cav_types is None:
        cav_types = ["signal", "logistic"]
    if minimize_distractors_subsets is None:
        minimize_distractors_subsets = ["all", "y"]

    for mode in minimize_distractors_subsets:
        assert mode in VALID_MINIMIZE_DISTRACTOR_SUBSETS, (
            f"Invalid subset mode '{mode}'. Must be one of {VALID_MINIMIZE_DISTRACTOR_SUBSETS}."
        )

    config     = deepcopy(config)
    model_name = config["model_name"]
    ckpt_name  = basename(ckpt_file).replace(".pth", "")

    ood_suffix = (
        f"_OOD-{basename(dirname(concepts_table))}"
        if concepts_table and "microscope" in basename(dirname(concepts_table))
        else ""
    )
    config["dir_precomputed_data"] = (
        f"{config['dir_precomputed_data']}/{ckpt_name}{ood_suffix}/_fhhi"
    )
    ckpt_dir = dirname(config["dir_precomputed_data"])  # one level above _fhhi

    print(f"[INFO] Precomputed data directory: '{config['dir_precomputed_data']}'")
    assert os.path.isdir(config["dir_precomputed_data"]), (
        f"Precomputed data directory does not exist: '{config['dir_precomputed_data']}'"
    )

    # ── layer names ───────────────────────────────────────────────────────────
    if "CXAI_on_layers" not in config:
        if "resnet" in model_name:
            config["CXAI_on_layers"] = ["identity_2"]
        elif "vgg" in model_name:
            config["CXAI_on_layers"] = ["features.29"]
        elif "vit" in model_name:
            config["CXAI_on_layers"] = ["inspection_layer"]

    layer_names     = config["CXAI_on_layers"]
    layer_names_drv = config.get("layernames_renaming", {l: l for l in layer_names})

    # ── concepts ──────────────────────────────────────────────────────────────
    concepts_sample_ids = _load_concepts_table(concepts_table, artifact_names_filter)
    artifact_names      = list(concepts_sample_ids.keys())

    if not artifact_names:
        print("[WARN] No artifacts after filtering. Exiting.")
        return {}

    print(f"[INFO] Artifacts  : {artifact_names}")
    print(f"[INFO] Layers     : {layer_names}")
    print(f"[INFO] CAV types  : {cav_types}")
    print(f"[INFO] Subsets    : {minimize_distractors_subsets}")
    n_total_cavs = (
        len(layer_names) * len(cav_types) * len(artifact_names) * len(minimize_distractors_subsets)
    )
    print(f"[INFO] Total CAV jobs: {n_total_cavs}")

    # ── dataset ───────────────────────────────────────────────────────────────
    dataset   = load_dataset(config, normalize_data=True)
    n_classes = len(dataset.classes)

    # ── device ────────────────────────────────────────────────────────────────
    if devices:
        device = f"cuda:{devices[0]}"
    elif torch.cuda.device_count() > 0:
        device = "cuda:1"
    else:
        device = "cpu"
    print(f"[INFO] Using device '{device}' for gradient extraction.")

    # ── data.csv: canonical sample ordering ───────────────────────────────────
    data_csv_path = os.path.join(ckpt_dir, "data.csv")
    assert os.path.exists(data_csv_path), f"data.csv not found: '{data_csv_path}'"
    data_csv          = pd.read_csv(data_csv_path)
    sample_ids_ordered = data_csv["IDs"].tolist()

    # ── activation metadata: for sanity checks ────────────────────────────────
    precomputed_acts_path = (
        f"{config['dir_precomputed_data']}/global_relevances_and_activations"
        f"/{config['dataset_name']}/{model_name}"
    )
    split_name = _get_split_name(precomputed_acts_path)
    meta       = torch.load(
        f"{precomputed_acts_path}/class_all_{split_name}_meta.pth",
        weights_only=False,
    )
    true_label_by_id = {k: int(v) for k, v in zip(meta["samples_names"], meta["labels"])}
    pred_label_by_id = {k: int(v) for k, v in zip(meta["samples_names"], meta["output"])}

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 1 - CAV computation (CPU parallel)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("PHASE 1 - [1.Fit_CAVs()] Computing CAVs from saved activations (CPU parallel)")
    print("=" * 70)
    cavs = compute_and_save_all_cavs(
        config, layer_names, layer_names_drv,
        cav_types, artifact_names, concepts_sample_ids,
        minimize_distractors_subsets, ckpt_dir, save_cavs=save_cavs,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 2 + 3 - Gradient extraction + HDF5 saving (GPU)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("PHASE 2+3 - Extracting & saving gradients (GPU)")
    print("=" * 70)
    grad_h5_paths, valid_ids = extract_and_save_gradients(
        config, ckpt_file, dataset,
        sample_ids_ordered, layer_names, layer_names_drv,
        n_classes, device,
        batch_size=grad_batch_size,
        true_label_by_id=true_label_by_id,
        pred_label_by_id=pred_label_by_id,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 4 - TCAV computation (CPU, from saved gradients)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("PHASE 4 - Computing TCAV from gradients x CAVs")
    print("=" * 70)

    # only load the output classes actually needed
    cav_scope            = config.get("cav_scope", {})
    output_classes_needed = list({
        int(cav_scope[a][0]) for a in artifact_names if a in cav_scope
    }) or list(range(n_classes))

    gradients = _load_gradients_from_h5(grad_h5_paths, layer_names, output_classes_needed)

    results = compute_tcav_from_gradients(
        gradients, cavs, config,
        layer_names, artifact_names, cav_types, minimize_distractors_subsets,
        sample_ids=valid_ids, true_label_by_id=true_label_by_id,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 5 - Save results + cleanup
    # ══════════════════════════════════════════════════════════════════════════
    suffix = "" if before_correction else "_after_correction"
    results_out = {
        layer: {art + suffix: metrics for art, metrics in layer_res.items()}
        for layer, layer_res in results.items()
    }

    print("\n[INFO] TCAV results:")
    pprint(results_out)

    os.makedirs(config["dir_precomputed_data"], exist_ok=True)
    out_json = os.path.join(config["dir_precomputed_data"], "tcav_results.json")
    with open(out_json, "w") as f:
        json.dump(results_out, f, indent=4)
    print(f"\n[INFO] Results saved in: {out_json}")

    gc.collect()
    return results_out


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logger = logging.getLogger(__name__)
    logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)

    parser = ArgumentParser(
        description="Compute TCAV scores from saved activations and model checkpoints."
    )
    parser.add_argument(
        "-cf", "--config_file", type=str,
        default="configs/isic_vgg16_cxai.json",
        help="Path to config file (paths inside it are relative to this directory).",
    )
    parser.add_argument(
        "-c", "--concepts_table", type=str,
        default="dataset/concepts_table.csv",
        help=(
            "Path to the concepts table CSV file. "
            "Columns: 'image' (ID), concept columns (True/False), 'datasplit'."
        ),
    )
    parser.add_argument(
        "--model_ckpt", "-m", type=str, default="*",
        help="Glob pattern for model checkpoint(s) inside config['ckpt_path'].",
    )
    parser.add_argument(
        "-a", "--artifact_names_filter", type=str, default=".*",
        help="Regex to filter concept/artifact column names.",
    )
    parser.add_argument(
        "--cuda_devices", "-cd", nargs="+", type=int, default=None,
        help="CUDA device indices. First device used for gradient extraction.",
    )
    parser.add_argument(
        "--cav_types", "-cav", nargs="+", type=str, default=["signal", "logistic"],
        help="CAV types to compute: signal, logistic (the two used in the paper), svm, ridge, mean, median.",
    )
    parser.add_argument(
        "--minimize_distractors_subsets", "-ds", nargs="+", type=str,
        default=["y"],
        help=(
            "Sample subset modes for CAV training. "
            "'all': all samples; 'y': true-label == output_class; "
            "'yhat': predicted-label == output_class."
        ),
    )
    parser.add_argument(
        "--save_cavs", nargs="+", type=str, default=['microscope'],
        help="Save CAV vectors to disk for the artifacts provided.",
    )
    parser.add_argument(
        "--grad_batch_size", type=int, default=64,
        help="Batch size for gradient extraction (default: %(default)s).",
    )

    args = parser.parse_args()

    # ── validate subset modes ─────────────────────────────────────────────────
    for mode in args.minimize_distractors_subsets:
        assert mode in VALID_MINIMIZE_DISTRACTOR_SUBSETS, (
            f"Invalid subset '{mode}'. Must be one of {VALID_MINIMIZE_DISTRACTOR_SUBSETS}."
        )

    config = load_config(args.config_file)

    ckpt_files = sorted(glob(config["ckpt_path"] + f"/{args.model_ckpt}.pth"))
    assert ckpt_files, (
        f"No checkpoint found in '{config['ckpt_path']}' matching '{args.model_ckpt}'"
    )
    print(f"[INFO] Found checkpoint(s): {ckpt_files}")

    concepts_table = args.concepts_table if os.path.exists(args.concepts_table) else None
    if concepts_table is None and args.concepts_table != parser.get_default("concepts_table"):
        raise FileNotFoundError(f"Concepts table not found: '{args.concepts_table}'")
    if concepts_table is None:
        print(
            f"[INFO] Concepts table not found at '{args.concepts_table}'. "
            f"Falling back to config['artifacts_file'] = '{config.get('artifacts_file', 'N/A')}'"
        )

    for i, ckpt_file in enumerate(ckpt_files):
        print(f"\n{'#' * 70}")
        print(f"[INFO] ({i+1}/{len(ckpt_files)}) Checkpoint: {ckpt_file}")
        print(f"{'#' * 70}")

        results = measure_quality_cav(
            config, ckpt_file,
            artifact_names_filter=args.artifact_names_filter,
            before_correction=True,
            cav_types=args.cav_types,
            minimize_distractors_subsets=args.minimize_distractors_subsets,
            devices=args.cuda_devices,
            concepts_table=concepts_table,
            save_cavs=args.save_cavs,
            grad_batch_size=args.grad_batch_size,
        )
