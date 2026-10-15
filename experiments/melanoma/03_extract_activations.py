#!/usr/bin/env python3
"""Minimal runner to precompute activations and relevances.

This script mirrors the minimal pieces from the notebook required to
call `precompute_activations_and_relevances` and write results to
`config['dir_precomputed_data']`.
"""
import os
from os.path import abspath, dirname, join, basename
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import shutil
import json
import torch
import h5py
from sklearn.decomposition import PCA
from tqdm import tqdm
import argparse as arg
from glob import glob
from copy import deepcopy

# import from the pinned medical-ai-safety fork (FHHI_REPO is set by experiments/_env.sh; see README)
CURDIR = dirname(abspath(__file__))
FHHI_REPO = abspath(os.environ.get("FHHI_REPO") or join(CURDIR, "../../external/medical-ai-safety"))
assert os.path.exists(FHHI_REPO+'/README.md'), "Path to the medical-ai-safety repository is incorrect or the repository is not found. Set FHHI_REPO."
if FHHI_REPO not in sys.path: sys.path.append(FHHI_REPO)

from datasets import load_dataset
from models import get_fn_model_loader
from utils.helper import load_config

#################################################      HELPER      ###############################################
def get_module_by_name(mod, name):
    cur = mod
    for part in name.split('.'):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur

def get_module_drv_name(model, query_name):
    """
    Simple mapping from a dotted module name (e.g., 'features.29' or 'classifier.4')
    to DeepRepViz folder name 'layer{idx}'.

    Strategy:
    - Build an ordered list of modules that have trainable parameters (skip BatchNorm).
    - Find the position of the queried module in model.named_modules() (exact or endswith).
    - Walk backwards from that position to the nearest parameterized module and return its index.
    - Fallback to matching parameterized module names or 'layer0'.
    """
    named = list(model.named_modules())

    # collect parameterized modules in order (skip BatchNorm)
    param_modules = []
    for nm, mod in named:
        try:
            nparams = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        except Exception:
            nparams = 0
        if nparams > 0 and not isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            param_modules.append((nm, mod))

    # map object id -> drv index
    drv_map = {id(mod): idx for idx, (_, mod) in enumerate(param_modules)}

    # find position of query in named modules (exact match first, then endswith)
    pos = None
    for i, (nm, mod) in enumerate(named):
        if nm == query_name:
            pos = i
            break
    if pos is None:
        for i, (nm, mod) in enumerate(named):
            if nm.endswith(query_name):
                pos = i
                break

    # if we found a position, walk backwards until we hit a parameterized module
    if pos is not None:
        for j in range(pos, -1, -1):
            mod = named[j][1]
            if id(mod) in drv_map:
                return f"layer{drv_map[id(mod)]}"

    # fallback: try to match by parameterized module names
    for idx, (nm, mod) in enumerate(param_modules):
        if nm == query_name or nm.endswith(query_name):
            return f"layer{idx}"

    # final fallback
    return "layer0"

##############################################      MAIN        #################################################################
def extract_activations(model, dataset,
                        splits, layer_names, config,
                        ckpt_file, # class_idx=[1],
                        device='cuda', outdir_suffix='',
                        debug=False, verbose=0):
    """Local replacement for precompute_activations_and_relevances.
    Saves all `config['dir_precomputed_data']+outdir_suffix/...`.
    """
    # HACK to reduce size of training samples: only use samples with artifacts
    # to reduce compute time, when training data is used, only use a subset of samples that have atleast one artifact in them
    artifacts_file = json.load(open(config['artifacts_file'], 'r'))
    ids_with_artifacts = [v for k,v in artifacts_file.items()]
    # flatten and remove repeated ids 
    ids_with_artifacts = list(set([item for sublist in ids_with_artifacts for item in sublist])) 

    idxs_train_with_artifacts = [i for i in dataset.idxs_train if dataset.get_sample_name(i) in ids_with_artifacts ]
    if 'train' in splits: print(f"[INFO] Using {len(idxs_train_with_artifacts)}/{len(dataset.idxs_train)} training samples only (samples that have atleast one artifact in them).")

    # choose the subset of the data based on the splits requested
    datasplit_idxs = {
        "train": idxs_train_with_artifacts,
        "val": dataset.idxs_val,
        "test": dataset.idxs_test,
    }
    dataset_split = dataset.get_subset_by_idxs([idx for split in splits for idx in datasplit_idxs[split]])
    datasplit_name_combined = 'all' if ('train' in splits and 'val' in splits and 'test' in splits)  else '-'.join(sorted(splits))

    model_name = config["model_name"]
    dataset_name = config["dataset_name"]
    results_dir = config["dir_precomputed_data"] 
    ckpt_name = os.path.basename(ckpt_file).replace('.pth','') + outdir_suffix
    batch_size = config["batch_size"] #if (("batch_size" in config) and (config["batch_size"]<=32)) else 32
    fhhi_path = f"{results_dir}/{ckpt_name}/_fhhi/global_relevances_and_activations/{dataset_name}/{model_name}"
    class_idx = None # hardcoded to always run on all classes # if class_idx == 'all' else class_idx
    str_class_id = 'all' if class_idx is None else class_idx
    samples = np.array([i for i in range(len(dataset_split)) if ((class_idx is None) or (dataset_split.get_target(i) == class_idx))])
    if verbose > 0: print(f"{'-'*50}\nStarting activations extraction for n={len(samples)} samples\
\n\tfor the model {model_name} ({ckpt_name}) \
\n\t\tat layers {layer_names} ...")

    n_samples = len(samples)
    n_batches = int(np.ceil(n_samples / batch_size))

    # Minimal activation-only extraction (no relevance / CRP)
    acts_full = dict(zip(layer_names, [[] for _ in layer_names]))
    smpls = []
    preds_all = []

    # activation cache filled by hooks (CPU tensors)
    activations_cache = {lname: [] for lname in layer_names}

    # register forward hooks
    handles = []
    def make_hook(name):
        def _hook(module, inp, out):
            try:
                act = out.detach().cpu()
                if act.dim() == 4:  # CNN layer: (N, C, H, W) → (N, C)
                    act = act.mean(dim=(2, 3))
                activations_cache[name].append(act)
            except Exception:
                activations_cache[name].append(torch.tensor([]))
        return _hook

    for lname in layer_names:
        try:
            m = get_module_by_name(model, lname)
            handles.append(m.register_forward_hook(make_hook(lname)))
        except Exception as e:
            print(f"[WARN] could not register hook for layer '{lname}': {e}")
        if verbose > 1: print(f"[INFO] Hooked layer '{lname}'")

    for i in tqdm(range(n_batches)):
        samples_batch = samples[i * batch_size:(i + 1) * batch_size]
        data = torch.stack([dataset_split[j][0] for j in samples_batch], dim=0).to(device).requires_grad_()
        ys = torch.stack([dataset_split[j][1] for j in samples_batch], dim=0).to(device)
        # forward pass to trigger hooks and get predictions
        preds = model(data)
        try:
            preds_all.append(preds.detach().cpu())
        except Exception:
            preds_all.append(torch.tensor([]))

        smpls += [s for s in samples_batch]

        # collect activations from hooks (last appended per layer)
        for l in layer_names:
            acts = activations_cache[l][-1]
            if verbose > 1: print(f"[INFO] Layer {l} activations extracted with shape: {acts.shape}") 
            # sanity check that activations are not empty
            if acts.numel() == 0: 
                if verbose > 0:
                    print(f"[ERROR] Layer {l} has empty activations.")
                continue
            # For DEEPREPVIZ save the full activations for DeepRepViz
            acts_full[l] += acts.detach().cpu()
            activations_cache[l].clear()  # free batch tensor immediately
            # # compute max and mean over spatial dimensions if its a CNN layer - used for CAVs
            # if acts.dim() == 4:
            #     acts_max = acts.flatten(start_dim=2).max(2)[0]
            #     acts_mean = acts.mean((2,3))
            # else: # for FC layers don't do anything
            #     acts_max = acts
            #     acts_mean = acts
            # cavs_max[l] += acts_max.clamp(min=0)
            # cavs_mean[l] += acts_mean

        if debug and (i >= 2):
            print("[DEBUG] Debug mode: breaking after 3 batches.")
            break
    preds_all = torch.tensor([]) if len(preds_all) == 0 else torch.cat(preds_all, dim=0)
    yhat_all = preds_all.argmax(dim=1).cpu().numpy() if preds_all.numel() > 0 else np.array([])

    # delete all hooks
    for h in handles: h.remove()

    # Re-running this step for a (model, test set) pair starts from scratch: the whole folder of that pair is
    # deleted, including the results of the later steps (gradients, CAVs, tcav_results.json, metametadata.json
    # written by 04a-04c), so 04a-04c have to be run again afterwards.
    if verbose > 0: print(f"[INFO] Deleting all previous contents (also outputs of steps 04a-04c) in {results_dir}/{ckpt_name}/")
    if ckpt_name in os.listdir(results_dir): shutil.rmtree(f"{results_dir}/{ckpt_name}")
    os.makedirs(fhhi_path, exist_ok=True)
    path_h5py = f"{fhhi_path}/class_{str_class_id}_{datasplit_name_combined}.hdf5"
    if verbose > 0: print(f"[INFO] writing activations to {path_h5py} ...")
    acts_reduced = {}   # reused for the DeepRepViz save block below
    f = h5py.File(path_h5py, "w")
    for layer in layer_names:
        layer_group = f.create_group(layer)
        # stack activations over samples
        data_act = torch.stack(acts_full[layer]).numpy()
        # (a) spatial average pool over (H, W) for CNN layers → (N, C)
        if data_act.ndim > 2:
            data_act = data_act.mean(axis=(2, 3))
        # (b) PCA cap at 100k if still very high-dimensional
        if data_act.shape[1] > 100000:
            n_out = 100000
            if verbose > 0:
                print(f"[INFO] PCA: reducing layer '{layer}' {data_act.shape[1]} → {n_out} dims ...")
            pca = PCA(n_components=n_out, svd_solver='auto', whiten=False)
            data_act = pca.fit_transform(data_act)
        acts_reduced[layer] = data_act
        layer_group.create_dataset("act", data=data_act)
    f.close()

    if verbose > 0: print(f"[INFO] writing metadata to {fhhi_path}/class_{str_class_id}_{datasplit_name_combined}_meta.pth ...")
    metadata = {
        "samples_idxs": smpls,
        "idxs_train": np.intersect1d(smpls, dataset_split.idxs_train),
        "idxs_val": np.intersect1d(smpls, dataset_split.idxs_val),
        "idxs_test": np.intersect1d(smpls, dataset_split.idxs_test),
        # save the image IDs as well for easier debugging and matching with the original dataset
        "samples_names": [dataset_split.get_sample_name(i) for i in smpls],
        "names_train": [dataset_split.get_sample_name(i) for i in dataset_split.idxs_train],
        "names_val": [dataset_split.get_sample_name(i) for i in dataset_split.idxs_val],
        "names_test": [dataset_split.get_sample_name(i) for i in dataset_split.idxs_test],
        "labels": [int(dataset_split.get_target(i)) for i in smpls],
        "output": [int(yhat) for yhat in yhat_all],
    }
    # write
    torch.save(metadata,
        f"{fhhi_path}/class_{str_class_id}_{datasplit_name_combined}_meta.pth")
    
    ### DEEPREPVIZ: save full activations for DeepRepViz in its native folder structure
    # save one folder up outside fhhi
    deeprepviz_path = f"{results_dir}/{ckpt_name}/"
    # (a) save the activations for each layer in separate folders as h5 files
    if verbose > 0: print(f"[INFO] writing DeepRepViz activations to {deeprepviz_path} ...")

    # use deeprepviz layer naming convention
    layer_names_drv = []
    # (no external get_all_model_layers call; use the simple helper instead)
    for l in tqdm(layer_names):
        # reuse the already-reduced array (spatial avg pool + optional PCA applied in FHHI block)
        data_acts = acts_reduced.get(l)
        if data_acts is None:   # fallback: shouldn't happen in normal usage
            data_acts = torch.stack(acts_full[l]).numpy()
            print(f"[WARN] The dimensionality of the Layer '{l}' activations wasn't reduced. Using full activations with shape {data_acts.shape} for DeepRepViz save.")
            if data_acts.ndim > 2:
                data_acts = data_acts.mean(axis=(2, 3)) # data_acts is reduced to 2D (N, C)
        # write to h5 file with key "acts"
        # use config's layernames_renaming first; fall back to dynamic computation
        layernames_renaming = config.get('layernames_renaming', {})
        layername_drv = layernames_renaming.get(l) or get_module_drv_name(model, l)
        os.makedirs(f"{deeprepviz_path}/{layername_drv}", exist_ok=True)
        h5_file = f"{deeprepviz_path}/{layername_drv}/tensors.h5"
        with h5py.File(h5_file, 'w') as f:
            f.create_dataset("acts", data=data_acts)

    # (b) save the metadata file in data.csv file
    if verbose > 0: print(f"[INFO] writing DeepRepViz metadata to {deeprepviz_path}/data.csv ...")
    _get_datasplit_name = lambda i: (
        "train" if i in dataset_split.idxs_train else
        "val" if i in dataset_split.idxs_val else
        "test" if i in dataset_split.idxs_test else
        "unknown"
    )
    metadata = {}
    for i in smpls:
        metadata[i] = {
            'IDs': dataset_split.get_sample_name(i),
            "labels": dataset_split.get_target(i),
            "datasplit": _get_datasplit_name(i),
        }
    # save to csv
    pd.DataFrame.from_dict(metadata, orient='index').to_csv(f"{deeprepviz_path}/data.csv")

    print(f"[INFO] Finished extracting activations... Shutting down.")

#####################################################################################################################################

def main():
    # use argparser
    parser = arg.ArgumentParser(description="Run FHHI's native Logger scripts on their native DL models trained for Melanoma classification models trained using ICON.")
    parser.add_argument("-c", "--config_file", type=str, default="configs/isic_vgg16_cxai.json", help="Path to config file (paths inside it are relative to this directory).")
    parser.add_argument("--model_ckpt", '-m', type=str, default='*', help="Name of the model checkpoint to use.")
    parser.add_argument("--use_datasplits", '-ud', type=str, nargs='+', default=['test'], help="Which datasplit to use for computing metrics among ['train', 'val', 'holdout']") 
    parser.add_argument("--ood_data_path", '-ood', type=str, default='', help="Path to OOD dataset to use instead of the original data for computing metrics. If not specified, will only compute metrics on in-distribution data.")
    parser.add_argument("--cuda_device", '-cd', type=int, default=0, help="Which cuda device to use")
    parser.add_argument("--layer_names", '-ln', type=str, nargs='+', default=None, help="Layer names to extract activations from. If not provided, uses value from config file.")
    parser.add_argument("--layer_names_deeprepvizlog", '-lnd', type=str, default=None, help="JSON string mapping layer names to DeepRepViz folder names (e.g., '{\"features.30\": \"layer14\"}'). If not provided, uses value from config file.")
    parser.add_argument("--verbose", '-v', type=int, default=1, help="Set verbosity level")
    parser.add_argument("--debug", '-d', action='store_true', help="Run in debug mode")
    args = parser.parse_args()

    config = deepcopy(load_config(args.config_file))

    if args.layer_names is not None:
        config['CXAI_on_layers'] = args.layer_names
    if args.layer_names_deeprepvizlog is not None:
        import json
        config['layernames_renaming'] = json.loads(args.layer_names_deeprepvizlog)
    outdir_suffix = ''
    # 1) If an OOD dataset path is specified, overwrite the dataset in the config to point to the OOD dataset instead of the original dataset
    if args.ood_data_path:
        ood_data_path =  os.path.abspath(os.path.join(config['data_paths'][0], args.ood_data_path))
        if args.verbose > 0: print(f"[INFO] Overwriting dataset path in config to use OOD dataset {ood_data_path} for computing metrics...")
        config['data_paths'] = [ood_data_path]
        outdir_suffix = f"_OOD-{basename(args.ood_data_path.rstrip('/'))}"

    # 2) Get the Output directory for saving the activations
    if args.debug:
        # update output dir to indicate debug mode
        # delete the old debug output (only the dedicated '-debugmode' copy of the output folder, never the real results)
        shutil.rmtree(f"{config['dir_precomputed_data'].rstrip('/')}-debugmode", ignore_errors=True)
        config['dir_precomputed_data'] = f"{config['dir_precomputed_data'].rstrip('/')}-debugmode" 
        print(f"[DEBUG] Running in debug mode on reduced number of samples and saving in {config['dir_precomputed_data']}")
    os.makedirs(config['dir_precomputed_data'], exist_ok=True)

    device = f"cuda:{args.cuda_device}" if torch.cuda.is_available() else "cpu"
    if args.verbose > 0: print(f"Using device: {device}")

    ckpt_files = sorted(glob(config['ckpt_path']+f'/{args.model_ckpt}.pth'))
    if args.verbose > 0: print(f"Chose the following checkpoint in the checkpoints folder = \n\t'{ckpt_files}'")

    dataset = load_dataset(config, normalize_data=True)
    if args.verbose > 0: print(f"Loaded dataset '{config['dataset_name']}' with {len(dataset)} samples.")
    
    for ckpt_file in ckpt_files:

        model = get_fn_model_loader(model_name=config['model_name'])(
            n_class=len(dataset.classes), ckpt_path=ckpt_file, device=device
        ).to(device).eval()

        # run precompute and writes files to config['dir_precomputed_data'])
        extract_activations(model, dataset,
                            config=config, outdir_suffix=outdir_suffix,
                            splits=args.use_datasplits,
                            layer_names=config['CXAI_on_layers'],
                            ckpt_file=ckpt_file, 
                            device=device,
                            debug=args.debug, verbose=args.verbose)  


if __name__ == '__main__':
    main()
