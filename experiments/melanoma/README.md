# Experiment 2: shortcut learning in skin-lesion classification (ISIC 2019, VGG-16)

A VGG-16 classifies nine ISIC 2019 diagnostic classes. The `microscope` artifact (a natural dermoscopy artifact) is
inserted into a fraction *k* of the melanoma (MEL) images (k = 10 ... 90 %, 9 datasets) and one VGG-16 is trained on
each; a tenth model is trained on the clean data. A synthetic `timestamp` artifact is inserted into a fraction *k* of
the microscope images of the 40 % dataset (9 more datasets, used as test sets). ICON, linear probes and two CAV variants
(CAV-classic = logistic, CAV-signal) audit layers of the trained networks on test sets with controlled concept-outcome
(`microscope`-MEL) and concept-concept (`timestamp`-`microscope`) correlation: 3 audit modes x 9 test sets =
**27 audit jobs**.

| Paper item | File | Produced by |
|---|---|---|
| Fig. 3a (example images) | `results/isic_data-examples.png` | `01_prepare_data.ipynb` cells 27-28 (`random_seed=27`; needs the ISIC images) |
| Fig. 3b-d (importance vs. k) | `results/isic_results.pdf` | `05_show_results.ipynb` cells 5-10 (+ `isic_figstyle.py`) |
| Fig. 4 (per-layer decomposition) | `results/isic_results_qual-full.pdf` | `05_show_results.ipynb` cell 12 |
| Extended Data (un-normalised scores) | `results/isic_results_abs.pdf` | `05_show_results.ipynb` cell 14 |
| Extended Data (counts, correlations) | `results/isic_data-dist.pdf` | `01_prepare_data.ipynb` cells 30-31 (needs only `concepts_table.csv`) |
| Numbers quoted in the text | `results/isic_numbers_for_text.md` (written, not tracked) | `05_show_results.ipynb` cell 16 |

## Inputs and how to obtain them

* **ISIC 2019 training data** (public, CC BY-NC): download commands in cell 0 of `01_prepare_data.ipynb`
  (`dataset/Train/*.jpg`, `dataset/ISIC_2019_Training_GroundTruth.csv`).
* **Natural-artifact annotations** (`microscope`, `ruler`, `band_aid`, `red_color`, `white_dots`, `reflection`,
  `skin_marker`, `piano_like_ruler`): `data/artifact_samples/artifact_samples_isic.json` of the pinned fork, copied to
  `dataset/artifact_samples_isic.json` (cell 0). The 795 images annotated `microscope` are removed from the data
  (cell 15), leaving 24,536 of 25,331 images.
* **The pinned fork** `RoshanRane/medical-ai-safety` (data generation, VGG-16 training, CAV helpers), not vendored:
  ```bash
  git clone --branch icon-v1.0.0 https://github.com/RoshanRane/medical-ai-safety external/medical-ai-safety   # from the repository root
  ```
  `experiments/_env.sh` points `FHHI_REPO` at that directory (override it with the environment variable).
* **Pipeline outputs** (`dataset/` and `output/`, not part of this repository): 27 `metametadata.json`, 19 `concepts_table.csv`,
  `split_ids.json` (re-created with the snippet in `01_prepare_data.ipynb`, cell 18) and `artifact_samples_isic.json`.
  The 10 `training_logs.csv` are in `precomputed/` (git).

## Pipeline

All scripts run from this directory and are self-submitting: `bash script_XX.sh` submits the full array,
`bash script_XX.sh -d` a one-task debug job and tails its log. The `#SBATCH` partition names belong to the authors'
cluster; adapt them and pass account / mail options through `ICON_SBATCH_OPTS`. Wall times are those of the retained
job logs of the paper runs.

| # | Step | Script | Inputs -> outputs | Resources (`#SBATCH`) | Wall time |
|---|---|---|---|---|---|
| 1 | download, remove microscope images, concepts table, split, config | `01_prepare_data.ipynb` cells 0-24 | ISIC download + annotations + `split_ids.json` -> `dataset/concepts_table.csv`, `dataset/split_ids.json`, `configs/isic_vgg16_cxai.json` | interactive, CPU | |
| 2 | 9 microscope datasets (k = 10..90) | `script_01a-gen-data_micro.sh` | `dataset/` -> `dataset/microscope-{10..90}/` (~6.2 GB each) | array 1-9; 50 CPU, 100 GB, no GPU, 4 h | 0.3-1.8 h |
| 3 | 9 microscope+timestamp datasets | `script_01b-gen-data_micro+time.sh` | `dataset/microscope-40/` -> `dataset/timestamp-on-microscope-{10..90}/` | array 1-9; 50 CPU, 100 GB, no GPU, 4 h | ~5 min |
| 4 | split-consistency check | `01_prepare_data.ipynb` cell 25 | all `dataset/*/split_ids.json` | CPU | |
| 5 | train 10 VGG-16 | `script_02-train.sh` | `dataset/` -> `${FHHI_REPO}/model_checkpoints/vgg16_microscope-{00..90}/` (`*_best.pth`, `*_last.pth`, `training_logs.csv`) | array 0-9; 1 GPU, 32 CPU, 64 GB, 2 d | 3-4 h |
| 6 | copy the best checkpoints | snippet below | -> `output/isic_y-lbl-NV__vgg16/trial_0/checkpoints/vgg16-microscope-XX.pth` | login node | |
| 7 | activations (27 jobs) | `script_03-extract-activations.sh` | checkpoints + `dataset/` -> `.../deeprepvizlog/<model>_OOD-<test set>/{layerN/tensors.h5, data.csv, _fhhi/}` | 3 modes x array 1-9; 1 GPU, 8 CPU, 64 GB, 6 h | ~3 min |
| 8 | ICON + linear probe | `script_04a-run-deeprepviz.sh` | step 7 + `concepts_table.csv` -> `.../<ckpt>/metametadata.json` | 3 x array 1-9; 32 CPU, 32 GB, no GPU, 2 h | ~1 min |
| 9 | CAV-classic / CAV-signal | `script_04b-run-cavs.sh` | step 7 -> `.../<ckpt>/{layerN/gradients.h5, _fhhi/tcav_results.json}` | 3 x array 1-9; 1 GPU, 128 CPU, 32 GB, 8 h | 10-20 min |
| 10 | merge CAV results | `script_04c-integrate-cav.sh` (direct, light CPU) | `tcav_results.json` -> `metametadata.json` | CPU | seconds |
| 11 | figures, numbers | `05_show_results.ipynb` | 27 `metametadata.json`, 19 `concepts_table.csv`, training logs -> `results/*.pdf` | CPU | |

The three audit modes of steps 7-9 are set in each script (`RUN_MODES`):
(a) clean model `vgg16-microscope-00` on `dataset/microscope-{10..90}`; (b) `vgg16-microscope-40` on
`dataset/timestamp-on-microscope-{10..90}`; (c) each model `vgg16-microscope-{10..90}` on `dataset/microscope-10`.
Step 7 re-run for a (model, test set) pair deletes that pair's whole result folder, including steps 8-10; run 8-10 again
afterwards. Run step 10 after all tasks of steps 8 and 9 have finished (04a and 04c both read-modify-write
`metametadata.json`; never run them at the same time).

Copy of the best checkpoints (the fork's `icon_models_copy.sh` expects the fork and this repository to be siblings, so
use this instead):
```bash
CK=output/isic_y-lbl-NV__vgg16/trial_0/checkpoints; mkdir -p $CK
for d in "${FHHI_REPO}"/model_checkpoints/vgg16_*/; do
  cp "$(ls "${d}"*_best.pth | head -1)" "${CK}/$(basename "$d" | sed 's/_/-/g').pth"; done
```

## Regenerating the paper's figures from the pipeline outputs

CPU only, no GPU, no ISIC images. This needs the outputs of a full re-run (tier C), which are not part of this repository
(the figures of the paper are shipped in `results/`). `dataset/` and `output/` must contain
```
dataset/concepts_table.csv   dataset/microscope-{10,20,...,90}/concepts_table.csv   dataset/timestamp-on-microscope-{10,...,90}/concepts_table.csv
output/isic_y-lbl-NV__vgg16/trial_0/deeprepvizlog/<27 folders>/metametadata.json
```
then, in the `icon` environment from this directory (`source ../_env.sh` first):
```bash
cp -r precomputed/. output/        # training logs of the 10 models (Delta-acc strip of Fig. 3b)
```
and run all cells of `05_show_results.ipynb` (Fig. 3b-d, Fig. 4, Extended Data `isic_results_abs.pdf`, numbers
ledger) and cells 3, 8, 30, 31 of `01_prepare_data.ipynb` (`isic_data-dist.pdf`). The notebooks overwrite the files in
`results/`. The training logs are looked up in `${FHHI_REPO}/model_checkpoints/`, then `output/training_logs/`, then
`precomputed/training_logs/`, so the `cp` is optional. `isic_data-examples.png` needs the ISIC images (tier C, step 1).

## Full re-run (tier C)

Needs ~130 GB for `dataset/` (the original data plus 18 generated copies of ~6.2 GB), ~40 GB for `output/`, and GPUs
(A100 for training; the audit steps ran on RTX 2080 Ti / A100). From the repository root:
```bash
git clone --branch icon-v1.0.0 https://github.com/RoshanRane/medical-ai-safety external/medical-ai-safety
source experiments/_env.sh && cd experiments/melanoma
```
1. **Data.** Run `01_prepare_data.ipynb` cells 0-24 in the `icon` environment (kernel started from this
   directory with `FHHI_REPO` set; the `fhhi` environment has the same packages). Before the cell that loads the
   dataset (cell 20) create `dataset/split_ids.json` with the snippet in cell 18 (see "Known issues": the split cannot be
   re-derived after the removal). Cell 15 modifies the downloaded table in place. Then
   ```bash
   bash script_01a-gen-data_micro.sh && bash script_01b-gen-data_micro+time.sh   # 01b needs dataset/microscope-40 from 01a
   ```
   then cell 25 of the notebook (checks that all variants share the split) and, optionally, cells 26-31 (figures).
2. **Training and checkpoint copy.** `bash script_02-train.sh`, then the copy snippet above.
3. **Audit.** `bash script_03-extract-activations.sh`, then `bash script_04a-run-deeprepviz.sh` and
   `bash script_04b-run-cavs.sh` (may run in parallel), then `bash script_04c-integrate-cav.sh`.
4. **Figures.** `05_show_results.ipynb`.

Smoke test: `bash script_01a-gen-data_micro.sh -d` (one dataset); `bash script_02-train.sh -d` (the clean model; for a
short run temporarily set `num_epochs: 2` and `eval_every_n_epochs: 1` in
`${FHHI_REPO}/config_files/training/icon/vgg16_microscope-00.yaml`); `bash script_03-extract-activations.sh -d`
(3 batches, writes to `output/.../trial_0/deeprepvizlog-debugmode`). `04a -d` copies `deeprepvizlog/` (not the
debug folder) and `04b` reads `deeprepvizlog/`, so for a debug chain rename `deeprepvizlog-debugmode` to
`deeprepvizlog` after 03, then run `script_04a-run-deeprepviz.sh -d`, `script_04b-run-cavs.sh` (no debug mode) and
`script_04c-integrate-cav.sh`. The first training run downloads the ImageNet VGG-16 weights (torchvision cache).

Environment variables (set by `experiments/_env.sh`, overridable in `experiments/_env.local.sh`): `FHHI_REPO` (the
fork), `FHHI_ENV` (conda env of steps 2, 3, 5: Python 3.10.20, PyTorch 2.11.0+cu128), `ICON_ENV` (steps 7-11 and the
notebooks: Python 3.12), `ICON_SBATCH_OPTS`. Steps 7 and 9 run in `ICON_ENV` but import the fork's `datasets`,
`models` and `utils` packages through `FHHI_REPO`. Scripts and the config assume the working directory
`experiments/melanoma/`.

## Other files

`04a_runDeepRepVizBackend.py` is the command-line entry of step 8 (selects the log folders, parses the options);
`runDeepRepVizBackend.py` is the library module with `run_compute_metrics`, which it imports. `isic_figstyle.py` holds
the colours, line styles and fonts shared by all ISIC figures (imported by both notebooks).

## Configuration file

`configs/isic_vgg16_cxai.json` is written by cell 10 of `01_prepare_data.ipynb` and read by
`03_extract_activations.py`, `04b_extract_cavs.py`, `04c_integrate_cav_results.py` (default arguments) and by cell 16 of
`05_show_results.ipynb`. All paths in it are relative to this directory (`dataset`, `output/isic_y-lbl-NV__vgg16/...`),
so the tracked file works unchanged. It sets the audited layers (8 of the 17 named VGG-16 layers, e.g. `classifier.4`
= `layer17` = H_{L-1}, `classifier.6` = `layer18` = H_L), the CAV scope per artifact and the batch size of the
activation extraction (64; unrelated to the training batch size).

## Known issues and facts about the code

* **Training is unseeded.** The fork's `model_training/start_training.py` and `train_model.py` never seed torch, numpy
  or `random`, and the yaml configs carry no seed key: retrained models differ from the ones behind the paper, and so do all
  downstream scores. (Only the artifact insertion is seeded: `generate_attacked_dataset.py --seed` defaults to 42.)
  `04b_extract_cavs.py` calls `torch.random.manual_seed(0)`; the CAV types used (`signal`, `logistic`) draw no random numbers.
* **Batch size.** The fork's yamls say `batch_size: 64`; all reported models were trained with 128: `script_02-train.sh`
  replaces that one key (it is the only `64` in the yamls) before training.
* **Schedules.** SGD, lr 0.001, class-weighted cross-entropy, `MultiStepLR` (gamma 0.1), flip/blur/rotation/colour-jitter
  augmentation, ImageNet-pretrained VGG-16. The clean model is trained for 301 epochs (milestones 150, 250), the nine
  others for 201 (milestones 100, 150). Validation every 5 epochs; the audited checkpoint is the one with the highest
  validation accuracy (`*_best.pth`; epoch 195 for the clean model), not the last epoch. The log of the model with k = 20 has
  four repeated epoch rows.
* **Reported accuracy is plain accuracy** (`(y_true == y_hat).mean()`), also in the logs. The Delta-acc strip of Fig. 3b
  (`05_show_results.ipynb` cell 10) uses the validation split of each model's own data, the last logged epoch, and
  scales the plain-accuracy difference by (1/9)/p_MEL (p_MEL = 0.1633; `_C_BAL = 9`). `UNK` has 0 images, so only 8
  classes occur (the ceiling k/9 drawn in the strip would be k/8 with C = 8). The clean model has no `val_clean_*`
  columns, hence no Delta-acc bar for k = 0.
* **Splits.** `split_ids.json` is the `numpy.random.default_rng(0)` draw (10 % val, then 10 % test) over the original
  25,331 images, restricted afterwards to the 24,536 kept images (2,455 val / 2,459 test). Re-deriving a split after
  the 795 microscope images are removed gives a different split (only 233 shared validation images), so recreate it with the
  snippet in the notebook (cell 18), which reproduces the split of the paper. All 18 generated datasets copy it.
* **k is a probability.** Each eligible image receives the artifact independently, so realised fractions deviate
  (k = 10: 9.3 % of MEL validation and 11.9 % of MEL test images carry the microscope). `microscope-k` tables have 8
  concept columns, `timestamp-on-microscope-k` tables 9 (`timestamp` added).
* **CAV gradients come from the original images.** `04b_extract_cavs.py` loads the dataset through `data_paths` of the
  config (`dataset/`) and, unlike `03_extract_activations.py`, never switches to the OOD test set. The activations and
  the CAV targets (steps 7 and 9) use the OOD images, whereas the gradients behind the `mean-sensitivity` scores of
  CAV-classic / CAV-signal are computed on the artifact-free images with the same IDs. The script's own check reports the
  difference as a predicted-label mismatch between the two passes (11-66 of 2,459 test images in the retained logs,
  growing with k in modes (a) and (c)). ICON and the linear probe (step 8) are not affected.
* **Results folders are rebuilt.** `03_extract_activations.py` deletes the whole folder of a (model, test set) pair
  before writing; in `-d` mode it first removes `.../deeprepvizlog-debugmode`. `04b_extract_cavs.py` without `-cd` uses
  `cuda:1` (the launchers pass `-cd 0`), its CAV default is `signal logistic` (as run) and its activations are
  spatially average-pooled by step 7. The figures use the `mean-sensitivity_*` scores of the CAV methods.
* The numbers ledger (cell 16 of `05_show_results.ipynb`) covers: Delta-acc and p_MEL, last/best epoch and validation
  accuracy per model, realised MEL artifact fractions, the correlations of Fig. 3c-d (all splits vs. test split),
  `UNK` handling, VGG-16 layer indexing and the counts of `timestamp-on-microscope-40`.

## Licence and third-party material

Code: Apache-2.0 (see the top-level `LICENSE` and `NOTICE`). The ISIC 2019 images are distributed by the ISIC archive
under a CC BY-NC licence (sources: Tschandl et al., Sci. Data 2018, HAM10000; Codella et al., 2018, MSK;
Combalia et al., 2019, BCN20000; see the ISIC archive's data page for the per-source terms);
`results/isic_data-examples.png` shows a few of them for illustration and is therefore for non-commercial use with
attribution to ISIC and these sources. Generated datasets are not redistributed. `RoshanRane/medical-ai-safety` is a
fork of `frederikpahde/medical-ai-safety` (Fraunhofer HHI) and keeps its own licence terms; see `NOTICE`.
