# Experiment 3: UK Biobank (brain-age regression and binge-drinking classification)

Two 3D-CNN tasks on T1-weighted brain MRI of UK Biobank participants: **brain age** (SFCN, regression) and
**binge drinking** (SFCN and 3D ResNet-18, binary classification; one variant with natural age-matched controls
`r23`, one additionally matched on sex `r00`). ICON and a linear probe decompose each model's layer representations
into 30 concepts (demographics, socioeconomic status, physical and mental health, cognitive tests, MRI scanner
settings). For the brain-age model the findings are then validated with matched-resampling OOD test sets (change in
MAE versus a matched random control) and a conditional independence test (CIT).

| Paper item | File in `results/` | Produced by (0-based cell index) |
|---|---|---|
| Fig. 5 | `neuro_results.png` | `05_show_results.ipynb` cell 15 |
| Extended Data, training dynamics + architecture comparison | `neuro_results-diagnostics.png` | `05_show_results.ipynb` cell 19 |
| Table 1 | `neuro_results-ood.csv`, `neuro_results-ood.tex` | `06_validate_CXAI.ipynb` cell 18 (cells 5, 10, 12, 14, 15, 17 feed it) |
| Extended Data, OOD vs. control correlations | `neuro_ood-vs-rc-corr.png` | `06_validate_CXAI.ipynb` cell 22 |
| Extended Data, concept table / correlations | `neuro_data-concepts.tex`, `neuro_data-concept-correlations.png` | `01_prepare_data.ipynb` cells 10 and 12 |

## UK Biobank data: access and what this repository contains

The data come from the UK Biobank (application 33073 of the authors). **This repository contains no participant-level
data**: no images, no concept annotations, no per-participant labels, predictions, activations or participant IDs, and
no model checkpoints trained on them. Anyone who wants to re-run the pipeline needs their own UK Biobank access
(<https://www.ukbiobank.ac.uk/enable-your-research>) and has to build the inputs below. What is released are
aggregate results only (`results/`, `precomputed/`).

## Inputs and how to obtain them

All inputs live outside the repository, under `dataset/` (cwd-relative, git-ignored) unless stated otherwise.

1. **UK Biobank working directory** (`ICON_UKB_SRC`, default `dataset/UKBB_2020`; layout and scripts in
   [ukb_prep/README.md](ukb_prep/README.md)). From the UK Biobank main table (40,682 participants with a T1 image) `ukb_prep/build_concepts_table.py`
   builds the raw concept table `UKBB_confs_40k.csv` and the label tables, and `ukb_prep/create_h5_conftool.py` writes the image h5 files
   (brain-extracted T1 registered to MNI space, brain-masked, zoom factor 0.525 to 96 x 114 x 96 voxels). The `holdout` split of the participants
   is the imaging site Newcastle (10,089 participants); train = Cheadle + Reading. Required files:
   * `dataset/ukbb-n26k.h5` and `dataset/test/ukbb-n26k.h5` (renamed copies of `ukbb-conftool-train.h5` / `ukbb-conftool-holdout.h5`;
     21,354 + 5,307 participants), keys `X` (images), `i` (participant ID), `age`, `sex`, ...
   * `dataset/concepts_n40k_confounds.csv`: cleaned concept table (index column `subjectID`, columns `Dem-*`, `SES-*`, `PH-*`,
     `MH-*`, `Cog-*`, `Sca-*`), built once from `UKBB_confs_40k.csv` (cleaning steps: `01_prepare_data.ipynb`, section 1a).
   * `$ICON_UKB_SRC/tables/UKBB_confs_40k.csv` (raw concept table, needed for the binge label) and, for `gen_holdout.py`,
     `$ICON_UKB_SRC/h5files/ukbb-conftool-{train,holdout}.h5`.
2. **Pretrained 3D ResNet-18 weights** (binge-drinking ResNet-18 configs only; SFCN is trained from scratch):
   `r3d18_KM_200ep.pth` from Hara et al., *3D-ResNets-PyTorch* (<https://github.com/kenshohara/3D-ResNets-PyTorch>, see its
   "pretrained models" links). Place it at `icon_utils/pretrained_models/r3d18_KM_200ep.pth` (repository root; not shipped).
3. **Conda environments**: `icon` (Python, GPU training and analysis) and `icon-r` (R 4.3.3 with `comets`, `ranger`,
   `jsonlite`, for the CIT); specifications are in the repository's `environment/` directory.

**UK Biobank data fields.** The fields read from the main table are listed in `ukb_prep/column_queries.json` (predefined groups
`demographics`, `socioeconomic`, `physical_health`, `mental_health`, `alcohol`, `other-substance`, `icd`) and in
`ukb_prep/build_concepts_table.py` (label fields) and `01_prepare_data.ipynb` cell 19: 6350-2.0 (trail making, duration of path 2),
20023-2.0 (reaction time), 53-2.0 (date of acquisition), 25756/25757/25758-2.0 (scanner X/Y/Z position), 25759-2.0 (scanner table
position). The binge outcome (`Sub-AlcoholBinge`) is the AUDIT item of field 20416-0.0 (frequency of consuming six or more units of
alcohol), coded Never or not asked = 0, Less than monthly = 1, Monthly = 2, Weekly = 3, Daily or almost daily = 4; a participant is
a binge case at >= 3 (weekly or daily) and a control at 0. (The label table `df_lbls_*.csv` of the same script uses a different order,
Weekly = 2 and Monthly = 3; only the concept-table coding enters the paper's binge definition.)

## Pipeline

All steps run from `experiments/neuroimaging/`. Every `script_*.sh` is a self-submitting launcher (`bash script.sh`, or
`bash script.sh -d`, where supported, to submit a debug job and tail its log), sources `../_env.sh` and writes logs to `_slurm/`.
Resources are the `#SBATCH` values; times are from the logs of the reported runs.

| # | Script (`bash ...`) | Purpose | Main inputs | Main outputs | Resources / typical time |
|---|---|---|---|---|---|
| 1 | `script_01-prepare-data.sh` (`01_prepare_data.py`, `gen_holdout.py`) | training/test subsets, binge labels, fixed 5k test set | step "Inputs" | `dataset/{,test/}ukbb-n10k_age.h5`, `dataset/{,test/}ukbb-n<N>k-alc-sex-r<rr>.h5`, `dataset/test/ukbb-n5k_age-non-healthy.h5` | CPU 32 / 128 GB / 8 h; ~1 h |
| 2a | `script_02a-hptune.sh` (optional) | Optuna search of lr, weight decay, scheduler settings (first fold); `02a_integrate.py` applies only lr and weight decay | one config | `configs/_optuna_hptune/<config>/best_params.json`; apply with `python 02a_integrate.py <config>` | 1 GPU, 32 CPU / 256 GB / 2 d |
| 2b | `script_02b-train.sh` | train one config, one array task per CV trial (default `--array=0-4`), hold-out test | `configs/*.py`, step 1 | `output/<config>/trial_k/{checkpoints,holdout_results.json,val_ids.json}` | 1 A100, 16 CPU / 256 GB / 2 d; 13-155 min per trial |
| 3 | `script_03-extract-activations.sh` | per-layer activations of the hold-out set (best checkpoint) | step 2 | `output/<config>/trial_k/deeprepvizlog/` | 1 GPU, 8 CPU / 128 GB / 8 h; ~20 min per config |
| 4 | `script_04-run-backend.sh` | ICON and linear-probe scores per layer | steps 1, 3 | `deeprepvizlog/<ckpt>/metametadata.json`, `best_checkpoint.json` | CPU 32 / 128 GB / 4 h; ~40 min |
| 4b | `script_04d-extract-ICON-all-epochs.sh` | ICON for every epoch checkpoint of one trial (Extended Data epochs) | step 2 (age config) | one `metametadata.json` per epoch | 1 GPU, 8 CPU / 256 GB / 2 h per checkpoint |
| 5 | `05_show_results.ipynb` | Fig. 5 and Extended Data diagnostics | `metametadata.json`, `holdout_results.json` | `results/neuro_results*.png` | minutes, CPU |
| 6a | `06_validate_CXAI.ipynb` cells 1-8 | choose the 8 concepts; build OOD sets and matched random controls (seeds 42/43) | steps 1, 4 | `dataset/test_OOD/*.h5`, `_control_confound_names.txt` | CPU, long (reads the 26k h5) |
| 6b | `script_07a-eval-ood-baseline.sh` | baseline on the standard test set | step 4 | `holdout_results_pinned.json` | array 0-4, 1 GPU / 1 h |
| 6c | `script_06-eval-ood.sh` | MAE/R2 on every OOD set and its control, per trial | step 6a | `holdout_results_ood_*.json`, `holdout_results_randcontrol_*.json` | array (confounds x 5 x 2), 1 GPU / 1 h; ~1-2 min per task |
| 6d | `script_07b-infer-reference-predictions.sh` (`sfcn_infer_cxai.py`) | per-participant predictions on the 5k test set | step 4 | `trial_k/predictions_ukbb-n5k_age-non-healthy_cxai.csv` | array 0-4, 1 GPU / 1 h |
| 6e | `script_08-eval-ood-persubject.sh` then `python 08_bootstrap_delta_mae.py` | per-participant OOD/control predictions; stratified bootstrap of the MAE difference (5,000 resamples, age bins of 2 y) | steps 6a, 4 | `ood_bootstrap/bootstrap_results.csv` | array 0-4, 1 GPU / 1 h; ~3 min per task |
| 6f | `script_07-run-CIT.sh` (`07_export_cit_input.py`, `07_run_CIT.R`) | conditional independence test, 8 concepts x 5 trials | steps 4, 6d | `cit/cit_results.csv` | 16 CPU / 32 GB / 2 h; ~2-4 min |
| 6g | `06_validate_CXAI.ipynb` cells 10-18, 22 | Table 1 and OOD-vs-control correlations | steps 6a-6f | `results/neuro_results-ood.*`, `results/neuro_ood-vs-rc-corr.png` | minutes |

Step 1 writes the binge files as `ukbb-n<N>k-alc-sex-r<rr>.h5` (N = subsample size in thousands), whereas the configs and
notebooks use the historical names `ukbb-n8k_alc-sex-r<rr>.h5` (the paper's files hold 6,255 and 6,309 participants):
rename the binge files in `dataset/` and `dataset/test/` after step 1. The binge label is `alc` (positive: frequency code >= 3, control: code 0,
matched by 5-year age bin; `r23` keeps the natural sex imbalance, `r00` is additionally matched on sex).

## Reproducing the figures and Table 1 only (no UK Biobank access)

The aggregate results needed by notebooks 05 and 06 are in `precomputed/` (0.64 MB, mirrors the layout of `output/`):

```bash
cd experiments/neuroimaging
mkdir -p output && cp -r precomputed/. output/
```

then open the notebooks from this directory. `05_show_results.ipynb`: run all cells (Fig. 5 is cell 15, the diagnostics
figure cell 19, the quoted numbers cell 21). `06_validate_CXAI.ipynb`: run cells 1, 2, 5, 10, 12-15, 17 and 18 (Table 1);
cells 6, 8, 20 and 22 need participant-level data, cell 13 finds the cached `cit_results.csv`. The cells overwrite the
corresponding files in `results/`.

`precomputed/` contains: `metametadata.json` of the selected checkpoint of every model and trial (25 files; for each trial
the checkpoint with the lowest `loss_holdout`) plus the three epoch checkpoints 0, 13 and 97 of age trial 1 (28 in total);
the 25 `best_checkpoint.json`; the 95 `holdout_results*.json` (aggregate metrics: loss, R2/MAE or accuracy/recall/specificity);
`holdout_balanced_accuracy.json` for the two binge-drinking checkpoints shown in Figs. 5 and the diagnostics figure
(hold-out balanced accuracy, cached by `05_show_results.ipynb` cell 15 from the per-subject logits);
`ukbb-n10k_age__SFCN__age/cit/{cit_results.csv,column_types.json}`; and
`.../ood_bootstrap/bootstrap_results.csv`. Every file holds
only aggregate numbers: concept-level relevance scores and per-set metrics, no participant-level rows, IDs or predictions.
Steps 6d-6f cannot run from `precomputed/` (they need per-participant predictions); their aggregate outputs are included.

## Full re-run

```bash
cd experiments/neuroimaging
bash script_01-prepare-data.sh                                      # after building the inputs, see above
for c in configs/ukbb-n10k_age__SFCN__age.py configs/ukbb-n8k_alc-sex-r23__SFCN__alc.py \
         configs/ukbb-n8k_alc-sex-r23__ResNet18__alc.py configs/ukbb-n8k_alc-sex-r00__SFCN__alc.py \
         configs/ukbb-n8k_alc-sex-r00__ResNet18__alc.py; do CONFIG_FILE=$c bash script_02b-train.sh; done
bash script_03-extract-activations.sh && bash script_04-run-backend.sh
# optional, for the epoch panel of the diagnostics figure: TRIAL_FILTER=trial_1 bash script_04d-extract-ICON-all-epochs.sh
# validation: 06_validate_CXAI.ipynb cells 1-8, then
bash script_07a-eval-ood-baseline.sh; bash script_06-eval-ood.sh; bash script_07b-infer-reference-predictions.sh
bash script_08-eval-ood-persubject.sh; python 08_bootstrap_delta_mae.py; bash script_07-run-CIT.sh
# then run notebooks 05 and 06 (cells listed above)
```

Run each launcher after the previous array has finished. Never start two `04_runDeepRepVizBackend.py` jobs at the same time
(concurrent updates of `metametadata.json` can silently overwrite each other).

Environment variables (`../_env.sh`, or `experiments/_env.local.sh`): `ICON_ENV`, `ICON_R_ENV` (conda environments),
`ICON_SBATCH_OPTS` (extra `sbatch` options, e.g. account or mail options). Used by the scripts: `ICON_UKB_SRC` (UK Biobank working directory,
see above), `ICON_MNI_MASK` (optional: MNI152 brain mask for `ukb_prep`), `CONFIG_FILE` (`02a`, `02b`; required), `HOLDOUT_ONLY=1` (`02b`: evaluate existing checkpoints only),
`CONFIG_FILTER`, `TRIAL_FILTER`, `CONCEPTS_TABLE` (`04d`), `OVERWRITE=1` (`07b`).
Debug mode (`-d`) trains 5 epochs on 100 participants into `output/<config>__debugmode/`; every run of
`02b_runDLpipeline.py` first deletes all `output/*debugmode*` folders.

## Known issues and facts about the code

* **Seeds.** The configs carry seeds (`RAND_STATE` 2000-2040: CV split seed; model initialisation uses `RAND_STATE + trial`),
  but the reported snapshots were trained with `RAND_STATE = None`. The five "folds" of those snapshots are therefore five
  independent random splits (validation fraction 1/`N_CV_TRIALS`) that overlap, not a partition; with the shipped seeds a re-run
  uses a true 5-fold split. Training is not bit-reproducible, so a re-run reproduces the protocol, not the exact numbers.
  The training logs of the two `r00` configs show `N_CV_TRIALS=6` (the launcher default at that time); trials 0-4 are analysed.
* **Checkpoint selection.** Training monitors `loss_val` (binge configs keep only the best checkpoint, the age config keeps every
  epoch, `save_top_k=-1`). All
  later steps (03/04 metrics, `02b --holdout_only`, `sfcn_infer_cxai.py`, `07`/`08` scripts, notebook 06) use the checkpoint
  with the lowest `loss_holdout`, i.e. selected on the hold-out set that is also used for evaluation. If ICON scores exist for
  several checkpoints of a trial (age trials 1 and 2 were extracted for all epochs with step 4b), the minimum is taken over
  all of them. `best_checkpoint.json` is only a cached copy and is not used for the selection.
* **Hold-out metrics.** `BinaryAccuracy_*` is plain accuracy (not balanced). `R2Score` is computed per mini-batch, clamped at 0
  and averaged by Lightning, so the R2 of `holdout_results_pinned.json` (0.750 on average) differs from a global R2 over the
  whole set. MAE 2.89 comes from the pinned baseline (lowest `loss_holdout`); `holdout_results.json` (checkpoint with the lowest
  validation loss) gives a slightly different value.
* **Label scaler.** For the brain-age model (`rescale_y=True`) `03_runDeepRepViz.py` re-fits the label `StandardScaler` on
  the labels loaded in that run (the hold-out set for `-ud holdout`), not on the training folds as in `02b_runDLpipeline.py`.
  It is used for the metrics computed in step 3 (including `loss_holdout`), whereas `02b --holdout_only` uses the scaler stored
  in the checkpoint.
* **Missing concept values** are imputed in `runDeepRepVizBackend.py` (median for continuous, most frequent value for categorical).
* **Binge-model concepts.** The h5 label `alc` (binary, as above) is the training target, but in the ICON/probe concept set
  the outcome entry of the binge models is `lbl-FrequencyOfAlcoholUse`: `load_concepts_df` takes the one concept column whose
  name contains `alc` (the 0-5 alcohol-use frequency, `MH-FrequencyOfAlcoholUse`); the notebooks relabel it "Binge drinking".
* **CIT.** Table 1 uses `comets::gcm` with random-forest nuisance regressions (500 trees) fitted in-sample (no cross-fitting);
  employment status is dummy coded (df = 2). Both significance rules are worst-case per-trial p-values with Bonferroni
  correction (0.05/6 for the MAE difference, 0.05/8 for the CIT).
* **OOD gates** (|mean age difference| <= 0.05 y, |variance difference| <= 1 %, |r(age, concept)| <= 0.03) are printed by
  notebook 06 cell 8 but not enforced; only a minimum size of 200 decides feasibility (6 of 8 concepts are feasible). Sets and
  controls are not always equally sized (sex: 5,000 vs. 4,987).
* **Step 1.** `01_prepare_data.py` draws with the global numpy RNG (seed 42), so its output depends on the order of the
  `--age/--alc` runs; the h5 files used for the paper (November 2025) predate the current script and are not guaranteed to be
  reproduced subject by subject. The binge frequency is read from the raw table (it is not a column of
  `concepts_n40k_confounds.csv`). The optional brain-volume concept table (`--concepts`) is skipped when its input is absent.
* **Output folders.** `02b_runDLpipeline.py` deletes the previous `trial_<k>` folder of the trial it (re)runs; all trials of a
  config share `output/<config>/`.
* **Labels.** The shipped `neuro_results.png` and `neuro_results-diagnostics.png` label the accuracy/MAE printed in their
  panel titles "Validation"; these are hold-out values (`*_holdout` metrics). The notebooks print the same "Validation" label, so regenerated figures match the shipped ones.

## Third-party code and licences

SFCN (`icon_utils/DLpipe_models.py`) follows Peng et al., *Accurate brain age prediction with lightweight deep neural
networks* (<https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain>, MIT). The 3D ResNet-18 and its weights follow Hara et
al. (3D-ResNets-PyTorch, MIT). `DeepRepViz` is the lab's `Deep-confound-control` backend. See `../../NOTICE` for the
complete list. UK Biobank data are not covered by this repository's licence and must not be redistributed.
