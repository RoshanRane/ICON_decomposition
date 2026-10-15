# UK Biobank preparation (Experiment 3)

These scripts turn the UK Biobank (UKB) data of the author's application into the inputs of the neuroimaging pipeline. They need UKB
access; **this repository contains no UKB data** (the scripts write participant-level files into your own UKB working directory only).

Working directory (environment variable `ICON_UKB_SRC`, default `dataset/UKBB_2020` relative to `experiments/neuroimaging/`):
```
BIDS/participants.csv        index `subjectID`; `holdout` (True = imaging site Newcastle, 10,089 participants; train = Cheadle + Reading);
                             `path_T1_MNI` (brain-extracted T1 registered to MNI space, relative to BIDS/) ...
BIDS/<T1 images>
tables/sourceData_40682.csv  UKB main table of the 40,682 participants with a T1 image (field-session columns such as `31-0.0`)
tables/Data_Dictionary_Showcase.tsv, tables/Codings.tsv     UKB showcase data dictionary and codings
masks/MNI152_T1_1mm_brain_mask.nii.gz   FSL's standard MNI152 brain mask (or set ICON_MNI_MASK)
h5files/                     written by the scripts
```

| Script | What it does |
|---|---|
| `ukbb2020_dataloader.py` | class `UKBB2020`: reads the main table by field ID (`column_queries.json` holds the predefined field groups), builds labels / confounds, and writes the T1 images (zoom, brain mask) with them into an h5 file |
| `build_concepts_table.py` | builds the raw concept table `tables/UKBB_confs_40k.csv` (columns `Dem-*`, `SES-*`, `PH-*`, `MH-*`, `Sub-*`, `Lbl-*`; `Brain-*` with `--idps-csv`) and the label tables `df_lbls_{train,holdout}.csv`. `experiments/neuroimaging/01_prepare_data.ipynb` cleans the concept table further |
| `create_h5_conftool.py` | writes the image h5 files used by the paper (`UKBB_conftool_{holdout,train}-...h5`: T1 at zoom factor 0.525, 96 x 114 x 96 voxels, labels from `df_lbls_*.csv`). The files used as `dataset/ukbb-n26k.h5` (train) and `dataset/test/ukbb-n26k.h5` (holdout) are renamed copies |
| `create_h5_alcohol.py` | h5 files of the first alcohol analyses (AUDIT-based labels `highalc`, `bingeaudit`, `alcfreq`; confounds sex and age); not used for the final experiments |

Run them on a compute node (reading the 3 GB main table takes minutes, writing the train h5 takes many hours and ~100 GB):
```bash
export ICON_UKB_SRC=/path/to/UKBB_2020
python build_concepts_table.py        # -> $ICON_UKB_SRC/tables/{UKBB_confs_40k.csv, df_lbls_train.csv, df_lbls_holdout.csv}
python create_h5_conftool.py          # -> $ICON_UKB_SRC/h5files/UKBB_conftool_{holdout,train}-*.h5
```
Needs `pandas`, `numpy`, `scipy`, `nibabel`, `h5py`, `tqdm` (in `environment/icon.environment.yml`).

Facts about the code
* The ICD-10 summary (`MH-HasICDdiagnosisFG`, `MH-ICDdiagnosisFG`) keeps hospital diagnoses dated after 2010-01-01 and reduces them to
  the F chapter plus G20, G30, G35 and G4x (main category). The first diagnosis of that list is stored per participant.
* `Sub-AlcoholBinge` (field 20416-0.0) is coded Never / not asked = 0, Less than monthly = 1, Monthly = 2, Weekly = 3, Daily = 4 in the
  concept table, whereas the label table uses Weekly = 2, Monthly = 3. The binge definition of the paper (case >= 3, control 0) uses the concept table.
* The `Lbl-*` columns of the concept table are the label table of all participants.
