"""Synthetic test of experiments/neuroimaging/ukb_prep (no UK Biobank data): a fake UKB working directory with a main table, data
dictionary, codings and tiny T1 volumes; checks metadata loading, labels / confounds and the T1 -> h5 conversion.
Needs nibabel and h5py. Run with `pytest tests/` or `python tests/test_ukb_prep_synthetic.py`."""
import os
import sys
import tempfile

import h5py
import nibabel as nib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments", "neuroimaging", "ukb_prep"))
from ukbb2020_dataloader import UKBB2020  # noqa: E402


def make_fake_ukb(root, n=8, shape=(8, 12, 8)):
    rng = np.random.default_rng(0)
    for d in ("BIDS", "tables", "masks"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    paths = []
    for i in range(n):
        rel = f"sub-{100 + i}/ses-2/anat/T1_brain_to_MNI.nii.gz"
        os.makedirs(os.path.join(root, "BIDS", os.path.dirname(rel)), exist_ok=True)
        nib.save(nib.Nifti1Image(rng.random(shape).astype(np.float32) * 100, np.eye(4)), os.path.join(root, "BIDS", rel))
        paths.append(rel)
    pd.DataFrame({"subjectID": 100 + np.arange(n), "path_T1_MNI": paths, "holdout": [False] * (n - 2) + [True] * 2}).to_csv(
        os.path.join(root, "BIDS", "participants.csv"), index=False)
    # category codes are stored as floats (e.g. 1.0) in the UKB table
    pd.DataFrame({"eid": 100 + np.arange(n), "31-0.0": [0.0, 1.0] * (n // 2), "21003-2.0": 50 + np.arange(n) * 1.5,
                  "1558-2.0": [1.0, 2.0, 3.0, 4.0] * (n // 4)}).to_csv(os.path.join(root, "tables", "sourceData_40682.csv"), index=False)
    pd.DataFrame({"FieldID": [31, 21003, 1558], "Field": ["Sex", "Age when attended assessment centre", "Alcohol intake frequency."],
                  "ValueType": ["Categorical single", "Integer", "Categorical single"], "Coding": [9, 0, 100402]}).to_csv(
        os.path.join(root, "tables", "Data_Dictionary_Showcase.tsv"), sep="\t", index=False)
    pd.DataFrame({"Coding": [9, 9, 100402, 100402, 100402, 100402], "Value": [0, 1, 1, 2, 3, 4],
                  "Meaning": ["Female", "Male", "Daily", "Weekly", "Monthly", "Never"]}).to_csv(
        os.path.join(root, "tables", "Codings.tsv"), sep="\t", index=False)
    mask = np.ones(shape, dtype=np.float32); mask[0] = 0
    nib.save(nib.Nifti1Image(mask, np.eye(4)), os.path.join(root, "masks", "mask.nii.gz"))


def test_metadata_and_h5():
    with tempfile.TemporaryDirectory() as root:
        make_fake_ukb(root)
        os.environ["ICON_MNI_MASK"] = os.path.join(root, "masks", "mask.nii.gz")
        ds = UKBB2020(BIDS_DIR=os.path.join(root, "BIDS"), META_DATA=os.path.join(root, "tables", "sourceData_40682.csv"),
                      META_DATA_DICT=os.path.join(root, "tables", "Data_Dictionary_Showcase.tsv"),
                      META_DATA_DICT_CODING=os.path.join(root, "tables", "Codings.tsv"))
        # split handling: holdout = the last 2 participants
        df_hold = ds.get_metadata(predefined=[], cols=["31-0.0"], split="holdout", rename_cols=False, print_cols=False)
        df_train = ds.get_metadata(predefined=[], cols=["31-0.0"], split="train", rename_cols=False, print_cols=False)
        assert list(df_hold.index) == [106, 107] and len(df_train) == 6
        # renamed columns and decoded categories
        df = ds.get_metadata(predefined=[], cols=["31-0.0", "21003-2.0", "1558-2.0"], split="all", print_cols=False)
        assert set(df["Sex (s0.0)"].unique()) == {"Female", "Male"} and "Alcohol intake frequency." in df.columns
        # T1 -> h5
        df = ds.get_metadata(predefined=[], cols=["31-0.0", "21003-2.0"], split="train", rename_cols=False, print_cols=False)
        ds.add_var_to_h5(df, "21003-2.0", y_colname="age", typ="lbl")
        ds.add_var_to_h5(df, "31-0.0", y_colname="sex", typ="conf")
        ds.prepare_X(mri_col="path_T1_MNI")
        ds.save_h5("synthetic", mri_kwargs={"z_factor": 0.5})
        h5s = [f for f in os.listdir(os.path.join(root, "h5files")) if f.endswith(".h5")]
        assert len(h5s) == 1
        with h5py.File(os.path.join(root, "h5files", h5s[0])) as h5:
            assert h5["X"].shape == (6, 4, 6, 4)                       # zoom 0.5 of 8 x 12 x 8
            assert list(h5["i"][:]) == list(range(100, 106)) and h5["age"].shape == (6,)
            assert np.all(h5["X"][:, 0] == 0)                          # the brain mask removes the outer slice
            assert list(h5.attrs["labels"]) == ["age"] and list(h5.attrs["confs"]) == ["sex"]


if __name__ == "__main__":
    test_metadata_and_h5()
    print("passed test_metadata_and_h5")
