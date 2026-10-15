# print date and time
from datetime import datetime
start_time = datetime.now()
print("Notebook started on {}".format(str(start_time).split(".")[0]), flush=True)

# standard python packages
import os, sys, shutil
from os.path import abspath, dirname, basename, join, exists, isdir, isfile
__file__ = os.path.curdir
import json
from tqdm.notebook import tqdm
from glob import glob
import numpy as np
import pandas as pd
import warnings
import joblib
from tqdm import tqdm
import json
import re
from copy import copy, deepcopy
import math
from matplotlib import pyplot as plt
import seaborn as sns
sns.set(color_codes=False)
import h5py
import statsmodels.api as sm

# Directory with the upstream-preprocessed UK Biobank inputs (not part of this repository, see README), expected to
# contain tables/UKBB_confs_40k.csv. Override with the environment variable ICON_UKB_SRC.
DATA_DIR = os.environ.get("ICON_UKB_SRC", "dataset/UKBB_2020")
TRAIN_DATA_H5 = h5py.File("dataset/ukbb-n26k.h5", 'r')
print(f"Training data from dataset/ukbb-n26k.h5 :   n={len(TRAIN_DATA_H5['i'])},    X.shape={TRAIN_DATA_H5['X'].shape},    y = {[k for k in TRAIN_DATA_H5.keys() if k not in ['X', 'i']]}", flush=True)
TEST_DATA_H5 = h5py.File("dataset/test/ukbb-n26k.h5", 'r')
print(f"Test data from dataset/test/ukbb-n26k.h5:   n={len(TEST_DATA_H5['i'])},     X.shape={TEST_DATA_H5['X'].shape},     y = {[k for k in TEST_DATA_H5.keys() if k not in ['X', 'i']]}", flush=True)


# === Helper function to filter H5 and create subsets ===
def create_filtered_h5(h5_in, output_path, sel_sub_ids, new_labels=None):
    """Create a new .h5 file from the base file with only selected subject IDs."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not output_path.endswith('.h5'): output_path += '.h5'
    print(f"Creating filtered h5 file at {output_path} with {len(sel_sub_ids)} samples ... ", flush=True)

    # with h5py.File(base_h5_path, 'r') as h5_in:
    with h5py.File(output_path, 'w') as h5_out:
        # Identify indices of selected subjects in the input file
        all_subjects = h5_in['i'][:].flatten()
        mask = np.isin(all_subjects, sel_sub_ids)
        selected_idx = np.where(mask)[0]
        selected_ids_order = all_subjects[selected_idx]
        
        
        # Copy datasets with filtering
        for key in h5_in.keys():
            # if the label is explicitly provided then only copy X, i and the provided label
            if (new_labels is None) or (new_labels is not None and key in ['i', 'X']):
                data = h5_in[key][:]
                if (len(data.shape) > 0) and (data.shape[0] == len(all_subjects)):
                    h5_out.create_dataset(key, data=data[selected_idx], compression='gzip')
                else:
                    # copy as-is (e.g. metadata)
                    h5_in.copy(key, h5_out)
                
        if new_labels is not None:
            for data_series in new_labels:
                # sort the data by the same sel_sub_ids order as everything else
                data_series = data_series.loc[selected_ids_order]
                assert data_series.index.tolist() == selected_ids_order.tolist(), "Index mismatch after sorting additional dataset."
                h5_out.create_dataset(data_series.name, data=data_series.values, compression='gzip')
                    
    print(f"✅ Created {output_path} with {len(sel_sub_ids)} subjects.", flush=True)
    return output_path


# %% [markdown]
# ### Load Dataset and Concepts
df_concepts = pd.read_csv("dataset/concepts_n40k_confounds.csv").set_index('subjectID')

# %%
# select subjects from df_concepts_cleaned that are also in TRAIN_DATA_H5 and TEST_DATA_H5
train_ids = set(TRAIN_DATA_H5['i'][:].astype(int))
test_ids = set(TEST_DATA_H5['i'][:].astype(int))
all_ids = train_ids.union(test_ids)
df_filtered = df_concepts[df_concepts.index.isin(all_ids)]
print(f"Filtered df_concepts: n={len(df_filtered)} subjects", flush=True)


######################################################################################################
# BRAIN AGE DATA GENERATION
#######################################################################################################
def RUN_BRAIN_AGE(splits=['train', 'test']):
    import h5py
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    import os


    # 1) Define healthy subset
    df_no_icd = df_concepts_cleaned[
        ~(df_concepts_cleaned['MH-HasPsychiatricDisorder'] | df_concepts_cleaned['PH-HasNeurologicalDisease'])
    ].index.tolist()



    # === Process train and test separately ===
    for split in splits:

        h5_file = TRAIN_DATA_H5 if split=='train' else TEST_DATA_H5

        print(f"\n===== Processing {split.upper()} set =====", flush=True)

        # Filter healthy subjects in this h5 file
        subject_ids = h5_file['i'][:].flatten().tolist()
        healthy_ids = [sid for sid in subject_ids if sid in df_no_icd]
        print(f"{split}: n={len(healthy_ids)} healthy subjects", flush=True)

        # Extract demographics
        c_sex = df_concepts_cleaned.loc[healthy_ids, ['Dem-Age', 'Dem-Sex']].dropna()
        male_ids = c_sex[c_sex['Dem-Sex'] == 'Male'].index.tolist()
        female_ids = c_sex[c_sex['Dem-Sex'] == 'Female'].index.tolist()

        # 2) Subset creation
        male_10k = np.random.choice(male_ids, size=min(10000, len(male_ids)), replace=False)
        female_10k = np.random.choice(female_ids, size=min(10000, len(female_ids)), replace=False)

        # 3) Age-matched 5k male + 5k female
        male_df = c_sex.loc[male_ids].copy()
        female_df = c_sex.loc[female_ids].copy()

        age_bins = np.arange(int(c_sex['Dem-Age'].min()), int(c_sex['Dem-Age'].max()) + 5, 5)
        male_df['age_bin'] = pd.cut(male_df['Dem-Age'], bins=age_bins)
        female_df['age_bin'] = pd.cut(female_df['Dem-Age'], bins=age_bins)

        matched_males, matched_females = [], []
        for b in male_df['age_bin'].dropna().unique():
            males_bin = male_df[male_df['age_bin'] == b].index.tolist()
            females_bin = female_df[female_df['age_bin'] == b].index.tolist()
            n = min(len(males_bin), len(females_bin))
            if n > 0:
                matched_males.extend(np.random.choice(males_bin, n, replace=False))
                matched_females.extend(np.random.choice(females_bin, n, replace=False))

        matched_males = np.random.choice(matched_males, size=min(5000, len(matched_males)), replace=False)
        matched_females = np.random.choice(matched_females, size=min(5000, len(matched_females)), replace=False)
        age_matched_ids = np.concatenate([matched_males, matched_females])

        # Create output directory for this split
        outdir = f"dataset/" if split=='train' else f"dataset/test/"
        os.makedirs(outdir, exist_ok=True)

        # Save each as new h5 file
        if CREATE_H5:
            create_filtered_h5(h5_file, outdir + "ukbb-n10k_age.h5",        age_matched_ids, new_labels=None)
            create_filtered_h5(h5_file, outdir + "ukbb-n10k_age-male.h5",   male_10k, new_labels=None)
            create_filtered_h5(h5_file, outdir + "ukbb-n10k_age-female.h5", female_10k, new_labels=None)


        #  4) Plotting
        if PLOT:
            fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True, sharex=True)

            # (1) Original male/female age distribution (unbalanced)
            sns.histplot(data=c_sex, x='Dem-Age', hue='Dem-Sex', bins=30, kde=True, ax=axes[0])
            axes[0].set_title(f'{split.upper()}: All Healthy (Unbalanced)')

            # (2) Male 10k
            sns.histplot(data=c_sex.loc[male_10k], x='Dem-Age', bins=30, kde=True, color='blue', ax=axes[1])
            axes[1].set_title('10k Males')

            # (3) Female 10k
            sns.histplot(data=c_sex.loc[female_10k], x='Dem-Age', bins=30, kde=True, color='red', ax=axes[2])
            axes[2].set_title('10k Females')

            # (4) Age-matched 10k (5k+5k)
            sns.histplot(data=c_sex.loc[age_matched_ids], x='Dem-Age', hue='Dem-Sex', bins=30, kde=True, ax=axes[3])
            axes[3].set_title('Age-Matched (5k M + 5k F)')

            for ax in axes:
                ax.set_xlabel('Age')
                ax.set_ylabel('Count')

            plt.tight_layout()
            plt.show()

######################################################################################################
# TRAIL MAKING TEST DATA GENERATION
#######################################################################################################
def RUN_TRAIL_MAKING(splits=['train', 'test']):
    Y_NAME = 'trailmakingtest'

    # only select subjects that are also in the filtered df_filtered
    # first drop subjects who did not participate in the Trail Making Test or have 0 as value
    trailmaking_col = df_concepts_cleaned[['Cog-TrailMakingTest']].dropna() 
    trailmaking_col = trailmaking_col[trailmaking_col['Cog-TrailMakingTest'] > 0]
    # remove outliers
    q_hi  = trailmaking_col['Cog-TrailMakingTest'].quantile(0.995)
    trailmaking_col = trailmaking_col[(trailmaking_col['Cog-TrailMakingTest'] < q_hi)]

    y_out =pd.DataFrame(index=trailmaking_col.index)
    y_out['split'] = 'train'
    y_out.loc[trailmaking_col.index.isin(test_ids), 'split'] = 'test'
    ### (1) Original Trail Making Test variable
    y_out['trailmakingtest'] = trailmaking_col.values
    # get age and BMI
    c_age = df_concepts_cleaned.loc[y_out.index, 'Dem-Age'].values
    c_bmi = df_concepts_cleaned.loc[y_out.index, 'PH-BMI'].values
    y_out['age'] = c_age
    y_out['bmi'] = c_bmi
    # impute missing values with mean
    y_out['bmi'] = y_out['bmi'].fillna(y_out['bmi'].mean())
    # print correlation with age and BMI
    print(f"Corr(trailmaking, age) = {y_out[['trailmakingtest', 'age']].corr()['trailmakingtest']['age']:.2f}", flush=True)
    print(f"Corr(trailmaking, bmi) = {y_out[['trailmakingtest', 'bmi']].corr()['trailmakingtest']['bmi']:.2f}", flush=True)
    if PLOT:
        fig, axes = plt.subplots(1,3, figsize=(12,4), sharex=True, sharey=True)
        axes = axes.flatten()
        # PLOT the distribution of the Trail Making Test scores before any correction
        axes[0].set_title(f'Trail Making Test Scores')
        sns.histplot(y_out, x='trailmakingtest', hue='split', ax=axes[0], 
                    bins=50, kde=True, stat='density', alpha=0.6)


    ### (2) Correct Trail Making Test for age by regressing out chronological age
    # Regress trailmakingtest on age using the train data
    y_out_train = y_out[y_out['split'] == 'train'].copy()
    model = sm.OLS(y_out_train['trailmakingtest'], sm.add_constant(y_out_train['age'])).fit()
    # Get residuals on both train and test data
    y_out['trailmakingtest_age'] = y_out['trailmakingtest'] - model.predict(sm.add_constant(y_out['age'])) +  y_out_train['trailmakingtest'].mean() # Add back mean to preserve scale

    print(f"Corr(trailmakingtest_age, age) = {y_out[['trailmakingtest_age', 'age']].corr()['trailmakingtest_age']['age']:.2f}", flush=True)
    print(f"Corr(trailmakingtest_age, bmi) = {y_out[['trailmakingtest_age', 'bmi']].corr()['trailmakingtest_age']['bmi']:.2f}", flush=True)
    if PLOT: 
        axes[1].set_title(f'Age adjusted Trail Making Test Scores')
        sns.histplot(y_out, x='trailmakingtest_age', hue='split', ax=axes[1], 
                    bins=50, kde=True, stat='density', alpha=0.6)

    ### (3) Correct Trail Making Test by age and BMI
    y_out_train = y_out[y_out['split'] == 'train'].copy()
    model = sm.OLS(y_out_train['trailmakingtest_age'], sm.add_constant(y_out_train['bmi'])).fit()
    # Get residuals on both train and test data
    y_out['trailmakingtest_age_bmi'] = y_out['trailmakingtest_age'] - model.predict(sm.add_constant(y_out['bmi'])) +  y_out_train['trailmakingtest_age'].mean() # Add back mean to preserve scale
    print(f"Corr(trailmakingtest_age_bmi, age) = {y_out[['trailmakingtest_age_bmi', 'age']].corr()['trailmakingtest_age_bmi']['age']:.2f}", flush=True)
    print(f"Corr(trailmakingtest_age_bmi, bmi) = {y_out[['trailmakingtest_age_bmi', 'bmi']].corr()['trailmakingtest_age_bmi']['bmi']:.2f}", flush=True)

    if PLOT:
        axes[2].set_title(f'Age and BMI adjusted Trail Making Test Scores')
        sns.histplot(y_out, x='trailmakingtest_age_bmi', hue='split', ax=axes[2], 
                    bins=50, kde=True, stat='density', alpha=0.6)
        plt.xlabel('Trail Making Test Score (seconds)')
        plt.ylabel('Density')
        plt.show()

    y_out = y_out.drop(columns=['age','bmi'])
    if PLOT: display(y_out)

    # %%
    if CREATE_H5:
        # For each split, match the y labels to subjects present in the source H5. 'train' is
        # always processed first (regardless of groupby's alphabetical group order, under which
        # 'test' would otherwise sort before 'train') so that n_samples -- computed from train's
        # matched count -- is already known by the time the test split's filename is built, and
        # both splits' files share the same ukbb-n{N}k_ tag.
        n_samples = None
        for split in sorted(y_out['split'].unique(), key=lambda s: s != 'train'):
            y_df = y_out[y_out['split'] == split]
            if split in splits:
                src_h5 = TRAIN_DATA_H5 if split=='train' else TEST_DATA_H5
                # available subject ids in the source H5
                available_ids = set(src_h5['i'][:].astype(int))
                idxs = y_df.index.astype(int).tolist()
                # keep only ids that exist in the source file and warn about missing ones
                matched_ids = [int(sid) for sid in idxs if int(sid) in available_ids]
                missed = [int(sid) for sid in idxs if int(sid) not in available_ids]
                if missed:
                    print(f"Warning: {len(missed)} {split} subject IDs not found in source H5 and will be skipped.", flush=True)
                if len(matched_ids) == 0:
                    print(f"No matched {split} subjects to save. Skipping.", flush=True)
                    continue
                
                n_samples = len(matched_ids) // 1000 if split=='train' else n_samples
                outdir = "dataset/" if split=='train' else "dataset/test/"
                filename = f"ukbb-n{n_samples}k_{Y_NAME}.h5"
                
                create_filtered_h5(                                                                                               
                    h5_in=src_h5,
                    output_path=f"{outdir}/{filename}",
                    sel_sub_ids=matched_ids,
                    new_labels=[
                        y_df.loc[matched_ids, 'trailmakingtest'].astype(float),
                        y_df.loc[matched_ids, 'trailmakingtest_age'].astype(float),
                        y_df.loc[matched_ids, 'trailmakingtest_age_bmi'].astype(float)
                    ]
                )
                print(f"Saved {split} h5: {filename} (n_labels={len(matched_ids)})", flush=True)

######################################################################################################
# ALCOHOL BINGE DATA GENERATION
#######################################################################################################
def RUN_ALCOHOL_BINGE(splits=['train', 'test']):
    def stratified_balanced_subsample(df,
        label_col, age_col, sex_col,
        pos_label=1, neg_label=0,
        age_bin_width=5,
        sex_imbalance_percent=1.0,      # 1.0 = keep original sex ratio (imbalanced); 0.0 = perfectly balanced by sex; in-between = interpolate
        random_state=None, shuffle=True,
        debug_print=False
        ):
        """
        Create a subsample where the negative class is stratified to match the positive class
        by age (binned) and sex. Allows controlling sex imbalance from original (1.0) to balanced (0.0).

        Strategy:
        1) Define positive reference set (downsample if `n` given).
        2) Compute target negative counts per (age_bin, sex) using:
            - target sex ratio = sex_imbalance * pos_sex_ratio + (1 - sex_imbalance) * uniform
            - within each sex, age-bin proportions follow the positive reference.
        3) Sample negatives per (age_bin, sex) capped by availability.
        4) Optionally downsample positives to match final negative count (label-balanced).

        Notes:
        - If some strata lack enough negatives, the total negatives will be smaller than requested.
            In that case, positives are downsampled to keep labels balanced (if balance_labels=True).
        - If `n` is provided, the target per label is n//2 (capped by availability).

        Debugging:
        - When debug_print=True, prints key intermediate results at each step.
        """
        rng = np.random.RandomState(random_state)

        # Work on a copy with only necessary columns (keep index to return original rows)
        # cols_needed = [label_col, age_col, sex_col]
        dfi = df.copy()
        if debug_print: print("[DEBUG] Initial data shape:", dfi.shape)
        
        ### Create strata by combining (1) Age bins X (2) Sex categories
        # Build age bins dynamically using age_bin_width 
        a_min = np.nanmin(dfi[age_col].values.astype(float))
        a_max = np.nanmax(dfi[age_col].values.astype(float))
        lo = age_bin_width * int(np.floor(a_min / age_bin_width))
        hi = age_bin_width * int(np.ceil(a_max / age_bin_width))
        edges = np.arange(lo, hi + age_bin_width, age_bin_width)
        # Bin ages (include_lowest=True to avoid NaNs at the left edge; keep NaNs as a separate bin label)
        def cut_with_nan(series):
            b = pd.cut(series, bins=edges, include_lowest=True)
            return b.astype(object).where(~series.isna(), other="age_nan")

        dfi["age_bin"] = cut_with_nan(dfi[age_col])
        if debug_print: print("[DEBUG] Age bins distribution:\n", dfi[["age_bin", label_col]].value_counts().sort_index())

        ### For the (1 - sex_imbalance_percent) % of the binge subjects, match both age_bin and sex
        df_out = []
        for (age_sex_bin_i, bin_grp) in dfi.groupby(["age_bin", sex_col]):
            n_pos_cls = bin_grp[bin_grp[label_col] == pos_label].shape[0]
            n_pos_cls_to_sample = int(round(n_pos_cls * (1.0 - sex_imbalance_percent)))
            pos_ids = bin_grp[bin_grp[label_col] == pos_label].sample(
                n=n_pos_cls_to_sample, random_state=random_state, replace=False).index.tolist()
            # sample matching number of negatives
            neg_ids = bin_grp[bin_grp[label_col] == neg_label].sample(
                n=n_pos_cls_to_sample, random_state=random_state, replace=False).index.tolist()
            df_out.append(dfi.loc[pos_ids + neg_ids])
        df_out = pd.concat(df_out)
        if len(df_out) > 0 and debug_print: print(f"[DEBUG] Age bins distribution after matching age_bin & sex for {1-sex_imbalance_percent:.0%} of binge group\n:", 
        df_out[["age_bin", label_col]].value_counts().sort_index())

        ### For the remaining, match binge and control with just age_bin for 'sex_imbalance_percent'% of the binge subjects
        dfi_remaining = dfi.drop(index=df_out.index) if len(df_out) > 0 else dfi
        
        for age_bin_i, bin_grp in dfi_remaining.groupby("age_bin"):
            n_pos_cls = bin_grp[bin_grp[label_col] == pos_label].shape[0]
            n_pos_cls_to_sample = int(round(n_pos_cls * sex_imbalance_percent))
            pos_ids = bin_grp[bin_grp[label_col] == pos_label].sample(
                n=n_pos_cls_to_sample, random_state=random_state, replace=False).index.tolist() 
            # sample matching number of negatives
            neg_ids = bin_grp[bin_grp[label_col] == neg_label].sample(
                n=n_pos_cls_to_sample, random_state=random_state, replace=False).index.tolist()

            df_out = pd.concat([df_out, dfi.loc[pos_ids + neg_ids]])
        
        if debug_print: print(f"[DEBUG] Age bins distribution after matching age_bin for {sex_imbalance_percent:.0%} of binge group\n:", 
        df_out[["age_bin", label_col]].value_counts().sort_index())
        if shuffle:
            df_out = df_out.sample(frac=1.0, random_state=random_state).copy()

        return df_out
        

    def plot_age_sex_distribution(df, label_col='alc_binge_binary', age_col='age', sex_col='sex', age_bins=30, figsize=(10,4)):
        """Quick diagnostics: age density by label and sex counts by label."""
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        sns.histplot(data=df, x=age_col, hue=label_col, bins=age_bins, kde=True, stat='density', alpha=0.6, ax=axes[0])
        axes[0].set_title('Age by Label')
        sns.countplot(data=df, x=label_col, hue=sex_col, ax=axes[1])
        axes[1].set_title('Sex by Label')
        plt.tight_layout()
        return fig, axes

    # The binge frequency (UK Biobank field 20416, coded 0-4) is not a column of the cleaned concepts table
    # dataset/concepts_n40k_confounds.csv; it is read from the upstream raw table (as in 01_prepare_data.ipynb).
    df_raw = pd.read_csv(join(DATA_DIR, "tables/UKBB_confs_40k.csv"),
                         usecols=['subjectID', 'Dem-Age', 'Dem-Sex', 'Sub-AlcoholBinge']).set_index('subjectID')

    # Alcohol binge: distribution, binarization, stratified matching (age x sex)
    if PLOT:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
        # Raw distribution
        df_raw['Sub-AlcoholBinge'].value_counts().sort_index().plot.bar(ax=axes[0], rot=0)
        axes[0].set_title('Alcohol Binge Frequency')
        
    # Binarize: positive if >= 3 (≈ "1-2x/week or more"), negative if == 0, else ignored
    s_bin = df_raw['Sub-AlcoholBinge'].apply(lambda x: 1 if x >= 3 else (0 if x == 0 else np.nan))
    s_bin.dropna(inplace=True)

    if PLOT:
        # Binarized distribution
        s_bin.value_counts().sort_index().plot.bar(ax=axes[1], rot=0)
        axes[1].set_title('Binarized ( Positive>=3  Negative=0 )')
        plt.tight_layout()
        plt.show()

    # Build temporary table with demographics for the subjects that have a valid binary label
    df_alc = pd.DataFrame({'alc_binge_binary': s_bin}).join(
        df_raw.loc[s_bin.index, ['Dem-Age', 'Dem-Sex']], how='left'
    ).rename(columns={'Dem-Age': 'age', 'Dem-Sex': 'sex'})
    # add split column
    df_alc['split'] = 'train'
    df_alc.loc[df_alc.index.isin(test_ids), 'split'] = 'test'
    if PLOT:
        fig1, axes1 = plot_age_sex_distribution(df_alc, label_col='alc_binge_binary', age_col='age', sex_col='sex', age_bins=30, figsize=(8,3))
        fig1.suptitle('Original sample: Age and Sex distributions across the Alcohol Binge Label')
        plt.tight_layout() 
        plt.show()

    # Stratified subsample (1) balanced by age but 0% by sex
    # Stratified subsample (2) balanced by age and 50% by sex
    # Stratified subsample (3) balanced by age and 100% by sex
    subsets = {}
    for sex_imbalance in [1.0, 0.6, 0.0]:
        df_subsampled = stratified_balanced_subsample(
            df_alc,
            label_col='alc_binge_binary', age_col='age', sex_col='sex',
            sex_imbalance_percent=sex_imbalance,
            debug_print=False
        )
        # display(df_subsampled)
        sex_imbalance_str = f"{int(sex_imbalance*100)}%"
        subsets[sex_imbalance_str] = df_subsampled

        if PLOT:
            fig_sub, axes_sub = plot_age_sex_distribution(df_subsampled, label_col='alc_binge_binary', age_col='age', sex_col='sex', age_bins=30, figsize=(8,3))
            fig_sub.suptitle(f'Stratified Subsample (n={len(df_subsampled)}): Balanced by Age and {sex_imbalance_str} by Sex')
            plt.tight_layout()
            plt.show()
        # print the correlation between sex and the binary label in each subsample
        from scipy.stats import pearsonr
        sex_coded = df_subsampled['sex'].map({'Male': 1, 'Female': 0})
        corr, pval = pearsonr(sex_coded, df_subsampled['alc_binge_binary'])
        print(f"Correlation between sex and alcohol binge label in subsample (sex imbalance {sex_imbalance_str}): r={corr:.3f}")  

        # divide into train and test splits and save each as h5 file
        if CREATE_H5:
            n_samples = len(df_subsampled) // 1000
            for split in splits:
                df_split = df_subsampled[df_subsampled['split'] == split]#.sample(frac=0.05, random_state=42).copy()
                ids_split = df_split.index.astype(int).tolist()

                outdir = f"dataset/" if split == 'train' else f"dataset/test/"
                filename = f"ukbb-n{n_samples}k-alc-sex-r{int(round(corr*100)):02d}"

                label_col = df_split['alc_binge_binary'].astype(bool)
                label_col.name = 'alc'
                create_filtered_h5(
                    h5_in=TRAIN_DATA_H5 if split == 'train' else TEST_DATA_H5,
                    output_path=f"{outdir}/{filename}.h5",
                    sel_sub_ids=ids_split, 
                    new_labels=[label_col]
                    ) 

######################################################################################################
# FLUID INTELLIGENCE DATA GENERATION
#######################################################################################################
def RUN_FLUID_INTELLIGENCE(splits=['train', 'test'], n_max=10000):
    Y_NAME = 'fluidintelligence'

    fi_col = df_concepts_cleaned[['Cog-FluidIntelligence']].dropna()
    # remove outliers (top 0.5%)
    q_hi = fi_col['Cog-FluidIntelligence'].quantile(0.995)
    fi_col = fi_col[fi_col['Cog-FluidIntelligence'] <= q_hi]

    y_out = pd.DataFrame(index=fi_col.index)
    y_out['split'] = 'train'
    y_out.loc[fi_col.index.isin(test_ids), 'split'] = 'test'
    y_out[Y_NAME] = fi_col['Cog-FluidIntelligence'].values

    if PLOT:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        sns.histplot(data=y_out, x=Y_NAME, hue='split', bins=30, kde=True, stat='density', alpha=0.6, ax=axes[0])
        axes[0].set_title('Fluid Intelligence distribution')
        # correlation with age
        age = df_concepts_cleaned.loc[y_out.index, 'Dem-Age']
        axes[1].scatter(age, y_out[Y_NAME], alpha=0.1, s=2)
        axes[1].set_xlabel('Age'); axes[1].set_ylabel(Y_NAME)
        axes[1].set_title('FI vs Age')
        plt.tight_layout(); plt.show()

    if CREATE_H5:
        for split in splits:
            src_h5 = TRAIN_DATA_H5 if split == 'train' else TEST_DATA_H5
            available_ids = set(src_h5['i'][:].astype(int))
            y_split = y_out[y_out['split'] == split]
            matched_ids = [int(sid) for sid in y_split.index if int(sid) in available_ids]
            missed = len(y_split) - len(matched_ids)
            if missed:
                print(f"Warning: {missed} {split} subject IDs not found in source H5 and will be skipped.", flush=True)
            if not matched_ids:
                print(f"No matched {split} subjects to save. Skipping.", flush=True)
                continue

            # subsample train to n_max; keep all test subjects
            if split == 'train' and len(matched_ids) > n_max:
                matched_ids = np.random.choice(matched_ids, size=n_max, replace=False).tolist()

            n_k = len(matched_ids) // 1000
            outdir = "dataset/" if split == 'train' else "dataset/test/"
            filename = f"ukbb-n{n_k}k_fi.h5"
            label_series = y_split.loc[[sid for sid in matched_ids if sid in y_split.index], Y_NAME].astype(float)
            label_series.name = Y_NAME
            create_filtered_h5(
                h5_in=src_h5,
                output_path=f"{outdir}/{filename}",
                sel_sub_ids=matched_ids,
                new_labels=[label_series]
            )
            print(f"Saved {split} h5: {filename} (n={len(matched_ids)})", flush=True)

######################################################################################################
# SEX CLASSIFICATION DATA GENERATION
######################################################################################################
def RUN_SEX_CLASSIFICATION(splits=['train', 'test'], n_per_sex=5000):
    Y_NAME = 'sex'

    for split in splits:
        src_h5 = TRAIN_DATA_H5 if split == 'train' else TEST_DATA_H5
        available_ids = src_h5['i'][:].astype(int)
        sex_vals = src_h5['sex'][:].astype(float)

        female_ids = available_ids[sex_vals == 0.0].tolist()
        male_ids   = available_ids[sex_vals == 1.0].tolist()

        n = min(n_per_sex, len(female_ids), len(male_ids))
        sel_female = np.random.choice(female_ids, size=n, replace=False).tolist()
        sel_male   = np.random.choice(male_ids,   size=n, replace=False).tolist()
        sel_ids    = sel_female + sel_male
        print(f"{split}: {n} females + {n} males = {len(sel_ids)} total", flush=True)

        if PLOT:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.bar(['Female (0)', 'Male (1)'], [n, n])
            ax.set_title(f'{split} sex distribution')
            plt.tight_layout(); plt.show()

        if CREATE_H5:
            n_k = len(sel_ids) // 1000
            outdir = "dataset/" if split == 'train' else "dataset/test/"
            filename = f"ukbb-n{n_k}k_sex.h5"
            sex_series = src_h5[Y_NAME][:]
            all_ids = src_h5['i'][:].astype(int)
            idx_map = {sid: i for i, sid in enumerate(all_ids)}
            label_series = pd.Series(
                [float(sex_series[idx_map[sid]]) for sid in sel_ids],
                index=sel_ids, name=Y_NAME
            )
            create_filtered_h5(
                h5_in=src_h5,
                output_path=f"{outdir}/{filename}",
                sel_sub_ids=sel_ids,
                new_labels=[label_series]
            )
            print(f"Saved {split} h5: {filename}", flush=True)



######################################################################################################
# CONCEPTS TABLE WITH GROUPED BRAIN VOLUMES (≤15 concepts)
######################################################################################################
def RUN_CONCEPTS_BRAIN_GROUPED():
    in_path  = "dataset/concepts_n40k_confounds_brain_vol.csv"
    out_path = "dataset/concepts_n40k_confounds_brain_grouped.csv"
    if not exists(in_path):  # optional table (not used for the paper's results)
        print(f"Skipping the grouped brain-volume concepts table: {in_path} not found.", flush=True)
        return
    print(f"Loading {in_path} ...", flush=True)
    df = pd.read_csv(in_path, index_col='subjectID')

    brain_cols = [c for c in df.columns if c.startswith('Brain-')]
    gm_cols    = [c for c in brain_cols if c.startswith('Brain-GreyMatterIn')]

    BRAIN_GROUPS = {
        # 7 subcortical structures — average L+R (FSL FIRST)
        'Brain-Thalamus':    ['Brain-ThalamusLeft',    'Brain-ThalamusRight'],
        'Brain-Hippocampus': ['Brain-HippocampusLeft', 'Brain-HippocampusRight'],
        'Brain-Amygdala':    ['Brain-AmygdalaLeft',    'Brain-AmygdalaRight'],
        'Brain-Caudate':     ['Brain-CaudateLeft',     'Brain-CaudateRight'],
        'Brain-Putamen':     ['Brain-PutamenLeft',     'Brain-PutamenRight'],
        'Brain-Pallidum':    ['Brain-PallidumLeft',    'Brain-PallidumRight'],
        'Brain-Accumbens':   ['Brain-AccumbensLeft',   'Brain-AccumbensRight'],
        # 6 cortical lobes — average Harvard-Oxford GreyMatterIn* columns
        'Brain-FrontalLobe':    [c for c in gm_cols if any(k in c for k in
                                  ['Frontal', 'Precentral', 'Juxtapositional', 'Operculum'])],
        'Brain-TemporalLobe':   [c for c in gm_cols if any(k in c for k in
                                  ['Temporal', 'Parahippocampal', 'Heschl', 'Planum'])],
        'Brain-ParietalLobe':   [c for c in gm_cols if any(k in c for k in
                                  ['Parietal', 'Postcentral', 'Angular', 'Supramarginal', 'Precuneous'])],
        'Brain-OccipitalLobe':  [c for c in gm_cols if any(k in c for k in
                                  ['Occipital', 'Calcarine', 'Cuneal', 'Lingual', 'Fusiform'])],
        'Brain-CingulateCortex':[c for c in gm_cols if 'Cingulate' in c],
        'Brain-Insula':         ['Brain-GreyMatterInInsularCortexLeft', 'Brain-GreyMatterInInsularCortexRight'],
        # Cerebellum — average all lobules
        'Brain-Cerebellum':     [c for c in gm_cols if 'Cerebellum' in c],
        # 1 global summary
        'Brain-TotalGreyMatter': ['Brain-TotalgrayWholeBrain'],
    }

    for name, cols in BRAIN_GROUPS.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"  WARNING: {name} — {len(missing)} source cols not found: {missing[:3]}", flush=True)
        present = [c for c in cols if c in df.columns]
        df[name] = df[present].mean(axis=1)
        print(f"  {name}: averaged {len(present)} cols", flush=True)

    df = df.drop(columns=brain_cols)
    new_brain = [c for c in df.columns if c.startswith('Brain-')]
    print(f"New Brain- cols ({len(new_brain)}): {new_brain}", flush=True)
    na_subjs = df.filter(like='Brain-').isna().any(axis=1).sum()
    print(f"Subjects with any Brain- NaN: {na_subjs} (missing source measurements — expected)", flush=True)
    df.to_csv(out_path)
    print(f"Saved {out_path} ({df.shape[0]} subjects, {df.shape[1]} columns)", flush=True)


# %% [markdown]
########################################################################################################
#######################################      MAIN()         ###########################################

if __name__ == "__main__":
    # take flag from command line arguments using argparse
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--plot', action='store_true', help='Whether to plot the results')
    parser.add_argument('--h5', action='store_true', help='Whether to create H5 files')
    parser.add_argument('--age', action='store_true', help='Whether to run brain age analysis')
    parser.add_argument('--tm', action='store_true', help='Whether to run trail making analysis')
    parser.add_argument('--alc', action='store_true', help='Whether to run alcohol binge analysis')
    parser.add_argument('--fi', action='store_true', help='Whether to run fluid intelligence analysis')
    parser.add_argument('--sex', action='store_true', help='Whether to run sex classification analysis')
    parser.add_argument('--concepts', action='store_true', default=True, help='Create grouped brain volume concepts table (≤15 concepts)')
    parser.add_argument('-s', '--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--splits', type=str, default=['train', 'test'], nargs='+', help='Data splits to process')
    args = parser.parse_args()
    PLOT = args.plot
    CREATE_H5 = args.h5
    # Ensure reproducibility
    np.random.seed(args.seed)

    # concepts_n40k_confounds.csv is already fully cleaned — use it directly
    df_concepts_cleaned = df_concepts
    if args.age: RUN_BRAIN_AGE(splits=args.splits)
    if args.tm: RUN_TRAIL_MAKING(splits=args.splits)
    if args.alc: RUN_ALCOHOL_BINGE(splits=args.splits)
    if args.fi: RUN_FLUID_INTELLIGENCE(splits=args.splits)
    if args.sex: RUN_SEX_CLASSIFICATION(splits=args.splits)
    if args.concepts: RUN_CONCEPTS_BRAIN_GROUPED()