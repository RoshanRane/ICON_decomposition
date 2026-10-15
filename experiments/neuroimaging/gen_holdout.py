"""Generate the fixed brain-age test set (hold-out file of configs/ukbb-n10k_age__SFCN__age.py).

--target-n 5000 writes dataset/test/ukbb-n5k_age-non-healthy.h5: ALL subjects of the ukbb-n26k pool that carry an ICD-10
F/G diagnosis and are not in the age training set (dataset/ukbb-n10k_age.h5, run 01_prepare_data.py first), plus
randomly drawn healthy subjects of that pool up to 5,000 in total (numpy default_rng, seed 0).
--target-n all writes the healthy-only variant (all remaining pool subjects).
This is the script version of cell 37 of 01_prepare_data.ipynb (which reads the same pool from dataset/ukbb-n26k.h5).

Reads the upstream preprocessed UK Biobank files (see README, "Inputs"): $ICON_UKB_SRC/h5files/ukbb-conftool-{train,holdout}.h5
(same shape and file size as dataset/ukbb-n26k.h5 and dataset/test/ukbb-n26k.h5) and $ICON_UKB_SRC/tables/UKBB_confs_40k.csv.

Usage:
    python gen_holdout.py --target-n 5000
    python gen_holdout.py --target-n all
"""
import argparse, os
import numpy as np
import pandas as pd
import h5py

# ── Paths ────────────────────────────────────────────────────────────────────
UKBB_DATA_DIR         = os.path.join(os.environ.get('ICON_UKB_SRC', os.path.join(os.path.dirname(__file__), 'dataset/UKBB_2020')), '')
TRAIN_H5_PATH         = UKBB_DATA_DIR + 'h5files/ukbb-conftool-train.h5'
TEST_H5_PATH          = UKBB_DATA_DIR + 'h5files/ukbb-conftool-holdout.h5'
CONCEPTS_CSV          = UKBB_DATA_DIR + 'tables/UKBB_confs_40k.csv'
HEALTHY_TRAIN_H5_PATH = os.path.join(os.path.dirname(__file__), 'dataset/ukbb-n10k_age.h5')
OUT_DIR               = os.path.join(os.path.dirname(__file__), 'dataset/test/')
CHUNK_SIZE            = 100

# ── Args ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--target-n', required=True,
                    help="Number of subjects (int) or 'all' for full healthy pool")
args = parser.parse_args()
TARGET_N = args.target_n if args.target_n == 'all' else int(args.target_n)
RANDOM_SEED = 0

# ── 1. Load ICD concepts ─────────────────────────────────────────────────────
print("Loading concepts CSV...")
df_concepts = pd.read_csv(CONCEPTS_CSV, index_col='subjectID')

# Derive HasPsychiatricDisorder / HasNeurologicalDisease from MH-ICDdiagnosisFG
df_concepts['HasPsychiatric']  = df_concepts['MH-ICDdiagnosisFG'].apply(
    lambda x: False if (pd.isna(x) or 'F' not in str(x)) else True)
df_concepts['HasNeurological'] = df_concepts['MH-ICDdiagnosisFG'].apply(
    lambda x: False if (pd.isna(x) or 'G' not in str(x)) else True)

non_healthy_set_raw = set(df_concepts[
    df_concepts['HasPsychiatric'] | df_concepts['HasNeurological']
].index.astype(int).tolist())

# ── 2. Build 26k MRI pool ────────────────────────────────────────────────────
print("Loading source pool IDs...")
with h5py.File(TRAIN_H5_PATH, 'r') as f:
    train_ids_all = f['i'][:].flatten().astype(int)
with h5py.File(TEST_H5_PATH, 'r') as f:
    test_ids_all = f['i'][:].flatten().astype(int)
pool_all = set(train_ids_all.tolist()) | set(test_ids_all.tolist())
print(f"26k pool: n={len(pool_all)}")

# ── 3. Exclude age-train subjects only (NOT age-test) ────────────────────────
with h5py.File(HEALTHY_TRAIN_H5_PATH, 'r') as f:
    exclude_ids = set(f['i'][:].flatten().astype(int).tolist())
print(f"Excluding {len(exclude_ids)} age-train subjects")

non_healthy_ids = sorted((non_healthy_set_raw & pool_all) - exclude_ids)
remaining_pool  = sorted(pool_all - exclude_ids - set(non_healthy_ids))
print(f"Non-healthy (ICD F/G, not age-train): n={len(non_healthy_ids)}")
print(f"Healthy remaining pool:               n={len(remaining_pool)}")

# ── 4. Select subjects ───────────────────────────────────────────────────────
rng = np.random.default_rng(RANDOM_SEED)
if TARGET_N == 'all':
    # Healthy-only holdout: all remaining pool subjects, no non-healthy
    selected_ids = remaining_pool
    suffix = 'age'
else:
    # Mixed holdout: all non-healthy + random healthy fill up to TARGET_N
    n_fill   = max(0, TARGET_N - len(non_healthy_ids))
    fill_ids = sorted(rng.choice(remaining_pool,
                                  size=min(n_fill, len(remaining_pool)),
                                  replace=False).tolist())
    print(f"Non-healthy included: {len(non_healthy_ids)}, healthy fill: {len(fill_ids)}")
    selected_ids = non_healthy_ids + fill_ids
    suffix = 'age-non-healthy'

sel_set = set(selected_ids)
print(f"Total selected: n={len(selected_ids)}")

# ── 5. Dynamic output filename ───────────────────────────────────────────────
n_label      = round(len(selected_ids) / 1000)
out_path     = os.path.join(OUT_DIR, f'ukbb-n{n_label}k_{suffix}.h5')
print(f"Output: {out_path}")

# ── 6. Locate subjects in source pools ───────────────────────────────────────
train_sel   = np.sort(np.where(np.isin(train_ids_all, list(sel_set)))[0])
test_sel    = np.sort(np.where(np.isin(test_ids_all,  list(sel_set)))[0])
found_train = train_ids_all[train_sel]
found_test  = test_ids_all[test_sel]
all_found   = np.concatenate([found_train, found_test])
print(f"Pulled {len(found_train)} from train pool, {len(found_test)} from test pool")

# ── 7. Write output h5 in chunks (avoids OOM) ────────────────────────────────
with h5py.File(TRAIN_H5_PATH, 'r') as f_train, \
     h5py.File(TEST_H5_PATH,  'r') as f_test:

    age_train = f_train['age'][:].flatten()[train_sel]
    age_test  = f_test['age'][:].flatten()[test_sel]
    ages_out  = np.concatenate([age_train, age_test])

    X_item_shape = f_train['X'].shape[1:]
    n_out        = len(all_found)

    os.makedirs(OUT_DIR, exist_ok=True)
    with h5py.File(out_path, 'w') as f_out:
        f_out.create_dataset('i',   data=all_found, compression='gzip')
        f_out.create_dataset('age', data=ages_out,  compression='gzip')
        ds_X = f_out.create_dataset('X', shape=(n_out,) + X_item_shape,
                                     dtype=f_train['X'].dtype, compression='gzip')
        write_pos = 0
        for cs in range(0, len(train_sel), CHUNK_SIZE):
            ci = train_sel[cs:cs + CHUNK_SIZE]
            ds_X[write_pos:write_pos + len(ci)] = f_train['X'][ci]
            write_pos += len(ci)
            print(f"  train {write_pos}/{n_out}", flush=True)
        for cs in range(0, len(test_sel), CHUNK_SIZE):
            ci = test_sel[cs:cs + CHUNK_SIZE]
            ds_X[write_pos:write_pos + len(ci)] = f_test['X'][ci]
            write_pos += len(ci)
            print(f"  test  {write_pos}/{n_out}", flush=True)

print(f"\n✅ Saved {n_out} subjects → {out_path}")
