#!/usr/bin/env python
"""Builds the raw UK Biobank concept table and the label tables from the UKB main table.

Outputs (written to --out-dir, default $ICON_UKB_SRC/tables; participant-level, never part of this repository):
  UKBB_confs_40k.csv     one row per participant (index `subjectID`): concept columns Dem-*, SES-*, PH-*, MH-*, Sub-*, Lbl-*
                         (+ Brain-* if --idps-csv is given). `01_prepare_data.ipynb` cleans this table into
                         dataset/concepts_n40k_confounds.csv.
  df_lbls_train.csv, df_lbls_holdout.csv
                         label tables per data split (train = all sites but Newcastle, holdout = Newcastle imaging site) that
                         `create_h5_conftool.py` turns into the image h5 files.

Needs the UKB working directory of ukbb2020_dataloader.py (ICON_UKB_SRC). Reads the 3 GB main table several times: run on a
compute node (about 15-30 min, < 32 GB RAM).
    python build_concepts_table.py [--out-dir DIR] [--idps-csv sourceData_customIDPs_40682.csv]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ukbb2020_dataloader import UKBB2020, UKB_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=os.path.join(UKB_DIR, "tables"))
ap.add_argument("--idps-csv", default=None, help="optional table of image-derived phenotypes (index `eid`): adds the Brain-* columns")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

dataset = UKBB2020()

### (1) ICD-10 diagnoses: keep diagnoses dated after 2010-01-01, summarise those of chapter F and selected G codes
df_icd = dataset.get_metadata(predefined=['icd'], cols=[], print_cols=False)
df_icd_dates = dataset.get_metadata(predefined=[], cols=['41280-*'], print_cols=False)
mask_after = df_icd_dates.map(lambda x: x > np.datetime64('2010-01-01'))
df_icd = df_icd.apply(lambda row: row[mask_after.loc[row.name].values], axis=1)


def unique_nonna(row):
    """unique diagnoses of a participant without missing values"""
    return np.array([v for v in row.unique() if (not pd.isnull(v) and v not in ['missing', 'nan'])])


df_icdFG = pd.DataFrame()
df_icdFG['ICDdiagnosis'] = df_icd.apply(unique_nonna, axis=1)
df_icdFG['ICDdiagnosisCount'] = df_icdFG['ICDdiagnosis'].apply(len)
df_icdFG['HasICDdiagnosis'] = df_icdFG['ICDdiagnosisCount'].apply(lambda x: x > 0)


def FG_filter(ICDlist):
    """keep only the F chapter and G20 (Parkinson), G30 (Alzheimer), G35 (MS), G4x (episodic disorders); main category only"""
    return [x[:2] for x in ICDlist if (x[0] == 'F') or ('G20' in x) or ('G30' in x) or ('G35' in x) or ('G4' in x)]


df_icdFG['ICDdiagnosisFG'] = df_icdFG['ICDdiagnosis'].apply(FG_filter)
df_icdFG['ICDdiagnosisFGCount'] = df_icdFG['ICDdiagnosisFG'].apply(len)
df_icdFG['HasICDdiagnosisFG'] = df_icdFG['ICDdiagnosisFGCount'].apply(lambda x: x > 0)


def to_nan(df):
    """map all 'missing' / 'Prefer not to answer' / 'Do not know' answers to NaN"""
    return df.map(lambda val: np.nan if isinstance(val, str) and (val.lower() in ['missing', 'prefer not to answer', 'do not know']) else val)


### (2) label tables (used as the labels of the image h5 files and as `Lbl-*` concepts)
LBL_COLS = [
    '31-0.0', '21022-0.0',                       # demographics: sex, age at recruitment
    '399-2.1', '399-2.2',                        # cognitive test: number of incorrect matches in round (2 rounds)
    '20018-2.0', '20023-2.0', '20016-2.0',       # cognitive test: prospective memory result, mean time to identify matches, fluid intelligence
    '20019-2.0', '20021-2.0',                    # physical: speech-reception-threshold estimate (left, right)
    '21001-2.0', '22040-0.0',                    # physical: BMI, summed MET minutes per week
    '26410-0.0',                                 # mental: index of multiple deprivation (England)
    '20487-0.0', '20488-0.0', '20489-0.0', '20490-0.0', '20491-0.0',                # mental: childhood trauma
    '20531-0.0', '20530-0.0', '20529-0.0', '20528-0.0', '20527-0.0', '20526-0.0',   # mental: life-threatening trauma
    '20406-0.0', '20401-0.0', '20456-0.0', '20503-0.0',                              # mental: substance addiction
    '20416-0.0', '1558-2.0',                     # mental: alcohol use (frequency of 6+ units, alcohol intake frequency)
]
LBL_RENAME = {
    'Sex (s0.0)': 'Sex',
    'Age at recruitment (s0.0)': 'Age',
    'Fluid intelligence score': 'FluidIntelligence',
    'Mean time to correctly identify matches': 'PairMatchingTime',
    'Body mass index (BMI)': 'BMI',
    'Summed MET minutes per week for all activity (s0.0)': 'PhysicalActivitiesMET',
    'Index of Multiple Deprivation (England) (s0.0)': 'SocioeconomicDeprivation',
    'Alcohol intake frequency.': 'AlcoholFreq',
    'Frequency of consuming six or more units of alcohol (s0.0)': 'AlcoholBinge',
}
YES_NO_RECENT = ['Yes, within the last 12 months', 'Yes, but not in the last 12 months']

df_lbls_all = {}
for data_split in ['all', 'holdout', 'train']:
    print(f"\nData split = {data_split}")
    df = dataset.get_metadata(predefined=[], cols=LBL_COLS, split=data_split)
    df_lbls = df[list(LBL_RENAME.keys())].rename(columns=LBL_RENAME)

    df_lbls['PairMatchingTaskSum'] = df[['Number of incorrect matches in round (s2.1)', 'Number of incorrect matches in round (s2.2)']].sum(axis=1)
    df_lbls['HearingTestSRT'] = df[['Speech-reception-threshold (SRT) estimate (left)', 'Speech-reception-threshold (SRT) estimate (right)']].mean(axis=1)

    # childhood trauma / life-threatening trauma: any of the questionnaire items answered in the trauma direction
    trauma_child = (df['Felt loved as a child (s0.0)'].isin(['Never true', 'Rarely true'])
                    | df['Felt hated by family member as a child (s0.0)'].isin(['Very often true', 'Often'])
                    | df['Physically abused by family as a child (s0.0)'].isin(['Very often true', 'Often'])
                    | df['Sexually molested as a child (s0.0)'].isin(['Sometimes true', 'Very often true', 'Often'])
                    | df['Someone to take to doctor when needed as a child (s0.0)'].isin(['Never true', 'Rarely true']))
    trauma_threat = (df['Been in serious accident believed to be life-threatening (s0.0)'].isin(YES_NO_RECENT)
                     | df['Been involved in combat or exposed to war-zone (s0.0)'].isin(YES_NO_RECENT)
                     | df['Diagnosed with life-threatening illness (s0.0)'].isin(YES_NO_RECENT)
                     | df['Victim of physically violent crime (s0.0)'].isin(YES_NO_RECENT)
                     | df['Victim of sexual assault (s0.0)'].isin(YES_NO_RECENT))
    df_lbls['TraumaChildhood'] = trauma_child
    df_lbls['TraumaLifethreat'] = trauma_threat
    df_lbls['HasICDdiagnosisFG'] = df_icdFG['HasICDdiagnosisFG']

    df_lbls['AlcoholBinge'] = df_lbls['AlcoholBinge'].map({'missing': 0,  # AUDIT skip rule: participants who never drink were not asked
                                                           'Never': 0, 'Less than monthly': 1, 'Weekly': 2, 'Monthly': 3,
                                                           'Daily or almost daily': 4})
    df_lbls['AlcoholFreq'] = df_lbls['AlcoholFreq'].map({'Never': 0, 'Special occasions only': 1, 'One to three times a month': 2,
                                                         'Once or twice a week': 3, 'Three or four times a week': 4,
                                                         'Daily or almost daily': 5})

    ever_addicted = df.iloc[:, 0].apply(lambda x: False)
    for addict_col in ['Ever addicted to alcohol (s0.0)', 'Ever addicted to any substance or behaviour (s0.0)',
                       'Ever addicted to illicit or recreational drugs (s0.0)',
                       'Ever addicted to prescription or over-the-counter medication (s0.0)']:
        ever_addicted = ever_addicted | df[addict_col].isin(['Yes'])
    df_lbls['EverAddicted'] = ever_addicted

    df_lbls = to_nan(df_lbls)
    df_lbls_all[data_split] = df_lbls.copy()
    print(f"complete cases: {len(df_lbls.dropna())}/{len(df_lbls)}")

df_lbls_all['train'].to_csv(os.path.join(args.out_dir, 'df_lbls_train.csv'))
df_lbls_all['holdout'].to_csv(os.path.join(args.out_dir, 'df_lbls_holdout.csv'))

### (3) concept table
df = dataset.get_metadata(predefined=['demographics', 'socioeconomic', 'physical_health', 'mental_health', 'alcohol', 'other-substance'],
                          cols=['20262-*'], split='all')
CONCEPT_COLS = {  # demographics
    'Sex (s0.0)': 'Dem-Sex',
    'Age at recruitment (s0.0)': 'Dem-Age',
    'UK Biobank assessment centre': 'Dem-ImagingSite',
    'Handedness (chirality/laterality) (s0.0)': 'Dem-Handedness',
    'Ethnic background (s0.0)': 'Dem-EthnicBackground',
    # socio-economics
    'Average total household income before tax': 'SES-HouseholdIncome',
    'Current employment status (s0.0)': 'SES-EmploymentStatus',
    'Townsend deprivation index at recruitment (s0.0)': 'SES-DeprivationIndex',
    # physical health self-report
    'Body mass index (BMI)': 'PH-BMI',
    'Cholesterol (s0.0)': 'PH-Cholesterol',
    'Summed MET minutes per week for all activity (s0.0)': 'PH-PhysicalActivityMET',
    'Systolic blood pressure, automated reading': 'PH-BloodPressureSystolic',
    'Myopia diagnosis (s0.0)': 'PH-EyeMyopia',
    # mental health self-report
    'Ever sought or received professional help for mental distress (s0.0)': 'MH-SoughtHelp',
    'Ever had prolonged feelings of sadness or depression (s0.0)': 'MH-DepressionEver',
    'Recent feelings of depression (s0.0)': 'MH-DepressedDaysLastMonth',
    'Ever felt worried, tense, or anxious for most of a month or longer (s0.0)': 'MH-AnxietyEver',
    'Recent feelings or nervousness or anxiety (s0.0)': 'MH-AnxiousDaysLastMonth',
    'Ever contemplated self-harm (s0.0)': 'MH-SelfHarm',
    'General happiness (s0.0)': 'MH-Happiness',
    # substance use self-report
    'Alcohol intake frequency.': 'Sub-AlcoholFreq',
    'Amount of alcohol drunk on a typical drinking day (s0.0)': 'Sub-AlcoholAmount',
    'Frequency of consuming six or more units of alcohol (s0.0)': 'Sub-AlcoholBinge',
    'Current tobacco smoking': 'Sub-TobaccoFreq',
    'Maximum frequency of taking cannabis (s0.0)': 'Sub-CannabisFreq',
}
df_out = df[list(CONCEPT_COLS.keys())].rename(columns=CONCEPT_COLS)

df_out['Dem-ImagingSite'] = df_out['Dem-ImagingSite'].apply(lambda x: x.replace(' (imaging)', ''))
df_out['Dem-EthnicBackground'] = df_out['Dem-EthnicBackground'].apply(
    lambda x: "White" if (x in ['British', 'Irish'] or 'white' in x.lower()) else "Non-white")
df_out['Dem-Handedness'] = df_out['Dem-Handedness'].apply(lambda x: "Left-handed-or-both" if (x != 'Right-handed') else x)
df_out['SES-EmploymentStatus'] = df_out['SES-EmploymentStatus'].apply(
    lambda x: "Employed" if x == 'In paid employment or self-employed' else ("Retired" if x == 'Retired' else 'Unemployed'))
df_out['SES-HouseholdIncome'] = df_out['SES-HouseholdIncome'].map({
    'Less than 18,000': 20, '18,000 to 30,999': 30, '31,000 to 51,999': 50, '52,000 to 100,000': 100, 'Greater than 100,000': 150})
DAYS = {'Not at all': 0, 'Several days': 10, 'More than half the days': 20, 'Nearly every day': 30}
df_out['MH-DepressedDaysLastMonth'] = df_out['MH-DepressedDaysLastMonth'].map(DAYS)
df_out['MH-AnxiousDaysLastMonth'] = df_out['MH-AnxiousDaysLastMonth'].map(DAYS)
df_out['MH-Happiness'] = df_out['MH-Happiness'].map({
    'Extremely unhappy': -1.0, 'Very unhappy': -0.8, 'Moderately unhappy': -0.3,
    'Moderately happy': +0.3, 'Very happy': +0.8, 'Extremely happy': +1.0})
df_out['Sub-AlcoholFreq'] = df_out['Sub-AlcoholFreq'].map({
    'Never': 0, 'Special occasions only': 1, 'One to three times a month': 2, 'Once or twice a week': 3,
    'Three or four times a week': 4, 'Daily or almost daily': 5})
df_out['Sub-AlcoholAmount'] = df_out['Sub-AlcoholAmount'].map({
    'missing': 0,  # AUDIT skip rules
    '1 or 2': 0, '3 or 4': 1, '5 or 6': 2, '7, 8 or 9': 3, '10 or more': 4})
df_out['Sub-AlcoholBinge'] = df_out['Sub-AlcoholBinge'].map({
    'missing': 0,  # AUDIT skip rules
    'Never': 0, 'Less than monthly': 1, 'Monthly': 2, 'Weekly': 3, 'Daily or almost daily': 4})
df_out['Sub-TobaccoFreq'] = df_out['Sub-TobaccoFreq'].map({'No': 0, 'Only occasionally': 1, 'Yes, on most or all days': 2})
# heavier smokers score higher
df_out.loc[df['Number of cigarettes currently smoked daily (current cigarette smokers)'] > 5, 'Sub-TobaccoFreq'] = 3
df_out.loc[df['Number of cigarettes currently smoked daily (current cigarette smokers)'] > 10, 'Sub-TobaccoFreq'] = 4
df_out['Sub-CannabisFreq'] = df_out['Sub-CannabisFreq'].map({
    'missing': 0, 'Less than once a month': 1, 'Once a month or more, but not every week': 2,
    'Once a week or more, but not every day': 3, 'Every day': 4})

df_out = to_nan(df_out)


def map_to_bool(val):
    """'Yes ...' -> True, 'No' -> False"""
    if isinstance(val, str) and ('Yes' in val):
        return True
    elif isinstance(val, str) and (val == 'No'):
        return False
    return val


df_out = df_out.map(map_to_bool)

df_out['MH-HasICDdiagnosisFG'] = df_icdFG['HasICDdiagnosisFG']
df_out['MH-ICDdiagnosisFG'] = df_icdFG['ICDdiagnosisFG'].apply(lambda l: 'None' if len(l) == 0 else l[0])
# add all labels that are not already part of the concept table
df_out_cols = [c.split('-')[1].lower() for c in df_out.columns]
for col in df_lbls_all['all']:
    if col.lower() not in df_out_cols:
        df_out[f'Lbl-{col}'] = df_lbls_all['all'][col]

### (4) optional: brain features (FSL image-derived phenotypes)
if args.idps_csv:
    df_idps = pd.read_csv(args.idps_csv, index_col='eid')
    df_idps = df_idps.rename(columns=dataset._get_metadata_desc(df_idps.columns)[0])
    IDP_COLS = {'Volume of brain, grey+white matter (normalised for head size)': 'Brain-VolGMWMNormalized',
                'Volume of brain, grey+white matter': 'Brain-VolGMWM',
                'Volume of ventricular cerebrospinal fluid (normalised for head size)': 'Brain-VolVentricleCSF',
                'Volume of Whole-brainstem (whole brain)': 'Brain-VolBrainStem',
                'Volume of Whole-hippocampus (right hemisphere)': 'Brain-VolHippocampusR',
                'Area of superiorfrontal (left hemisphere)': 'Brain-AreaSuperiorfrontalL',
                'Area of caudalanteriorcingulate (right hemisphere)': 'Brain-AreaCaudalanteriorcingulateR',
                'Mean thickness of caudalmiddlefrontal (right hemisphere)': 'Brain-ThickCaudalmiddlefrontalR',
                'Mean thickness of cuneus (left hemisphere)': 'Brain-ThickCuneusL',
                'Mean thickness of lateraloccipital (left hemisphere)': 'Brain-ThickLateraloccipitalL',
                'Mean FA in posterior corona radiata on FA skeleton (right)': 'Brain-DTIFAPostcoronaradiataR',
                'Mean MD in body of corpus callosum on FA skeleton': 'Brain-DTIMDCorpuscallosumbody'}
    for ogname, colname in IDP_COLS.items():
        val = df_idps[ogname]
        if isinstance(val.iloc[0], pd.Series):
            val = val.apply(lambda row: row.values[0], axis=1)
        df_out[colname] = val

out = os.path.join(args.out_dir, 'UKBB_confs_40k.csv')
df_out.to_csv(out)
print(f"wrote {out}: {df_out.shape[0]} participants x {df_out.shape[1]} columns")
