# %%
# standard python packages
import os, sys
from os.path import abspath, dirname, join
from math import exp, log
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
# from tqdm.notebook import tqdm
from copy import deepcopy
from glob import glob
from tqdm import tqdm
from joblib import Parallel, delayed   
import itertools
from pprint import pprint
# import functions from the ToyBrains library (v1.1.0, see README.md). Its location is taken from the
# TOYBRAINS_DIR environment variable (default: <repo>/external/toybrains).
# NOTE: ToyBrains' top-level package is called `utils` (generic name), so TOYBRAINS_DIR is put on sys.path.
TOYBRAINS_DIR = os.environ.get('TOYBRAINS_DIR') or abspath(join(dirname(abspath(__file__)), '../../external/toybrains'))
if TOYBRAINS_DIR not in sys.path: sys.path.append(TOYBRAINS_DIR)
from create_toybrains import ToyBrainsData
from utils.vizutils import show_contrib_table
from utils.genutils import gen_toybrains_dataset
from utils.genutils_all import *
from datetime import datetime
import argparse


#########################################################################################################
def main():
    # %% 
    start_time = datetime.now()    

    TWEAK_STEPS = len(EFFECTS_COMBO)
    if VERBOSE>0: print(f"{TWEAK_STEPS} number of dataset variations will be generated")
    # %%
    # a list of all the generative attributes in Toybrains
    tb = ToyBrainsData()
    if VERBOSE>1: print(tb.show_all_states())
    attrs = sorted(list(tb.GENVARS.keys()))
    if VERBOSE>0: print(f"Total generative parameters in Toybrains = {len(attrs)}: ")

    # %% [markdown]
    # ### (1b) Create the config file (generative structural graph)

    # %%
    # call the sampler repeatedly until the covariates dtype is what is expected in CON_TYPE_SHOULD_BE
    if 'CON_TYPE_SHOULD_BE' not in globals() or CON_TYPE_SHOULD_BE is None:
        # 1) Sample 100 covariate names and their datatypes (states) that can be either categorical-binary (33%), categorical-multiclass(33%), or continuous (34%)
        covs = sample_covars(N_COVS, ctype_probs={'cont':0.5, 'cat2':0.5, 'catn':0.0}) # ICON exp hack: to make it comparable with other CAV methods, only use binary categorical variables
        # 2) Assign the covariates as confounders, label influencing covariates, and latent influencing the label
        covs_to_lats, covs_lbl, covs_con, lat_direct  = sample_influential_covars(
                                                                    covs, attrs, 
                                                                    N_COVS_ENC, 
                                                                    n_covs_lbl=N_COVS_LBL, 
                                                                    lat_direct=None,  # setting to none will randomly select a latent variable influencing the label
                                                                    verbose=1)
    else:
        CORRECT_LDIR_TYPE = False
        CORRECT_CON_TYPE = False
        CORRECT_LINDIR_TYPE = False
        while not (CORRECT_CON_TYPE and CORRECT_LDIR_TYPE and CORRECT_LINDIR_TYPE):

            # 1) Sample 100 covariate names and their datatypes (states) that can be either categorical-binary (33%), categorical-multiclass(33%), or continuous (34%)
            covs = sample_covars(N_COVS, ctype_probs={'cont':0.5, 'cat2':0.5, 'catn':0.0}) # ICON exp hack: to make it comparable with other CAV methods, only use binary categorical variables
            # 2) Assign the covariates as confounders, label influencing covariates, and latent influencing the label
            covs_to_lats, covs_lbl, covs_con, lat_direct = sample_influential_covars(
                                                                        covs, attrs, 
                                                                        N_COVS_ENC, 
                                                                        n_covs_lbl=N_COVS_LBL,
                                                                        lat_direct=None, # setting to none will randomly select a latent variable influencing the label
                                                                        verbose=VERBOSE)

            CORRECT_LDIR_TYPE = LINDIR_TYPE_SHOULD_BE(lat_direct)
            CORRECT_CON_TYPE = CON_TYPE_SHOULD_BE(covs_con)
            l_indir = [covs_to_lats[c] for c in covs_con]
            CORRECT_LINDIR_TYPE = np.array([LINDIR_TYPE_SHOULD_BE(l) for l in l_indir]).all()
            if not CORRECT_CON_TYPE and VERBOSE>0:
                print(f"dtype of the Confound is not as expected, resampling everything...")
            if not CORRECT_LDIR_TYPE and VERBOSE>0:
                print(f"dtype of the latent influencing the label is not as expected, resampling everything...")
            if not CORRECT_LINDIR_TYPE and VERBOSE>0:
                print(f"dtype of the latent influenced by the confound is not as expected, resampling everything...")

    if VERBOSE>0:
        ctypes_count = pd.Series([k.split('_')[-1] for k in covs.keys()]).value_counts().sort_index()
        print(f"sampled {N_COVS} random covariates with datatypes: \n{ctypes_count}")
    covs_attrs = sorted(list(covs_to_lats.keys()))

    print("{}\nGenerating dataset '{}': started on {}\n{}".format('='*100, 
                                                                make_dataset_name(lat_direct, covs_con, 
                                                                                cX = 0, cys = [0], Xy = 0,
                                                                                suffix = f"err{N_COVS_LBL-N_COVS_ENC}").replace('0', '*'),
                                                                str(start_time).split(".")[0], 
                                                                '='*100)) 
    # %% 
    # 2) Create a base config file:
    # <br>
    #     a) Define the covariates dict `covars`
    covars = {'lbl_y'  : dict(states=['s0', 's1'])}
    covars.update({ci: dict(states=covs[ci]) for ci in covs})

    if VERBOSE>0: pprint(covars)

    # %% [markdown]
    # 2) Create a base config file:
    RULES_TWEAKED_ALL = []

    for eff_cys, eff_Xy, eff_cX  in EFFECTS_COMBO:
        assert len(eff_cys) == len(covs_con), f"Number of effects on label {len(eff_cys)} does not match the number of confounders {len(covs_con)}."

        if VERBOSE>0: 
            print(f"{'-'*100} \n Effect sizes: \n\t True --> Y = {eff_Xy}") 
            for i, eff_cy in enumerate(eff_cys):
                print(f"\t Cov{i+1} --> Y = {eff_cy}")
                print(f"\t Cov{i+1} --> G = {eff_cX}")

        ##### b) i) Define the 'true effect' rule of $L_dir \mapsto y$ (eff_Xy)
        rule_true = get_rule_for_cov(cov_name=lat_direct,  # the 'true' attribute is a generative parameter that is a continuous variable
                                    ci_states=tb.GENVARS[lat_direct].states.tolist(), 
                                    attr='lbl_y', attr_states_n=2,
                                    effect_size=eff_Xy, verbose=VERBOSE-1)

        rules = {lat_direct: rule_true}

        ##### b) ii) Define the other effects on y: $c \mapsto y$ (EFFECT_NOISE_TO_Y and eff_cy)
        # then the other cov-->y effects
        for ci in covs_lbl:
            effect_size = eff_cys[covs_con.index(ci)] if ci in covs_con else EFFECT_NOISE_TO_Y
            rule = get_rule_for_cov(cov_name=ci, 
                                    ci_states=covs[ci], 
                                    attr='lbl_y', attr_states_n=2,
                                    effect_size=effect_size, verbose=VERBOSE)
            rules.update({ci: rule})

        ##### b) iii) finally, the effects of c-->g (EFFECT_COV_TO_L)    
        for ci, attri in covs_to_lats.items():
            effect_size = eff_cX if ci in covs_con else EFFECT_COV_TO_L

            rule = get_rule_for_cov(cov_name=ci, 
                                    ci_states=covs[ci],
                                    attr=attri,
                                    attr_states_n=tb.GENVARS[attri].k,
                                    effect_size=effect_size,
                                    verbose=VERBOSE)

            if ci in covs_con: # then the ci is already in the rules dict
                for state in rules[ci]:
                    rules[ci][state].update(rule[state]) 
            else:
                rules.update({ci: rule})
        
        dataset_name = make_dataset_name(lat_direct, covs_con, 
                                        cX = eff_cX,
                                        cys = eff_cys, 
                                        Xy = eff_Xy,
                                        suffix = f"err{N_COVS_LBL-N_COVS_ENC}",
                                        effect_mul = EFFECT_MUL)

        RULES_TWEAKED_ALL.append([dataset_name, deepcopy(rules)])

    if VERBOSE>0: print(f"Creating dataset variations: \n {list(zip(*RULES_TWEAKED_ALL))[0]}")

    # %%
    # throw error when the keys of RULES_TWEAKED_ALL are not unique
    tweaked_names = sorted(list(zip(*RULES_TWEAKED_ALL))[0])
    assert tweaked_names == sorted(list(set(tweaked_names))), f"Dataset variation names are not unique! = {pprint(tweaked_names)}"

    # %%
    ##### Create config directory
    # debug mode always writes to a separate 'configs-debugmode/' dir, never the live 'configs/' --
    # OVERWRITE_EXISTING=True + debug mode's EFFECTS_COMBO=[EFFECTS_COMBO[0]] means a debug run can
    # land on whichever scenario currently happens to be first in EFFECTS_COMBO (this has already
    # happened once: a debug run silently overwrote a production scenario's live configs/*.py after
    # an unrelated EFFECTS_COMBO reordering, though the dataset/ output itself was safe since its
    # n=100 debug sample size never collides with a scenario's real n=5000 dataset dir). Config
    # filenames don't embed n_samples (unlike dataset dirs), so this was the one place actually at
    # risk -- isolating debug mode's config directory closes that off unconditionally, regardless of
    # whether the scenario it happens to land on already has production data or not.
    config_dirname = 'configs-debugmode' if DEBUG_MODE else 'configs'  # a folder to save all the configs
    if not os.path.exists(config_dirname):
        os.makedirs(config_dirname)

    # %% [markdown]
    # ## (2) Generate dataset with the configured associations (CA)
    bl_results = Parallel(
        n_jobs=1 if VERBOSE>1 else 20, verbose=VERBOSE)(
                            delayed(
                                gen_toybrains_dataset_parallel)(
                                    dataset, covars, rules,
                                    lat_direct, covs_con, covs_to_lats, covs_lbl,
                                    config_dirname) for dataset, rules in tqdm(RULES_TWEAKED_ALL))

    print(f"Dataset generation finished in {str(datetime.now()-start_time).rsplit('.', 1)[0]}s")




#########################################################################################################
#########################################################################################################

if __name__ == "__main__": 
    argparser = argparse.ArgumentParser(description='Generate Toybrains datasets with specified configurations.')
    argparser.add_argument('--debug', '-d', action='store_true', help='Run in debug mode with reduced sample size and verbosity.')
    args = argparser.parse_args()

    
    #####################################          CONFIGURATION          ###################################
    # Dataset generation settings
    VERBOSE = 0
    N_SAMPLES = 5000
    # test_all: kept as large as train so the n-sweep ablation (04_run_backend.py's EXPERIMENT_ABLATION_N,
    # up to n=5000) has genuine held-out samples to draw from instead of silently capping at a smaller size.
    N_SAMPLES_TEST = N_SAMPLES
    N_SAMPLES_TEST_OOD = N_SAMPLES//10 # each of the 8 OOD test-set variants -- doesn't need to be as large
    TEST_ON_OOD = True 
    GEN_IMAGES = True
    OVERWRITE_EXISTING = True
    GEN_BASELINES = True
    # Fixed seed for numpy, torch and random in THIS process: it makes the sampled covariates and their roles
    # (and therefore the scenario names) deterministic. In a full run (n_jobs=20) the per-scenario datasets are
    # generated in joblib worker processes, which are not seeded from here (ToyBrains' seed/seed_base options
    # are not used), so the sampled subjects/images of a re-generated dataset differ from the archived ones.
    RANDOM_SEED = 42
    if RANDOM_SEED is not None:
        np.random.seed(RANDOM_SEED)
        import torch
        torch.manual_seed(RANDOM_SEED)
        import random
        random.seed(RANDOM_SEED)

    BASELINE_MODELS = [('LR', {}), 
                    # ('LR', {'C':0.0001}), ('LR', {'C':0.0002}), ('LR', {'C':0.0005}), ('LR', {'C':0.001}), ('LR', {'penalty': None}),
                    # ('SVM', {})
                    ]
    BASELINE_METRICS = ['balanced_accuracy', 
                        'logodds_r2', 
                    #   'logodds_mae','logodds_mse'
                    #   'deviance', 'd2', 
                    ]

    ### Fix the covariates and label
    N_COVS = 100
    N_COVS_LBL = 5 # number of covariates influencing label (either as noise, confounders, or as mediators)
    N_COVS_ENC = 2 # number of covariates influencing both attributes and label (confounders)

    ### Configure the effects 
    # $p(y=1) = sigma(\beta.L_{dir} + \sum_{\forall c_k \in C^{con}} \gamma_i. L[\alpha.c_k] + \epsilon)$
    # effect of the true signal on the label # NOTE: the probability of the variable is (effect/(1+effect))
    # The 6 scenarios S1-S6 of the paper, one entry per scenario: ((beta_c1, beta_c2), beta_Xy, beta_cX).
    # The effect sizes were tuned (S1-S4 retuned, S5/S6 original values) so that the trained CNNs of every
    # scenario show a strict ground-truth dominance ordering of the pathways l_d / c1 / c2 at all five
    # architecture widths (adjacent gaps >= 10 percentage points; S4 at 4096-1024 misses this by 0.016 pp).
    # The comments give sigma(beta) in percent for (c1y, c2y, Xy), as encoded in the scenario names.
    # NOTE: the first entry is the scenario that the debug run (-d) generates.
    EFFECTS_COMBO = [
    # sigma (65%, 70%, 50%)  == S5
        ((0.6191, 0.8473), 0.0, 5),
    # sigma (50%, 78%, 85%)  == S1
        ((0.0, 1.2656664), 1.73465, 5),
    # sigma (65%, 85%, 65%)  == S6
        ((0.6191, 1.73465), 0.6191, 5),
    # sigma (55%, 90%, 80%)  == S3
        ((0.2007, 2.1972246), 1.3863, 5),
    # sigma (50%, 90%, 78%)  == S2
        ((0.0, 2.1972246), 1.2656664, 5),
    # sigma (68%, 50%, 75%)  == S4 (the scenario name says c1y067: int() truncation of 67.9999..% when
    # the name is built; the configured effect is 68%)
        ((0.7537718, 0.0), 1.0986123, 5),
    ]
    # \beta -> sigmoid(\beta) :{'50%': 0.0, '55%': 0.2007, '60%': 0.4055, '65%': 0.6191, '70%': 0.8473,
    # #                           '75%': 1.0987, '78%': 1.2656664, '80%': 1.3863, '85%': 1.73465, '90%': 2.1972}
    #     ((c1y, c2y), xy, 5)
    #     for c1y in [0.0, 0.2007, 0.4055, 0.6191, 0.8473, 1.0987, 1.3863, 1.73465, 2.1972]
    #     for c2y in [0.0, 0.2007, 0.4055, 0.6191, 0.8473, 1.0987, 1.3863, 1.73465, 2.1972]
    #     for xy in [0.0, 0.2007, 0.4055, 0.6191, 0.8473, 1.0987, 1.3863, 1.73465, 2.1972]
    # # HACK filter our duplicates from EFFECTS_COMBO
    # EFFECTS_COMBO = list(set(EFFECTS_COMBO))
    # # HACK filter our effect_combos if they are all < 0.75
    # EFFECTS_COMBO = [ec for ec in EFFECTS_COMBO if (ec[0] >= 0.75 or ec[1][0] >= 0.75 or ec[1][1] >= 0.75)]
    # # HACK filter our effect_combos if they are all > 1.5 # A sigmoid can have an approx. linear relationship when \beta is between [0.0, 1.0] with (lin function 0.23\beta+0.5)
    # EFFECTS_COMBO = [ec for ec in EFFECTS_COMBO if (ec[0] <= 1.5 and ec[1][0] <= 1.5 and ec[1][1] <= 1.5)]
    # fix the effects of noise
    EFFECT_NOISE_TO_Y = 0.5 #  the effect of the error covariates on the label (e-->y effect)
    EFFECT_COV_TO_L = 5 # c_k-->L_{indir} effect: keep it high so that it is deterministic

    # force dtype of the confounder to be either continuous or categorical binary or categorical multiclass
    # ICON EXP HACK: force first confounder to be continuous and second one to be binary categorical
    def CON_TYPE_SHOULD_BE(cons):
        first_cat2 = ('cat2' in cons[0]) 
        second_cont = ('cont' in cons[1])
        return first_cat2 and second_cont # use only cont and cat2 for comparability with CAV methods

    # CON_TYPE_SHOULD_BE = lambda con: 'cont' in con # use only cont data (for proof estimation)
    # # CON_TYPE_SHOULD_BE = lambda con: ('cat' in con) and (int(con.split('_')[-1].replace('cat',''))==2)
    # # CON_TYPE_SHOULD_BE = lambda con: ('cat' in con) and (int(con.split('_')[-1].replace('cat',''))>2)
    LDIR_TYPE_SHOULD_BE: lambda ldir: 'int' in ldir # don't use categorical latents for direct latents (for proof estimation)
    LINDIR_TYPE_SHOULD_BE = lambda ldir: 'int' not in ldir # don't use categorical latents for indirect latents (for proof estimation)

    # in debug mode, use a small number of samples and only one effect config
    DEBUG_MODE = args.debug
    if DEBUG_MODE:
        print("[DEBUG] Running in debug mode...")
        N_SAMPLES = 100
        N_SAMPLES_TEST = N_SAMPLES
        N_SAMPLES_TEST_OOD = N_SAMPLES//10
        VERBOSE = 3
        EFFECTS_COMBO = [EFFECTS_COMBO[0]]  # use only the first effect config
        # NOTE: images are still generated in debug mode -- a smoke test of the downstream
        # training/DeepRepViz/ICON pipeline needs real image files to run against.
        # Config files are written to 'configs-debugmode/' instead of 'configs/' (see main()) so this
        # can never overwrite a production scenario's live descriptor, whichever scenario happens to
        # be EFFECTS_COMBO[0] at the time.

    #########################################################################################################
    ##############################       Define HELPER FUNCS       ##########################################

    eff_to_proba = lambda z: exp(z)/(1+exp(z))
    proba_to_eff = lambda p: log(p/(1-p))
    # Reformulate the effect size as percentages before storing it in the dataset's name.
    EFFECT_MUL = lambda eff: int(eff_to_proba(eff)*100)

    def gen_toybrains_dataset_parallel(dataset_name, covars, rules,
                                    lat_direct, covs_con, covs_to_lats, covs_lbl,
                                    config_dirname='configs',
                                    n_samples=N_SAMPLES, n_samples_test=N_SAMPLES_TEST,
                                    n_samples_test_ood=N_SAMPLES_TEST_OOD, test_on_ood=TEST_ON_OOD,
                                    gen_baselines=GEN_BASELINES,
                                    baseline_models=BASELINE_MODELS, baseline_metrics=BASELINE_METRICS, 
                                    gen_images=GEN_IMAGES):
        
        config_fname = f'{config_dirname}/{dataset_name}.py'
        print(f'Creating dataset with config file {config_fname}')

        # ToyBrains writes the config file of every split and imports it right away by module name. A stale
        # directory listing in Python's import cache can then hide the new file ('No module named ...'), which
        # happens in debug mode where a split takes < 1 s. Invalidate the caches before every import
        # (done here, as this function runs inside the joblib worker that does the imports).
        import importlib
        if not getattr(importlib.import_module, '_fresh', False):
            _import_module = importlib.import_module
            def _fresh_import_module(name, package=None):
                importlib.invalidate_caches()
                return _import_module(name, package)
            _fresh_import_module._fresh = True
            importlib.import_module = _fresh_import_module

        bl_result = gen_toybrains_dataset(
                            config_fname, covars, rules, 
                            config_write_kwargs= {"LATENTS_DIRECT"  : [lat_direct], 
                                                "CONFOUNDERS"       : covs_con, 
                                                "MEDIATORS"         : [],
                                                "COV_TO_LATENTS"    : covs_to_lats,
                                                "COV_TO_LABEL"      : covs_lbl,
                                                },
                            return_baseline_results=gen_baselines,
                            baseline_models=baseline_models,
                            baseline_metrics=baseline_metrics,
                            n_samples=n_samples,
                            n_samples_test=n_samples_test, n_samples_test_ood=n_samples_test_ood if test_on_ood else 0,
                            gen_images=gen_images,
                            verbose=VERBOSE,
                            n_jobs=-1,
                            overwrite_existing=OVERWRITE_EXISTING)
        return bl_result

    main()