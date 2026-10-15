import os
from os.path import join, dirname, abspath
import sys
import torch.optim as optim
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

ICON_DIR = abspath(join(dirname(__file__), '../../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
DATASET_DIR = abspath(join(dirname(__file__), '../dataset/'))
DATASET_TEST_DIR = abspath(join(dirname(__file__), '../dataset/test/'))
from icon_utils.DLpipe_models import SFCN
from icon_utils.DLpipe_transforms import SagittalFlip, CoronalFlip, SagittalTranslate, CoronalTranslate, AxialTranslate


class Config:
    H5_FILE      = join(DATASET_DIR,      "ukbb-n10k_age.h5")
    H5_HOLD_FILE = join(DATASET_TEST_DIR, "ukbb-n5k_age-non-healthy.h5")
    LABEL        = "age"
    MODEL_NAME   = "SFCN"
    MODEL_SETTING = dict(
        model_class=SFCN,
        model_params=dict(
            task_type='regression', out_classes=1,
            debug_print=False,
            dropout=True,
        ),
        lightning_model_params=dict(
            task_type='regression',
            optimizer=optim.Adam,
            optimizer_params=dict(lr=0.00154777747387465, weight_decay=2.7384131262131347e-08),
            scheduler=optim.lr_scheduler.ReduceLROnPlateau,
            scheduler_params=dict(mode='min', factor=0.75, patience=2),
        ),
        lightning_trainer_params=dict(max_epochs=150),
        dataloader_params=dict(
            x_transforms=[SagittalFlip(), CoronalFlip(), SagittalTranslate(), CoronalTranslate(), AxialTranslate()],
        ),
        batch_size=32, num_workers=8,
        rescale_y=True,
        callbacks=[EarlyStopping(monitor="loss_val", mode="min", patience=15)],
        # keep save_top_k=-1 for age regression (intentional: save all improving checkpoints)
        ckpt_callback_kwargs=dict(
            monitor="loss_val", mode="min", save_top_k=-1,
            filename='{epoch}-{MeanAbsoluteError_val:.2f}',
        ),
    )
    # Seed of the CV split (StratifiedKFold(shuffle=True, random_state=RAND_STATE), identical for all trials); the model
    # initialisation of trial k uses RAND_STATE + k. NOTE: the snapshots reported in the paper were trained with
    # RAND_STATE = None (unseeded: the trials are then independent random splits that overlap), so a re-run with the
    # seed below reproduces the protocol but not the exact numbers.
    RAND_STATE    = 2000
    N_MAX_SAMPLES = None
    HOOK_LAYERS   = [0, 2, 4, 5, 6, 7]
