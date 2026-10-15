import os
from os.path import join, dirname, abspath, basename
import sys
import torch.optim as optim
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

ICON_DIR = abspath(join(dirname(__file__), '../../../'))
if ICON_DIR not in sys.path: sys.path.append(ICON_DIR)
DATASET_DIR = abspath(join(dirname(__file__), '../dataset/'))
DATASET_TEST_DIR = abspath(join(dirname(__file__), '../dataset/test/'))
from icon_utils.DLpipe_models import ResNet18
from icon_utils.DLpipe_transforms import SagittalFlip, CoronalFlip, SagittalTranslate, CoronalTranslate, AxialTranslate


class Config:
    H5_FILE      = join(DATASET_DIR,      "ukbb-n8k_alc-sex-r23.h5")
    H5_HOLD_FILE = join(DATASET_TEST_DIR, "ukbb-n8k_alc-sex-r23.h5")
    LABEL        = "alc"
    MODEL_NAME   = "ResNet18"
    MODEL_SETTING = dict(
        model_class=ResNet18,
        model_params=dict(
            out_classes=1,
            task_type='classif_binary',
            freeze_feature_extractor=False,
            pretrained_model=os.path.join(ICON_DIR, 'icon_utils/pretrained_models/r3d18_KM_200ep.pth'),
            debug_print=False,
        ),
        lightning_model_params=dict(
            optimizer=optim.Adam,
            optimizer_params=dict(lr=1.0933406535705531e-05, weight_decay=2.7357643428203643e-06),
            scheduler=optim.lr_scheduler.ReduceLROnPlateau,
            scheduler_params=dict(mode='min', factor=0.75, patience=3),
        ),
        lightning_trainer_params=dict(max_epochs=120),
        dataloader_params=dict(
            x_transforms=[SagittalFlip(), CoronalFlip(), SagittalTranslate(), CoronalTranslate(), AxialTranslate()],
        ),
        batch_size=32, num_workers=8,
        callbacks=[EarlyStopping(monitor="loss_val", mode="min", patience=15)],
        ckpt_callback_kwargs=dict(
            monitor="loss_val", mode="min", save_top_k=1, save_last=False,
            filename='{epoch}-{loss_val:.2f}',
        ),
    )
    # Seed of the CV split (StratifiedKFold(shuffle=True, random_state=RAND_STATE), identical for all trials); the model
    # initialisation of trial k uses RAND_STATE + k. NOTE: the snapshots reported in the paper were trained with
    # RAND_STATE = None (unseeded: the trials are then independent random splits that overlap), so a re-run with the
    # seed below reproduces the protocol but not the exact numbers.
    RAND_STATE    = 2030
    N_MAX_SAMPLES = None
    HOOK_LAYERS   = [0, 4, 9, 14, 19, 20]
