"""LightningModule used to train and later re-load the ToyBrains CNNs (Experiment 1).

Purpose: wraps a ToyBrains `SimpleCNN` (from the ToyBrains library, v1.1.0) for binary classification of the
outcome `lbl_y`: binary cross-entropy on the logit, balanced accuracy (BAC) and D2 (deviance explained) as
metrics, Adam optimiser with `ReduceLROnPlateau` on `val_loss` (factor 0.75, patience 3). The learning rate
is passed in by 02_train.py from the config (see configs/_generate_train_configs.py).

Used by: 02_train.py (training), run_deeprepviz_logger.py / 03_extract_activations.py (loading the
checkpoints; DeepRepViz calls `_compute_loss_and_metrics`).
Inputs: none (class definition only; needs `utils.DLutils` and `utils.metrics` of the ToyBrains library,
located through $TOYBRAINS_DIR, default <repo>/external/toybrains).
Outputs: none. Checkpoints written with this class contain its hyper-parameters (the pickled network
included), so loading them requires the same class and the same ToyBrains version (v1.1.0).
"""
# standard python packages
import os, sys
from os.path import dirname, abspath, join
from glob import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import random
import math
from joblib import Parallel, delayed  
from copy import copy, deepcopy
from tqdm import tqdm
import argparse
from datetime import datetime
import re
# pytorch
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import torchmetrics
from torchvision import transforms
# pytorch lightning
import lightning as L

# import the ToyBrains library (v1.1.0): location from $TOYBRAINS_DIR, default <repo>/external/toybrains
# (its top-level package is called `utils`, hence TOYBRAINS_DIR is put on sys.path)
TOYBRAINS_DIR = os.environ.get('TOYBRAINS_DIR') or abspath(join(dirname(abspath(__file__)), '../../external/toybrains'))
if TOYBRAINS_DIR not in sys.path: sys.path.append(TOYBRAINS_DIR)
from utils.DLutils import D2metric
from utils.metrics import deviance
###############################################################################
####################       LIGHTNING trainer    ###############################
###############################################################################


class LightningModel(L.LightningModule):
    
    def __init__(self, model, learning_rate,
                 task="binary", num_classes=1):
        '''LightningModule that receives a PyTorch model as input'''
        super().__init__()
        self.save_hyperparameters() # save all args of the model. Useful when loading the model later with load_from_checkpoint
        self.learning_rate = learning_rate
        self.model = model
        self.num_classes = num_classes
        # self.metric_acc = torchmetrics.Accuracy(task=task, num_classes=num_classes) 
        self._metric_spec = torchmetrics.Specificity(task=task, num_classes=num_classes)
        self._metric_recall = torchmetrics.Recall(task=task, num_classes=num_classes)
        self.metric_D2 = D2metric() 

    def forward(self, x):
        return self.model(x)

    def _compute_loss_and_metrics(self, true_labels, logits):
        """Factored out of _shared_step() so that DeepRepViz (icon_utils/deeprepviz/DeepRepViz.py)
        can call it directly on raw model output (label, logits) collected during its own forward
        pass -- this is the interface DeepRepViz.on_save_checkpoint() expects
        (`model_hooked._compute_loss_and_metrics(labels, preds)`), the same as
        icon_utils/DLpipe_lightningmodel.py's LightningModel used by the neuroimaging experiment."""
        # compute all metrics on the predictions
        if self.num_classes==1:
            logits = torch.squeeze(logits, dim=-1)
            true_labels = true_labels.to(torch.float32)
            # print(logits.shape, true_labels.shape)
            loss = F.binary_cross_entropy_with_logits(logits, true_labels)
            predicted_labels = torch.sigmoid(logits)>0.5

        else:
            loss = F.cross_entropy(logits, true_labels)
            predicted_labels = torch.argmax(logits, dim=1)
        # acc = self.metric_acc(predicted_labels, true_labels)
        # calculate balanced accuracy
        spec = self._metric_spec(predicted_labels, true_labels)
        recall = self._metric_recall(predicted_labels, true_labels)
        BAC = (spec+recall)/2
        D2 = self.metric_D2(logits, true_labels)
        y_pred_probas = torch.softmax(logits, dim=-1)
        # Deviance = deviance(y=true_labels.cpu().detach().numpy(),
        #                     y_pred=y_pred_probas.cpu().detach().numpy()
        #                     )
        metrics = {'loss':loss, 'BAC':BAC, 'D2':D2} #, 'Deviance':Deviance}
        return true_labels, logits, metrics

    def _shared_step(self, batch):
        features, true_labels = batch
        logits = self(features)
        return self._compute_loss_and_metrics(true_labels, logits)

    def training_step(self, batch, batch_idx):
        labels, preds, metrics = self._shared_step(batch)
        # append 'train_' to every key
        log_metrics = {'train_'+k:v for k,v in metrics.items()}
        self.log_dict(log_metrics,
                      prog_bar=True, 
                      on_epoch=True, on_step=False)
        return log_metrics['train_loss']

    def validation_step(self, batch, batch_idx):
        labels, preds, metrics = self._shared_step(batch)
        # append 'val_' to every key
        log_metrics = {'val_'+k:v for k,v in metrics.items()}
        self.log_dict(log_metrics,
                      prog_bar=True, 
                      on_epoch=True, on_step=False)
        return labels, preds

    def test_step(self, batch, batch_idx):
        labels, preds, metrics = self._shared_step(batch)
        # append 'val_' to every key
        log_metrics = {'test_'+k:v for k,v in metrics.items()}
        self.log_dict(log_metrics,
                      prog_bar=True, 
                      on_epoch=True, on_step=False)
        return labels, preds
        
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        # DeepRepViz returns ids and the normal batch outputs as tuples
        ids, batch = batch
        true_labels, logits, metrics = self._shared_step(batch)
        return ids, true_labels, logits, metrics

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', 
                                                         factor=0.75, patience=3)
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": sch,
                "monitor": "val_loss",
                "interval": "epoch", # default
                "frequency": 1, # default
            },
        }