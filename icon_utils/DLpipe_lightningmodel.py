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
from torch.nn import init
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch import optim
import torchmetrics
from torchvision import transforms
# pytorch lightning
import lightning as L


####################       LIGHTNING  helpers    ###############################
###############################################################################
####################       LIGHTNING trainer    ###############################
###############################################################################


class LightningModel(L.LightningModule):
    
    def __init__(self, model, 
                 optimizer= optim.Adam,
                 optimizer_params=dict(lr=1e-3, weight_decay=1e-4),
                 scheduler= optim.lr_scheduler.ReduceLROnPlateau,
                 scheduler_params=dict(mode='min', 
                                       factor=0.75, 
                                       patience=3),
                 task_type="classif_binary", num_classes=1,
                 y_transform_fn=None, # function used to transform the labels, e.g. StandardScaler() or MinMaxScaler()
                 ):
        '''LightningModule that receives a PyTorch model as input'''
        super().__init__()
        self.save_hyperparameters(ignore=['model']) # save all args of the model. Useful when loading the model later with load_from_checkpoint
        # Training settings
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.scheduler = scheduler
        self.scheduler_params = scheduler_params
        self.y_transform_fn = y_transform_fn
        # Model 
        self.model = model
        self.task_type = task_type
        self.num_classes = num_classes

        # Metrics
        self.metrics = []
        if "classif" in self.task_type:
            task = 'binary' if self.num_classes<=2 else 'multiclass'
            num_classes = 2 if self.num_classes<=2 else self.num_classes
            self._metric_acc = torchmetrics.Accuracy(task=task, num_classes=num_classes) # must explicitly declare metrics as a self.object for pytorch lightning to log them and assign them to the gpu device
            self._metric_spec = torchmetrics.Specificity(task=task, num_classes=num_classes)
            self._metric_rec = torchmetrics.Recall(task=task, num_classes=num_classes)
            self.metrics.extend([self._metric_acc, self._metric_spec, self._metric_rec])
        else: # regression
            self._metric_mae = torchmetrics.MeanAbsoluteError()
            self._metric_r2 = torchmetrics.R2Score()
            # self._metric_mse = torchmetrics.MeanSquaredError()
            self.metrics.extend([self._metric_r2, self._metric_mae]) #, self._metric_mse])

    def forward(self, x):
        return self.model(x)


    def _compute_loss_and_metrics(self, y_true, y_pred):
        if "classif" in self.task_type:
            y_true = y_true.long()
            if self.num_classes==1:
                logits = torch.squeeze(y_pred, dim=-1) # TODO check
                y_true = y_true.to(torch.float32)
                # print(logits.shape, y_true.shape)
                loss = F.binary_cross_entropy_with_logits(logits, y_true)
                y_pred = torch.sigmoid(logits)>0.5
            else:
                logits = y_pred.float() 
                loss = F.cross_entropy(logits, y_true)
                y_pred = torch.argmax(logits, dim=1)
                # y_pred_probas = torch.softmax(logits, dim=-1)

        elif self.task_type == "regression":
            y_true = y_true.float()
            y_pred = y_pred.reshape_as(y_true).float() # for regression we return the features as predictions
            loss = F.mse_loss(y_pred, y_true)
            # dummy hack since there is no logit in regression 
            logits = y_pred

        # compute Metrics on the predictions
        metrics_scores = {'loss': loss}
        for metric in self.metrics:
            # if the metric is MeanAbsoluteError, then we can to inverse transform the labels and preds to the original scale 
            # this allows us to directly interpret the MAE as error in years 
            if isinstance(metric, (torchmetrics.MeanAbsoluteError, torchmetrics.MeanSquaredError)) and (self.y_transform_fn is not None):
                y_pred_og = torch.tensor(self.y_transform_fn.inverse_transform(y_pred.cpu().detach().numpy().reshape(-1, 1))).squeeze(-1).float()
                y_true_og = torch.tensor(self.y_transform_fn.inverse_transform(y_true.cpu().detach().numpy().reshape(-1, 1))).squeeze(-1).float()
                metric_score = metric(y_pred_og, y_true_og)
            else:
                metric_score = metric(y_pred, y_true)
                # R2Score force negatives scores to >=0
                if isinstance(metric, torchmetrics.R2Score):
                    metric_score = torch.clamp(metric_score, min=0.0)
                    
            metrics_scores[metric.__class__.__name__] = metric_score

        return y_true, logits, metrics_scores


    def _shared_step(self, batch):
        X, y_true = batch
        # forward pass
        y_pred = self(X) 
        return self._compute_loss_and_metrics(y_true, y_pred)


    def training_step(self, batch, batch_idx):
        labels, preds, metrics = self._shared_step(batch)
        # suffix '_tr' to every metric key
        log_metrics = {k+'_tr':v for k,v in metrics.items()}
        self.log_dict(log_metrics,
                      prog_bar=True, 
                      on_epoch=True, on_step=False)
        return log_metrics['loss_tr']

    def validation_step(self, batch, batch_idx):
        labels, preds, metrics = self._shared_step(batch)
        # suffix '_val' to every metric key
        log_metrics = {k+'_val':v for k,v in metrics.items()}
        self.log_dict(log_metrics,
                      prog_bar=True, 
                      on_epoch=True, on_step=False)
        return labels, preds

    def test_step(self, batch, batch_idx):
        labels, preds, metrics = self._shared_step(batch)
        # suffix '_test' to every metric key
        log_metrics = {k+'_test':v for k,v in metrics.items()}
        self.log_dict(log_metrics,
                      prog_bar=True, 
                      on_epoch=True, on_step=False)
        return labels, preds
        
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        # DeepRepViz returns ids and the normal batch outputs as tuples
        ids, batch = batch
        y_true, logits, metrics = self._shared_step(batch)
        return ids, y_true, logits, metrics

    def configure_optimizers(self):
        opt = self.optimizer(self.parameters(), **self.optimizer_params)
        # if scheduler is not None:
        if self.scheduler is not None:
            sch = self.scheduler(opt, **self.scheduler_params)
            # if the scheduler is ReduceLROnPlateau, then it needs to be monitored
            if isinstance(sch, optim.lr_scheduler.ReduceLROnPlateau):
                return {
                    "optimizer": opt,
                    "lr_scheduler": {
                        "scheduler": sch,
                        "monitor": "loss_val",
                        "interval": "epoch", # default
                        "frequency": 1, # default
                    },}
            else:
                # if the scheduler is not ReduceLROnPlateau, then it can be returned without monitor settings
                return [opt], [sch]
        else:
            return opt

    def get_progress_bar_dict(self):
        tqdm_dict = super().get_progress_bar_dict()
        tqdm_dict.pop("v_num", None)
        return tqdm_dict


    # def on_train_batch_end(self, outputs, batch, batch_idx):
    #     for name, param in self.named_parameters():
    #         if param.grad is None:
    #             print(f"{name} has NO grad")

    ### manually print train and val metrics at the end of each epoch
    def on_validation_epoch_end(self):
        val_metrics = ''
        train_metrics = ''
        for k, v in self.trainer.callback_metrics.items():
            if k.endswith("_val"):
                val_metrics += f'{k}: {v:.4f} | '
            elif k.endswith("_tr"):
                train_metrics += f'{k}: {v:.4f} | '
        print(f"\n[Epoch {self.current_epoch}] || {val_metrics} || {train_metrics}", flush=True)