# License: Apache 2.0
# standard python packages
import os, sys, shutil, time
from os.path import join, abspath
from glob import glob
import ast
import numpy as np
import pandas as pd
# import h5py
import random
from copy import deepcopy
from einops import rearrange
import statsmodels.api as sm
import warnings
from tqdm import tqdm
import json
import h5py 

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
# from torch.utils.tensorboard.writer import SummaryWriter
# from torch.utils.tensorboard._embedding import make_tsv

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch.loggers.logger import Logger, rank_zero_experiment
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
from lightning.pytorch.utilities import rank_zero_only
from lightning.pytorch.callbacks import Callback    

def get_all_model_layers(module: torch.nn.Module, name=''):
    """
    Recursively get all children layers with trainable parameters
    from the architecture as a flat list

    PARAMETER
    --------
    module : torch.nn.module()

    RETURN
    ------
    layers : list
        list of all layers; element is a torch.nn.module
    """
    layers_list = []
    children = tuple(module.named_children())
    # if a layer has no more children module then this is
    # the child layer which we need.
    if (len(children)==0) and (
        # Exclude activation functions & BatchNorm layers
        len(list(module.parameters()))>0) and (
        not isinstance(module, nn.modules.batchnorm._BatchNorm)):
        # return layer name and the layer object as a tuple
        return [(name, module)]
    else:
       # recurse from child to children until we get to the last child
        for name, child in children:
            try:
                layers_list.extend(get_all_model_layers(child, name))
            except TypeError:
                layers_list.append(get_all_model_layers(child, name))
    # rename layers to have unique numbers
    layers_list = [(i, layer_obj) for i,(child_idx, layer_obj) in enumerate(layers_list)]

    return layers_list

def _reshape_acts(act):
    """
    Reshape the input activations into a list shape.
    https://einops.rocks/1-einops-basics/
    """
    shape_dict = {
                    5 : 'b c h w d -> b (c h w d)',
                    4 : 'b c h w -> b (c h w)',
                    3 : 'b h w -> b (h w)',
                    2 : 'b h -> b (h)',
                    1 : 'b -> b'
                    }
    if act.ndim > 5:
        raise ValueError(f"Activation tensor is expected to be less than 6 dimensions (b c h w d), but it is {act.ndim}.")
    act = rearrange(act, shape_dict[act.ndim])
    return act

def get_param_count(module: torch.nn.Module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def create_dataloader(dataloader_class, dataloader_kwargs,
                      expected_IDs, expected_labels=None):
        """Returns an instance of the dataloader such that it also provides the ID along with X,y when __getitem__() is called"""
        # perform some sanity checks on the provided dataloader
        dataloader_dummy = dataloader_class(**dataloader_kwargs)
        assert len(dataloader_dummy) == len(expected_IDs)
        labels_gen = np.array([dataloader_dummy[i][-1] for i in range(len(dataloader_dummy))])
        # cross check that the dataloader y matches with the conf_table
        if expected_labels is not None:
            expected_labels = np.array(expected_labels).flatten()
            assert np.allclose(labels_gen, expected_labels, atol=1e-3), f"the labels in the conf_table and the ones generated \
by the dataloader match at {np.isclose(labels_gen, expected_labels, atol=1e-3).sum()}/{len(expected_labels)} instances.\
Expected labels[[0,1,2]]: {expected_labels[[0,1,2]]}, but got {labels_gen[[0,1,2]]} from the dataloader."

        class DatasetWithID(dataloader_class):
            def __init__(self, IDs, **dataloader_kwargs):
                super().__init__(**dataloader_kwargs)
                self.IDs = IDs

            def __getitem__(self, idx):
                X_y = super().__getitem__(idx)
                i = self.IDs[idx]
                return i,X_y

        dataset = DatasetWithID(IDs=expected_IDs,
                                **dataloader_kwargs)
        return dataset

##########################    end of helper functions   ####################################

################################      Main Class      ######################################

class DeepRepViz(Callback):
    def __init__(self, dataloader_class,
                 datasets_kwargs,
                 hook_layers=[-1], also_grads=False,
                 batch_size=128, num_workers=8,
                 save_last_layer_weights=False,
                 best_ckpt_by=None, best_ckpt_metric_should_be='min',
                 log_testdata_too=True,
                 save_acts=True, save_grads=False,
                 save_acts_for_tensorboard=False,
                 activation_transform=None,
                 verbose=0):
        '''
        dataloader_class(**dataloader_kwargs) should return all data points as X,y on which we want
        to generate DeepRepViz logs.
        expected_IDs: the IDs of the subjects in the dataset in the order that they are expected
        to be returned by the dataloader.
        expected_labels: the labels of the subjects in the dataset in the order that they are expected
        to be returned by the dataloader.
        '''
        self.verbose = verbose
        self.activation_transform = activation_transform

        ### prepare all the provided dataloaders
        self.dataloaders = {}
        dfs_data = []
        for datasplit, dataset_kwargs in datasets_kwargs.items():
            dataset_kwargs = self._check_dataset_kwargs(dataset_kwargs, split=datasplit)
            dataloader = create_dataloader(dataloader_class,
                                            dataloader_kwargs=dataset_kwargs["dataloader_kwargs"],
                                            expected_IDs=dataset_kwargs["expected_IDs"],
                                            expected_labels=dataset_kwargs["expected_labels"])
            self.dataloaders.update({datasplit: dataloader})

            # save all the provided data IDs,labels, splits in a table to store in the deeprepvizlog folder later
            df_data = pd.DataFrame({"IDs"    : dataset_kwargs["expected_IDs"],
                                    "datasplit": dataset_kwargs["datasplit"],
                                    "labels"   : dataset_kwargs["expected_labels"]
                                    })
            dfs_data.append(df_data)

        self.df_data = pd.concat(dfs_data) if len(dfs_data) > 1 else dfs_data[0]

        ### store all DeepRepViz results in a dict for each checkpoint
        # Save the IDs and labels in the global log
        self.deeprepvizlog = {**self.df_data.to_dict(orient='list'),
                              "checkpoints" : []}
        # if user requests to hook the input data X, do it separately in another array before passing X through the model
        self.hook_input = False
        self.input_X = []
        for layer_name in hook_layers:
            if isinstance(layer_name, str) and (layer_name.lower() == 'input' or layer_name.lower() == 'x'):
                self.hook_input = True
                hook_layers.remove(layer_name)
                
        self.hook_layers=hook_layers
        if not self.hook_layers: print(f"[WARN][DeepRepViz] No layers have been hooked")
        self.also_grads = also_grads
        self.hooked_layers = []
        self._reset_hooked_vals([])
        self.verbose = verbose
        self.drvlog_dir = None
        self.ckpt_idx = 0

        self.save_last_layer_weights = save_last_layer_weights # TODO remove this feature completely as the whole model is saved in checkpoints/ folder
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.save_acts = save_acts # save the activations as tensors.h5 in the deeprepvizlog folder
        self.save_acts_for_tensorboard = save_acts_for_tensorboard if save_acts else False
        self.save_grads = save_grads # save the gradients as gradients.h5 in the deeprepvizlog folder

        self.best_ckpt_by = best_ckpt_by
        self.best_ckpt_metric_should_be = best_ckpt_metric_should_be
        assert self.best_ckpt_metric_should_be in ['min', 'max'], "best_ckpt_metric_should_be should be either 'min' or 'max'"
        self.previous_best_ckpt_score = 0 if self.best_ckpt_metric_should_be=='max' else np.inf

        self.log_testdata_too = log_testdata_too

    def _check_dataset_kwargs(self, dataset_kwargs, split='train'):
        # check all necessary keys are provided
        for k in ["dataloader_kwargs","expected_IDs", "expected_labels"]:
            assert k in dataset_kwargs, f"{k} should be provided for the train dataset in dataset_kwargs"
        assert len(dataset_kwargs["expected_IDs"]) == len(dataset_kwargs["expected_labels"]), f"\
For split={split}, the len(expected_IDs)={len(dataset_kwargs['expected_IDs'])} != len(expected_labels)={len(dataset_kwargs['expected_labels'])}"
        
        # prepare the datasplit names
        dataset_kwargs["datasplit"] = len(dataset_kwargs["expected_IDs"])*[split]
        
        return dataset_kwargs



    def reset(self):
        '''Reset all states of the DeepRepViz callback'''
        self.drvlog_dir = None
        self.ckpt_idx = 0
        self.previous_best_ckpt_score = 0 if self.best_ckpt_metric_should_be=='max' else np.inf
        self._reset_hooked_vals(self.hooked_layers)
        self.deeprepvizlog = {**self.df_data.to_dict(orient='list'),
                              "checkpoints" : []}
    
################################    hook functions    ######################################

    def apply_hook(self, model, hook_layers=[-1], also_grads=False):
        ''' Set a deeprepviz hook to read the activations from the
        specific layer of the model and return the hooked model'''
    
        layers = get_all_model_layers(model)
        self._layer_shortname = {}
        self.hooked_layers = []
        for hook_layer in hook_layers:
            # if layer name is given then iterate from the last and select the first layername that matches
            if isinstance(hook_layer, str):
                for layer in layers[::-1]:
                    if hook_layer.lower() == layer[0].lower():
                        # set the retain_grad=True to save the gradients for the hooked layer
                        if also_grads: layer.retain_grad()
                        self.hooked_layers.append(layer)
                if len(self.hooked_layers)==0:
                    raise ValueError(
                        f"[Error] Requested layer name '{hook_layer}' doesn't exist in the model.\
    Existing layers in the model (name, Module): \n{layers}")
            # if layer index is given then get the layer by index
            else:
                self.hooked_layers.append(layers[hook_layer])

        if self.verbose: print(f"[DeepRepViz] Applying DeepRepViz hooks to model '{model.__class__.__name__}' \
at the output of the following layers:")
        for hooked_layer_idx, hooked_layer_obj in self.hooked_layers:
            # apply hook (src references: https://pytorch.org/docs/stable/generated/torch.nn.modules.module.register_module_forward_hook.html)
            hooked_layer_obj.register_forward_hook(self._hook_fn)
            if also_grads: # to also save gradients, use an additional backward hook
                hooked_layer_obj.register_full_backward_hook(self._hook_grads_fn)

            # save a mapping of the layer object str to the user provided layer name for _hook_fn
            self._layer_shortname[str(hooked_layer_obj)] = hooked_layer_idx
            if self.verbose: print(f"\tLayer (idx= {hooked_layer_idx}): {hooked_layer_obj}\
\tn(params): {get_param_count(hooked_layer_obj)}")
        
        self._reset_hooked_vals(self.hooked_layers)
#         print(f'[D] apply_hook. self.hook_layers = {self.hook_layers} \t\
#  self.hooked_layers = {self.hooked_layers} \t self._layer_shortname = {self._layer_shortname} \t \
#  self.acts.keys() = {list(self.acts.keys())} \t self.weights.keys() = {list(self.weights.keys())} \t self.biases.keys() = {list(self.biases.keys())}')
        return model

    # define the hook function
    def _hook_fn(self, layer, inp, out):
        layer_idx = self._layer_shortname[str(layer)]
        if self.verbose>2: print(f'[DeepRepViz] Forward hook triggered (activations) at layer_idx={layer_idx} with input.shape={inp[0].shape} and output.shape={out.shape}')
        # get the input activations of all data points
        acts = out.detach().float().cpu()
        if self.activation_transform is not None:
            acts = self.activation_transform(acts)
        # print(f"[D] act append at layer_idx= {layer_idx}, acts.shape = {acts.shape}, acts.reshaped.shape = {_reshape_acts(acts).shape}")
        self.acts[layer_idx].extend(_reshape_acts(acts))

        # if it is the last layer, get the weights and biases of the hooked layer and store them just once
        if self.save_last_layer_weights:
            if layer_idx == self.hooked_layers[-1][0]:
                if len(self.weights[layer_idx])==0:
                    self.weights[layer_idx] = layer.state_dict()['weight'].detach().float().cpu()
                    if 'bias' in layer.state_dict():
                        self.biases[layer_idx] = layer.state_dict()['bias'].detach().float().cpu()
        
    def _hook_grads_fn(self, layer, grad_inp, grad_out):
        ''' Hook the output activations but don't detach them from the graph.''' 
        # grad_inp = grad_inp[0].detach().float().cpu()
        # .clone() is required: grad_out can alias a reused autograd backward buffer, so without
        # it every appended per-sample gradient ends up referencing the same overwritten memory
        # once later samples are processed (unlike the forward hook, whose `out` is a freshly
        # allocated tensor each call and needs no clone).
        grad_out = grad_out[0].detach().clone().float().cpu()
        layer_idx = self._layer_shortname[str(layer)]
        if self.verbose>2: print(f'[DeepRepViz] Backward hook triggered (gradients) at layer_idx={layer_idx}\
 with grad_inp.shape={grad_inp[0].shape} and grad_out.shape={grad_out.shape}')
        self.grads[layer_idx].extend(_reshape_acts(grad_out))


    def _reset_hooked_vals(self, layer_tuples):
        # reset/initialize the lists that save model activations using the forward hook fn
        self.acts    = {li:[] for li,_ in layer_tuples}
        self.grads   = {li:[] for li,_ in layer_tuples}
        self.input_X = [] # if hook_input is True, this will save the input X activations

        if len(layer_tuples)>0 and self.save_last_layer_weights:
            # only save the weights and biases of the last layer
            last_layer = layer_tuples[-1][0]
            self.weights = {last_layer:[]}
            self.biases  = {last_layer:[]}
        else:
            self.weights = {}
            self.biases  = {}
            

##################################   Main callback functions     ######################################

    def on_save_checkpoint(self, trainer, pl_module, checkpoint, ckpt_name=None):
        '''everytime a check point is called (either by a ModelCheckpoint callback or the EarlyStopping callback) run the DeepRepViz inference and save states in the same folder.'''
        ckpt_name = f"epoch={checkpoint['epoch']}-step={checkpoint['global_step']}" if ckpt_name is None else ckpt_name

        # if the best_ckpt_by is provided save checkpoints as 'best_checkpoint' so that in the end only one ckpt is saved to reduce memory usage
        ckpt_folder_name = 'best_checkpoint' if self.best_ckpt_by is not None else ckpt_name
        if self.verbose>0: print(f"[DeepRepViz] Creating snapshot at {ckpt_name}")
        model_ckpt_callbacks = [checkpoint['callbacks'][k] for k in checkpoint['callbacks'] if 'ModelCheckpoint' in k]
        assert len(model_ckpt_callbacks)>0, "DeepRepViz only works when the ModelCheckpoint callback is enabled. Ensure that `enable_checkpointing=True` when calling the pytorch lightning Trainer()."
        
        # use the the same folder to store DeepRepViz logs as the ModelCheckpoint
        if self.drvlog_dir is None:
            self.drvlog_dir = model_ckpt_callbacks[0]['dirpath'].replace('checkpoints', 'deeprepvizlog')
#             # if the drvlog_dir is already populated with a previous run then delete all the contents and print a warning
#             if os.path.isdir(self.drvlog_dir) and len(os.listdir(self.drvlog_dir))>0:
#                 print(f"[WARN][DeepRepViz] log folder already exists at {self.drvlog_dir}. \
# All the log contents will be deleted and overwritten.")
#                 shutil.rmtree(self.drvlog_dir)
            # create the folder if it doesn't exist
            # os.makedirs(self.drvlog_dir, exist_ok=True)
        assert self.drvlog_dir is not None, "The directory of the current model could not be retrieved from the 'checkpoint' argument. Does it have ModelCheckpoint callback enabled?"

        ### create all training and test dataloaders with shuffle off and batch_size=1 (for gradients)
        dataloaders = {}
        for datasplit, dataset in self.dataloaders.items():
            dataloader = DataLoader(
                    dataset=dataset,
                    batch_size=1, # if self.also_grads else self.batch_size, 
                    num_workers=self.num_workers,
                    shuffle=False, drop_last=False)
            dataloaders[datasplit] = dataloader

        ### create a copy of the model not to interfere with the main training
        model_hooked = deepcopy(pl_module)
        # TEMP
        assert hasattr(model_hooked, "_shared_step"), "The Pytorch Lightning Model must implement a method called _compute_loss_and_metrics(labels, preds)\
that takes (labels, preds) as input and returns (y_true, logits, metrics_scores)"
        model_hooked = self.apply_hook(model=model_hooked,
                                       hook_layers=self.hook_layers,
                                       also_grads=self.also_grads)
        # from the trainer get the gpu device configured
        device = pl_module.device
        # load the model to the device
        model_hooked.to(device)
        # set the model to eval mode to disable dropout and batch norm
        model_hooked.eval()

        # collect the predictions and metrics across all dataloaders
        all_IDs, all_labels, all_preds = [], [], []
        all_metrics = {}
        with torch.enable_grad():
            for split, dataloader in dataloaders.items():
                # concatenate ID, label, pred across all samples of the split
                IDs, labels, preds = [], [], []
                # deeprepviz dataloaders return a tuple (idx,(X, y)) where idx is the unique data point ID
                for id, (X, label) in tqdm(dataloader, desc=f"Running Inference on datasplit = {split}"):
                    assert (not self.also_grads) or (self.also_grads and X.shape[0] == 1), "The dataloader should have batch_size=1 to get independant gradient for each data point for sensitivity scores."
                    if self.hook_input: 
                        self.input_X.extend(_reshape_acts(X.detach().float().cpu()))
                    # forward pass the data point through the model with gradient on and hook() set on the required layers
                    if self.also_grads: X.requires_grad = True
                    X = X.to(device)
                    label = label.to(device)
                    # Zero out gradients from previous backward calls
                    if self.also_grads: model_hooked.zero_grad()  
                    pred = model_hooked(X)
                    # TODO currently works only for single output (binary classification). To support multiclass compute grads separately for each class using torch.autograd.grad(y_hat[:], acts[li], retain_graph=True)[0]
                    if pred.ndim==0: pred = pred.unsqueeze(0)
                    if pred.ndim==1: pred = pred.unsqueeze(1)
                    assert pred.shape[-1] == 1, f"Currently gradient collection process (using .backward()) expects a single output (binary classification or regression) but it has a shape of {pred.shape}."
                    if self.also_grads: pred.backward(retain_graph=True)
                    # collect the id, label, and prediction
                    IDs.append(id)
                    labels.append(label.detach().cpu())
                    preds.append(pred.detach().cpu())
                    del X, label, pred # remove the high-dim input from the GPU RAM

                # concatenate first across a split to compute metrics
                IDs = torch.cat(IDs).numpy().flatten().astype(int)
                labels = torch.cat(labels) # keep labels as torch tensors for _compute_loss_and_metrics() computation
                preds = torch.cat(preds) # keep preds as torch tensors for _compute_loss_and_metrics() computation
                # if preds.ndim==1: preds = preds.unsqueeze(1)
                
                # sanity check: ensure the ID of the datapoints that went through the model was in the order of the df_data so that we can do later inference 
                df_ids = self.df_data.loc[self.df_data.datasplit == split, 'IDs'].values.flatten()
                assert (IDs == df_ids).all(), f"IDs returned by the dataloader (n={len(IDs)}) does not match with the IDs provided in the init (n={len(df_ids)}) at {(IDs!=df_ids).sum()}/{len(IDs)} instances"
                
                ### Calculate the metrics for all samples of each split separately
                labels, preds, metric_scores = model_hooked._compute_loss_and_metrics(labels, preds)
                
                # save the metrics by appending the datasplit name to the start of the metrics keys                
                for k, v in metric_scores.items():
                    if isinstance(v, torch.Tensor): v = v.cpu().numpy().item()
                    all_metrics[f"{k}_{split}"] = v

                all_IDs.append(IDs)
                all_labels.append(labels)
                all_preds.append(preds)

        # join the ID, label, pred tensors across each dataloaders into one big tensor each
        all_IDs = np.concatenate(all_IDs).flatten().astype(int)
        all_labels = torch.cat(all_labels).numpy()
        all_preds = torch.cat(all_preds).numpy()
        # sanity check number of samples
        assert len(all_labels) == len(all_preds), f"len(all_labels)={len(all_labels)} != len(all_preds)={len(all_preds)}"
        assert len(all_IDs) == len(all_labels), f"len(all_IDs)={len(all_IDs)} != len(all_labels)={len(all_labels)}"
        # sanity check number of classes in the output
        num_classes = all_preds.shape[-1] if all_preds.ndim > 1 else 1
        assert num_classes == 1, "Currently only binary classification or single output regression is supported."
        # save the preds in the global deeprepvizlog data.csv
        df_data = deepcopy(self.df_data)
        df_data[f'preds'] = all_preds.flatten()
        # all_preds = all_preds.unsqueeze(-1) if all_preds.ndim==1 else all_preds
        # for cls_i in range(num_classes):    
        #     df_data[f'preds_class{cls_i+1}'] = all_preds[:, cls_i]

        # only save the logs for this checkpoint if the best_ckpt_by metric has improved as expected
        if self.best_ckpt_by is not None:
            if self.best_ckpt_by not in all_metrics.keys():
                raise RuntimeError(f"Provided metric name for best_ckpt_by ('{self.best_ckpt_by}')  is not in the metrics list. \
Available metrics are {list(all_metrics.keys())}. Please provide one of these (and set the 'best_ckpt_metric_should_be' appropriately) \
to check for improvements over the checkpoints.")
            # check if this checkpoint is better than the previous best checkpoint
            ckpt_metric = all_metrics[self.best_ckpt_by]
            if ((self.best_ckpt_metric_should_be == 'min') and (ckpt_metric > self.previous_best_ckpt_score))\
                 or \
               ((self.best_ckpt_metric_should_be == 'max') and (ckpt_metric < self.previous_best_ckpt_score)):
                    if self.verbose: print(f"[DeepRepViz] Checkpoint performance at {ckpt_name} ({self.best_ckpt_by}={ckpt_metric:.2f}) is not better \
than the previous best checkpoint score ({self.previous_best_ckpt_score:.2f}). Skipping.")
                    # delete all states saved in this hook and exit
                    self._reset_hooked_vals(self.hooked_layers)
                    del model_hooked
                    return
            # if not then update the previous best checkpoint score
            self.previous_best_ckpt_score = ckpt_metric
        
        ### collect the activations, gradients, and weights and biases for all hooked layers
        acts, grads = {}, {}
        if self.verbose>0: print(f"[DeepRepViz] Following activations and gradients where collected from the hooked layers...")
        if self.hook_input: 
            input_X = torch.stack(self.input_X).numpy()
            if self.verbose>0: print(f"\tInput X acts.shape={(input_X.shape)}")

        for li, _ in self.hooked_layers: 
            print(f"\tLayer idx={li}: acts.shape={(torch.stack(self.acts[li]).shape)}" + (f", grads.shape={(torch.stack(self.grads[li]).shape)}" if self.also_grads else ""))
            # (1) get the activation arrays collected by the self._hook_fn into numpy arrays
            act = torch.stack(self.acts[li]).numpy()
            acts.update({li: act})
            # (2) get the gradient arrays collected by the self._hook_grads_fn into numpy arrays
            grad = torch.stack(self.grads[li]).numpy() if self.also_grads else None
            grads.update({li: grad})

        # TODO support models with outcome classes > 2
        # if acts.ndim==2: acts = np.expand_dims(acts, axis=-1)
        # sanity check
        if self.hook_input: 
            assert input_X.shape[0] == len(self.df_data), f"len(input X)={input_X.shape[0]} != total data points = {len(self.df_data)}"
        for li, _ in self.hooked_layers:
            assert all_preds.shape[0] == acts[li].shape[0], f"len(all_preds) ={all_preds.shape[0]} != len(acts)={acts[li].shape[0]} at layer {li}"
            assert acts[li].shape[0] == len(self.df_data), f"len(acts)={acts[li].shape[0]} != total data points = {len(self.df_data)} at layer {li}"
            if self.also_grads:
                assert all_preds.shape[0] == grads[li].shape[0], f"len(all_preds) ={all_preds.shape[0]} != len(grads)={grads[li].shape[0]} at layer {li}"

        if self.save_last_layer_weights:
            # transpose weights and biases to (nfeatures, nclasses) from (nclasses, nfeatures) 
            last_layer_idx = self.hooked_layers[-1][0]
            weights = np.array(self.weights[last_layer_idx]).T 
            # assert num_classes == weights.shape[-1], f"number of classes in the model according to the activations = ({num_classes}) does not match with the number of classes in the weights ({weights.shape})"
            if len(self.biases[last_layer_idx])>0:
                    biases = np.array(self.biases[li]).T
                # assert num_classes == biases.shape[-1], f"number of classes in the model according to the activations = ({num_classes}) does not match with the number of classes in the biases ({biases.shape})"
        # reset all states obtained from the hook
        self._reset_hooked_vals(self.hooked_layers)
        del model_hooked

        ### Save the results specific to this checkpoint in self.deeprepvizlog/[ckpt_name] 
        ckpt_results = {"metrics": all_metrics}
        if self.hook_input: 
            ckpt_results.update({'acts_input': (input_X, None)}) # save the input X activations
        for li,_ in self.hooked_layers:
            ckpt_results.update({f'acts_layer{li}': (acts[li], grads[li])}) # save the activations and gradients as a tuple

        # save weights and biases of the last layer as separate lists for each class (dim 2) 
        if self.save_last_layer_weights:
            for i in range(num_classes):
                ckpt_results.update({f'preds_cls{i}' :all_preds[:,i].squeeze().tolist(),
                                    f'weights_cls{i}':weights[:,i].squeeze().tolist()})
                if len(biases)>0:
                    ckpt_results.update({f'biases_cls{i}':biases[i].squeeze().tolist()})

        self.deeprepvizlog["checkpoints"] += [(ckpt_name, ckpt_results)]
        

        ### SAVE RESULTS        
        # create the DeepRepViz Log directory if it is not present
        ckpt_dir = f'{self.drvlog_dir}/{ckpt_folder_name}'
        os.makedirs(ckpt_dir, exist_ok=True)
        ## First save the datapoint IDs,labels, datasplit, predictions in a global csv file of the deeprepvizlog folder 
        df_data.to_csv(f'{ckpt_dir}/data.csv', index=False)
        # Always save the metrics as a json file in the parent dir of the add_embedding().
        # CODER HINT: we will follow the same folder structure as add_embeddings()
        # that creates the folder structure deeprepvizlog/{ckpt_folder_name}/layer{i}.
        metrics_file = f'{ckpt_dir}/metametadata.json' 
        with open(metrics_file, 'w') as fp:
            out_dict = {"metrics": dict(sorted(ckpt_results["metrics"].items()))} # sort the metrics dict by keys before saving
            json.dump(out_dict, fp, indent=4)

        # Users can choose to save as tensorboard embeddings or as numpy arrays in h5 files (which is much faster)
        save_acts_for_tensorboard = self.save_acts_for_tensorboard
        if self.save_acts_for_tensorboard:
            # get the tensorboard logger object from the Trainer() class
            tensorboard_writer = None
            for logger in trainer.loggers:
                if isinstance(logger, TensorBoardLogger):
                    tensorboard_writer = logger.experiment
                    break
            if tensorboard_writer is None:
                warnings.warn("[DeepRepViz] TensorboardLogger must be provided to the Trainer() for DeepRepViz logging \
when save_acts_for_tensorboard=True is provided. Forcing save_acts_for_tensorboard=Fasle and saving tensors in h5 file instead. \
In PyTorch Lightning you can provide multiple loggers as a list.", stacklevel=2) #TODO test if this works with multiple loggers
                save_acts_for_tensorboard=False

        start_time = time.time()
        if save_acts_for_tensorboard:
            # create a metadata for the tensorboard with IDs, labels and predicted_logits
            metadata_dict = {k:v for k,v in self.deeprepvizlog.items() if k in ["IDs", "labels", "datasplit"]}
            metadata_dict.update({k:v for k,v in ckpt_results.items() if 'preds' in k})

            metadata, metadata_header = [], []
            for key, val in metadata_dict.items():
                assert np.array(val).ndim==1, "tensorboard accepts metadata that are 1D arrays only"
                metadata.append(val)
                metadata_header.append(key)
            # change shape of metadata to have nfeatures X datapoints as expected by tensorboard
            metadata = list(zip(*metadata))
            # save activations to the logs dir using Tensorboard data structure                    
            for li,_ in self.hooked_layers:
                tensorboard_writer.add_embedding(
                            mat = ckpt_results[f'acts_layer{li}'],
                            metadata = metadata, metadata_header = metadata_header,
                            global_step = f"deeprepvizlog/{ckpt_folder_name}",
                            tag = f'layer{li}', # CODER HINT: adds another subfolder deeprepvizlog/{ckpt_folder_name}/layer{li} that cannot be avoided
                            label_img = None)

        ## We can alternatively save the embeddings as h5 files since tensorboard-tsv-write is slow and the main bottleneck
        elif self.save_acts:
            for li,_ in self.hooked_layers:
                acts_li = ckpt_results[f'acts_layer{li}'][0]
                os.makedirs(f'{ckpt_dir}/layer{li}', exist_ok=True)
                if self.verbose>0: print(f"[DeepRepViz] Saving activations for layer {li} with shape {acts_li.shape}")
                # CODER HINT: we will follow the same folder structure as add_embeddings() 
                # that creates the folder structure deeprepvizlog/{ckpt_folder_name}/layer{i}.
                with h5py.File(f'{ckpt_dir}/layer{li}/tensors.h5', 'w') as h5:
                    h5.create_dataset(f'acts', data=acts_li)
        
        if self.verbose>1: print(f"[DEEPREPVIZ][INFO] It took {time.time()-start_time:.0f}s to write activations to logs (used tensorboard? = {save_acts_for_tensorboard})") 

        ## Save the gradients in deeprepvizlog dir as 'gradients.h5' as a matrix of shape (n_samples, n_classes)
        if self.also_grads and self.save_grads:
            for li, _ in self.hooked_layers:
                grads_li = ckpt_results[f'acts_layer{li}'][1]
                os.makedirs(f'{ckpt_dir}/layer{li}', exist_ok=True)
                if self.verbose>0: print(f"[DeepRepViz] Saving gradients for layer {li} with shape {grads_li.shape}")
                with h5py.File(f'{ckpt_dir}/layer{li}/gradients.h5', 'w') as h5:
                    h5.create_dataset(f'grads', data=grads_li)

        # save the weights of the last layer and the predicted labels in a h5 file in the parent dir of the add_embedding().
        if self.save_last_layer_weights:
            os.makedirs(f'{ckpt_dir}', exist_ok=True)
            with h5py.File(f'{ckpt_dir}/weights.h5', 'w') as h5:
                for i in range(num_classes):
                    h5.create_dataset(f'weights_cls{i}', data=ckpt_results[f'weights_cls{i}'])
                    h5.create_dataset(f'preds_cls{i}', data=ckpt_results[f'preds_cls{i}'])
                    if len(biases)>0:
                        h5.create_dataset(f'biases_cls{i}', data=ckpt_results[f'biases_cls{i}'])
        

        # Finally, save the current checkpoint as the 'best_checkpoint.json' for the tool if the best_ckpt_by is provided
        if self.best_ckpt_by is not None:
            with open(join(self.drvlog_dir, 'best_checkpoint.json'), 'w') as fp:
                if 'train' in self.best_ckpt_by:
                    # throw a warning message that the best checkpoint is not decided on a test metric
                    warnings.warn(f"The 'best_checkpoint' is decided based on the '{self.best_ckpt_by}' metric \
    which is calculated on the training data. It is recommended to configure DeepRepVizBackend(best_ckpt_by=..) \
    to a test or validation data metric instead.")
                json.dump({
                    'ckpt_idx' : self.ckpt_idx,
                    'ckpt_name': ckpt_name,
                    'metrics'  : ckpt_results["metrics"]
                }, fp, indent=4)

                self.ckpt_idx += 1



                