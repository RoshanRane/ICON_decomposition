import os, sys
from os.path import join, dirname
from glob import glob
import numpy as np

# pytorch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

###################################  DATA LOADERS   ##########################################

class MRIDataloader(Dataset):
    """Class for manipulating the IMAGEN Dataset. Inherits from the torch Dataset class.
    Parameters
    ----------
    X: Input data, i.e MRI images.
    y: Labels for the data.
    transfrom: Function for transforming the data into the appropriate format.
    mask: A mask that can be applied to the data with load_nifti.
    z_factor: A zoom factor that can be applied to the data with load_nifti.
    dtype: The desired data type of the data.      
    """
    def __init__(self, X, y, 
                 x_transforms=None,
                 y_transforms=None,
                 lbl_type="classif", 
                 soft_labels=False):
        assert len(X) == len(y) 
        assert lbl_type in ['classif_binary', 'classif', 'regression'], f"unsupported lbl_type = {lbl_type}"
        # TODO test with multitask and 'other' modes
        self.X = X
        self.y = y
        self.x_transforms = x_transforms
        self.y_transforms = y_transforms
        self.lbl_type = lbl_type
        self.soft_labels = soft_labels
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        image, label = self.X[idx], self.y[idx]
        # apply transforms to image
        if self.x_transforms is not None: image = self.x_transforms(image)
        # image = torch.from_numpy(image).unsqueeze(0).float() #Apply ToTensor here always in the end
        # apply transforms to label
        if self.y_transforms is not None: 
            for y_transforms_i in self.y_transforms:
                label = y_transforms_i(label.reshape(-1, 1)) # sklearn.preprocessing function
        label = torch.tensor(label.squeeze())
        
        if self.lbl_type=='classif_binary':
            # since torch.BCEloss* expect float type (prob) convert it to float
            label = label.float()
            # use soft-probability label if requested
            if self.soft_labels:  ##TODO test
                if label[0]==1.0: label-=0.01
                if label[0]==0.0: label+=0.01
        elif self.lbl_type=='classif':
            label = label.type(torch.int).long()
        elif self.lbl_type=='regression':
            label = label.float()
        return image, label
    
    

class MRIDataloaderWithID(MRIDataloader):
    """Same as the 'MRIDataloader' class but also returns the subject's idx / ID
    from the __getitem__"""
    def __init__(self, IDs, **dataloader_kwargs):
        super().__init__(**dataloader_kwargs)
        self.IDs = IDs

    def __getitem__(self, idx):
        X_y = super().__getitem__(idx)
        i = self.IDs[idx]
        return i,X_y