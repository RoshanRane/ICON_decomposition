import numpy as np
import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
import os
from collections import OrderedDict
########################### FCN_3D* models #########################################

class FCN_3D(nn.Module):
    '''A class to build 3D CNN (fully-convolutional networks) model architectures on-the-fly
        
        Args::
            convs: A list that specifies (1) number of layers and 
                                          (2) number of conv-channels per layer in the model architecture.
                Ex: [16, 32, 64] creates 3 layer FCN_3D with 16, 32 and 64 conv. channels resp. followed 
                by a final convolutional layer to create class predictions.
                Each layer consists of a block of *Convolution-BatchNorm-ELU*.
                
            pools (optional): Can be 'max', 'avg' or False/None/''. Can be a list or a single value 
            in which case the same pooling is applied at the end of all conv layers in the network.
                    
            kernels (optional): kernel size to use at each convolutional layers. Can either be a list of 
                with same length as number of layers (convs) or a single kernel_size accepted by pytorch's conv
                layers.
                    
            dropout (optional): additionally add a dropout layer before each *Convolution-BatchNorm-ELU* block.
                The value between [0.,1.] represents the amount of 3D dropout to perform.
                the length of this list should be smaller than the length of 'convs' (obviously).
                To add dropout only before the first n layers, give a smaller list of len(dropout) < len(convs).
            
            in_shape (optional): The input shape of the images of format (im_x, im_y, im_z)
            out_class (optional): The number of output classes in the classification task
            debug_print (optional): prints shapes at every layer of the conv model for debugging
    '''
    def __init__(self, convs, pools='max', kernels=3, dropout=[], 
                 in_shape=(96, 114, 96), out_classes=2, 
                 debug_print=False):
        
        super().__init__()
        
        self.out_classes = out_classes
        # if a single kernel is given, make it a list of len equal to no. of layers 
        # with same kernel for all the layers
        if isinstance(kernels, int) or (isinstance(kernels,(list,tuple)) and len(kernels)==3 and isinstance(kernels[0],int)):
            kernels = [kernels]*len(convs)
        assert len(kernels)==len(convs), f"number of kernels given ({len(kernels)}) is not equal to number of layers i.e. len(convs)={len(convs)}"
        self.dropout = dropout        
        if isinstance(pools, str):
            pools = [pools]*len(convs)
        if len(pools)<len(convs):
            pools += ([False]*(len(convs)-len(pools)))
        
        self.debug_print = debug_print
        
        # build the convolutional layers
        self.convs = nn.ModuleList([])
        self.pools = [] # not a nn.ModuleList()
        self._conv_out_shape = np.array(in_shape)     
        
        for i, (cin, cout) in enumerate(zip([1]+convs, convs)):
            
            kernel = kernels[i]
            layers = []
            # add dropout layer if requested
            if i<len(self.dropout) and self.dropout[i]>0: 
                layers.append(nn.Dropout3d(p=self.dropout[i]))    
                                            
            layers.extend([nn.Conv3d(cin, cout, kernel_size=kernel),
                           nn.BatchNorm3d(cout),
                           nn.ELU()
                          ])
            self.convs.append(nn.Sequential(*layers))
                
            # dynamically calculate the output shape of convolutions + pooling
            self._conv_out_shape = (self._conv_out_shape-((np.array(kernel))-1)) # equations from https://medium.com/mlreview/a-guide-to-receptive-field-arithmetic-for-convolutional-neural-networks-e0f514068807   
            if self.debug_print: print(f"output shape = {self._conv_out_shape} \t after layer-{i} conv (cout={cout}, kernel={kernel})")
            
            # add the pooling layer
            if pools[i]=='max':
                self.pools.append(nn.MaxPool3d(kernel_size=2, stride=2)) # TODO kernel size can be made configurable too
                self._conv_out_shape //= 2
            elif pools[i]=='avg':                
                self.pools.append(nn.AvgPool3d(kernel_size=2, stride=2)) 
                self._conv_out_shape //= 2
            else:
                self.pools.append(False)
                
            if self.debug_print and pools[i]: print(f"output shape = {self._conv_out_shape} \t layer-{i} pool ({pools[i]}, kernel=2)")
            assert np.all(self._conv_out_shape>0), f"output shape at layer {i} has 0 or lower value/s = {self._conv_out_shape}"

        # set the last FCN layer kernel such that it produces a single output prediction
        self.finalconv = nn.Conv3d(convs[-1], self.out_classes, kernel_size=self._conv_out_shape)
        
    def _forward_convs(self, t):
        # loop over all convolution layers
        for i, (conv, pool) in enumerate(zip(self.convs, self.pools)):
            #  covolution + non-linear Elu operation
            t = conv(t)
            if self.debug_print: print("conv{}>{}".format(i,list(t.shape)))
            if pool:
                # perform maxpool with (2x2x2) kernels
                t = pool(t)
                if self.debug_print: print("pool{}>{}".format(i,list(t.shape)))
        return t
        
        
    def forward(self, t):
        # pass through all conv layers
        t = self._forward_convs(t)
        # final layer
        t = self.finalconv(t)
        
        if self.out_classes>1:
            t = t.reshape(-1, self.out_classes)
        else:
            # for BCEWithLogits compatibility convert to float
            t = t.reshape(-1).float() 
            
        if self.debug_print: 
            print("final>{}".format(list(t.shape)))
            self.debug_print = False   
        # no activations in the last layer since 
        # we use cross_entropy_loss with logits
        return t
        

class FCN_3D_hooked(FCN_3D):
    '''An additional 3-variable linear layer 'features_3D' is attached to FCN_3D just
    before the final prediction layer. This layer acts as a 3D feature space bottleneck
    that can be visualized. The output activations of this layer will be stored in an
    array 'self.features_3D_outputs' when 'set_hook'=True
    '''
    def __init__(self, convs, **kwargs):
        
        super().__init__(convs=convs, **kwargs) 
        
        # delete the previous final layer and replace with 2 layers
        self.features_3D = nn.Conv3d(convs[-1], 3, kernel_size=self._conv_out_shape)
        self.finalconv = nn.Conv3d(3, self.out_classes, kernel_size=1)
        
        self._reset_hook()
    
    
    def forward(self, t):
        # pass through all conv layers
        t = self._forward_convs(t)
        if self.debug_print: print("conv_out>{}".format(list(t.shape)))
        # apply the feature_3D layer before the final layer
        t = self.features_3D(t)
        if self.debug_print: print("features_3D>{}".format(list(t.shape)))
        t = self.finalconv(t)
        
        if self.out_classes>1:
            t = t.reshape(-1, self.out_classes)
        else:
            # for BCEWithLogits compatibility convert to float
            t = t.reshape(-1).float() 
            
        if self.debug_print: 
            print("final>{}".format(list(t.shape)))
            self.debug_print = False   
        return t
    
    
    def _hook_viz_layer(self, hook_func_lambda=None):
        # implements a hook (https://pytorch.org/docs/stable/generated/torch.nn.modules.module.register_module_forward_hook.html) on features_3D layer    
        def hook_func(model, input, output):
            # save output to an array
            self.features_3D_outputs = np.append(self.features_3D_outputs, 
                     output.detach().cpu().numpy().reshape(-1,3), axis=0)
            # if additional custom hook function operations are provided then also perform them
            if hook_func_lambda is not None: hook_func_lambda(model, input, output)
            
        self._hook_handler = self.features_3D.register_forward_hook(hook_func)
        
    
    def _reset_hook(self):
        if hasattr(self, '_hook_handler'):
            self._hook_handler.remove()
        self.features_3D_outputs = np.empty(shape=(0,3))
        
        
############################ SixtyFourNet model ###################################

class SixtyFourNet(nn.Module):
    """A basic CNN network designed to do your first tests. 
    Input MRI images should be of shape [].
    Consists of 5 [Conv-pool-dropout] layers followed by a linear classifier.
    ----------
    drp_rate: The drop out rate used for regulariztion during training.
        
    """
    def __init__(self, drp_rate=0.1, print_size=False):
        """Initialization Process."""
        super().__init__()
        self.drp_rate = drp_rate
        self.print_size = print_size
        self.dropout = nn.Dropout3d(p=self.drp_rate)
        self.Conv_1 = nn.Conv3d(1, 64, kernel_size=3, stride=1, padding=0)
        self.pool_1 = nn.MaxPool3d(kernel_size=3, stride=3, padding=0)
        self.Conv_2 = nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=0)
        self.pool_2 = nn.MaxPool3d(kernel_size=3, stride=2, padding=0)
        self.Conv_3 = nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=0)
        self.Conv_4 = nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=0)
        self.Conv_5 = nn.Conv3d(64, 36, kernel_size=3, stride=1, padding=0)
        self.pool_4 = nn.MaxPool3d(kernel_size=4, stride=2, padding=0)
        self.classifier = nn.Sequential(
            nn.Linear(1296, 80),
            nn.Sigmoid(),
            nn.Linear(80, 1)) 
        # NOTE: we need to leave out the last sigmoid activation as the loss function needs logits.

    def encode(self, x):
        if self.print_size: print(x.shape)
        x = F.elu(self.Conv_1(x))
        h = self.dropout(self.pool_1(x))
        x = F.elu(self.Conv_2(h))
        if self.print_size: print(x.shape)
        h = self.dropout(self.pool_2(x))
        x = F.elu(self.Conv_3(h))
        if self.print_size: print(x.shape)
        x = F.elu(self.Conv_4(x))
        if self.print_size: print(x.shape)
        x = F.elu(self.Conv_5(x))
        if self.print_size: print(x.shape)
        h = self.dropout(self.pool_4(x))
        if self.print_size: print(h.shape)        
        return h

    def forward(self, x):
        x = self.encode(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x
    
    def flatten(self, x):
        return x.view(x.size(0), -1)
    

############################ SFCN model from Peng. et. al. 2021 (https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain/blob/master/dp_model/model_files/sfcn.py) ###################################

class SFCN(nn.Module):
    def __init__(self, channel_number=[32, 64, 128, 256, 256, 64], 
                dropout=False,
                task_type='regression', # TODO
                out_classes=1,
                freeze_feature_extractor=False,
                pretrained_model='',
                debug_print=False 
                ):

        super(SFCN, self).__init__()
        self.debug_print = debug_print
        n_layer = len(channel_number)
        self.feature_extractor = nn.Sequential()
        for i in range(n_layer):
            if i == 0:
                in_channel = 1
            else:
                in_channel = channel_number[i-1]
            out_channel = channel_number[i]
            if i < n_layer-1:
                self.feature_extractor.add_module('conv_%d' % i,
                                                  self.conv_layer(in_channel,
                                                                  out_channel,
                                                                  maxpool=True,
                                                                  kernel_size=3,
                                                                  padding=1))
            else:
                self.feature_extractor.add_module('conv_%d' % i,
                                                  self.conv_layer(in_channel,
                                                                  out_channel,
                                                                  maxpool=False,
                                                                  kernel_size=1,
                                                                  padding=0))

        if self.debug_print: print(f"[MODELS[SFCN] Feature extractor architecture: {self.feature_extractor}")
        
        ### Classifier head: choice of option (1) vs (2) below
        self.classifier = nn.Sequential()
        # add a dropout layer if requested with a high 50% chance of drops
        if dropout is True: self.classifier.add_module('dropout1', nn.Dropout(0.25))

        ### (option 1) a custom classifier head on top of Peng et al.'s encoder with 2 fc-layers
        self.classifier.add_module('flatten', nn.Flatten())
        # self.classifier.add_module('conv_%d' % i, 
        #                               nn.Conv3d(channel_number[-1], 256, padding=0, kernel_size=1))
        self.classifier.add_module('fc_1', nn.Linear(channel_number[-1]*3*3*3, 256))
        # flatten the 3D feature maps to 1D vector
        # self.classifier.add_module('flatten', nn.Flatten())
        self.classifier.add_module('relu_1', nn.ReLU())
        # add a dropout layer if requested with a high 25% chance of drops
        # if dropout is True: self.classifier.add_module('dropout2', nn.Dropout(0.25))
        self.classifier.add_module('fc_2', nn.Linear(256, out_classes))

        # ### (option 2) Use the same classifier head as Peng et al. but add a additional fc-layer on top of the final conv layer that summarizes the 40 class probabilities into a single output
        # avg_shape = [3,3,3] # HARDCODED: have to readjust to the input shape of the data
        # self.classifier.add_module('average_pool', nn.AvgPool3d(avg_shape))
        # i = n_layer
        # in_channel = channel_number[-1]
        # # self.classifier.add_module('conv_%d' % i,
        # #                            nn.Conv3d(in_channel, out_classes, padding=0, kernel_size=1)) 
        # # out_channel_year_cls = 256 # 40 individual classes for each age from Peng et al.'s model
        # # self.classifier.add_module('logsoftmax_%d' % i, nn.LogSoftmax(dim=1))
        # self.classifier.add_module('flatten', nn.Flatten())
        # self.classifier.add_module('fc', nn.Linear(in_channel, out_classes)) # final layer to output the final prediction

        if self.debug_print: print(f"[MODELS[SFCN] Classifier head architecture: {self.classifier}")
        
        ### weights initialization
        # initialize the model weights randomly first
        for m in self.modules():
            _init_weights(m, debug_print=self.debug_print)

        # Loading pretrained weights if provided
        if pretrained_model:    
            if isinstance(pretrained_model, str):
                if os.path.exists(pretrained_model):
                    pt_state_dict = torch.load(pretrained_model, map_location='cpu')
                else:
                    raise FileNotFoundError(f"[MODELS][SFCN][ERROR] Pretrained model file {pretrained_model} not found.")
            elif isinstance(pretrained_model, nn.Module):
                pt_state_dict = pretrained_model.state_dict()
            else:
                raise ValueError("[MODELS][SFCN][ERROR] pretrained_model should be a path to a file or a PyTorch model instance.")
            # clean up and adjust the pretrained state_dict to match the current model
            if 'state_dict' in pt_state_dict: pt_state_dict = pt_state_dict['state_dict'] # if the pretrained model is saved with meta data about the training then ignore these meta data
            # remove 'module.' prefix from the saved model that might be added by DataParallel
            # if our model is not DataParallel, then this will not change anything
            if not isinstance(self, nn.DataParallel):
                pt_state_dict_renamed = OrderedDict()
                for k, v in pt_state_dict.items():
                    if k.startswith('module.'):
                        pt_state_dict_renamed[k.replace('module.', '')] = v
                    else:
                        pt_state_dict_renamed[k] = v
                pt_state_dict = pt_state_dict_renamed

            log = self.load_state_dict(pt_state_dict, strict=False)
            if debug_print:
                if log.missing_keys: print(f"[MODELS][SFCN][WARN] missing_keys in current model: {log.missing_keys}")
                # are there any layers that didnt match other than the fully connected layers?
                if log.unexpected_keys and len([l for l in log.unexpected_keys if 'fc' not in l])>0:                     
                    print(f"[MODELS][SFCN][WARN] unexpected_keys in pretrained model: {log.unexpected_keys}")
            print(f"[MODELS][SFCN] Finished loading pretrained model from {pretrained_model}")
        ### Freezing the pretrain weights if requested
        if freeze_feature_extractor == True:
            for name, layer in self.feature_extractor.named_parameters():
                layer.requires_grad = False
                if (debug_print == True) and ("bias" not in name) and ("bn" not in name): 
                    print(f"layer {name.replace('.weight','')}({list(layer.shape)}) was frozen")


    @staticmethod
    def conv_layer(in_channel, out_channel, maxpool=True, kernel_size=3, padding=0, maxpool_stride=2):
        if maxpool is True:
            layer = nn.Sequential(
                nn.Conv3d(in_channel, out_channel, padding=padding, kernel_size=kernel_size),
                nn.BatchNorm3d(out_channel),
                nn.MaxPool3d(2, stride=maxpool_stride),
                nn.ReLU(),
            )
        else:
            layer = nn.Sequential(
                nn.Conv3d(in_channel, out_channel, padding=padding, kernel_size=kernel_size),
                nn.BatchNorm3d(out_channel),
                nn.ReLU()
            )
        return layer

    def _mean_print(self, x):
        """Returns the mean of the input tensor along all axis except the batch dimension.
        as a list of values with 2 decimal places."""
        out_list = x.mean(dim=[-4, -3, -2, -1]).cpu().detach().numpy().tolist()
        return [round(x, 2) for x in out_list]

    def forward(self, x):
        if self.debug_print: 
            print(f"[MODELS[SFCN] Input shape: {x.shape}")
        # out_list = list()
        x_f = self.feature_extractor(x)
        if self.debug_print: 
            print(f"[MODELS[SFCN] Feature extractor output shape: {x_f.shape}")
        out = self.classifier(x_f)
        if self.debug_print: print(f"[MODELS[SFCN] Classifier head   output shape: {out.shape}")
        # out = F.log_softmax(x_c, dim=1)
        # out_list.append(out)
        if self.debug_print: self.debug_print = False # Turn off debug print after one run
        return out #out_list

   
###############################   ResNet* models from MONAI  ######################################
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

###############################
#This file includes all the functions needed by the ResNetxx models in models.py
 ###############################

def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=3,
                     stride=stride,
                     padding=1,
                     bias=False)


def conv1x1x1(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes,
                     out_planes,
                     kernel_size=1,
                     stride=stride,
                     bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(self,
                 block,
                 layers,
                 block_inplanes,
                 out_classes=2,
                 n_input_channels=1,
                 conv1_t_size=7,
                 conv1_t_stride=1,
                 no_max_pool=False,
                 shortcut_type='B',
                 widen_factor=1.0,
                 debug_print=False
                  ):
        super().__init__()

        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = block_inplanes[0]
        self.no_max_pool = no_max_pool

        self.conv1 = nn.Conv3d(n_input_channels,
                               self.in_planes,
                               kernel_size=(conv1_t_size, 7, 7),
                               stride=(conv1_t_stride, 2, 2),
                               padding=(conv1_t_size // 2, 3, 3),
                               bias=False)
        self.bn1 = nn.BatchNorm3d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 
                                       block_inplanes[0], 
                                       layers[0],
                                       shortcut_type)
        self.layer2 = self._make_layer(block,
                                       block_inplanes[1],
                                       layers[1],
                                       shortcut_type,
                                       stride=2)
        self.layer3 = self._make_layer(block,
                                       block_inplanes[2],
                                       layers[2],
                                       shortcut_type,
                                       stride=2)
        self.layer4 = self._make_layer(block,
                                       block_inplanes[3],
                                       layers[3],
                                       shortcut_type,
                                       stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        #self.fc = nn.Linear(block_inplanes[3] * block.expansion, out_classes)
        self.debug_print = debug_print  
        # Initialize the weights
        for m in self.modules():
            _init_weights(m, init.kaiming_normal_, debug_print=self.debug_print)

    def _downsample_basic_block(self, x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = torch.zeros(out.size(0), planes - out.size(1), out.size(2),
                                out.size(3), out.size(4))
        if isinstance(out.data, torch.cuda.FloatTensor):
            zero_pads = zero_pads.cuda()

        out = torch.cat([out.data, zero_pads], dim=1)

        return out

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(self._downsample_basic_block,
                                     planes=planes * block.expansion,
                                     stride=stride)
            else:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(
            block(in_planes=self.in_planes,
                  planes=planes,
                  stride=stride,
                  downsample=downsample))
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        if not self.no_max_pool:
            x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = x.view(x.size(0), -1)
        #x = self.fc(x)

        return x
        
class ResNet50(nn.Module):  
    def __init__(self, out_classes=1, 
                 task_type='classif', 
                 freeze_feature_extractor=False, 
                 pretrained_model='', 
                 debug_print=False):
        """Args::
            out_classes: Number of classes your label has, for regression 'out_classes'=1. *Warning: for classif_binary the out_classes should also be 1.
            
            task_type: 'classif_binary','classif','regression'.
            
            freeze_feature_extractor(optional): If True, It will freeze all the layers in the ResNet except for the last linear layer.
            
            pretrained_model (optional):'Add a path to a file and loads parameters from a trained model, 
                                          e.g pretrained_model =os.path.join(ICON_DIR, 'icon_utils/pretrained_models/r3d50_KMS_200ep.pth')
            
            debug_print(optional): If True, It will print all the layers name and weigths freeze.
        """
        super().__init__()
        
        self.out_classes =  out_classes
        self.block_inplanes=[64, 128, 256, 512]
        self.block=Bottleneck
        self.feature_extractor = ResNet(block=self.block, 
                                        layers=[3, 4, 6, 3], 
                                        block_inplanes=self.block_inplanes, 
                                        out_classes=self.out_classes,
                                        debug_print=debug_print)
        self.task_type = task_type
        self.pretrained_model = pretrained_model
        
        # Loading pretrained weights if provided
        if self.pretrained_model:    
            state_dict = torch.load(self.pretrained_model)
            # if the pretrained model is saved with meta data about the training
            # then only extract the trained model from this dict
            if 'state_dict' in state_dict: state_dict = state_dict['state_dict']
                
            # pretrained model expect 3 input_channels [R,G,B] if it was trained on videos 
            n_in_chns = state_dict['conv1.weight'].shape[1]
            # a work around for this is to squeeze the 3 channels into one as suggested in
            # https://stackoverflow.com/a/54777347/3293428
            if n_in_chns==3:
                state_dict['conv1.weight']= state_dict['conv1.weight'].sum(dim=1, keepdim=True)
                
            log = self.feature_extractor.load_state_dict(state_dict, strict=False)
            if debug_print:
                if log.missing_keys: print(f"[WARN] missing_keys in current model: {log.missing_keys}")
                # are there any layers that didnt match other than the fully connected layers?
                if log.unexpected_keys and len([l for l in log.unexpected_keys if 'fc' not in l])>0:                     
                    print(f"[WARN] unexpected_keys in pretrained model: {log.unexpected_keys}")
            
        # Adding linear layer
        self.classifier = nn.Linear(self.block_inplanes[3]*self.block.expansion, self.out_classes)
    
        ####Freezing the pretrain weights
        if freeze_feature_extractor == True:
            for name, layer in self.feature_extractor.named_parameters():
                layer.requires_grad = False
  
                if debug_print == True and "bias" not in name and "bn" not in name: 
                    print(f"layer {name.replace('.weight','')}({list(layer.shape)}) was frozen")

    def forward(self, x):
        h = self.feature_extractor(x)
        out = self.classifier(h)
        if self.task_type=='regression' or self.out_classes<=2:
            out = out.squeeze()
        if self.task_type=='regression':
            out = out.float()
        return out


class ResNet18(nn.Module):
    def __init__(self, out_classes=1,
                 task_type='classif',
                 freeze_feature_extractor=False,
                 pretrained_model='',
                 debug_print=False):
        """Args::
            out_classes: Number of classes your label has, for regression 'out_classes'=1. *Warning: for classif_binary the out_classes should also be 1.

            task_type: 'classif_binary','classif','regression'.

            freeze_feature_extractor(optional): If True, It will freeze all the layers in the ResNet except for the last linear layer.

            pretrained_model (optional): Path to pretrained weights,
                                          e.g pretrained_model=os.path.join(ICON_DIR, 'icon_utils/pretrained_models/r3d18_KM_200ep.pth')

            debug_print(optional): If True, It will print all the layers name and weights freeze.
        """
        super().__init__()

        self.out_classes = out_classes
        self.block_inplanes = [64, 128, 256, 512]
        self.block = BasicBlock
        self.feature_extractor = ResNet(block=self.block,
                                        layers=[2, 2, 2, 2],
                                        block_inplanes=self.block_inplanes,
                                        out_classes=self.out_classes,
                                        debug_print=debug_print)
        self.task_type = task_type
        self.pretrained_model = pretrained_model

        if self.pretrained_model:
            state_dict = torch.load(self.pretrained_model)
            if 'state_dict' in state_dict: state_dict = state_dict['state_dict']
            n_in_chns = state_dict['conv1.weight'].shape[1]
            if n_in_chns == 3:
                state_dict['conv1.weight'] = state_dict['conv1.weight'].sum(dim=1, keepdim=True)
            log = self.feature_extractor.load_state_dict(state_dict, strict=False)
            if debug_print:
                if log.missing_keys: print(f"[WARN] missing_keys in current model: {log.missing_keys}")
                if log.unexpected_keys and len([l for l in log.unexpected_keys if 'fc' not in l]) > 0:
                    print(f"[WARN] unexpected_keys in pretrained model: {log.unexpected_keys}")

        self.classifier = nn.Linear(self.block_inplanes[3] * self.block.expansion, self.out_classes)

        if freeze_feature_extractor:
            for name, layer in self.feature_extractor.named_parameters():
                layer.requires_grad = False
                if debug_print and "bias" not in name and "bn" not in name:
                    print(f"layer {name.replace('.weight', '')}({list(layer.shape)}) was frozen")

    def forward(self, x):
        h = self.feature_extractor(x)
        out = self.classifier(h)
        if self.task_type == 'regression' or self.out_classes <= 2:
            out = out.squeeze()
        if self.task_type == 'regression':
            out = out.float()
        return out


class ResNet34(nn.Module):
    def __init__(self, out_classes=1,
                 task_type='classif',
                 freeze_feature_extractor=False,
                 pretrained_model='',
                 debug_print=False):
        """Args::
            out_classes: Number of classes your label has, for regression 'out_classes'=1. *Warning: for classif_binary the out_classes should also be 1.

            task_type: 'classif_binary','classif','regression'.

            freeze_feature_extractor(optional): If True, It will freeze all the layers in the ResNet except for the last linear layer.

            pretrained_model (optional): Path to pretrained weights,
                                          e.g pretrained_model=os.path.join(ICON_DIR, 'icon_utils/pretrained_models/r3d34_KM_200ep.pth')

            debug_print(optional): If True, It will print all the layers name and weights freeze.
        """
        super().__init__()

        self.out_classes = out_classes
        self.block_inplanes = [64, 128, 256, 512]
        self.block = BasicBlock
        self.feature_extractor = ResNet(block=self.block,
                                        layers=[3, 4, 6, 3],
                                        block_inplanes=self.block_inplanes,
                                        out_classes=self.out_classes,
                                        debug_print=debug_print)
        self.task_type = task_type
        self.pretrained_model = pretrained_model

        if self.pretrained_model:
            state_dict = torch.load(self.pretrained_model)
            if 'state_dict' in state_dict: state_dict = state_dict['state_dict']
            n_in_chns = state_dict['conv1.weight'].shape[1]
            if n_in_chns == 3:
                state_dict['conv1.weight'] = state_dict['conv1.weight'].sum(dim=1, keepdim=True)
            log = self.feature_extractor.load_state_dict(state_dict, strict=False)
            if debug_print:
                if log.missing_keys: print(f"[WARN] missing_keys in current model: {log.missing_keys}")
                if log.unexpected_keys and len([l for l in log.unexpected_keys if 'fc' not in l]) > 0:
                    print(f"[WARN] unexpected_keys in pretrained model: {log.unexpected_keys}")

        self.classifier = nn.Linear(self.block_inplanes[3] * self.block.expansion, self.out_classes)

        if freeze_feature_extractor:
            for name, layer in self.feature_extractor.named_parameters():
                layer.requires_grad = False
                if debug_print and "bias" not in name and "bn" not in name:
                    print(f"layer {name.replace('.weight', '')}({list(layer.shape)}) was frozen")

    def forward(self, x):
        h = self.feature_extractor(x)
        out = self.classifier(h)
        if self.task_type == 'regression' or self.out_classes <= 2:
            out = out.squeeze()
        if self.task_type == 'regression':
            out = out.float()
        return out




#################################    Helper functions    ######################################
# Initialize weights ramdomly 
def _init_weights(m, func=init.kaiming_uniform_, debug_print=False):
    """Performs weight initialization for a layer.
    Parameters
    ----------
    m   :  The layer which weights should be initialized.
    func:  The sampling function from torch.nn.init class
           to use to initialize weights.
           Some other examples: init.xavier_normal_, 
           xavier_uniform_, kaiming_normal_
    Returns
    -------
    m:  Weight initialized layer.
    """ 
    if hasattr(m, 'weight') and ('BatchNorm' not in m.__class__.__name__):
        func(m.weight)
        # if debug_print: print(f'to mean={m.weight.mean()} std={m.weight.std()}')
        if m.bias is not None:
            init.constant_(m.bias, 0.001)
    # for layers like nn.BatchNorm3d, just reset the parameters
    elif hasattr(m, 'reset_parameters') and callable(m.reset_parameters): 
        m.reset_parameters()
    # else skip the layer and print out its name
    elif debug_print and len(list(m.children()))==0:
        print(f"[DEBUG][_init_weights] skipping layer {m}")