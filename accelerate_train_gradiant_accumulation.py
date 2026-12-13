#!/usr/bin/env python3
"""
LoRaFBSNet feedback-connection training -- single-file, Hugging Face Accelerate version.

All model / dataset / weight-loading / helper code below is copied VERBATIM from the
LoRaFBSNet_Wang_Model repository (src/...). The training logic (loss, optimizer, scheduler,
early stopping, best-model saving, resume checkpoint, plots, signal handling) follows
src/train_feedback/train.py; the only changes are the ones Accelerate/DDP strictly needs
(metric reduction across GPUs, rank-0-only saving, distributed sampler).

Kaggle (2 x T4):
    !accelerate launch --multi_gpu --num_processes 2 --mixed_precision no \
        /kaggle/working/accelerate_train.py --feedback 4-3 --epochs 10

Effective batch 32 via gradient accumulation (4 per GPU x 2 GPUs x 4 accumulation steps):
    !accelerate launch --multi_gpu --num_processes 2 --mixed_precision no \
        /kaggle/working/accelerate_train.py --feedback 4-3 --epochs 10 --effective-batch-size 32

Single GPU (still works):
    !accelerate launch --num_processes 1 --mixed_precision no /kaggle/working/accelerate_train.py
"""
import os
import re
import json
import signal
import argparse
import logging
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display on Kaggle
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.utils import set_seed
from spikingjelly.activation_based import functional


# ======================================================================
# src/utils/paths.py  (Kaggle branch)
# ======================================================================
DATA_ROOT = Path("/kaggle/input/datasets/matthewjansen/ucf101-action-recognition")
ANNOTATION_ROOT = Path("/kaggle/working/annotations")
WEIGHTS_ROOT = Path(
    "/kaggle/input/datasets/nasimjavdanii/lorafbs-weights/lorafb_snet18.pth"
)

OUTPUT_ROOT = Path("/kaggle/working/feedback_weights")


# ======================================================================
# src/utils/dataset_configs.py
# ======================================================================
baseline_configs = {
    "crop_size": (256, 256),
    "resize_size": (224, 224),
    "mean": [0.5, 0.6, 0.6],
    "std": [0.5, 0.5, 0.5],
    "primary_resize_size": (256, 340),
}

FRAMES_PER_CLIP = 16
STEP_BETWEEN_CLIPS = 16

BATCH_SIZE = 4
NUM_WORKERS = 2



# ======================================================================
# src/utils/functional.py  --  step-mode / backend helpers
# ======================================================================
import logging
from spikingjelly.activation_based import base, layer


def set_step_mode(net, step_mode, keep_instance):
    keep_step_mode_instance = (
        layer.StepModeContainer, layer.ElementWiseRecurrentContainer, layer.LinearRecurrentContainer
    )
    keep_step_mode_instance += keep_instance
    # step_mode of sub-modules in keep_step_mode_instance will not be changed
    
    keep_step_mode_containers = []
    for m in net.modules():
        if isinstance(m, keep_step_mode_instance):
            keep_step_mode_containers.append(m)
    
    for m in net.modules():
        if hasattr(m, "step_mode"):
            is_contained = False
            for container in keep_step_mode_containers:
                if not isinstance(m, keep_step_mode_instance) and m in container.modules():
                    is_contained = True
                    break
            if is_contained:
                # this function should not change step_mode of submodules in keep_step_mode_containers
                pass
            else:
                if not isinstance(m, (base.StepModule)):
                    logging.warning(f"Trying to set the step mode for {m}, which is not spikingjelly.activation_based"
                                    f".base.StepModule")
                m.step_mode = step_mode

def set_backend(net, backend, instance, keep_instance):
    keep_backend_instance = keep_instance
    
    keep_backend_containers = []
    for m in net.modules():
        if isinstance(m, keep_backend_instance):
            keep_backend_containers.append(m)

    for m in net.modules():
        if isinstance(m, instance):
            if hasattr(m, 'backend'):
                is_contained = False
                for container in keep_backend_containers:
                    if m in container.modules():
                        is_contained = True
                        break
                if is_contained:
                    pass
                else:
                    if not isinstance(m, base.MemoryModule):
                        logging.warning(
                            f'Trying to set the backend for {m}, which is not spikingjelly.activation_based.base.MemoryModule')
                    if backend in m.supported_backends:
                        m.backend = backend
                    else:
                        logging.warning(f'{m} does not supports for backend={backend}. It will still use backend={m.backend}.')


# ======================================================================
# src/model/feedback_manager.py  --  FeedbackConnection
# ======================================================================
import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate, layer

class FeedbackConnection(nn.Module):
    def __init__(self,source_channels,target_channels,source_stride,target_stride):
        super().__init__()
        self.last_output = None
        self.source_channels = source_channels
        self.target_channels = target_channels
        self.source_stride = source_stride
        self.target_stride = target_stride
        if source_stride % target_stride != 0:
            raise ValueError(
                f"Source Stride {source_stride} Must Be "
                f"Divisible by Target Stride {target_stride}"
            )
        scale_factor = source_stride // target_stride
        modules = []
        current_channels = source_channels
        if scale_factor > 1:
            if scale_factor & (scale_factor - 1) != 0:
                raise ValueError("Scale Factor must be a Power of 2")
            num_upsamples = int(torch.log2(torch.tensor(float(scale_factor))).item())
            for _ in range(num_upsamples):
                modules.append(
                    nn.ConvTranspose2d(
                        current_channels,
                        current_channels,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                        groups=current_channels,
                        bias=False
                    )
                )
                modules.append(layer.BatchNorm2d(current_channels))
                modules.append(neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True))
            if current_channels != target_channels:
                modules.append(
                    nn.Conv2d(
                        current_channels,
                        target_channels,
                        kernel_size=1,
                        bias=False
                    )
                )
                modules.append(neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True))
            self.feedback = nn.Sequential(*modules)
    def forward(self,x):
        out = self.feedback(x)
        self.last_output = out.detach()
        return out


# ======================================================================
# src/model/lorafb_snet.py  --  ConvRecurrentContainer / blocks / LoRaFBSNet
# ======================================================================
import torch
import torch.nn as nn
from spikingjelly.activation_based import base, layer, neuron, surrogate, functional

class ConvRecurrentContainer(base.MemoryModule):
    def __init__(self, sub_module, in_channels, out_channels, stride, step_mode="s", external_feedback_channels=0):
        super().__init__()
        self.step_mode = step_mode
        assert not hasattr(sub_module, "step_mode") or sub_module.step_mode == "s"
        self.sub_module_out_channels = out_channels
        self.sub_module = sub_module
        self.external_feedback_channels = external_feedback_channels
        if stride > 1:
            self.dwconv = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=3, stride=stride, 
                                             padding=1, output_padding=1, groups=out_channels, bias=False)
            self.bn1 = layer.BatchNorm2d(out_channels)
            self.sn1 = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        else:
            self.dwconv = None
        recurrent_fusion_channels = in_channels + out_channels
        self.pwconv = nn.Conv2d(recurrent_fusion_channels, in_channels, kernel_size=1, stride=1, bias=False)
        self.bn = layer.BatchNorm2d(in_channels)
        if external_feedback_channels > 0:
            self.feedback_pwconv = nn.Conv2d(external_feedback_channels, in_channels, kernel_size=1, bias=False)
            self.feedback_bn = layer.BatchNorm2d(in_channels)
            nn.init.normal_(self.feedback_pwconv.weight, mean=0.0, std=1e-3)
        else:
            self.feedback_pwconv = None
            self.feedback_bn = None
        self.sn = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.register_memory("y", None)
    
    def single_step_forward(self, x, external_feedback=None):
        if self.y is None:
            if self.dwconv is None:
                self.y = torch.zeros(x.size(0), self.sub_module_out_channels, x.size(2), x.size(3)).to(x)
            else:
                h = (x.size(2) + 2 - (3 - 1) - 1) // 2 + 1
                w = (x.size(3) + 2 - (3 - 1) - 1) // 2 + 1
                self.y = torch.zeros(x.size(0), self.sub_module_out_channels, h, w).to(x)
        if self.dwconv is None:
            recurrent = self.y
        else:
            recurrent = self.sn1(self.bn1(self.dwconv(self.y)))
        original_fusion = torch.cat([x, recurrent], dim=1)
        original_fusion = self.bn(self.pwconv(original_fusion))
        if self.feedback_pwconv is not None:
            if external_feedback is None:
                external_feedback = x.new_zeros(
                    x.shape[0],
                    self.external_feedback_channels,
                    x.shape[-2],
                    x.shape[-1]
                )
            if external_feedback.shape[-2:] != x.shape[-2:]:
                raise ValueError("External feedback spatial dimensions must match container input dimensions.")
            if external_feedback.shape[1] != self.external_feedback_channels:
                raise ValueError(
                    f"Expected {self.external_feedback_channels} "
                    f"feedback channels, got "
                    f"{external_feedback.shape[1]}."
                )
            feedback_fusion = self.feedback_pwconv(external_feedback)
            feedback_fusion = self.feedback_bn(
                feedback_fusion
            )
            fused = original_fusion + feedback_fusion
        else:
            fused = original_fusion
        fused = self.sn(fused)
        stage_output = self.sub_module(fused)
        self.y = stage_output
        return self.y


def sew_function(x, y, cnf):
    if cnf == "ADD":
        return x + y
    elif cnf == "AND":
        return x * y
    elif cnf == "OR":
        return x + y - x * y
    else:
        raise NotImplementedError


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return layer.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                        padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return layer.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, norm_layer=None, cnf=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = layer.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.sn1 = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.sn2 = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.downsample = downsample
        if downsample is not None:
            self.downsample_sn = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.stride = stride
        self.cnf = cnf
    
    def forward(self, x):
        identity = x
        
        out = self.sn1(self.bn1(self.conv1(x)))
        out = self.sn2(self.bn2(self.conv2(out)))
        
        if self.downsample is not None:
            identity = self.downsample_sn(self.downsample(x))
        
        out = sew_function(out, identity, self.cnf)
        
        return out
    
    def extra_repr(self):
        return super().extra_repr() + f"cnf={self.cnf}"


class Bottleneck(nn.Module):
    expansion = 4
    
    def __init__(self, in_planes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, norm_layer=None, cnf=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = layer.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        self.conv1 = conv1x1(in_planes, width)
        self.bn1 = norm_layer(width)
        self.sn1 = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.conv2 = conv3x3(width, width, stride, groups)
        self.bn2 = norm_layer(width)
        self.sn2 = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.sn3 = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.downsample = downsample
        if downsample is not None:
            self.downsample_sn = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.stride = stride
        self.cnf = cnf
    
    def forward(self, x):
        identity = x
        
        out = self.sn1(self.bn1(self.conv1(x)))
        out = self.sn2(self.bn2(self.conv2(out)))
        out = self.sn3(self.bn3(self.conv3(out)))
        
        if self.downsample is not None:
            identity = self.downsample_sn(self.downsample(x))
        
        out = sew_function(out, identity, self.cnf)
        
        return out
    
    def extra_repr(self):
        return super().extra_repr() + f"cnf={self.cnf}"


class LoRaFBSNet(nn.Module):
    def __init__(self, block, layers, num_classes=101, groups=1, width_per_groups=64, 
                 feedback_connection=None, norm_layer=None, cnf=None, zero_init_residual=False):
        super(LoRaFBSNet, self).__init__()
        if norm_layer is None:
            norm_layer = layer.BatchNorm2d
        self._norm_layer = norm_layer
        self.in_planes = 64
        self.stage_channels = {
            1: 64 * block.expansion,
            2: 128 * block.expansion,
            3: 256 * block.expansion,
            4: 512 * block.expansion
        }
        self.stage_strides = {
            1: 4,
            2: 8,
            3: 16,
            4: 32
        }

        self.stage_input_strides = {
            1: 4,
            2: 4,
            3: 8,
            4: 16
        }
        self.feedback_connection = tuple(feedback_connection or ())
        self.feedback_modules = nn.ModuleDict()
        incoming_feedback_channels = {i: 0 for i in range(1, 5)}
        for source, target in self.feedback_connection:
            if source not in (1, 2, 3, 4):
                raise ValueError(f"Invalid source stage: {source}")
            if target not in (1, 2, 3, 4):
                raise ValueError(f"Invalid target stage: {target}")
            if source <= target:
                raise ValueError("Feedback must connect a higher stage to a lower stage.")

            key = f"{source}_to_{target}"
            if key in self.feedback_modules:
                raise ValueError(f"Duplicate feedback connection: {key}")
            
            self.feedback_modules[key] = FeedbackConnection(
                source_channels=self.stage_channels[source],
                target_channels=self.stage_channels[target],
                source_stride=self.stage_strides[source],
                target_stride=self.stage_input_strides[target]
            )
            incoming_feedback_channels[target] += self.stage_channels[target]
        self.groups = groups
        self.base_width = width_per_groups
        self.conv1 = layer.Conv2d(3, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = self._norm_layer(self.in_planes)
        self.sn1 = neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True)
        self.maxpool = layer.MaxPool2d(kernel_size=3, stride=2, padding=1)
        layer1 = self._make_layer(block, 64, layers[0], cnf=cnf)
        self.recurrent_layer1 = ConvRecurrentContainer(layer1, in_channels=64, out_channels=self.stage_channels[1], stride=1, external_feedback_channels=incoming_feedback_channels[1])
        layer2 = self._make_layer(block, 128, layers[1], stride=2, cnf=cnf)
        self.recurrent_layer2 = ConvRecurrentContainer(layer2, in_channels=self.stage_channels[1], out_channels=self.stage_channels[2], stride=2, external_feedback_channels=incoming_feedback_channels[2])
        layer3 = self._make_layer(block, 256, layers[2], stride=2, cnf=cnf)
        self.recurrent_layer3 = ConvRecurrentContainer(layer3, in_channels=self.stage_channels[2], out_channels=self.stage_channels[3], stride=2, external_feedback_channels=incoming_feedback_channels[3])
        layer4 = self._make_layer(block, 512, layers[3], stride=2, cnf=cnf)
        self.recurrent_layer4 = ConvRecurrentContainer(layer4, in_channels=self.stage_channels[3], out_channels=self.stage_channels[4], stride=2, external_feedback_channels=incoming_feedback_channels[4])
        self.avgpool = layer.AdaptiveAvgPool2d((1, 1))
        self.fc = layer.Linear(self.stage_channels[4], num_classes)
        
        for m in self.modules():
            if isinstance(m, (layer.Conv2d, nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (layer.BatchNorm2d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        for m in self.modules():
            if isinstance(m, ConvRecurrentContainer):
                if m.feedback_pwconv is not None:
                    nn.init.normal_(m.feedback_pwconv.weight, mean=0.0, std=1e-3)
        
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)
    
    def _make_layer(self, block, planes, num_blocks, stride=1, cnf=None):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.in_planes, planes * block.expansion, stride),
                self._norm_layer(planes * block.expansion)
            )
        
        layers = []
        layers.append(block(self.in_planes, planes, stride, downsample, self.groups, self.base_width, self._norm_layer, cnf))
        self.in_planes = planes * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_planes, planes, groups=self.groups, base_width=self.base_width, norm_layer=self._norm_layer, cnf=cnf))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        functional.reset_net(self)
        T, B, C, H, W = x.shape
        stages = [self.recurrent_layer1, self.recurrent_layer2, self.recurrent_layer3, self.recurrent_layer4]
        outputs = []
        for t in range(T):
            x_t = x[t]
            x_t = self.conv1(x_t)
            x_t = self.bn1(x_t)
            x_t = self.sn1(x_t)
            x_t = self.maxpool(x_t)
            previous_outputs = [stage.y for stage in stages]
            for source_idx, stage in enumerate(stages):
                target_stage = source_idx + 1
                incoming_feedback = []
                for source, target in self.feedback_connection:
                    if target != target_stage:
                        continue
                    key = f"{source}_to_{target}"
                    source_feature = previous_outputs[source - 1]
                    if source_feature is None:
                        feedback_feature = x_t.new_zeros(B, self.stage_channels[target], x_t.shape[-2], x_t.shape[-1]).to(x_t)
                    else:
                        feedback_feature = self.feedback_modules[key](source_feature)
                
                    incoming_feedback.append(feedback_feature)
                if len(incoming_feedback) > 0:
                    external_feedback = torch.cat(incoming_feedback, dim=1)
                else:
                    external_feedback = None

                x_t = stage(x_t, external_feedback)
            pooled = self.avgpool(x_t)
            pooled = torch.flatten(pooled, 1)
            logits = self.fc(pooled)
            outputs.append(logits)
        outputs = torch.stack(outputs, dim=0)
        return outputs

        
def lorafb_snet18(**kwargs):
    return LoRaFBSNet(BasicBlock, [2, 2, 2, 2], **kwargs)


# ======================================================================
# src/train_feedback/load_weights.py  --  create_model / create_model_with_feedback
# ======================================================================
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from spikingjelly.activation_based import neuron

def create_model(weights_path, num_classes, device):
    """
    Create a LoRA-FB-SNet model with feedback connections and load pretrained weights.

    Args:
        num_classes (int): Number of output classes for the model.
        pretrained_weights_path (str or Path): Path to the pretrained weights file.
        device (torch.device): Device to load the model onto.

    Returns:
        torch.nn.Module: The model with feedback connections and loaded weights.
    """

    # ==========================================
    # 1. Initialize model
    # ==========================================
    model = lorafb_snet18(num_classes=num_classes, cnf="ADD")
    set_backend(model, 'cupy', neuron.BaseNode, (ConvRecurrentContainer,))
    set_step_mode(model, 'm',(ConvRecurrentContainer,))

    # ==========================================
    # 2. Load pretrained weights
    # ==========================================
    
    print(f"Loading weights from {weights_path}...", flush=True)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    
    else:
        state_dict = checkpoint
    
    # Remove DataParallel prefix
    state_dict = {
        k.replace("module.", ""): v
        for k, v in state_dict.items()
    }
    
    # Remap recurrent layer names
    new_state_dict = {}
    
    for k, v in state_dict.items():
        if ".sub_" in k:
            parts = k.split(".")
            for idx, part in enumerate(parts):
                if part.startswith("sub_") and part[4:].isdigit():
                    sub_idx = part.split("_")[1]
                    parts[idx] = "sub_module"
                    parts.insert(idx + 1, sub_idx)
                    break
            k = ".".join(parts)
        new_state_dict[k] = v

    # Load pretrained backbone weights
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict,strict=False)

    # ==========================================
    # 3. Feedbach connection weights detection and initialization
    # ==========================================
    unexpected_backbone_keys = [
        k for k in missing_keys
        if not k.startswith("feedback_modules.")
    ]
    if unexpected_backbone_keys:
        raise RuntimeError(
            f"Unexpected missing pretrained parameters: "
            f"{unexpected_backbone_keys}"
        )

    if unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected_keys}")

    # ==========================================
    # 4. Move model to device
    # ==========================================
    model.to(device)
    print("Pretrained weights loaded successfully.")
    print("Missing feedback parameters:", len(missing_keys))
    
    return model



def create_model_with_feedback(weights_path, feedback_connection, num_classes, device):
    """
    Initialize LoRaFB-SNet with external feedback connections
    and load compatible pretrained backbone weights.

    Newly introduced feedback parameters remain initialized
    by the current model.
    """

    # ==========================================
    # 1. Initialize model
    # ==========================================

    model = lorafb_snet18(num_classes=num_classes, cnf="ADD", feedback_connection=feedback_connection)
    set_backend(model, 'cupy', neuron.BaseNode, (ConvRecurrentContainer,))
    set_step_mode(model, 's', ())

    # ==========================================
    # 2. Load checkpoint
    # ==========================================

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    print(f"Loading weights from {weights_path}...", flush=True)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    # ==========================================
    # 3. Remove DataParallel prefix
    # ==========================================

    cleaned_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned_state_dict[key] = value

    # ==========================================
    # 4. Remap old recurrent layer names
    # ==========================================

    new_state_dict = {}
    for key, value in cleaned_state_dict.items():
        parts = key.split(".")
        for idx, part in enumerate(parts):
            if part.startswith("sub_") and part[4:].isdigit():
                sub_idx = part[4:]
                parts[idx] = "sub_module"
                parts.insert(idx + 1, sub_idx)
                break
        new_key = ".".join(parts)
        new_state_dict[new_key] = value

    # ==========================================
    # 5. Compare checkpoint and current model
    # ==========================================

    model_state = model.state_dict()
    compatible_state_dict = {}
    unexpected_checkpoint_keys = []
    shape_mismatches = []
    for key, value in new_state_dict.items():
        if key not in model_state:
            unexpected_checkpoint_keys.append(key)
            continue
        if value.shape != model_state[key].shape:
            shape_mismatches.append((key, tuple(value.shape), tuple(model_state[key].shape)))
            # Different classifier dimensions are allowed.
            if key in ["fc.weight", "fc.bias"]:
                continue
            continue
        compatible_state_dict[key] = value

    # ==========================================
    # 6. Load compatible weights
    # ==========================================

    missing_keys, unexpected_keys = model.load_state_dict(compatible_state_dict, strict=False)

    # ==========================================
    # 7. Identify expected feedback parameters
    # ==========================================

    def is_feedback_parameter(key):
        return (
            key.startswith("feedback_modules.")
            or ".feedback_pwconv." in key
            or ".feedback_bn." in key
        )

    allowed_missing_keys = [
        key for key in missing_keys
        if is_feedback_parameter(key)
        or key in ["fc.weight", "fc.bias"]
    ]

    unexpected_missing_keys = [
        key for key in missing_keys
        if key not in allowed_missing_keys
    ]

    # ==========================================
    # 8. Validate loading
    # ==========================================

    if unexpected_checkpoint_keys:
        raise RuntimeError(
            "Unexpected checkpoint keys:\n"
            + "\n".join(unexpected_checkpoint_keys)
        )
    if unexpected_keys:
        raise RuntimeError(f"Unexpected keys after loading: {unexpected_keys}")
    if unexpected_missing_keys:
        raise RuntimeError(
            "Missing pretrained backbone parameters:\n"
            + "\n".join(unexpected_missing_keys)
        )
    invalid_shape_mismatches = [
        item for item in shape_mismatches
        if item[0] not in ["fc.weight", "fc.bias"]
    ]
    if invalid_shape_mismatches:
        raise RuntimeError(
            "Backbone parameter shape mismatches:\n"
            + "\n".join(
                f"{key}: checkpoint={old_shape}, model={new_shape}"
                for key, old_shape, new_shape
                in invalid_shape_mismatches
            )
        )

    # ==========================================
    # 9. Initialize new feedback fusion weights
    # ==========================================

    # Small nonzero initialization allows gradients to reach
    # the upstream FeedbackConnection modules immediately.

    for module in model.modules():
        if (isinstance(module, ConvRecurrentContainer) and module.feedback_pwconv is not None):
            nn.init.normal_(module.feedback_pwconv.weight, mean=0.0, std=1e-3)

    # ==========================================
    # 10. Move model to device
    # ==========================================

    model = model.to(device)
    print("\nPretrained loading completed successfully.")
    print(f"Loaded parameters: {len(compatible_state_dict)}")
    print(f"New feedback parameters: {len(allowed_missing_keys)}")
    if shape_mismatches:
        print("\nSkipped classifier shape mismatches:")
        for key, old_shape, new_shape in shape_mismatches:
            print(
                f"  {key}: checkpoint={old_shape}, "
                f"model={new_shape}"
            )

    print("\nFeedback connections:", feedback_connection)

    return model

    


# ======================================================================
# src/utils/train_helper.py  --  configure_feedback_training / set_feedback_train_mode
# ======================================================================
from spikingjelly.activation_based import neuron


def configure_feedback_training(model):

    # Freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze top-down feedback connections
    for param in model.feedback_modules.parameters():
        param.requires_grad = True

    # Unfreeze feedback fusion inside target containers
    for module in model.modules():
        if isinstance(module, ConvRecurrentContainer):
            if module.feedback_pwconv is not None:
                for param in module.feedback_pwconv.parameters():
                    param.requires_grad = True
                for param in module.feedback_bn.parameters():
                    param.requires_grad = True

    # Collect all trainable parameters
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    return trainable_params


def set_feedback_train_mode(model):
    model.eval()                                  # frozen BN uses running stats
    for m in model.modules():
        if isinstance(m, neuron.BaseNode):
            m.train()                             # surrogate gradients need train mode
    model.feedback_modules.train()                # trainable feedback path (incl. its BN)
    for m in model.modules():
        if hasattr(m, "feedback_bn") and m.feedback_bn is not None:
            m.feedback_bn.train()
        # (the other BNs in the containers stay in eval)


# ======================================================================
# src/dataset/annotation.py  --  create_annotations
# ======================================================================
SPLITS = ["train", "val", "test"]

def create_annotations(split):

    split_root = DATA_ROOT / split
    annotation_dir = ANNOTATION_ROOT / split
    annotation_dir.mkdir(parents=True, exist_ok=True)

    video_paths = sorted(split_root.glob("*/*.avi"))

    relative_paths = [
        path.relative_to(split_root).as_posix()
        for path in video_paths
    ]

    assert len(relative_paths) > 0, f"No videos found in {split}"

    # The authors' class reads trainlist when train=True
    # and testlist when train=False.
    content = "\n".join(relative_paths) + "\n"

    (annotation_dir / "trainlist01.txt").write_text(content)
    (annotation_dir / "testlist01.txt").write_text(content)

    print(
        f"{split}: {len(relative_paths)} videos | "
        f"Annotations: {annotation_dir}"
    )


# ======================================================================
# src/dataset/transformer.py  --  dataset + collate + transforms
# ======================================================================
import torchvision
import torchvision.transforms as transforms
import torch
from torch.utils.data._utils.collate import default_collate


class UCF101WithVideoID(torchvision.datasets.UCF101):

    def __getitem__(self, idx):

        # Decode video clip
        try:
            video, audio, info, video_idx = self.video_clips.get_clip(idx)

        except Exception as e:
            print(
                f"[VIDEO DECODE ERROR] "
                f"Clip index: {idx} | "
                f"Error: {type(e).__name__}: {e}"
            )
            return None

        # Retrieve the correct label
        label = self.samples[self.indices[video_idx]][1]

        # Apply transformations
        if self.transform is not None:
            video = self.transform(video)

        return video, label


def safe_video_collate(batch):

    # Remove failed video clips
    batch = [item for item in batch if item is not None]

    # Entire batch failed
    if len(batch) == 0:
        return None

    return default_collate(batch)


class ConvertBHWCtoBCHW:

    def __call__(self, video):
        return video.permute(0, 3, 1, 2)


def get_baseline_transforms(train=True):

    transform_list = [
        ConvertBHWCtoBCHW(),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Resize(baseline_configs["primary_resize_size"]),
    ]

    if train:
        transform_list.append(
            transforms.RandomCrop(baseline_configs["crop_size"])
        )
    else:
        transform_list.append(
            transforms.CenterCrop(baseline_configs["crop_size"])
        )

    transform_list.extend([
        transforms.Resize(baseline_configs["resize_size"]),
        transforms.Normalize(
            mean=baseline_configs["mean"],
            std=baseline_configs["std"]
        )
    ])

    return transforms.Compose(transform_list)


# ======================================================================
# src/train_feedback/train.py  --  same logic, adapted for Accelerate (multi-GPU)
# Adaptations (only what DDP requires):
#   * metrics are summed across GPUs with accelerator.reduce
#   * files / prints are written by the main process only
#   * stop-signal and empty-batch decisions are synchronised across ranks
#   * forward goes through the DDP-wrapped model, everything else uses the unwrapped one
# ======================================================================
_STOP_REQUESTED = False


def _signal_stop_handler(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(
        f"\n[Signal {signum}] Stop/timeout signal received. "
        "Will save checkpoint, history, and plots safely...",
        flush=True
    )


def _any_rank(accelerator, device, flag):
    """True if `flag` is True on at least one rank (keeps all ranks in lock-step)."""
    t = torch.tensor(1 if flag else 0, device=device)
    return accelerator.reduce(t, reduction="sum").item() > 0


def _save_plots_and_history(history, out_dir, suffix=""):
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{suffix}" if suffix else ""

    # Save history in both NPZ and JSON formats
    np_payload = {
        key: np.asarray(value)
        for key, value in history.items()
    }
    np.savez(out_dir / f"training_history{tag}.npz", **np_payload)

    json_payload = {
        key: [float(v) for v in value]
        for key, value in history.items()
    }
    with open(out_dir / f"training_history{tag}.json", "w") as f:
        json.dump(json_payload, f, indent=2)

    actual_epochs = len(history.get("train_acc", []))
    if actual_epochs == 0:
        return

    epochs = np.arange(1, actual_epochs + 1)

    # Accuracy plot
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_acc"], marker="o", linewidth=2, label="Training Accuracy")
    plt.plot(epochs, history["val_acc"], marker="s", linewidth=2, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Feedback Connection Training Accuracy")
    plt.xticks(epochs)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"feedback_accuracy_curve{tag}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Loss plot
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Training Loss")
    plt.plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross Entropy Loss")
    plt.title("Feedback Connection Training Loss")
    plt.xticks(epochs)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"feedback_loss_curve{tag}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # LR plot (if available)
    if "lr" in history and len(history["lr"]) == actual_epochs:
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, history["lr"], marker="o", linewidth=2, label="Learning Rate")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.xticks(epochs)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"learning_rate_curve{tag}.png", dpi=300, bbox_inches="tight")
        plt.close()


def _atomic_save(obj, path):
    """Write to a temp file first, then rename: a session killed mid-write never leaves a corrupt checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _save_best_files(model, state):
    """best_feedback_model.pth + best_feedback_connection.pth (model must hold the weights of `state`)."""
    torch.save(state, OUTPUT_ROOT / "best_feedback_model.pth")

    feedback_state = {}
    for name, module in model.named_modules():
        if name == "feedback_modules":
            feedback_state["feedback_modules"] = module.state_dict()
        elif isinstance(module, ConvRecurrentContainer):
            if module.feedback_pwconv is not None:
                feedback_state[f"{name}.feedback_pwconv"] = (
                    module.feedback_pwconv.state_dict()
                )
                if module.feedback_bn is not None:
                    feedback_state[f"{name}.feedback_bn"] = (
                        module.feedback_bn.state_dict()
                    )

    torch.save(feedback_state, OUTPUT_ROOT / "best_feedback_connection.pth")


def _save_resume_checkpoint(
    out_dir,
    epoch_idx,
    model,
    optimizer,
    scheduler,
    history,
    best_val_acc,
    best_val_loss,
    early_best_loss,
    early_best_acc,
    patience_counter,
    best_model_state,
    pending_val=None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": epoch_idx,
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "history": history,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "early_best_loss": early_best_loss,
        "early_best_acc": early_best_acc,
        "patience_counter": patience_counter,
        "best_model_state": best_model_state,
        # Set when training of `epoch+1` finished but its validation did not: resume runs validation only.
        "pending_val": pending_val,
    }
    _atomic_save(ckpt, out_dir / "latest_resume_checkpoint.pth")


def _resolve_resume_path(resume_from):
    """--resume-from may be a file or a folder (e.g. a Kaggle input dataset, searched recursively).
    Falls back to OUTPUT_ROOT when not given."""
    if resume_from:
        path = Path(resume_from)
        if path.is_dir():
            found = sorted(path.rglob("latest_resume_checkpoint.pth"))
            if not found:
                found = sorted(path.rglob("*.pth"))
            if len(found) == 0:
                listing = [str(x) for x in sorted(path.rglob("*"))][:30]
                raise FileNotFoundError(f"No .pth checkpoint inside {path}. Contents: {listing}")
            if len(found) > 1:
                raise FileNotFoundError(
                    f"Several checkpoints inside {path}; pass the exact file with --resume-from: "
                    f"{[str(x) for x in found]}"
                )
            return found[0]
        if not path.is_file():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {path}")
        return path
    path = OUTPUT_ROOT / "latest_resume_checkpoint.pth"
    return path if path.is_file() else None


def _try_resume_checkpoint(ckpt_path, model, optimizer, scheduler, device):
    if ckpt_path is None:
        return None

    print(f"\nFound resume checkpoint at {ckpt_path}. Resuming...", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        # Full checkpoint (written by this script / the repo trainer)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler is not None and ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        return ckpt

    # Model-only checkpoint (checkpoint_epoch_N.pth from the old DDP script): optimizer starts fresh,
    # the LR schedule is fast-forwarded by N epochs.
    match = re.search(r"checkpoint_epoch_(\d+)", Path(ckpt_path).name)
    if match is None:
        raise ValueError(
            f"{ckpt_path} is a model-only checkpoint; its file name must look like checkpoint_epoch_N.pth "
            "so the number of completed epochs is known."
        )
    done_epochs = int(match.group(1))
    model.load_state_dict(ckpt)
    model.to(device)
    for _ in range(done_epochs):
        scheduler.step()
    return {"epoch": done_epochs - 1}


def sync_buffers_from_rank0(model):
    """Keep BatchNorm running stats identical on all GPUs (DDP does not sync them in eval-mode BNs)."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        for buffer in model.buffers():
            torch.distributed.broadcast(buffer.data, src=0)


def train_one_epoch(accelerator, model, train_loader, criterion, optimizer, device, accum_steps=1):
    real_model = accelerator.unwrap_model(model)
    set_feedback_train_mode(real_model)
    stats = torch.zeros(3, device=device)  # sum(loss*n), correct, total

    trainable = [p for p in real_model.parameters() if p.requires_grad]
    pending = 0  # micro-batches whose gradients are accumulated but not yet applied

    def _apply_step(n_micro):
        # a last, incomplete window has fewer than accum_steps micro-batches: rescale to a true mean
        if n_micro != accum_steps:
            for p in trainable:
                if p.grad is not None:
                    p.grad.mul_(accum_steps / n_micro)
        # Clip all trainable feedback gradients (once per optimizer step, on the accumulated gradient)
        torch.nn.utils.clip_grad_norm_(
            [p for p in trainable if p.grad is not None],
            max_norm=1.0
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    optimizer.zero_grad(set_to_none=True)  # no stale gradients from an interrupted epoch

    for batch_idx, batch in enumerate(train_loader):
        # Stop request: all ranks must leave the loop at the same batch (otherwise DDP hangs)
        if _any_rank(accelerator, device, _STOP_REQUESTED):
            accelerator.print(
                f"\n[Stop requested] Ending epoch early at batch {batch_idx}/{len(train_loader)}.",
                flush=True
            )
            break

        # Undecodable batch (safe_video_collate returned None): skip it on every rank together
        if _any_rank(accelerator, device, batch is None):
            accelerator.print(f"[skip] batch {batch_idx}: empty batch on at least one rank", flush=True)
            continue

        clips, labels = batch
        functional.reset_net(real_model)
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # B,T,C,H,W -> T,B,C,H,W
        clips = clips.permute(1, 0, 2, 3, 4).contiguous()

        # Forward
        outputs = model(clips)

        # Temporal average
        outputs = outputs.mean(0)
        loss = criterion(outputs, labels)

        # Backpropagation: gradients are averaged across GPUs by DDP at every micro-batch
        # and summed over the accumulation window -> divide the loss by accum_steps to get a mean.
        # (The feedback parameters are tiny, so the per-micro-batch all-reduce is negligible
        #  and no_sync() is not needed.)
        accelerator.backward(loss / accum_steps)
        pending += 1

        if pending == accum_steps:
            _apply_step(pending)
            pending = 0

        # Metrics
        batch_size = labels.size(0)
        predictions = outputs.argmax(dim=1)
        stats += torch.stack([
            loss.detach() * batch_size,
            predictions.eq(labels).sum().float(),
            torch.tensor(float(batch_size), device=device),
        ])

        if batch_idx % 20 == 0:
            accelerator.print(
                f"Train [{batch_idx+1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f} "
                f"Acc (rank0): {100.0 * stats[1].item() / max(stats[2].item(), 1):.2f}%",
                flush=True
            )

    else:
        # Loop finished without a stop request: apply the leftover (incomplete) accumulation window
        if pending > 0:
            _apply_step(pending)

    stats = accelerator.reduce(stats, reduction="sum")
    total = stats[2].item()
    if total == 0:
        raise RuntimeError("Training loader produced 0 samples (empty loader or immediate stop).")

    return stats[0].item() / total, 100.0 * stats[1].item() / total


@torch.no_grad()
def validate_one_epoch(accelerator, model, val_loader, criterion, device):
    # Validation runs on the unwrapped model: no gradient sync is needed and the
    # per-rank shards may contain a different number of batches.
    real_model = accelerator.unwrap_model(model)
    real_model.eval()
    stats = torch.zeros(3, device=device)

    for batch in val_loader:
        if batch is None:  # all clips of this batch failed to decode
            continue
        clips, labels = batch
        functional.reset_net(real_model)
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # B,T,C,H,W -> T,B,C,H,W
        clips = clips.permute(1, 0, 2, 3, 4).contiguous()
        outputs = real_model(clips)

        # Temporal average
        outputs = outputs.mean(0)
        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)
        batch_size = labels.size(0)
        stats += torch.stack([
            loss.detach() * batch_size,
            predictions.eq(labels).sum().float(),
            torch.tensor(float(batch_size), device=device),
        ])

    stats = accelerator.reduce(stats, reduction="sum")
    total = stats[2].item()
    if total == 0:
        raise RuntimeError("Validation loader is empty!")

    return stats[0].item() / total, 100.0 * stats[1].item() / total


def _build_scheduler(optimizer, num_epochs, warmup_epochs=0):
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, num_epochs - warmup_epochs)
    )
    if warmup_epochs <= 0 or num_epochs <= 1:
        return cosine

    warmup_epochs = min(warmup_epochs, num_epochs - 1)
    warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs
    )
    return optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs]
    )


def train_model(
    accelerator,
    model,
    train_loader,
    val_loader,
    num_epochs,
    device,
    patience=4,
    min_delta_loss=1e-4,
    min_delta_acc=0.1,
    lr=3e-5,
    weight_decay=1e-2,
    label_smoothing=0.1,
    warmup_epochs=0,
    resume=True,
    resume_from=None,
    accum_steps=1,
):
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    is_main = accelerator.is_main_process

    # Register signal handlers for graceful timeout/termination flush
    prev_sigterm = signal.signal(signal.SIGTERM, _signal_stop_handler)
    prev_sigint = signal.signal(signal.SIGINT, _signal_stop_handler)

    # ==========================================
    # 1. Configure feedback-only training
    #    (trainable set must be fixed BEFORE accelerator.prepare wraps the model)
    # ==========================================
    functional.set_step_mode(model.feedback_modules, step_mode='s')
    trainable_params = configure_feedback_training(model)

    trainable = [
        n for n, p in model.named_parameters()
        if p.requires_grad
    ]
    accelerator.print("Trainable parameters:", len(trainable))
    accelerator.print(trainable[:10])

    # ==========================================
    # 2. Loss, optimizer, scheduler
    # ==========================================
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=weight_decay
    )
    scheduler = _build_scheduler(optimizer, num_epochs, warmup_epochs=warmup_epochs)

    model, optimizer = accelerator.prepare(model, optimizer)
    real_model = accelerator.unwrap_model(model)

    # ==========================================
    # 3. Training history & resume state
    # ==========================================
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    early_best_loss = float("inf")
    early_best_acc = -1.0
    patience_counter = 0
    best_model_state = None
    pending_val = None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    accelerator.wait_for_everyone()
    if resume:
        ckpt = _try_resume_checkpoint(
            _resolve_resume_path(resume_from), real_model, optimizer, scheduler, device
        )
        if ckpt is not None:
            start_epoch = ckpt.get("epoch", -1) + 1
            history = ckpt.get("history", history)
            best_val_acc = ckpt.get("best_val_acc", best_val_acc)
            best_val_loss = ckpt.get("best_val_loss", best_val_loss)
            early_best_loss = ckpt.get("early_best_loss", early_best_loss)
            early_best_acc = ckpt.get("early_best_acc", early_best_acc)
            patience_counter = ckpt.get("patience_counter", patience_counter)
            best_model_state = ckpt.get("best_model_state", best_model_state)
            pending_val = ckpt.get("pending_val")
            if pending_val is not None:
                start_epoch = pending_val["epoch"]
            accelerator.print(f"Resuming training from epoch {start_epoch + 1}/{num_epochs}", flush=True)
            if pending_val is not None:
                accelerator.print(
                    f"Epoch {start_epoch + 1} was already trained; only its validation will run first.",
                    flush=True
                )

            # New session / new account: the best_* files do not exist in the fresh working dir yet.
            # Recreate them from the best weights stored in the checkpoint.
            if (
                is_main
                and best_model_state is not None
                and not (OUTPUT_ROOT / "best_feedback_model.pth").exists()
            ):
                current_state = {k: v.detach().cpu().clone() for k, v in real_model.state_dict().items()}
                real_model.load_state_dict(best_model_state)
                _save_best_files(real_model, best_model_state)
                real_model.load_state_dict(current_state)
                print("Best-model files restored from the resume checkpoint.", flush=True)
    accelerator.wait_for_everyone()

    # ==========================================
    # 4. Training loop (fault-tolerant)
    # ==========================================
    interrupted_reason = None

    try:
        for epoch in range(start_epoch, num_epochs):
            if _any_rank(accelerator, device, _STOP_REQUESTED):
                interrupted_reason = "Stop/SIGTERM signal received before epoch start."
                break

            accelerator.print(f"\n{'='*55}", flush=True)
            accelerator.print(f"Epoch {epoch+1}/{num_epochs}", flush=True)
            accelerator.print(f"{'='*55}", flush=True)

            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            current_lr = optimizer.param_groups[0]["lr"]

            trained_now = pending_val is None or pending_val["epoch"] != epoch
            if trained_now:
                train_loss, train_acc = train_one_epoch(
                    accelerator,
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    device,
                    accum_steps=accum_steps
                )
            else:
                # Training of this epoch finished in the previous session; only validation is missing.
                train_loss, train_acc = pending_val["train_loss"], pending_val["train_acc"]
                current_lr = pending_val["lr"]
                pending_val = None
                accelerator.print("Training of this epoch was already completed -> validation only.", flush=True)

            # If stopped mid-epoch with partial batches, save partial history/plots and exit cleanly
            if _any_rank(accelerator, device, _STOP_REQUESTED):
                interrupted_reason = f"Stop/SIGTERM signal received mid-epoch {epoch+1}."
                sync_buffers_from_rank0(real_model)
                accelerator.wait_for_everyone()
                if is_main:
                    _save_resume_checkpoint(
                        OUTPUT_ROOT,
                        epoch - 1,  # epoch-1 may be -1: resume then repeats this (first) epoch
                        real_model,
                        optimizer,
                        scheduler,
                        history,
                        best_val_acc,
                        best_val_loss,
                        early_best_loss,
                        early_best_acc,
                        patience_counter,
                        best_model_state,
                    )
                    _save_plots_and_history(history, OUTPUT_ROOT, suffix="partial")
                accelerator.wait_for_everyone()
                break

            sync_buffers_from_rank0(real_model)

            # Save right after training, BEFORE validation: if validation crashes (e.g. a DataLoader
            # worker killed by the OOM killer) the finished training epoch is not lost.
            if trained_now:
                accelerator.wait_for_everyone()
                if is_main:
                    _save_resume_checkpoint(
                        OUTPUT_ROOT,
                        epoch - 1,
                        real_model,
                        optimizer,
                        scheduler,
                        history,
                        best_val_acc,
                        best_val_loss,
                        early_best_loss,
                        early_best_acc,
                        patience_counter,
                        best_model_state,
                        pending_val={
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "train_acc": train_acc,
                            "lr": current_lr,
                        },
                    )
                    print("Post-training checkpoint saved (validation still pending).", flush=True)
                accelerator.wait_for_everyone()

            val_loss, val_acc = validate_one_epoch(
                accelerator,
                model,
                val_loader,
                criterion,
                device
            )

            scheduler.step()

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["lr"].append(current_lr)

            accelerator.print(f"\nTrain Loss: {train_loss:.4f}", flush=True)
            accelerator.print(f"Train Acc:  {train_acc:.2f}%", flush=True)
            accelerator.print(f"Val Loss:   {val_loss:.4f}", flush=True)
            accelerator.print(f"Val Acc:    {val_acc:.2f}%", flush=True)
            accelerator.print(f"LR:         {current_lr:.7f}", flush=True)

            # Save best model
            is_best = (
                val_acc > best_val_acc
                or (
                    val_acc == best_val_acc
                    and val_loss < best_val_loss
                )
            )

            if is_best:
                best_val_acc = val_acc
                best_val_loss = val_loss

                best_model_state = {
                    k: v.detach().cpu().clone()
                    for k, v in real_model.state_dict().items()
                }

                if is_main:
                    _save_best_files(real_model, best_model_state)

                accelerator.print("\n*** Best feedback model saved! ***", flush=True)

            # Early Stopping
            loss_improved = val_loss < early_best_loss - min_delta_loss
            acc_improved = val_acc > early_best_acc + min_delta_acc

            if loss_improved:
                early_best_loss = val_loss
            if acc_improved:
                early_best_acc = val_acc

            if loss_improved or acc_improved:
                patience_counter = 0
                accelerator.print("Early stopping: Validation improved.", flush=True)
            else:
                patience_counter += 1
                accelerator.print(
                    f"No significant improvement: "
                    f"{patience_counter}/{patience}",
                    flush=True
                )

            # Save resumable checkpoint + plots + logs after EVERY completed epoch
            accelerator.wait_for_everyone()
            if is_main:
                _save_resume_checkpoint(
                    OUTPUT_ROOT,
                    epoch,
                    real_model,
                    optimizer,
                    scheduler,
                    history,
                    best_val_acc,
                    best_val_loss,
                    early_best_loss,
                    early_best_acc,
                    patience_counter,
                    best_model_state,
                )
                _save_plots_and_history(history, OUTPUT_ROOT)

                # Model-only checkpoint after every epoch (same naming as the old DDP script)
                epoch_ckpt = OUTPUT_ROOT / f"checkpoint_epoch_{epoch + 1}.pth"
                _atomic_save(
                    {k: v.detach().cpu() for k, v in real_model.state_dict().items()},
                    epoch_ckpt
                )
                print(f"Checkpoint saved: {epoch_ckpt}", flush=True)
                print(
                    f"Resume checkpoint saved: {OUTPUT_ROOT / 'latest_resume_checkpoint.pth'}",
                    flush=True
                )
            accelerator.wait_for_everyone()

            accelerator.print("-" * 55, flush=True)

            if patience_counter >= patience:
                accelerator.print("\nEarly stopping triggered!", flush=True)
                accelerator.print(f"Training stopped at epoch {epoch+1}", flush=True)
                break

            if _any_rank(accelerator, device, _STOP_REQUESTED):
                interrupted_reason = f"Stop/SIGTERM signal received after epoch {epoch+1}."
                break

    except (KeyboardInterrupt, Exception) as exc:
        interrupted_reason = f"{type(exc).__name__}: {exc}"
        print(f"\n[Interrupted] {interrupted_reason}", flush=True)
        if is_main:
            print("Saving latest history and plots before exiting...", flush=True)
            _save_plots_and_history(history, OUTPUT_ROOT, suffix="partial")
        raise

    finally:
        # Always flush plots & history if at least 1 epoch was recorded, and restore signal handlers
        if is_main and len(history.get("train_acc", [])) > 0:
            _save_plots_and_history(history, OUTPUT_ROOT)
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    # ==========================================
    # 5. Restore best model
    # ==========================================
    if best_model_state is not None:
        real_model.load_state_dict(best_model_state)
        accelerator.print("\nBest model weights restored.", flush=True)

    # ==========================================
    # 6. Final plots & report
    # ==========================================
    accelerator.wait_for_everyone()
    if is_main:
        _save_plots_and_history(history, OUTPUT_ROOT)
        accelerator.print(f"Outputs saved in: {OUTPUT_ROOT}", flush=True)
    accelerator.wait_for_everyone()

    return history


# ======================================================================
# main.py  --  same flow as the repo's main.py, launched through Accelerate
#   model = create_model_with_feedback(WEIGHTS_ROOT, feedback_connection=[(4, 3)], num_classes=101)
#   train_model(model, train_loader, val_loader, num_epochs=10, ...)
# ======================================================================
def parse_feedback(text):
    # "4-3" -> [(4, 3)] ; "4-3,3-2" -> [(4, 3), (3, 2)]
    return [tuple(int(x) for x in pair.split("-")) for pair in text.split(",")]


def _ensure_torch_file(path, dst, build):
    """Kaggle auto-extracts uploaded .pth files (they are zip archives) into folders
    (data.pkl, data/0, data/1, ...). Re-zip such a folder into a normal file torch.load can read.
    Returns the original path untouched when no re-zip is needed. Only the main process builds `dst`."""
    import zipfile

    path = Path(path)
    if not path.is_dir():
        return path
    if (path / "data.pkl").is_file():
        src = path
    else:
        src = next((q.parent for q in sorted(path.rglob("data.pkl"))), None)
    if src is None:
        return path

    if build:
        tmp = dst.with_name(dst.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            for f in sorted(src.rglob("*")):
                if f.is_file():
                    zf.write(f, arcname=f"archive/{f.relative_to(src).as_posix()}")
        os.replace(tmp, dst)
        print(f"Re-zipped extracted checkpoint folder {src} -> {dst}", flush=True)
    return dst


def main():
    global DATA_ROOT, ANNOTATION_ROOT, OUTPUT_ROOT, WEIGHTS_ROOT

    parser = argparse.ArgumentParser(description="LoRaFBSNet feedback training (Accelerate)")
    parser.add_argument("--feedback", default="4-3", help="e.g. 4-3 or 4-3,3-2 (repo main.py: 4-3)")
    parser.add_argument("--epochs", type=int, default=10, help="Target total epochs (repo main.py: 10)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Per-GPU batch size (repo: 8)")
    parser.add_argument(
        "--effective-batch-size", type=int, default=None,
        help="Target global batch size (e.g. 32). Gradient accumulation steps are derived as "
             "effective / (per-GPU batch * num GPUs). Default: no accumulation.")
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true", help="Ignore any resume checkpoint")
    parser.add_argument(
        "--resume-from", default=None,
        help="Checkpoint file or folder to continue from (e.g. /kaggle/input/<dataset>/latest_resume_checkpoint.pth). "
             "Also accepts a model-only checkpoint_epoch_N.pth. Default: <output-root>/latest_resume_checkpoint.pth")
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument("--annotation-root", default=str(ANNOTATION_ROOT))
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--weights", default=str(WEIGHTS_ROOT))
    args = parser.parse_args()

    DATA_ROOT = Path(args.data_root)
    ANNOTATION_ROOT = Path(args.annotation_root)
    OUTPUT_ROOT = Path(args.output_root)
    WEIGHTS_ROOT = Path(args.weights)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        mixed_precision="no",
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=60))],
    )
    set_seed(args.seed)

    # Kaggle may have extracted uploaded .pth files into folders: rebuild loadable files (main process only)
    resume_from = args.resume_from
    if resume_from:
        resume_from = _ensure_torch_file(
            resume_from, Path("/kaggle/working/_resume_rezipped.pth"), accelerator.is_main_process
        )
    WEIGHTS_ROOT = _ensure_torch_file(
        WEIGHTS_ROOT, Path("/kaggle/working/_weights_rezipped.pth"), accelerator.is_main_process
    )
    accelerator.wait_for_everyone()
    device = accelerator.device
    rank, world = accelerator.process_index, accelerator.num_processes
    accum_steps = 1
    if args.effective_batch_size is not None:
        per_step = args.batch_size * world
        if args.effective_batch_size % per_step != 0:
            raise ValueError(
                f"--effective-batch-size {args.effective_batch_size} must be a multiple of "
                f"per-GPU batch ({args.batch_size}) x GPUs ({world}) = {per_step}"
            )
        accum_steps = args.effective_batch_size // per_step
    accelerator.print(
        f"Processes: {world} | per-GPU batch: {args.batch_size} | accumulation steps: {accum_steps} | "
        f"effective batch: {args.batch_size * world * accum_steps}"
    )
    print(f"rank {rank} -> {device}", flush=True)

    # ---- annotations: written once by the main process (avoids concurrent writes) ----
    if accelerator.is_main_process:
        create_annotations("train")
        create_annotations("val")
    accelerator.wait_for_everyone()

    # ---- datasets (same arguments as src/dataset/dataloaders.py) ----
    train_dataset = UCF101WithVideoID(
        root=str(DATA_ROOT / "train"),
        annotation_path=str(ANNOTATION_ROOT / "train"),
        frames_per_clip=FRAMES_PER_CLIP,
        step_between_clips=STEP_BETWEEN_CLIPS,
        fold=1,
        train=True,
        transform=get_baseline_transforms(train=True)
    )
    val_dataset = UCF101WithVideoID(
        root=str(DATA_ROOT / "val"),
        annotation_path=str(ANNOTATION_ROOT / "val"),
        frames_per_clip=FRAMES_PER_CLIP,
        step_between_clips=STEP_BETWEEN_CLIPS,
        fold=1,
        train=False,
        transform=get_baseline_transforms(train=False)
    )

    # ---- loaders (same settings as the repo; DistributedSampler replaces shuffle=True) ----
    common_loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "collate_fn": safe_video_collate,
        # Not persistent: train workers are shut down before validation starts (lower host RAM use)
        "persistent_workers": False,
    }
    if args.num_workers > 0:
        common_loader_args["prefetch_factor"] = 2

    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world, rank=rank, shuffle=True,
        seed=args.seed, drop_last=True
    )
    train_video_loader = DataLoader(train_dataset, sampler=train_sampler, **common_loader_args)

    # disjoint, unpadded validation shards: every validation clip is counted exactly once
    val_shard = torch.utils.data.Subset(val_dataset, list(range(len(val_dataset)))[rank::world])
    val_video_loader = DataLoader(val_shard, shuffle=False, **common_loader_args)

    # ---- model ----
    model = create_model_with_feedback(
        WEIGHTS_ROOT,
        feedback_connection=parse_feedback(args.feedback),
        num_classes=101,
        device=device
    )

    history = train_model(
        accelerator,
        model,
        train_video_loader,
        val_video_loader,
        num_epochs=args.epochs,
        device=device,
        resume=not args.no_resume,
        resume_from=str(resume_from) if resume_from else None,
        accum_steps=accum_steps,
    )
    accelerator.end_training()
    return history


if __name__ == "__main__":
    main()