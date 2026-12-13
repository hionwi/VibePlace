"""PyTorch counterpart of mobile_model.py, with explicit TensorFlow SAME padding.

The weighted layer names match Keras. Run numerical checks on the laboratory host.
Export only copies learned weights; it does not fit or recalibrate the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURE_VERSION = "vibeplace-tiny-mobile-v1"


class SameConv2d(nn.Conv2d):
    """TensorFlow SAME: extra padding goes on the bottom/right for odd totals."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=(1, 1), groups=1):
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                         padding=0, dilation=1, groups=groups, bias=False)

    def forward(self, value):
        height, width = value.shape[-2:]
        out_height = (height + self.stride[0] - 1) // self.stride[0]
        out_width = (width + self.stride[1] - 1) // self.stride[1]
        pad_height = max(0, (out_height - 1) * self.stride[0] + self.kernel_size[0] - height)
        pad_width = max(0, (out_width - 1) * self.stride[1] + self.kernel_size[1] - width)
        value = F.pad(value, (pad_width // 2, pad_width - pad_width // 2,
                              pad_height // 2, pad_height - pad_height // 2))
        return F.conv2d(value, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


class TinyVibePlace(nn.Module):
    def __init__(self, fusion=True):
        super().__init__()
        self.fusion = bool(fusion)
        self._add_conv("audio_stem", 1, 16, (3, 3), (2, 2))
        self._add_separable("audio_ds1", 16, 24, (3, 3), (2, 2))
        self._add_separable("audio_ds2", 24, 32, (3, 3), (2, 1))
        self._add_separable("audio_ds3", 32, 48, (3, 3), (2, 1))
        self.audio_embedding = nn.Linear(4 * 48, 64)
        if self.fusion:
            self._add_conv("accel_stem", 4, 16, (1, 5), (1, 2))
            self._add_separable("accel_ds1", 16, 24, (1, 5), (1, 2))
            self._add_separable("accel_ds2", 24, 32, (1, 5), (1, 2))
            self.accel_embedding = nn.Linear(32, 32)
        self.fusion_embedding = nn.Linear(64 + (32 if self.fusion else 0) + 1, 64)
        self.surface_logits = nn.Linear(64, 4)
        self.reset_keras_style_parameters()

    def _add_conv(self, name, inputs, outputs, kernel, stride):
        self.add_module(name + "_conv", SameConv2d(inputs, outputs, kernel, stride))
        # Keras BN defaults: epsilon=.001, retained moving-stat momentum=.99.
        self.add_module(name + "_bn", nn.BatchNorm2d(outputs, eps=0.001, momentum=0.01))
        self.add_module(name + "_relu", nn.ReLU6())

    def _add_separable(self, name, inputs, outputs, kernel, stride):
        self.add_module(name + "_dw", SameConv2d(inputs, inputs, kernel, stride, groups=inputs))
        self.add_module(name + "_dw_bn", nn.BatchNorm2d(inputs, eps=0.001, momentum=0.01))
        self.add_module(name + "_dw_relu", nn.ReLU6())
        self._add_conv(name + "_pw", inputs, outputs, (1, 1), (1, 1))

    def _conv(self, value, name):
        return getattr(self, name + "_relu")(
            getattr(self, name + "_bn")(getattr(self, name + "_conv")(value)))

    def _separable(self, value, name):
        value = getattr(self, name + "_dw_relu")(
            getattr(self, name + "_dw_bn")(getattr(self, name + "_dw")(value)))
        return self._conv(value, name + "_pw")

    def forward(self, audio, accel, level, return_embedding=False):
        """Inputs: audio[N,64,T], accel[N,S,4] or None, level[N,1]."""
        value = audio.unsqueeze(1)
        value = self._conv(value, "audio_stem")
        value = self._separable(value, "audio_ds1")
        value = self._separable(value, "audio_ds2")
        value = self._separable(value, "audio_ds3")
        value = value.mean(dim=3, keepdim=True)
        # Keras flattens NHWC (N,F,1,C), so frequency must precede channel.
        value = value.permute(0, 2, 3, 1).contiguous().flatten(start_dim=1)
        audio_embedding = F.relu(self.audio_embedding(value))
        features = [audio_embedding]
        if self.fusion:
            if accel is None:
                raise ValueError("Fusion model requires acceleration input")
            value = accel.permute(0, 2, 1).unsqueeze(2)
            value = self._conv(value, "accel_stem")
            value = self._separable(value, "accel_ds1")
            value = self._separable(value, "accel_ds2")
            value = value.mean(dim=3, keepdim=True)
            value = value.permute(0, 2, 3, 1).contiguous().flatten(start_dim=1)
            features.append(F.relu(self.accel_embedding(value)))
        features.append(level.reshape(-1, 1))
        embedding = F.relu(self.fusion_embedding(torch.cat(features, dim=1)))
        logits = self.surface_logits(embedding)
        return (logits, embedding) if return_embedding else logits

    def reset_keras_style_parameters(self):
        """Glorot-style kernels, zero biases; RNG is controlled by the training seed."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                if module.groups == module.in_channels and module.out_channels == module.in_channels:
                    # Keras depthwise kernel is H,W,C,1; Glorot fan-in/out use that shape.
                    spatial = module.kernel_size[0] * module.kernel_size[1]
                    bound = (6.0 / (spatial * (module.in_channels + 1))) ** 0.5
                    nn.init.uniform_(module.weight, -bound, bound)
                else:
                    nn.init.xavier_uniform_(module.weight)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                module.running_mean.zero_()
                module.running_var.fill_(1.0)

    def configuration(self):
        return {"architecture_version": ARCHITECTURE_VERSION,
                "name": "vibeplace_tiny_fusion" if self.fusion else "vibeplace_tiny_audio",
                "fusion": self.fusion, "audio_bands": 64, "accel_channels": 4,
                "classes": 4, "embedding_dimensions": 64,
                "batchnorm_epsilon": 0.001, "pytorch_batchnorm_momentum": 0.01,
                "keras_batchnorm_momentum": 0.99, "convolution_padding": "TensorFlow SAME",
                "audio_flatten_order": "frequency, channel (NHWC flatten)",
                "output": "uncalibrated logits", "parameter_count": sum(p.numel() for p in self.parameters()),
                "training_note": "PyTorch BN uses its native batch/running variance estimator; exported inference copies all running statistics exactly."}


def build_model(*, fusion=True):
    return TinyVibePlace(fusion=fusion)


def load_checkpoint_model(path, device="cpu"):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not checkpoint.get("trained", False):
        raise ValueError("Checkpoint is not marked as trained")
    fusion = checkpoint.get("fusion", checkpoint.get("branch") == "fusion")
    model = TinyVibePlace(fusion=fusion)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def export_keras_weights(model_or_checkpoint, keras_model):
    """Copy PyTorch inference weights into an already built matching Keras model.

    Returns an auditable list of mapped weighted layers. Does not import TensorFlow,
    infer class order, change normalization, or run fitting/calibration.
    """
    if isinstance(model_or_checkpoint, (str, Path)):
        model, _ = load_checkpoint_model(model_or_checkpoint)
    elif isinstance(model_or_checkpoint, dict):
        checkpoint = model_or_checkpoint
        model = TinyVibePlace(fusion=checkpoint.get("fusion", checkpoint.get("branch") == "fusion"))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    else:
        model = model_or_checkpoint
    mapped, mapped_names = [], set()
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            continue
        layer = keras_model.get_layer(name)
        if isinstance(module, nn.Conv2d):
            weight = module.weight.detach().cpu().numpy()
            if module.groups == module.in_channels and module.out_channels == module.in_channels:
                # PyTorch [C,1,H,W] -> Keras depthwise [H,W,C,1].
                weights = [weight.transpose(2, 3, 0, 1)]
            elif module.groups == 1:
                # PyTorch [O,I,H,W] -> Keras [H,W,I,O].
                weights = [weight.transpose(2, 3, 1, 0)]
            else:
                raise ValueError(f"Unsupported grouped convolution: {name}")
            if module.bias is not None:
                weights.append(module.bias.detach().cpu().numpy())
        elif isinstance(module, nn.BatchNorm2d):
            weights = [getattr(module, key).detach().cpu().numpy()
                       for key in ("weight", "bias", "running_mean", "running_var")]
        else:
            weights = [module.weight.detach().cpu().numpy().T, module.bias.detach().cpu().numpy()]
        expected = layer.get_weights()
        if len(expected) != len(weights) or any(left.shape != right.shape for left, right in zip(expected, weights)):
            raise ValueError(f"Weight shape mismatch at {name}: expected {[a.shape for a in expected]}, "
                             f"received {[a.shape for a in weights]}")
        layer.set_weights([np.ascontiguousarray(weight, dtype=np.float32) for weight in weights])
        mapped.append({"name": name, "shapes": [list(weight.shape) for weight in weights]})
        mapped_names.add(name)
    unmapped = [layer.name for layer in keras_model.layers if layer.weights and layer.name not in mapped_names]
    if unmapped:
        raise ValueError(f"Keras weighted layers were not mapped: {unmapped}")
    return {"architecture": model.configuration(), "mapped_layers": mapped,
            "mapped_layer_count": len(mapped), "all_keras_weighted_layers_mapped": True}
