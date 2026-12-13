"""Prespecified compact CNN ablations for batch shift; no dataset fitting here."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from torch_mobile_model import TinyVibePlace


VARIANTS = {
    "bn_fixed": {"normalization": "batch", "audio_center": False, "accel_center": False, "statistics_pool": False},
    "gn_fixed": {"normalization": "group", "audio_center": False, "accel_center": False, "statistics_pool": False},
    "gn_shape_stats": {"normalization": "group", "audio_center": True, "accel_center": True, "statistics_pool": True},
}


class CompactShiftCNN(TinyVibePlace):
    def __init__(self, variant="gn_fixed", dropout=0.30):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        super().__init__(fusion=True)
        self.variant = variant
        self.settings = dict(VARIANTS[variant])
        self.dropout_probability = float(dropout)
        if self.settings["normalization"] == "group":
            for name, module in list(self.named_children()):
                if isinstance(module, nn.BatchNorm2d):
                    # No moving statistics; every example is normalized independently.
                    self.add_module(name, nn.GroupNorm(4, module.num_features, eps=0.001))
        if self.settings["statistics_pool"]:
            self.audio_embedding = nn.Linear(4 * 48 * 2, 64)
            self.accel_embedding = nn.Linear(32 * 2, 32)
            for module in (self.audio_embedding, self.accel_embedding):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        self.embedding_dropout = nn.Dropout(dropout)

    def _time_summary(self, value):
        mean = value.mean(dim=3, keepdim=True)
        if not self.settings["statistics_pool"]:
            return mean.permute(0, 2, 3, 1).contiguous().flatten(1)
        std = torch.sqrt(value.var(dim=3, keepdim=True, unbiased=False) + 1e-6)
        # Preserve coarse frequency location and channel identities in both statistics.
        return torch.cat([stat.permute(0, 2, 3, 1).contiguous().flatten(1)
                          for stat in (mean, std)], dim=1)

    def forward(self, audio, accel, level, return_embedding=False):
        value = self._conv(audio.unsqueeze(1), "audio_stem")
        for name in ("audio_ds1", "audio_ds2", "audio_ds3"):
            value = self._separable(value, name)
        a = self.embedding_dropout(F.relu(self.audio_embedding(self._time_summary(value))))
        value = self._conv(accel.permute(0, 2, 1).unsqueeze(2), "accel_stem")
        for name in ("accel_ds1", "accel_ds2"):
            value = self._separable(value, name)
        v = self.embedding_dropout(F.relu(self.accel_embedding(self._time_summary(value))))
        embedding = F.relu(self.fusion_embedding(torch.cat([a, v, level.reshape(-1, 1)], dim=1)))
        logits = self.surface_logits(self.embedding_dropout(embedding))
        return (logits, embedding) if return_embedding else logits

    def configuration(self):
        return {"architecture_version": "vibeplace-cnn-shift-v2", "variant": self.variant,
                "fusion": True, **self.settings, "dropout": self.dropout_probability,
                "normalization_epsilon": 0.001, "groupnorm_groups": 4,
                "audio_frequency_positions_retained": 4, "output_classes": 4,
                "parameter_count": sum(parameter.numel() for parameter in self.parameters()),
                "level_input": "disabled (zero)" if self.settings["audio_center"] else "training-standardized log10 RMS",
                "input_transform": "subtract each record's mean log10 audio power over frequency/time before train-only normalization"
                                   if self.settings["audio_center"] else "train-only normalization of original causal features",
                "keras_v1_weight_mapping_compatible": False}


class CenteredAudio:
    """Read-only adapter used to fit training statistics after the fixed input transform."""

    def __init__(self, source):
        self.source = source

    def __getitem__(self, key):
        value = self.source[key]
        return value - value.mean(axis=(-2, -1), keepdims=True)


class CenteredAccel:
    """Remove the observed prefix's DC drift and recompute dynamic magnitude."""

    def __init__(self, source):
        self.source = source

    def __getitem__(self, key):
        import numpy as np
        xyz = self.source[key][..., :3]
        xyz = xyz - xyz.mean(axis=-2, keepdims=True)
        return np.concatenate([xyz, np.sqrt(np.sum(xyz ** 2, axis=-1, keepdims=True))], axis=-1)
