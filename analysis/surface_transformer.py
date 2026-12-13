"""Small surface classifiers with explicit, input-dependent self-attention.

All weights start from a fresh random initialization.  Input normalization is an
external, training-group-only operation; this module never fits statistics.
The forward graph uses Linear/MatMul/Softmax/LayerNorm/ReLU operations instead
of fused scaled-dot-product attention, to simplify later mobile conversion.

Training and numerical checks must run on the laboratory Linux host.
"""
from __future__ import annotations

import copy
import math
from typing import Mapping

import torch
from torch import nn


ARCHITECTURE_VERSION = "vibeplace-surface-transformer-v1"

DEFAULT_CONFIG = {
    "variant": "ft",
    "num_classes": 7,
    "width": 64,
    "heads": 4,
    "depth": 2,
    "ff_multiplier": 2,
    "dropout": 0.15,
    "attention_dropout": 0.10,
    "feature_dropout": 0.05,
    "layer_norm_epsilon": 1e-5,
    "audio_bands": 64,
    "audio_frames": 298,
    "audio_segments": 4,
    "accel_frames": 600,
    "accel_channels": 4,
    "accel_segments": 24,
    "tabular_features": 108,
}

# These are architecture candidates, not claims about measured performance.
PRESETS = {
    "ft32": {"variant": "ft", "width": 32, "heads": 4, "depth": 2},
    "ft64": {"variant": "ft", "width": 64, "heads": 4, "depth": 2},
    "spectral64": {"variant": "spectral", "width": 64, "heads": 4, "depth": 2},
    "hybrid64": {"variant": "hybrid", "width": 64, "heads": 4, "depth": 2},
}


def preset_config(name: str, **overrides) -> dict:
    """Return an independent, JSON-serializable configuration for a preset."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}")
    config = dict(DEFAULT_CONFIG)
    config.update(PRESETS[name])
    config.update(overrides)
    return config


class ExplicitSelfAttention(nn.Module):
    """Standard multi-head attention, with no fused SDPA dependency."""

    def __init__(self, width: int, heads: int, attention_dropout: float,
                 output_dropout: float):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.scale = self.head_width ** -0.5
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.output_dropout = nn.Dropout(output_dropout)

    def forward(self, value):
        batch, length, width = value.shape
        qkv = self.qkv(value).reshape(batch, length, 3, self.heads, self.head_width)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, values = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        weights = self.attention_dropout(torch.softmax(scores, dim=-1))
        attended = torch.matmul(weights, values)
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        return self.output_dropout(self.projection(attended))


class TransformerBlock(nn.Module):
    """Pre-normalized residual attention followed by a two-layer feed-forward net."""

    def __init__(self, config):
        super().__init__()
        width = config["width"]
        epsilon = config["layer_norm_epsilon"]
        self.attention_norm = nn.LayerNorm(width, eps=epsilon)
        self.attention = ExplicitSelfAttention(
            width, config["heads"], config["attention_dropout"], config["dropout"])
        self.ff_norm = nn.LayerNorm(width, eps=epsilon)
        self.ff = nn.Sequential(
            nn.Linear(width, width * config["ff_multiplier"]),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(width * config["ff_multiplier"], width),
            nn.Dropout(config["dropout"]),
        )

    def forward(self, value):
        value = value + self.attention(self.attention_norm(value))
        return value + self.ff(self.ff_norm(value))


class ScalarFeatureTokenizer(nn.Module):
    """Each physical feature has its own learned vector scale and identity bias."""

    def __init__(self, features, width, feature_dropout):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(features, width))
        self.identity = nn.Parameter(torch.empty(features, width))
        self.feature_dropout = feature_dropout
        nn.init.uniform_(self.scale, -1 / math.sqrt(width), 1 / math.sqrt(width))
        nn.init.normal_(self.identity, std=0.02)

    def forward(self, values):
        if self.training and self.feature_dropout > 0:
            # A missing standardized feature is replaced by its training mean.
            # Keep its identity, and do not amplify retained features.
            keep = torch.rand_like(values) >= self.feature_dropout
            values = values * keep.to(values.dtype)
        return values.unsqueeze(-1) * self.scale.unsqueeze(0) + self.identity.unsqueeze(0)


class SignalTokenizer(nn.Module):
    """Frequency-identified audio tokens and time-identified acceleration tokens.

    Audio: mean, population standard deviation, and four segment means for
    each frequency band. Acceleration: mean and population standard deviation
    of each channel in 24 non-overlapping segments (25 samples per segment).
    These summaries are deterministic per-example operations. Their dimension
    is independent of the dataset and no labels are involved.
    """

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        width = config["width"]
        self.audio_projection = nn.Linear(2 + config["audio_segments"], width)
        self.accel_projection = nn.Linear(2 * config["accel_channels"], width)
        self.audio_identity = nn.Parameter(torch.empty(1, config["audio_bands"], width))
        self.accel_identity = nn.Parameter(torch.empty(1, config["accel_segments"], width))
        nn.init.normal_(self.audio_identity, std=0.02)
        nn.init.normal_(self.accel_identity, std=0.02)
        frames = config["audio_frames"]
        segments = config["audio_segments"]
        self.audio_boundaries = tuple((i * frames // segments, (i + 1) * frames // segments)
                                      for i in range(segments))

    @staticmethod
    def _mean_std(value, dim):
        mean = value.mean(dim=dim, keepdim=True)
        variance = ((value - mean) ** 2).mean(dim=dim, keepdim=True)
        return mean.squeeze(dim), torch.sqrt(variance + 1e-6).squeeze(dim)

    def forward(self, audio, accel):
        audio_mean, audio_std = self._mean_std(audio, dim=-1)
        audio_stats = [audio_mean, audio_std]
        audio_stats.extend(audio[..., start:end].mean(dim=-1)
                           for start, end in self.audio_boundaries)
        audio_tokens = self.audio_projection(torch.stack(audio_stats, dim=-1))
        segments = self.config["accel_segments"]
        accel_chunks = accel.reshape(accel.shape[0], segments, -1, self.config["accel_channels"])
        accel_mean, accel_std = self._mean_std(accel_chunks, dim=2)
        accel_tokens = self.accel_projection(torch.cat([accel_mean, accel_std], dim=-1))
        return audio_tokens + self.audio_identity, accel_tokens + self.accel_identity


class SurfaceTransformer(nn.Module):
    """Freshly initialized seven-surface Transformer with three input variants.

    Contract:
      audio   float [batch, 64, 298], standardized log10 band powers
      accel   float [batch, 600, 4], standardized dynamic xyz and magnitude
      tabular float [batch, 108], standardized fixed statistical features
      output  float [batch, 7], unnormalized class logits

    For ``ft``, audio and accel may be None. For ``spectral``, tabular may be
    None. All three are required by ``hybrid``. Scalar normalizers and clipping
    limits must be fit on training groups only and stored outside this module.
    Metadata such as filename, batch ID, date, surface label and pose label is
    never accepted as an input. The model requires the complete 3-second record.
    """

    def __init__(self, config: Mapping | str | None = None):
        super().__init__()
        if isinstance(config, str):
            supplied = preset_config(config)
        else:
            supplied = dict(config or {})
        unknown = set(supplied) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        self.config = dict(DEFAULT_CONFIG)
        self.config.update(supplied)
        c = self.config
        if c["variant"] not in ("ft", "spectral", "hybrid"):
            raise ValueError("variant must be ft, spectral, or hybrid")
        if type(c["num_classes"]) is not int or c["num_classes"] < 2:
            raise ValueError("num_classes must be an integer of at least two")
        for name in ("width", "heads", "depth", "ff_multiplier", "audio_bands", "audio_frames",
                     "audio_segments", "accel_frames", "accel_channels", "accel_segments", "tabular_features"):
            if not isinstance(c[name], int) or c[name] <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if c["width"] % c["heads"]:
            raise ValueError("width must be divisible by heads")
        if c["accel_frames"] % c["accel_segments"]:
            raise ValueError("accel_frames must be divisible by accel_segments")
        if c["audio_segments"] > c["audio_frames"]:
            raise ValueError("audio_segments cannot exceed audio_frames")
        for name in ("dropout", "attention_dropout", "feature_dropout"):
            if not 0 <= c[name] < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if c["layer_norm_epsilon"] <= 0:
            raise ValueError("layer_norm_epsilon must be positive")

        self.uses_tabular = c["variant"] in ("ft", "hybrid")
        self.uses_signals = c["variant"] in ("spectral", "hybrid")
        self.scalar_tokenizer = (ScalarFeatureTokenizer(c["tabular_features"], c["width"], c["feature_dropout"])
                                 if self.uses_tabular else None)
        self.signal_tokenizer = SignalTokenizer(c) if self.uses_signals else None
        self.cls = nn.Parameter(torch.empty(1, 1, c["width"]))
        nn.init.normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(TransformerBlock(c) for _ in range(c["depth"]))
        self.output_norm = nn.LayerNorm(c["width"], eps=c["layer_norm_epsilon"])
        self.output_dropout = nn.Dropout(c["dropout"])
        self.classifier = nn.Linear(c["width"], c["num_classes"])

    def forward(self, audio=None, accel=None, tabular=None, return_embedding=False):
        tokens = []
        if self.uses_tabular:
            if tabular is None:
                raise ValueError("tabular input is required for this variant")
            tokens.append(self.scalar_tokenizer(tabular))
        if self.uses_signals:
            if audio is None or accel is None:
                raise ValueError("audio and accel inputs are required for this variant")
            audio_tokens, accel_tokens = self.signal_tokenizer(audio, accel)
            tokens.extend([audio_tokens, accel_tokens])
        value = torch.cat(tokens, dim=1)
        value = torch.cat([self.cls.expand(value.shape[0], -1, -1), value], dim=1)
        for block in self.blocks:
            value = block(value)
        embedding = self.output_norm(value[:, 0])
        logits = self.classifier(self.output_dropout(embedding))
        return (logits, embedding) if return_embedding else logits

    def learned_parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def configuration(self):
        tokens = 1
        if self.uses_tabular:
            tokens += self.config["tabular_features"]
        if self.uses_signals:
            tokens += self.config["audio_bands"] + self.config["accel_segments"]
        return {
            "architecture_version": ARCHITECTURE_VERSION,
            "config": copy.deepcopy(self.config),
            "parameter_count": self.learned_parameter_count(),
            "tokens_including_cls": tokens,
            "normalization": "External; fit on training groups only, save with checkpoint",
            "attention": "Explicit input-dependent multi-head QKV attention; pre-norm residual blocks",
            "pooling": f"Learned CLS token followed by LayerNorm and a linear {self.config['num_classes']}-class head",
            "initialization": "Fresh random weights; no pretrained or earlier VibePlace model weights",
            "required_duration_seconds": 3.0,
            "input_contract": {
                "audio": [None, self.config["audio_bands"], self.config["audio_frames"]],
                "accel": [None, self.config["accel_frames"], self.config["accel_channels"]],
                "tabular": [None, self.config["tabular_features"]],
            },
            "mobile_status": "Conversion-friendly operators; actual mobile export and device timing remain unverified",
        }
