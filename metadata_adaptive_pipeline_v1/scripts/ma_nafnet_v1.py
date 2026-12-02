#!/usr/bin/env python3
"""Metadata-Adaptive NAFNet (MA-NAFNet) v1.

Input : packed Bayer RAW [B,4,H,W] in [R,G_on_R_row,G_on_B_row,B] order.
Output: full-resolution linear camera-native RGB [B,3,2H,2W].

MAG and metadata-conditioned SCA/SSA routing are active architectural paths,
not side outputs. Each NAF block at every encoder/bottleneck/decoder scale has
its own metadata projections. `return_aux=True` exposes gate/routing telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class MetadataEncoder(nn.Module):
    def __init__(self, numeric_dim: int, camera_vocab_size: int, cfa_vocab_size: int,
                 embedding_dim: int = 8, hidden_dim: int = 128):
        super().__init__()
        if numeric_dim <= 0:
            raise ValueError("numeric_dim must be positive")
        self.camera_embedding = nn.Embedding(max(camera_vocab_size, 1), embedding_dim)
        self.cfa_embedding = nn.Embedding(max(cfa_vocab_size, 1), embedding_dim)
        in_dim = numeric_dim + 2 * embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_dim = hidden_dim

    def forward(self, numeric: torch.Tensor, camera_id: torch.Tensor,
                cfa_id: torch.Tensor) -> torch.Tensor:
        if numeric.ndim != 2:
            raise ValueError(f"metadata_numeric must be [B,F], got {tuple(numeric.shape)}")
        if camera_id.ndim != 1 or cfa_id.ndim != 1:
            raise ValueError("camera_id and cfa_id must be one-dimensional [B] tensors")
        if numeric.shape[0] != camera_id.shape[0] or numeric.shape[0] != cfa_id.shape[0]:
            raise ValueError("Metadata batch dimensions do not match")
        x = torch.cat([
            numeric,
            self.camera_embedding(camera_id.long()),
            self.cfa_embedding(cfa_id.long()),
        ], dim=1)
        return self.mlp(x)


class MetadataAdaptiveGate(nn.Module):
    """Channel-wise metadata modulation applied to the SimpleGate product."""
    def __init__(self, meta_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(meta_dim, channels)
        # Near-identity, not exactly identity: metadata affects features from the
        # first forward pass while remaining close to ordinary SimpleGate.
        nn.init.normal_(self.proj.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        modulation = 1.0 + torch.tanh(self.proj(meta)).unsqueeze(-1).unsqueeze(-1)
        return x * modulation, modulation


class ChannelSpatialRouter(nn.Module):
    def __init__(self, channels: int, meta_dim: int, use_spatial_attention: bool,
                 adaptive_router: bool):
        super().__init__()
        self.use_spatial_attention = use_spatial_attention
        self.adaptive_router = adaptive_router
        self.sca_pool = nn.AdaptiveAvgPool2d(1)
        self.sca_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.ssa_proj = nn.Conv2d(channels, 1, kernel_size=7, padding=3)
        self.router = nn.Linear(meta_dim, 2)
        # Slightly nonuniform initial routing makes this metadata-conditioned
        # from step zero without strongly favoring either attention branch.
        nn.init.normal_(self.router.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.router.bias)

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Both branches are residual-style scalings around one for stable early training.
        sca_scale = 1.0 + torch.tanh(self.sca_proj(self.sca_pool(x)))
        f_channel = x * sca_scale
        if not self.use_spatial_attention:
            weights = x.new_zeros((x.shape[0], 2))
            weights[:, 0] = 1.0
            return f_channel, weights

        ssa_scale = 2.0 * torch.sigmoid(self.ssa_proj(x))
        f_spatial = x * ssa_scale
        if self.adaptive_router:
            weights = torch.softmax(self.router(meta), dim=-1)
        else:
            weights = x.new_full((x.shape[0], 2), 0.5)
        routed = (
            weights[:, 0, None, None, None] * f_channel
            + weights[:, 1, None, None, None] * f_spatial
        )
        return routed, weights


class MA_NAFBlock(nn.Module):
    def __init__(self, channels: int, meta_dim: int, enable_mag: bool = True,
                 enable_spatial_attention: bool = True,
                 enable_adaptive_router: bool = True, dropout: float = 0.0):
        super().__init__()
        self.enable_mag = enable_mag
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.dwconv = nn.Conv2d(channels * 2, channels * 2, kernel_size=3,
                                padding=1, groups=channels * 2)
        self.mag = MetadataAdaptiveGate(meta_dim, channels) if enable_mag else None
        self.attention = ChannelSpatialRouter(
            channels, meta_dim, enable_spatial_attention, enable_adaptive_router
        )
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=1)

        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.ffn_dw = nn.Conv2d(channels * 2, channels * 2, kernel_size=3,
                                padding=1, groups=channels * 2)
        self.ffn_mag = MetadataAdaptiveGate(meta_dim, channels) if enable_mag else None
        self.ffn2 = nn.Conv2d(channels, channels, kernel_size=1)

        # Small nonzero residual scales allow gradients to reach internal modules immediately.
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        y = self.dwconv(self.conv1(self.norm1(x)))
        u, v = y.chunk(2, dim=1)
        simple_gate = u * v
        if self.mag is not None:
            simple_gate, gate_scale = self.mag(simple_gate, meta)
        else:
            gate_scale = simple_gate.new_ones((simple_gate.shape[0], simple_gate.shape[1], 1, 1))

        attended, router_weights = self.attention(simple_gate, meta)
        x = x + self.beta * self.dropout(self.conv2(attended))

        y = self.ffn_dw(self.ffn1(self.norm2(x)))
        u, v = y.chunk(2, dim=1)
        ffn = u * v
        if self.ffn_mag is not None:
            ffn, ffn_gate_scale = self.ffn_mag(ffn, meta)
        else:
            ffn_gate_scale = ffn.new_ones((ffn.shape[0], ffn.shape[1], 1, 1))
        x = x + self.gamma * self.dropout(self.ffn2(ffn))

        aux = {
            "mag_scale": gate_scale,
            "ffn_mag_scale": ffn_gate_scale,
            "router_weights": router_weights,
        }
        return x, aux


@dataclass
class MANAFNetConfig:
    in_channels: int = 4
    out_channels: int = 3
    width: int = 16
    middle_blocks: int = 2
    encoder_blocks: tuple[int, int] = (1, 1)
    decoder_blocks: tuple[int, int] = (1, 1)
    metadata_numeric_dim: int = 1
    camera_vocab_size: int = 2
    cfa_vocab_size: int = 2
    metadata_hidden_dim: int = 128
    enable_mag: bool = True
    enable_spatial_attention: bool = True
    enable_adaptive_router: bool = True
    dropout: float = 0.0


class MA_NAFNet(nn.Module):
    """Compact three-scale MA-NAFNet, designed for patch training on limited VRAM."""
    def __init__(self, config: MANAFNetConfig | None = None):
        super().__init__()
        self.config = config or MANAFNetConfig()
        c = self.config.width
        meta_dim = self.config.metadata_hidden_dim
        self.metadata_encoder = MetadataEncoder(
            self.config.metadata_numeric_dim,
            self.config.camera_vocab_size,
            self.config.cfa_vocab_size,
            hidden_dim=meta_dim,
        )
        def make_blocks(channels: int, count: int) -> nn.ModuleList:
            return nn.ModuleList([
                MA_NAFBlock(
                    channels, meta_dim,
                    enable_mag=self.config.enable_mag,
                    enable_spatial_attention=self.config.enable_spatial_attention,
                    enable_adaptive_router=self.config.enable_adaptive_router,
                    dropout=self.config.dropout,
                ) for _ in range(count)
            ])

        self.intro = nn.Conv2d(self.config.in_channels, c, kernel_size=3, padding=1)
        self.enc1 = make_blocks(c, self.config.encoder_blocks[0])
        self.down1 = nn.Conv2d(c, c * 2, kernel_size=2, stride=2)
        self.enc2 = make_blocks(c * 2, self.config.encoder_blocks[1])
        self.down2 = nn.Conv2d(c * 2, c * 4, kernel_size=2, stride=2)
        self.middle = make_blocks(c * 4, self.config.middle_blocks)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = make_blocks(c * 2, self.config.decoder_blocks[0])
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = make_blocks(c, self.config.decoder_blocks[1])
        self.ending = nn.Conv2d(c, self.config.out_channels * 4, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(2)

    @staticmethod
    def _run_blocks(x: torch.Tensor, blocks: nn.ModuleList, meta: torch.Tensor,
                    aux: list[dict[str, torch.Tensor]], prefix: str) -> torch.Tensor:
        for i, block in enumerate(blocks):
            x, block_aux = block(x, meta)
            aux.append({f"{prefix}.{i}.{k}": v for k, v in block_aux.items()})
        return x

    def forward(self, raw: torch.Tensor, metadata_numeric: torch.Tensor,
                camera_id: torch.Tensor, cfa_id: torch.Tensor,
                return_aux: bool = False):
        if raw.ndim != 4 or raw.shape[1] != 4:
            raise ValueError(f"raw must be [B,4,H,W], got {tuple(raw.shape)}")
        h, w = raw.shape[-2:]
        if h % 4 or w % 4:
            raise ValueError("Packed RAW patch height and width must be divisible by 4")
        meta = self.metadata_encoder(metadata_numeric, camera_id, cfa_id)
        aux: list[dict[str, torch.Tensor]] = []

        x0 = self.intro(raw)
        x1 = self._run_blocks(x0, self.enc1, meta, aux, "encoder_scale1")
        x2 = self._run_blocks(self.down1(x1), self.enc2, meta, aux, "encoder_scale2")
        xm = self._run_blocks(self.down2(x2), self.middle, meta, aux, "bottleneck")
        y2 = self.up2(xm) + x2
        y2 = self._run_blocks(y2, self.dec2, meta, aux, "decoder_scale2")
        y1 = self.up1(y2) + x1
        y1 = self._run_blocks(y1, self.dec1, meta, aux, "decoder_scale1")
        prediction = self.pixel_shuffle(self.ending(y1))
        if prediction.shape[-2:] != (2 * h, 2 * w):
            raise RuntimeError(f"Unexpected output shape {tuple(prediction.shape)} for input {(h,w)}")

        if not return_aux:
            return prediction
        return prediction, {
            "metadata_embedding": meta,
            "blocks": aux,
            "gate_modulation_abs_mean": self._aggregate_aux(aux, "mag_scale"),
            "ffn_gate_modulation_abs_mean": self._aggregate_aux(aux, "ffn_mag_scale"),
            "router_weights_mean": self._aggregate_router(aux),
        }

    @staticmethod
    def _aggregate_aux(aux: list[dict[str, torch.Tensor]], key: str) -> torch.Tensor:
        values = [v[name] for v in aux for name in v if name.endswith("." + key)]
        if not values:
            return torch.tensor(0.0)
        deviations = [torch.mean(torch.abs(v - 1.0)) for v in values]
        return torch.stack(deviations).mean()

    @staticmethod
    def _aggregate_router(aux: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        values = [v[name] for v in aux for name in v if name.endswith(".router_weights")]
        if not values:
            return torch.zeros(2)
        return torch.stack([v.mean(dim=0) for v in values]).mean(dim=0)


def masked_charbonnier_loss(prediction: torch.Tensor, target: torch.Tensor,
                            valid_mask: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Channel-aware masked Charbonnier loss for linear RGB targets."""
    if prediction.shape != target.shape:
        raise ValueError(f"prediction/target shape mismatch: {prediction.shape} vs {target.shape}")
    if valid_mask.ndim == 3:
        valid_mask = valid_mask.unsqueeze(1)
    if valid_mask.ndim != 4 or valid_mask.shape[1] != 1:
        raise ValueError("valid_mask must be [B,1,H,W] or [B,H,W]")
    if valid_mask.shape[0] != prediction.shape[0] or valid_mask.shape[-2:] != prediction.shape[-2:]:
        raise ValueError("valid_mask shape does not match prediction")
    mask = valid_mask.to(dtype=prediction.dtype)
    error = torch.sqrt((prediction - target).pow(2) + eps * eps)
    numerator = (error * mask).sum()
    denominator = (mask.sum() * prediction.shape[1]).clamp_min(1.0)
    return numerator / denominator


def metadata_sensitivity_report(model: MA_NAFNet, raw: torch.Tensor,
                                metadata_numeric_a: torch.Tensor,
                                metadata_numeric_b: torch.Tensor,
                                camera_id: torch.Tensor, cfa_id: torch.Tensor) -> dict[str, float]:
    """Measure effect of changing metadata while holding image and weights fixed."""
    model.eval()
    with torch.no_grad():
        a = model(raw, metadata_numeric_a, camera_id, cfa_id)
        b = model(raw, metadata_numeric_b, camera_id, cfa_id)
        delta = a - b
    return {
        "prediction_mean_abs_change": float(delta.abs().mean().item()),
        "prediction_rmse_change": float(torch.sqrt(torch.mean(delta.square())).item()),
        "prediction_max_abs_change": float(delta.abs().max().item()),
    }
