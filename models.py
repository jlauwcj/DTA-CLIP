# Adapted from OpenAI CLIP: https://github.com/openai/CLIP/blob/a9b1bf5920416aaeaec965c25dd9e8f98c864f16/clip/model.py

from collections import OrderedDict
import functools
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.amp
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.bert.modeling_bert import BertConfig, BertPredictionHeadTransform

from configs import CLIP_VIT_B16_PATH, DWCONV3D_DISABLE_CUDNN
from modules.mdb import MotionDifferenceBranch
from modules.satd import ScaleAlignedTemporalDecoder


class GradientScaleFunction(torch.autograd.Function):
    """Autograd boundary gradient scaling operator G(., alpha) (Eq. 1)."""

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda')
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.alpha, None


def grad_scale(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Apply boundary gradient scaling without altering forward activations."""
    if alpha == 1.0:
        return x
    return GradientScaleFunction.apply(x, alpha)


class LayerNorm(nn.LayerNorm):
    """FP32-safe LayerNorm for mixed-precision CLIP blocks."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class MLMHead(nn.Module):
    """Masked Language Modeling prediction head (discarded at inference)."""

    def __init__(self, config: BertConfig, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.transform = BertPredictionHeadTransform(config)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))
        if weight is not None:
            self.decoder.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.transform(x)) + self.bias


class TemporalResidualAdapter(nn.Module):
    """Lightweight 1D temporal residual adapter T_adapt on frame embeddings (Eq. 8)."""

    def __init__(self, in_channels: int, adapter_channels: int, kernel_size: int, num_frames: int):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.conv = nn.Conv1d(
            adapter_channels,
            adapter_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=adapter_channels,
        )
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        self.num_frames = num_frames

        nn.init.constant_(self.conv.weight, 0.0)
        nn.init.constant_(self.conv.bias, 0.0)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.num_frames
        bt, _ = x.size()
        b = bt // t
        ca = self.conv.in_channels

        residual = x
        x = self.fc1(x).view(b, t, ca).permute(0, 2, 1).contiguous()

        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = cudnn_enabled and DWCONV3D_DISABLE_CUDNN
        x = self.conv(x)
        torch.backends.cudnn.enabled = cudnn_enabled

        x = x.permute(0, 2, 1).contiguous().view(bt, ca)
        return residual + self.fc2(x)


class TemporalOffsetAdapter(nn.Module):
    """Spatial-difference residual adapter capturing local inter-frame offsets inside ViT blocks."""

    def __init__(self, in_channels: int, adapter_channels: int, kernel_size: Tuple[int, int, int], num_frames: int):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.conv = nn.Conv3d(
            adapter_channels,
            adapter_channels,
            kernel_size=kernel_size,
            stride=(1, 1, 1),
            padding=tuple(k // 2 for k in kernel_size),
            groups=adapter_channels,
        )
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        self.num_frames = num_frames

        nn.init.constant_(self.conv.weight, 0.0)
        nn.init.constant_(self.conv.bias, 0.0)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.num_frames
        bt, seq_len, c = x.size()
        b = bt // t
        ca = self.conv.in_channels
        h = w = round(math.sqrt(seq_len - 1))
        assert seq_len - 1 == h * w

        x_spatial = x[:, 1:, :].view(b, t, seq_len - 1, c)
        former_idx = [0] + list(range(t - 1))
        offset = x_spatial - x_spatial[:, former_idx, :, :]

        offset = self.fc1(offset).view(b, t, h, w, ca).permute(0, 4, 1, 2, 3).contiguous()

        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = cudnn_enabled and DWCONV3D_DISABLE_CUDNN
        offset = self.conv(offset)
        torch.backends.cudnn.enabled = cudnn_enabled

        offset = offset.permute(0, 2, 3, 4, 1).contiguous().view(bt, seq_len - 1, ca)
        return self.fc2(offset)


class VisualTemporalAdapter(nn.Module):
    """Bottleneck visual adapter combining 1D temporal convolution and frame-offset cues."""

    def __init__(self, in_channels: int, adapter_channels: int, kernel_size: int, num_frames: int):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.conv = nn.Conv1d(
            adapter_channels,
            adapter_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=adapter_channels,
        )
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        self.num_frames = num_frames
        self.offset_adapter = TemporalOffsetAdapter(in_channels, adapter_channels, (1, 3, 3), num_frames)

        nn.init.constant_(self.conv.weight, 0.0)
        nn.init.constant_(self.conv.bias, 0.0)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_adapter(x)
        t = self.num_frames
        bt, seq_len, _ = x.size()
        b = bt // t
        ca = self.conv.in_channels

        residual = x
        h = self.fc1(x).view(b, t, seq_len, ca).permute(0, 2, 3, 1).contiguous().view(b * seq_len, ca, t)

        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = cudnn_enabled and DWCONV3D_DISABLE_CUDNN
        h = self.conv(h)
        torch.backends.cudnn.enabled = cudnn_enabled

        h = h.permute(0, 2, 1).contiguous().view(b, seq_len, t, ca).permute(0, 2, 1, 3).contiguous().view(bt, seq_len, ca)
        h = self.fc2(h)

        residual[:, 1:, :] += offset
        return residual + h


class BottleneckAdapter(nn.Module):
    """Lightweight MLP bottleneck residual adapter for text blocks and spatial class tokens."""

    def __init__(self, in_channels: int, adapter_channels: int):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, adapter_channels)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(adapter_channels, in_channels)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.gelu(self.fc1(x)))


class ResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        adapter_width: int,
        adapter_kernel_size: int,
        adapter_pre_attn: bool,
        adapter_pre_mlp: bool,
        num_frames: int,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict([
                ('c_fc', nn.Linear(d_model, d_model * 4)),
                ('gelu', QuickGELU()),
                ('c_proj', nn.Linear(d_model * 4, d_model)),
            ])
        )
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

        if num_frames == 0:
            adapter_cls = functools.partial(BottleneckAdapter, in_channels=d_model, adapter_channels=adapter_width)
        else:
            adapter_cls = functools.partial(
                VisualTemporalAdapter,
                in_channels=d_model,
                adapter_channels=adapter_width,
                kernel_size=adapter_kernel_size,
                num_frames=num_frames,
            )

        self.adapter_pre_attn = adapter_cls() if adapter_pre_attn else None
        self.adapter_pre_mlp = adapter_cls() if adapter_pre_mlp else None

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        if self.attn_mask is not None:
            self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device)
        x = x.permute(1, 0, 2)
        x = self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]
        return x.permute(1, 0, 2)

    def cross_attention(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = q.permute(1, 0, 2)
        kv = kv.permute(1, 0, 2)
        out = self.attn(q, kv, kv, need_weights=False, attn_mask=None)[0]
        return out.permute(1, 0, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adapter_pre_attn is not None:
            x = self.adapter_pre_attn(x)
        x = x + self.attention(self.ln_1(x))
        if self.adapter_pre_mlp is not None:
            x = self.adapter_pre_mlp(x)
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_cross(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        if self.adapter_pre_attn is not None:
            q = self.adapter_pre_attn(q)
        q = q + self.cross_attention(self.ln_1(q), self.ln_1(kv))
        if self.adapter_pre_mlp is not None:
            q = self.adapter_pre_mlp(q)
        q = q + self.mlp(self.ln_2(q))
        return q


class Transformer(nn.Module):
    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        adapter_width: int,
        adapter_layers: int,
        adapter_kernel_size: int,
        adapter_pre_attn: bool,
        adapter_pre_mlp: bool,
        num_frames: int,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(
                d_model=width,
                n_head=heads,
                adapter_width=adapter_width,
                adapter_kernel_size=adapter_kernel_size,
                adapter_pre_attn=adapter_pre_attn and i >= layers - adapter_layers,
                adapter_pre_mlp=adapter_pre_mlp and i >= layers - adapter_layers,
                num_frames=num_frames,
                attn_mask=attn_mask,
            )
            for i in range(layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Blocks 0-11 form the CLIP backbone; block 12 (text encoder only) is the MLM cross-modal fusion layer.
        for block in self.resblocks[:12]:
            x = block(x)
        return x


class VisionTransformer(nn.Module):
    """Frozen CLIP ViT visual encoder equipped with DTA-CLIP decoupled temporal adaptation."""

    def __init__(
        self,
        input_resolution: int,
        patch_size: int,
        width: int,
        layers: int,
        heads: int,
        output_dim: int,
        adapter_width: int,
        adapter_layers: int,
        adapter_kernel_size: int,
        adapter_pre_attn: bool,
        adapter_pre_mlp: bool,
        num_classes: int,
        num_frames: int,
        class_fc: bool = True,
        dta_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = LayerNorm(width)

        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            adapter_width=adapter_width,
            adapter_layers=adapter_layers,
            adapter_kernel_size=adapter_kernel_size,
            adapter_pre_attn=adapter_pre_attn,
            adapter_pre_mlp=adapter_pre_mlp,
            num_frames=num_frames,
        )

        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

        # Open-world 1D temporal residual adapter T_adapt (Eq. 8)
        self.t_adapt = TemporalResidualAdapter(
            in_channels=output_dim,
            adapter_channels=output_dim // 2,
            kernel_size=3,
            num_frames=num_frames,
        )

        # Closed-set dual-head classification track (Section 3.4.1)
        self.adapter_dropout = nn.Dropout(0.5)
        self.spatial_adapter = BottleneckAdapter(in_channels=width, adapter_channels=width // 4)
        self.head_spatial = nn.Linear(width, num_classes) if class_fc else None
        self.head_temporal = nn.Linear(width, num_classes) if class_fc else None
        if self.head_spatial is not None:
            nn.init.normal_(self.head_spatial.weight, std=0.02)
            nn.init.constant_(self.head_spatial.bias, 0.0)
            nn.init.normal_(self.head_temporal.weight, std=0.002)
            nn.init.constant_(self.head_temporal.bias, 0.0)

        # Dual-track gradient decoupling hyperparameters
        cfg = dta_config or {}
        self.alpha = float(cfg.get('alpha', 0.3))
        self.alpha_s = float(cfg.get('alpha_s', self.alpha))
        self.alpha_c = float(cfg.get('alpha_c', 0.1))
        self.use_fgc = bool(cfg.get('use_fgc', False))

        # Detached category feature bank W_text populated externally for TCQ
        self.text_bank: Optional[torch.Tensor] = None

        # Parallel temporal branches: SATD (Section 3.2) and MDB (Section 3.3)
        self.satd = None
        self.mdb = None
        self.gamma_1 = None
        self.fgc_proj = None
        self.gamma_c = None

        if dta_config is not None:
            if cfg.get('use_satd', True):
                self.satd = ScaleAlignedTemporalDecoder(
                    embed_dim=width,
                    num_queries=cfg.get('num_queries', 8),
                    num_layers=cfg.get('satd_layers', 2),
                    num_heads=heads,
                    num_frames=cfg.get('num_frames', num_frames),
                    num_spatial_tokens=cfg.get('num_spatial_tokens', (input_resolution // patch_size) ** 2),
                    sape_type=cfg.get('sape_type', 'sincos'),
                    use_tcq=bool(cfg.get('use_tcq', False)),
                    text_dim=cfg.get('text_dim', output_dim),
                )
                self.gamma_1 = nn.Parameter(torch.tensor([0.3]))

            if cfg.get('use_mdb', False):
                self.mdb = MotionDifferenceBranch(
                    dim=width,
                    num_frames=cfg.get('num_frames', num_frames),
                    num_patches=cfg.get('num_spatial_tokens', (input_resolution // patch_size) ** 2),
                    alpha=self.alpha,
                )

            if self.use_fgc:
                self.fgc_proj = nn.Linear(width, width, bias=False)
                nn.init.normal_(self.fgc_proj.weight, std=0.01)
                self.gamma_c = nn.Parameter(torch.tensor([0.1]))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        b, _, t, _, _ = x.shape
        x = x.permute(0, 2, 1, 3, 4).flatten(0, 1)
        x = self.conv1(x).flatten(-2).permute(0, 2, 1)
        cls_token = self.class_embedding.view(1, 1, -1).expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.ln_pre(x + self.positional_embedding.to(x.dtype))

        x = self.transformer(x)

        z_cls_raw = x[:, 0, :]      # [B*T, C]
        patch_tokens = x[:, 1:, :]  # [B*T, N, C]

        # 1. Parallel temporal pathways: SATD and MDB
        f_obj = None
        if self.satd is not None:
            vis_tokens = grad_scale(patch_tokens, self.alpha)
            f_obj = self.satd(vis_tokens, batch_size=b, num_frames=t, text_bank=self.text_bank)

        f_motion = None
        if self.mdb is not None:
            f_motion = self.mdb(patch_tokens, batch_size=b, num_frames=t)

        # 2. Closed-set dual-head track (Eqs. 6-7)
        logits_closed = None
        if self.head_spatial is not None:
            spatial_seq = self.spatial_adapter(z_cls_raw).view(b, t, -1)
            z_spatial = self.ln_post(spatial_seq.mean(dim=1))
            z_spatial_scaled = grad_scale(z_spatial, self.alpha_s)

            if f_obj is not None:
                f_obj_bar = self.ln_post(f_obj.mean(dim=1))
                z_temp = torch.tanh(self.gamma_1) * grad_scale(f_obj_bar, self.alpha)
            else:
                z_temp = torch.zeros_like(z_spatial_scaled)

            if f_motion is not None:
                z_temp = z_temp + grad_scale(f_motion, self.alpha)

            logits_closed = (
                self.head_spatial(self.adapter_dropout(z_spatial_scaled))
                + self.head_temporal(self.adapter_dropout(z_temp))
            )

        # 3. Open-world contrastive track with FGC routing (Eqs. 8-9)
        z_cls = self.ln_post(z_cls_raw)
        if self.use_fgc and f_obj is not None and self.fgc_proj is not None:
            f_obj_hat = grad_scale(f_obj.mean(dim=1), self.alpha_c)
            fgc_delta = self.fgc_proj(f_obj_hat).unsqueeze(1).expand(b, t, -1).reshape(b * t, -1)
            z_cls = z_cls + torch.tanh(self.gamma_c) * fgc_delta

        u = self.t_adapt(z_cls @ self.proj).view(b, t, -1)
        z_contrast = u.mean(dim=1)

        return z_contrast, u, logits_closed


def convert_weights(model: nn.Module) -> None:
    """Convert frozen backbone projection and convolution weights to FP16."""

    def _to_fp16(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            module.weight.data = module.weight.data.half()
            if module.bias is not None:
                module.bias.data = module.bias.data.half()

        if isinstance(module, nn.MultiheadAttention):
            for attr in ('in_proj_weight', 'q_proj_weight', 'k_proj_weight', 'v_proj_weight', 'in_proj_bias', 'bias_k', 'bias_v'):
                tensor = getattr(module, attr, None)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for attr in ('text_projection', 'proj'):
            tensor = getattr(module, attr, None)
            if isinstance(tensor, torch.Tensor):
                tensor.data = tensor.data.half()

    model.apply(_to_fp16)


def copy_weights(source_module: nn.Module, target_module: nn.Module) -> None:
    source_params = dict(source_module.named_parameters())
    for name, param in target_module.named_parameters():
        if name in source_params and source_params[name].data.shape == param.data.shape:
            param.data.copy_(source_params[name].data)


class DTACLIP(nn.Module):
    """DTA-CLIP: Decoupled Temporal Adaptation CLIP for Generalizable Video Action Recognition."""

    def __init__(
        self,
        embed_dim: int,
        image_resolution: int,
        vision_layers: int,
        vision_width: int,
        vision_patch_size: int,
        vision_adapter_width: int,
        vision_adapter_layers: int,
        vision_adapter_kernel_size: int,
        vision_adapter_pre_attn: bool,
        vision_adapter_pre_mlp: bool,
        context_length: int,
        vocab_size: int,
        transformer_width: int,
        transformer_heads: int,
        transformer_layers: int,
        text_adapter_width: int,
        text_adapter_layers: int,
        text_adapter_kernel_size: int,
        text_adapter_pre_attn: bool,
        text_adapter_pre_mlp: bool,
        num_classes: int,
        num_frames: int,
        mlm_head_len: int,
        dta_config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.context_length = context_length
        self.vocab_size = vocab_size
        self.mlm_head_len = mlm_head_len

        self.visual = VisionTransformer(
            input_resolution=image_resolution,
            patch_size=vision_patch_size,
            width=vision_width,
            layers=vision_layers,
            heads=vision_width // 64,
            output_dim=embed_dim,
            adapter_width=vision_adapter_width,
            adapter_layers=vision_adapter_layers,
            adapter_kernel_size=vision_adapter_kernel_size,
            adapter_pre_attn=vision_adapter_pre_attn,
            adapter_pre_mlp=vision_adapter_pre_mlp,
            num_classes=num_classes,
            num_frames=num_frames,
            class_fc=True,
            dta_config=dta_config,
        )

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            adapter_width=text_adapter_width,
            adapter_layers=text_adapter_layers,
            adapter_kernel_size=text_adapter_kernel_size,
            adapter_pre_attn=text_adapter_pre_attn,
            adapter_pre_mlp=text_adapter_pre_mlp,
            num_frames=0,
            attn_mask=self.build_attention_mask(),
        )

        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, transformer_width))
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.mlm_config = BertConfig(vocab_size=mlm_head_len, hidden_size=transformer_width)
        self.initialize_parameters()
        self.mlm_adapter = MLMHead(self.mlm_config)
        self.mlm_adapter.apply(self._init_mlm_weights)

    @staticmethod
    def _init_mlm_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def initialize_parameters(self) -> None:
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    def build_attention_mask(self) -> torch.Tensor:
        return torch.empty(self.context_length, self.context_length).fill_(float('-inf')).triu_(1)

    @property
    def dtype(self) -> torch.dtype:
        return self.visual.conv1.weight.dtype

    def encode_image(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        return self.visual(image.type(self.dtype))

    def encode_text(self, text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.token_embedding(text).type(self.dtype)
        x = x + self.positional_embedding[:x.size(1)].type(self.dtype)
        text_tokens = self.transformer(x)
        x = self.ln_final(text_tokens).type(self.dtype)
        eot_idx = text.argmax(dim=-1)
        text_embeds = x[torch.arange(x.shape[0], device=text.device), eot_idx] @ self.text_projection
        return text_embeds, text_tokens.type(self.dtype)

    def compute_mlm(
        self,
        text_feats: torch.Tensor,
        mlm_labels: torch.Tensor,
        visual_feats: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        fused = self.transformer.resblocks[12].forward_cross(text_feats, visual_feats)
        fused = self.ln_final(fused)
        mlm_logits = self.mlm_adapter(fused)
        mlm_loss = F.cross_entropy(mlm_logits.view(-1, self.mlm_head_len), mlm_labels.view(-1), ignore_index=-100)
        return {'mlm_loss': mlm_loss}

    def forward(
        self,
        image: torch.Tensor,
        text: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        z_contrast, u_mlm, logits_closed = self.encode_image(image)
        text_embeds, _ = self.encode_text(text)

        z_norm = F.normalize(z_contrast, dim=1)
        t_norm = F.normalize(text_embeds, dim=1)

        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * z_norm @ t_norm.t()
        logits_per_text = logits_per_image.t()

        return logits_per_image, logits_per_text, z_contrast, u_mlm, logits_closed


def _build_dta_clip_vit_b16(
    vision_adapter_pre_attn: bool = True,
    text_adapter_layers: int = 13,
    text_adapter_pre_attn: bool = True,
    **kwargs,
) -> DTACLIP:
    checkpoint = torch.jit.load(CLIP_VIT_B16_PATH, map_location='cpu')
    model = DTACLIP(
        embed_dim=512,
        image_resolution=224,
        vision_patch_size=16,
        vision_width=768,
        vision_layers=12,
        vision_adapter_width=384,
        vision_adapter_layers=12,
        vision_adapter_kernel_size=3,
        vision_adapter_pre_attn=vision_adapter_pre_attn,
        vision_adapter_pre_mlp=True,
        context_length=77,
        vocab_size=49408,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=13,
        text_adapter_width=384,
        text_adapter_layers=text_adapter_layers,
        text_adapter_kernel_size=3,
        text_adapter_pre_attn=text_adapter_pre_attn,
        text_adapter_pre_mlp=True,
        **kwargs,
    )
    model.load_state_dict(checkpoint.state_dict(), strict=False)
    copy_weights(model.transformer.resblocks[11], model.transformer.resblocks[12])
    convert_weights(model)
    return model


def dta_clip_vit_b16(**kwargs) -> DTACLIP:
    """Default DTA-CLIP ViT-B/16 multimodal architecture."""
    return _build_dta_clip_vit_b16(
        vision_adapter_pre_attn=True,
        text_adapter_layers=13,
        text_adapter_pre_attn=True,
        **kwargs,
    )


# Backward-compatible factory aliases
clip_vit_base_patch16_multimodal_adapter24x384 = dta_clip_vit_b16


def clip_vit_base_patch16_multimodal_adapter12x384(**kwargs) -> DTACLIP:
    return _build_dta_clip_vit_b16(
        vision_adapter_pre_attn=False,
        text_adapter_layers=2,
        text_adapter_pre_attn=False,
        **kwargs,
    )
