import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


def build_1d_sincos(length: int, dim: int) -> torch.Tensor:
    """Construct 1D sinusoidal temporal positional encodings PE_1D of shape [length, dim]."""
    assert dim % 2 == 0, f'1D sincos dim must be even, got {dim}.'
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def build_2d_sincos(height: int, width: int, dim: int) -> torch.Tensor:
    """Construct 2D factorized sinusoidal spatial positional encodings PE_2D of shape [H*W, dim]."""
    assert dim % 2 == 0, f'2D sincos dim must be even, got {dim}.'
    half = dim // 2
    pe_h = build_1d_sincos(height, half)
    pe_w = build_1d_sincos(width, half)
    pe = torch.zeros(height, width, dim, dtype=torch.float32)
    pe[:, :, :half] = pe_h.unsqueeze(1).expand(height, width, half)
    pe[:, :, half:] = pe_w.unsqueeze(0).expand(height, width, half)
    return pe.reshape(height * width, dim)


class FeedForward(nn.Module):
    """Position-wise feed-forward network used inside SATD decoder blocks."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class SelfAttention(nn.Module):
    """Multi-head self-attention among learnable entity queries."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))

        out = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj_drop(self.proj(out))


class CrossAttention(nn.Module):
    """Multi-head cross-attention for TCQ refinement and spatiotemporal visual decoding."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, num_q, dim = query.shape
        mem_len = memory.size(1)

        q = self.q(query).reshape(bsz, num_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k(memory).reshape(bsz, mem_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v(memory).reshape(bsz, mem_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(bsz, num_q, dim)
        out = self.proj_drop(self.proj(out))

        if return_attn:
            return out, attn.mean(dim=1)
        return out


class ScaleAwarePositionalEncoding(nn.Module):
    """Scale-Aware Positional Encoding (SAPE) for pre-decoding variance calibration (Eq. 2)."""

    def __init__(
        self,
        embed_dim: int,
        num_frames: int = 8,
        num_spatial_tokens: int = 196,
        sape_type: str = 'sincos',
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frames = num_frames
        self.num_spatial_tokens = num_spatial_tokens
        self.sape_type = sape_type

        self.ln_vis = nn.LayerNorm(embed_dim)

        grid_size = int(round(math.sqrt(num_spatial_tokens)))
        assert grid_size * grid_size == num_spatial_tokens, (
            f'Expected square spatial patch grid, got num_spatial_tokens={num_spatial_tokens}.'
        )

        if sape_type == 'sincos':
            self.register_buffer(
                'pe_1d',
                build_1d_sincos(num_frames, embed_dim).view(1, num_frames, 1, embed_dim),
                persistent=False,
            )
            self.register_buffer(
                'pe_2d',
                build_2d_sincos(grid_size, grid_size, embed_dim).view(1, 1, num_spatial_tokens, embed_dim),
                persistent=False,
            )
        elif sape_type == 'learnable':
            self.pe_1d = nn.Parameter(torch.zeros(1, num_frames, 1, embed_dim))
            self.pe_2d = nn.Parameter(torch.zeros(1, 1, num_spatial_tokens, embed_dim))
            nn.init.trunc_normal_(self.pe_1d, std=0.2)
            nn.init.trunc_normal_(self.pe_2d, std=0.2)
        else:
            raise ValueError(f'Unsupported sape_type: {sape_type}')

    def forward(self, vis_tokens: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
        """Standardize deep visual patch variance and add factorized 1D/2D coordinates.

        Args:
            vis_tokens: Gradient-scaled patch tokens of shape [B*T, N, C].
            batch_size: Batch size B.
            num_frames: Number of frames T.

        Returns:
            x_aligned: Flattened scale-calibrated spatiotemporal memory of shape [B, T*N, C].
        """
        bt, num_patches, channels = vis_tokens.shape
        assert bt == batch_size * num_frames, f'Expected B*T={batch_size * num_frames}, got {bt}.'
        assert num_patches <= self.num_spatial_tokens, (
            f'Patch count N={num_patches} exceeds configured num_spatial_tokens={self.num_spatial_tokens}.'
        )

        x_norm = self.ln_vis(vis_tokens).view(batch_size, num_frames, num_patches, channels)

        if self.sape_type == 'sincos' and num_frames > self.pe_1d.size(1):
            pe_t = build_1d_sincos(num_frames, channels).view(1, num_frames, 1, channels).to(
                device=x_norm.device, dtype=x_norm.dtype
            )
        else:
            pe_t = self.pe_1d[:, :num_frames].to(dtype=x_norm.dtype)
        pe_s = self.pe_2d[:, :, :num_patches].to(dtype=x_norm.dtype)

        x_aligned = x_norm + pe_t + pe_s
        return x_aligned.reshape(batch_size, num_frames * num_patches, channels)


class TextConditionedQueries(nn.Module):
    """Text-Conditioned Queries (TCQ) for class-agnostic foreground query refinement (Eq. 3)."""

    def __init__(self, embed_dim: int, text_dim: int = 512, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.w_p = nn.Linear(text_dim, embed_dim)
        self.ln_q = nn.LayerNorm(embed_dim)
        self.ln_text = nn.LayerNorm(embed_dim)
        self.cross_attn = CrossAttention(
            dim=embed_dim,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=dropout,
            proj_drop=dropout,
        )
        self.gamma_q = nn.Parameter(torch.zeros(1))

    def forward(self, q_obj: torch.Tensor, text_bank: torch.Tensor) -> torch.Tensor:
        """Refine learnable entity queries with detached global category embeddings W_text."""
        bsz = q_obj.size(0)
        text_proj = self.w_p(text_bank.to(q_obj.dtype)).unsqueeze(0).expand(bsz, -1, -1)
        cond = self.cross_attn(self.ln_q(q_obj), self.ln_text(text_proj))
        return q_obj + torch.tanh(self.gamma_q) * cond


class SATDDecoderLayer(nn.Module):
    """Pre-normalized Transformer decoder block for foreground entity decoding."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.self_attn = SelfAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=dropout,
            proj_drop=dropout,
        )
        self.ln_2 = nn.LayerNorm(dim)
        self.ln_mem = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=dropout,
            proj_drop=dropout,
        )
        self.ln_3 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim=dim, hidden_dim=int(dim * mlp_ratio), dropout=dropout)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        queries = queries + self.self_attn(self.ln_1(queries))
        if return_attn:
            cross_out, attn = self.cross_attn(self.ln_2(queries), self.ln_mem(memory), return_attn=True)
            queries = queries + cross_out
            queries = queries + self.mlp(self.ln_3(queries))
            return queries, attn

        queries = queries + self.cross_attn(self.ln_2(queries), self.ln_mem(memory))
        queries = queries + self.mlp(self.ln_3(queries))
        return queries


class ScaleAlignedTemporalDecoder(nn.Module):
    """Scale-Aligned Temporal Decoder (SATD) with SAPE and TCQ (Section 3.2)."""

    def __init__(
        self,
        embed_dim: int = 768,
        num_queries: int = 8,
        num_layers: int = 2,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        num_frames: int = 8,
        num_spatial_tokens: int = 196,
        sape_type: str = 'sincos',
        use_tcq: bool = False,
        text_dim: int = 512,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_queries = num_queries
        self.use_tcq = use_tcq

        self.sape = ScaleAwarePositionalEncoding(
            embed_dim=embed_dim,
            num_frames=num_frames,
            num_spatial_tokens=num_spatial_tokens,
            sape_type=sape_type,
        )

        self.q_obj = nn.Parameter(torch.zeros(1, num_queries, embed_dim))
        nn.init.normal_(self.q_obj, std=0.02)

        self.tcq = (
            TextConditionedQueries(
                embed_dim=embed_dim,
                text_dim=text_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            if use_tcq
            else None
        )

        self.layers = nn.ModuleList([
            SATDDecoderLayer(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.ln_out = nn.LayerNorm(embed_dim)

    def forward(
        self,
        vis_tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        text_bank: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Decode video-level foreground entity representations F_obj.

        Args:
            vis_tokens: Gradient-scaled final-layer patch tokens of shape [B*T, N, C].
            batch_size: Batch size B.
            num_frames: Number of frames T.
            text_bank: Optional L2-normalized category feature bank W_text of shape [K, C_t].
            return_attn: If True, also return final-layer cross-attention maps [B, M, T*N].

        Returns:
            f_obj: Entity representations of shape [B, M, C], or (f_obj, attn_map) when return_attn=True.
        """
        x_aligned = self.sape(vis_tokens, batch_size=batch_size, num_frames=num_frames)
        queries = self.q_obj.expand(batch_size, -1, -1)

        if self.tcq is not None and text_bank is not None:
            queries = self.tcq(queries, text_bank)

        last_attn = None
        for idx, layer in enumerate(self.layers):
            if return_attn and idx == len(self.layers) - 1:
                queries, last_attn = layer(queries, x_aligned, return_attn=True)
            else:
                queries = layer(queries, x_aligned)

        f_obj = self.ln_out(queries)
        if return_attn:
            return f_obj, last_attn
        return f_obj
