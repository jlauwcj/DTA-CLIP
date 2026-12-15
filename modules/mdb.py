from typing import Optional

import torch
import torch.amp
import torch.nn as nn


class _GradientScaleFunction(torch.autograd.Function):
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


def _grad_scale(x: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha == 1.0:
        return x
    return _GradientScaleFunction.apply(x, alpha)


class MotionDifferenceBranch(nn.Module):
    """Motion Difference Branch (MDB) for explicit inter-frame motion residual modeling (Section 3.3).

    Computes first-order adjacent-frame differences over normalized patch tokens, applies
    spatial depthwise convolution denoising, and aggregates temporal transitions via
    attention pooling with an independent learnable gate tanh(gamma_2).
    """

    def __init__(
        self,
        dim: int,
        num_frames: int = 8,
        num_patches: int = 196,
        hidden_dim: Optional[int] = None,
        alpha: float = 0.3,
        gate_init: float = 0.1,
    ):
        super().__init__()
        hidden = hidden_dim or dim
        self.dim = dim
        self.num_frames = num_frames
        self.num_patches = num_patches
        self.alpha = float(alpha)

        self.ln_in = nn.LayerNorm(dim)
        self.w_in = nn.Linear(dim, hidden)
        self.dw_conv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.w_out = nn.Linear(hidden, dim)

        self.ln_attn = nn.LayerNorm(dim)
        self.w_a = nn.Linear(dim, 1)
        self.ln_out = nn.LayerNorm(dim)
        self.gamma_2 = nn.Parameter(torch.tensor([gate_init], dtype=torch.float32))

    def forward(
        self,
        patch_tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
    ) -> torch.Tensor:
        """Extract gated video-level motion residual embeddings F_motion.

        Args:
            patch_tokens: Final-layer visual patch tokens X of shape [B*T, N, C].
            batch_size: Batch size B.
            num_frames: Number of sampled video frames T.

        Returns:
            f_motion: Video-level motion representation of shape [B, C].
        """
        _, num_patches, channels = patch_tokens.shape
        if num_frames < 2:
            return torch.zeros((batch_size, channels), device=patch_tokens.device, dtype=patch_tokens.dtype)

        height = width = int(round(num_patches ** 0.5))
        assert height * width == num_patches, f'Expected square patch grid, got N={num_patches}.'

        # Entry gradient scaling and normalization: X_tilde = LN(G(X, alpha))
        x_tilde = self.ln_in(_grad_scale(patch_tokens, self.alpha))
        x_tilde = x_tilde.view(batch_size, num_frames, num_patches, channels)

        # Adjacent-frame feature residuals: Delta_t = X_tilde_{t+1} - X_tilde_t
        delta = x_tilde[:, 1:] - x_tilde[:, :-1]
        num_transitions = num_frames - 1

        # Spatial projection, 2D depthwise denoising, and back-projection (Eq. 4)
        h = self.w_in(delta)
        h = h.reshape(batch_size * num_transitions, height, width, -1).permute(0, 3, 1, 2).contiguous()
        h = self.act(self.dw_conv(h))
        h = h.permute(0, 2, 3, 1).contiguous().reshape(batch_size, num_transitions, num_patches, -1)
        f_t = self.w_out(h).mean(dim=2)  # [B, T-1, C]

        # Temporal attention pooling and gated output (Eq. 5)
        weights = self.w_a(self.ln_attn(f_t)).softmax(dim=1)
        f_agg = self.ln_out((weights * f_t).sum(dim=1))
        f_motion = torch.tanh(self.gamma_2) * f_agg
        return f_motion
