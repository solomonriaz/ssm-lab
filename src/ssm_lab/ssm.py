"""Exact HiPPO-LegS, ZOH discretization, parallel associative scan, S4D (FFT),
Selective SSM (Mamba-style), and Causal RoPE Transformer from scratch in PyTorch.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import expm
from scipy.special import eval_legendre

# ---------------------------------------------------------------------------
# 1. Exact HiPPO-LegS Matrix & Online Legendre Signal Reconstruction
# ---------------------------------------------------------------------------


def hippo_legs_matrix(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact HiPPO-LegS state matrices (A, B) for online Legendre orthogonal projection (Gu et al. 2020)."""
    A = np.zeros((n, n), dtype=np.float64)
    B = np.zeros(n, dtype=np.float64)
    for i in range(n):
        sq_i = math.sqrt(2.0 * i + 1.0)
        B[i] = sq_i
        for k in range(i + 1):
            if i > k:
                A[i, k] = -sq_i * math.sqrt(2.0 * k + 1.0)
            else:
                A[i, k] = -(i + 1.0)
    return A, B


def zoh_discretize(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold (ZOH) discretization: A_bar = exp(dt*A), B_bar = A^-1 (A_bar - I) B."""
    n = A.shape[0]
    A_bar = expm(dt * A)
    B_bar = np.linalg.solve(A, (A_bar - np.eye(n)) @ B)
    return A_bar, B_bar


def hippo_reconstruct_signal(u: np.ndarray, n_state: int = 16) -> tuple[np.ndarray, np.ndarray, float]:
    """Run exact HiPPO-LegS GBT recurrence on signal u(t) and reconstruct history from final state c(T).

    Note: LegS uses the scaled time-varying step A_t = (1/t) * A_legs (Gu et al. 2020 eq. 10),
    projecting the entire history [0, T] onto shifted Legendre polynomials P_k(2t/T - 1).
    Returns (u_recon, state_history (T, N), relative_l2_error).
    """
    A, B = hippo_legs_matrix(n_state)
    t_len = len(u)
    c = np.zeros(n_state, dtype=np.float64)
    hist = np.zeros((t_len, n_state), dtype=np.float64)
    I_n = np.eye(n_state, dtype=np.float64)
    # Bilinear (Tustin) discretization of t * c'(t) = A c(t) + B u(t) at step k -> k+1
    for k in range(t_len):
        step_inv = 1.0 / float(k + 1)
        M1 = I_n - 0.5 * step_inv * A
        M2 = I_n + 0.5 * step_inv * A
        c = np.linalg.solve(M1, M2 @ c + step_inv * B * float(u[k]))
        hist[k] = c

    # Reconstruct f(t) = sum_n c_n(T) * sqrt(2n+1) * P_n(2t/T - 1)
    tau = np.linspace(-1.0, 1.0, t_len)
    u_rec = np.zeros(t_len, dtype=np.float64)
    for n in range(n_state):
        u_rec += c[n] * math.sqrt(2.0 * n + 1.0) * eval_legendre(n, tau)
    rel_err = float(np.linalg.norm(u_rec - u) / max(np.linalg.norm(u), 1e-8))
    return u_rec, hist, rel_err


# ---------------------------------------------------------------------------
# 2. Exact Parallel Associative Scan for Linear Recurrences h_t = a_t h_{t-1} + b_t
# ---------------------------------------------------------------------------


def parallel_scan_linear(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Hillis-Steele parallel associative scan in O(log L) sequential depth.

    Computes h_t = a_t * h_{t-1} + b_t with h_{-1} = 0 along dimension 1!
    Associative binary op: (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2).
    Args:
        a: (B, L, ...) multiplicative decay gates
        b: (B, L, ...) additive input drives
    Returns:
        h: (B, L, ...) hidden states (exact match to sequential loop, full autograd!).
    """
    seq_len = a.shape[1]
    if seq_len <= 1:
        return b
    p_a = a
    p_b = b
    stride = 1
    while stride < seq_len:
        # Avoid in-place writes so autograd stays clean and exact.
        a_left = p_a[:, :-stride]
        b_left = p_b[:, :-stride]
        a_right = p_a[:, stride:]
        b_right = p_b[:, stride:]
        new_a_right = a_right * a_left
        new_b_right = a_right * b_left + b_right
        p_a = torch.cat([p_a[:, :stride], new_a_right], dim=1)
        p_b = torch.cat([p_b[:, :stride], new_b_right], dim=1)
        stride *= 2
    return p_b


def sequential_scan_linear(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference O(L) sequential recurrence (for exact equivalence verification in pytest)."""
    seq_len = a.shape[1]
    h = torch.zeros_like(b[:, 0])
    outs = []
    for t in range(seq_len):
        h = a[:, t] * h + b[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1)


# ---------------------------------------------------------------------------
# 3. Diagonal Complex S4D (LTI) Layer — Exact FFT Convolution
# ---------------------------------------------------------------------------


class S4DLayer(nn.Module):
    """Diagonal complex LTI state-space layer executed via causal FFT convolution."""

    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        # S4D-Lin initialization: real = -0.5, imag = pi * n
        self.log_dt = nn.Parameter(torch.empty(d_model).uniform_(math.log(0.01), math.log(0.2)))
        self.log_a_real = nn.Parameter(torch.full((d_model, d_state), math.log(0.5)))
        a_imag = math.pi * torch.arange(d_state, dtype=torch.float32).unsqueeze(0).expand(d_model, -1)
        self.a_imag = nn.Parameter(a_imag.clone())
        self.C_real = nn.Parameter(torch.randn(d_model, d_state) * 0.2)
        self.C_imag = nn.Parameter(torch.randn(d_model, d_state) * 0.2)
        self.D = nn.Parameter(torch.ones(d_model))

    def kernel(self, seq_len: int) -> torch.Tensor:
        """Compute exact ZOH causal impulse response kernel K[0..L-1] of shape (d_model, L)."""
        dt = torch.exp(self.log_dt)[:, None]  # (D, 1)
        A = -torch.exp(self.log_a_real) + 1j * self.a_imag  # (D, N)
        dtA = A * dt
        # ZOH B_bar = (exp(dtA) - 1) / A (taking B = 1, absorbed into C).
        B_bar = (torch.expm1(dtA)) / A
        C = torch.complex(self.C_real, self.C_imag) * B_bar
        t = torch.arange(seq_len, device=dt.device, dtype=dt.dtype)[None, None, :]  # (1, 1, L)
        vand = torch.exp(dtA[:, :, None] * t)  # (D, N, L)
        k_c = torch.einsum("dn,dnl->dl", C, vand)
        return 2.0 * k_c.real

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (B, L, D) -> (B, L, D) via causal linear FFT convolution."""
        _, seq_len, _ = u.shape
        k = self.kernel(seq_len)  # (D, L)
        n_fft = 2 * seq_len
        u_f = torch.fft.rfft(u.transpose(1, 2), n=n_fft, dim=-1)
        k_f = torch.fft.rfft(k, n=n_fft, dim=-1).unsqueeze(0)
        y = torch.fft.irfft(u_f * k_f, n=n_fft, dim=-1)[..., :seq_len].transpose(1, 2)
        return y + u * self.D


class _S4DBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = S4DLayer(d_model, d_state)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.out(self.ssm(self.norm(x)))


class S4DLTIModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, d_state: int = 16, n_layers: int = 2, out_classes: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_S4DBlock(d_model, d_state) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


# ---------------------------------------------------------------------------
# 4. Selective SSM (Mamba-style) — Input-Dependent (Delta_t, B_t, C_t) + Parallel Scan
# ---------------------------------------------------------------------------


class SelectiveSSMLayer(nn.Module):
    """Mamba-style selective state-space layer executed with exact parallel associative scan."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, conv_k: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.conv_k = conv_k

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=conv_k, groups=self.d_inner, padding=conv_k - 1
        )
        # Input-dependent projections for Delta, B, C!
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        nn.init.constant_(self.dt_proj.bias, -2.5)
        self.b_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.c_proj = nn.Linear(self.d_inner, d_state, bias=False)

        # Diagonal negative S4D-real initialization A = -exp(A_log)
        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.a_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor, return_gates: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _, seq_len, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)  # (B, L, D_in)
        # Causal depthwise short convolution.
        u = self.conv(u.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        u = F.silu(u)

        dt = F.softplus(self.dt_proj(u))  # (B, L, D_in)  -- input-dependent selectivity gate!
        B = self.b_proj(u)  # (B, L, N)
        C = self.c_proj(u)  # (B, L, N)
        A = -torch.exp(self.a_log)  # (D_in, N)

        # Discretize: a_t = exp(dt_t * A), b_t = dt_t * B_t * u_t  -> (B, L, D_in, N)
        dt_a = dt.unsqueeze(-1) * A[None, None, :, :]
        a_bar = torch.exp(dt_a.clamp(min=-20.0))
        b_bar = (dt * u).unsqueeze(-1) * B.unsqueeze(2)

        h = parallel_scan_linear(a_bar, b_bar)  # (B, L, D_in, N)
        y = torch.einsum("bldn,bln->bld", h, C) + u * self.D
        out = self.out_proj(y * F.silu(z))
        if return_gates:
            return out, dt.detach()
        return out


class _SelectiveBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSMLayer(d_model, d_state=d_state)

    def forward(self, x: torch.Tensor, return_gates: bool = False):
        if return_gates:
            y, dt = self.ssm(self.norm(x), return_gates=True)
            return x + y, dt
        return x + self.ssm(self.norm(x))


class SelectiveSSMModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, d_state: int = 16, n_layers: int = 2, out_classes: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_SelectiveBlock(d_model, d_state) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_classes)

    def forward(self, tokens: torch.Tensor, return_gates: bool = False):
        x = self.emb(tokens)
        gates = []
        for blk in self.blocks:
            if return_gates:
                x, dt = blk(x, return_gates=True)
                gates.append(dt)
            else:
                x = blk(x)
        logits = self.head(self.norm(x))
        if return_gates:
            return logits, gates
        return logits


# ---------------------------------------------------------------------------
# 5. Causal Pre-LN Transformer with Rotary Positional Embeddings (RoPE)
# ---------------------------------------------------------------------------


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact RoPE rotation on (B, H, L, hd)."""
    _, _, seq_len, hd = q.shape
    half = hd // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=q.device, dtype=q.dtype) / max(half, 1))
    pos = torch.arange(seq_len, device=q.device, dtype=q.dtype)
    angles = pos[:, None] * freqs[None, :]  # (L, half)
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class _CausalRoPEBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(out.transpose(1, 2).contiguous().view(b, seq_len, d))
        return x + self.ff(self.ln2(x))


class CausalTransformerModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, out_classes: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_CausalRoPEBlock(d_model, n_heads, d_model * 2) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))
