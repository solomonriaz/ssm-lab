"""Exact mathematical verification tests for HiPPO-LegS, ZOH, parallel scan, S4D FFT, and SSM/RoPE models."""

from __future__ import annotations

import numpy as np
import torch

from ssm_lab.ssm import (
    CausalTransformerModel,
    S4DLayer,
    SelectiveSSMModel,
    hippo_legs_matrix,
    hippo_reconstruct_signal,
    parallel_scan_linear,
    sequential_scan_linear,
    zoh_discretize,
)


def test_parallel_scan_matches_sequential_forward_and_backward() -> None:
    torch.manual_seed(0)
    a = torch.rand(4, 23, 8, 5, requires_grad=True)
    b = torch.randn(4, 23, 8, 5, requires_grad=True)
    h_par = parallel_scan_linear(a, b)
    a2 = a.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    h_seq = sequential_scan_linear(a2, b2)
    assert torch.allclose(h_par, h_seq, atol=1e-5, rtol=1e-5)

    w = torch.randn_like(h_par)
    (h_par * w).sum().backward()
    (h_seq * w).sum().backward()
    assert a.grad is not None and a2.grad is not None
    assert b.grad is not None and b2.grad is not None
    assert torch.allclose(a.grad, a2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b.grad, b2.grad, atol=1e-5, rtol=1e-5)


def test_hippo_legs_reconstructs_smooth_signal() -> None:
    t = np.linspace(0.0, 1.0, 400)
    u = np.sin(2.0 * np.pi * 1.5 * t) + 0.5 * np.cos(2.0 * np.pi * 3.0 * t)
    _, _, rel_err = hippo_reconstruct_signal(u, n_state=20)
    assert rel_err < 0.08
    A, B = hippo_legs_matrix(6)
    Ab, Bb = zoh_discretize(A, B, dt=0.05)
    assert Ab.shape == (6, 6) and Bb.shape == (6,)
    assert np.max(np.abs(np.linalg.eigvals(Ab))) < 1.0


def test_s4d_fft_matches_direct_convolution() -> None:
    torch.manual_seed(1)
    layer = S4DLayer(d_model=8, d_state=6)
    u = torch.randn(2, 19, 8)
    y_fft = layer(u)
    k = layer.kernel(19)  # (D, L)
    # Direct causal sum: y[t] = sum_{j<=t} k[t-j] * u[j] + D * u[t]
    y_ref = torch.zeros_like(u)
    for t in range(19):
        for j in range(t + 1):
            y_ref[:, t, :] += u[:, j, :] * k[:, t - j]
        y_ref[:, t, :] += u[:, t, :] * layer.D
    assert torch.allclose(y_fft, y_ref, atol=1e-4, rtol=1e-4)


def test_models_forward_shapes_and_gates() -> None:
    toks = torch.randint(0, 12, (3, 16))
    m_sel = SelectiveSSMModel(vocab_size=12, d_model=32, d_state=8, n_layers=2, out_classes=12)
    lg, gates = m_sel(toks, return_gates=True)
    assert lg.shape == (3, 16, 12) and len(gates) == 2
    m_tr = CausalTransformerModel(vocab_size=12, d_model=32, n_heads=4, n_layers=2, out_classes=12)
    assert m_tr(toks).shape == (3, 16, 12)
