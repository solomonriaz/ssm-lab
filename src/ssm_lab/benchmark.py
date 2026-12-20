"""Controlled head-to-head benchmarks: S4D (LTI) vs Selective SSM (Mamba) vs Causal RoPE Transformer."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ssm_lab.ssm import (
    CausalTransformerModel,
    S4DLTIModel,
    SelectiveSSMModel,
    hippo_reconstruct_signal,
)
from ssm_lab.tasks import make_induction_heads, make_selective_copying


def _make_model(name: str, vocab_size: int, out_classes: int, d_model: int = 48, n_layers: int = 2) -> nn.Module:
    if name == "s4d_lti":
        return S4DLTIModel(vocab_size, d_model=d_model, d_state=16, n_layers=n_layers, out_classes=out_classes)
    if name == "selective_ssm":
        return SelectiveSSMModel(vocab_size, d_model=d_model, d_state=12, n_layers=n_layers, out_classes=out_classes)
    if name == "rope_transformer":
        return CausalTransformerModel(vocab_size, d_model=d_model, n_heads=4, n_layers=n_layers, out_classes=out_classes)
    raise ValueError(name)


def _train_copying(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 4e-3,
    device: torch.device | None = None,
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    dev = device or torch.device("cpu")
    model = model.to(dev)
    x_dev = x_tr.to(dev)
    y_dev = y_tr.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_dev.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            logits = model(x_dev[idx])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_dev[idx].reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep == 1 or ep == epochs:
            model.eval()
            with torch.no_grad():
                acc = float(((model(x_dev[:256]).argmax(-1) == y_dev[:256])[y_dev[:256] != -100]).float().mean().item())
            print(f"    ep {ep:2d}/{epochs} | train_acc={acc:.3f}")
    model = model.to("cpu").eval()
    return model


@torch.no_grad()
def _eval_copying(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    logits = model(x)
    mask = y != -100
    preds = logits.argmax(dim=-1)
    tok_acc = float((preds[mask] == y[mask]).float().mean().item())
    # Exact-sequence accuracy (all n_signal tokens correct simultaneously!).
    seq_acc = float(((preds == y) | ~mask).all(dim=1).float().mean().item())
    return tok_acc, seq_acc


def _train_induction(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 4e-3,
    device: torch.device | None = None,
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    dev = device or torch.device("cpu")
    model = model.to(dev)
    x_dev = x_tr.to(dev)
    y_dev = y_tr.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_dev.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            logits = model(x_dev[idx])[:, -1, :]
            loss = F.cross_entropy(logits, y_dev[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep == 1 or ep == epochs:
            model.eval()
            with torch.no_grad():
                acc = float((model(x_dev[:256])[:, -1, :].argmax(-1) == y_dev[:256]).float().mean().item())
            print(f"    ep {ep:2d}/{epochs} | train_acc={acc:.3f}")
    model = model.to("cpu").eval()
    return model


@torch.no_grad()
def _eval_induction(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return float((model(x)[:, -1, :].argmax(dim=-1) == y).float().mean().item())


def _latency_scaling(lengths: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)) -> dict[str, list[dict[str, float]]]:
    out: dict[str, list[dict[str, float]]] = {}
    for m_name in ("s4d_lti", "selective_ssm", "rope_transformer"):
        m = _make_model(m_name, vocab_size=16, out_classes=16, d_model=48, n_layers=2).eval()
        rows = []
        for L in lengths:
            toks = torch.randint(0, 16, (4, L))
            with torch.no_grad():
                _ = m(toks)  # warmup
                reps = 5 if L <= 512 else 3
                t0 = time.perf_counter()
                for _ in range(reps):
                    _ = m(toks)
                ms = (time.perf_counter() - t0) * 1000.0 / reps
            rows.append({"seq_len": L, "latency_ms": ms})
        out[m_name] = rows
    return out


def run_full_benchmark(out_json: str | Path = "results/benchmark.json", seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[ssm-lab] using training device: {train_dev} (latency scaling measured on CPU)")

    # 1. Exact HiPPO-LegS online signal reconstruction (compression into N=8, 16, 32 scalars!)
    print("[ssm-lab] 1/4 verifying exact HiPPO-LegS Legendre reconstruction...")
    t_grid = np.linspace(0.0, 1.0, 300)
    sig = np.sin(2 * np.pi * 1.6 * t_grid) + 0.6 * np.cos(2 * np.pi * 3.8 * t_grid) - 0.3 * np.sin(2 * np.pi * 6.0 * t_grid)
    hippo_data = {"t": t_grid.tolist(), "true": sig.tolist(), "recons": {}}
    for ns in (8, 16, 32):
        rec, _, err = hippo_reconstruct_signal(sig, n_state=ns)
        hippo_data["recons"][str(ns)] = {"u": rec.tolist(), "rel_err": err}
        print(f"  HiPPO-LegS N={ns:2d}: rel_l2_err={err:.4f}")

    # 2. Selective Copying (trained at L=32, n_signal=5 -> tested ID L=32 + OOD L=48, 64, 96!)
    print("[ssm-lab] 2/4 benchmarking Selective Copying (train L=32, OOD L=48..96)...")
    n_tok = 8
    vocab_c = n_tok + 2  # 0=blank, 1..8=sig, 9=cue
    xc_tr, yc_tr, _ = make_selective_copying(2560, seq_len=32, n_signal=5, n_tokens=n_tok, seed=seed)
    copy_lens = (32, 48, 64, 96)
    copy_sets = {L: make_selective_copying(400, seq_len=L, n_signal=5, n_tokens=n_tok, seed=seed + 100 + L) for L in copy_lens}
    copy_out: dict[str, Any] = {}
    gate_example: dict[str, Any] = {}
    param_counts: dict[str, int] = {}

    for m_name in ("s4d_lti", "selective_ssm", "rope_transformer"):
        print(f"  training {m_name} on Selective Copying...")
        m = _make_model(m_name, vocab_size=vocab_c, out_classes=vocab_c, d_model=48, n_layers=2)
        param_counts[m_name] = sum(p.numel() for p in m.parameters())
        # Note: S4D complex rfft is fastest/safest on CPU; Selective SSM accelerates nicely on MPS.
        m_dev = train_dev if m_name != "s4d_lti" else torch.device("cpu")
        _train_copying(m, xc_tr, yc_tr, epochs=26, batch_size=128, lr=4e-3, device=m_dev, seed=seed)
        res_m = {}
        for L in copy_lens:
            tx, ty, _ = copy_sets[L]
            ta, sa = _eval_copying(m, tx, ty)
            res_m[str(L)] = {"tok_acc": ta, "seq_acc": sa}
        copy_out[m_name] = res_m
        print(f"    {m_name:17s} ({param_counts[m_name]/1e3:5.1f}k): " + " | ".join(f"L={L}: tok={res_m[str(L)]['tok_acc']*100:.1f}%" for L in copy_lens))

        if m_name == "selective_ssm":
            # Extract learned Delta_t selectivity gate on one held-out sequence!
            ex_x, _, ex_mask = copy_sets[32]
            with torch.no_grad():
                _, gates = m(ex_x[:1], return_gates=True)
            # Average gate opening per position across inner channels -> (total_len,)
            g_layer0 = gates[0][0].mean(dim=-1).numpy()
            g_layer1 = gates[1][0].mean(dim=-1).numpy()
            gate_example = {
                "tokens": ex_x[0].tolist(),
                "signal_positions": np.nonzero(ex_mask[0].numpy())[0].tolist(),
                "cue_position": 32,
                "gate_layer0": g_layer0.tolist(),
                "gate_layer1": g_layer1.tolist(),
                "gate_heatmap_l1": gates[1][0, :, :24].T.numpy().tolist(),  # (24 channels, L)
            }

    # 3. Induction Heads / In-Context Associative Recall (trained at L=32 -> tested OOD L=64, 96, 128!)
    print("[ssm-lab] 3/4 benchmarking Induction Heads (train L=32, OOD L=64..128)...")
    n_k, n_v = 8, 8
    vocab_i = n_k + n_v + 1
    xi_tr, yi_tr = make_induction_heads(2560, seq_len=32, n_keys=n_k, n_vals=n_v, seed=seed + 50)
    ind_lens = (32, 64, 96, 128)
    ind_sets = {L: make_induction_heads(400, seq_len=L, n_keys=n_k, n_vals=n_v, seed=seed + 200 + L) for L in ind_lens}
    ind_out: dict[str, Any] = {}
    for m_name in ("s4d_lti", "selective_ssm", "rope_transformer"):
        print(f"  training {m_name} on Induction Heads...")
        m = _make_model(m_name, vocab_size=vocab_i, out_classes=n_v, d_model=48, n_layers=2)
        m_dev = train_dev if m_name != "s4d_lti" else torch.device("cpu")
        _train_induction(m, xi_tr, yi_tr, epochs=24, batch_size=128, lr=4e-3, device=m_dev, seed=seed + 50)
        res_i = {str(L): _eval_induction(m, *ind_sets[L]) for L in ind_lens}
        ind_out[m_name] = res_i
        print(f"    {m_name:17s}: " + " | ".join(f"L={L}: {res_i[str(L)]*100:.1f}%" for L in ind_lens))

    # 4. Forward latency scaling O(L) vs O(L^2)
    print("[ssm-lab] 4/4 measuring latency scaling (L = 64 -> 2048)...")
    scaling = _latency_scaling((64, 128, 256, 512, 1024, 2048))

    report = {
        "meta": {"seed": seed, "params": param_counts, "elapsed_seconds": time.perf_counter() - t0},
        "hippo": hippo_data,
        "selective_copying": copy_out,
        "induction_heads": ind_out,
        "selectivity_gate": gate_example,
        "latency_scaling": scaling,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[ssm-lab] saved benchmark -> {out_p} ({report['meta']['elapsed_seconds']:.1f}s)")
    return report
