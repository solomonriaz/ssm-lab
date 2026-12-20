"""Diagnostic sequence tasks: Selective Copying (Gu & Dao 2023) and Induction Heads."""

from __future__ import annotations

import numpy as np
import torch


def make_selective_copying(
    n_samples: int,
    seq_len: int = 48,
    n_signal: int = 6,
    n_tokens: int = 10,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Selective Copying: scatter `n_signal` random tokens with variable blank gaps, then emit them in order.

    Vocab:
        0: BLANK / distractor
        1..n_tokens: signal tokens
        n_tokens+1: COPY cue token (signals start of output slots)

    Returns (inputs (N, total_len), targets (N, total_len) with -100 ignore outside copy region, signal_mask (N, seq_len)).
    """
    rng = np.random.default_rng(seed)
    cue = n_tokens + 1
    total_len = seq_len + n_signal + 1
    xs = np.zeros((n_samples, total_len), dtype=np.int64)
    ys = np.full((n_samples, total_len), -100, dtype=np.int64)
    sig_mask = np.zeros((n_samples, seq_len), dtype=bool)

    for i in range(n_samples):
        pos = np.sort(rng.choice(seq_len, size=n_signal, replace=False))
        vals = rng.integers(1, n_tokens + 1, size=n_signal)
        xs[i, pos] = vals
        xs[i, seq_len] = cue
        ys[i, seq_len + 1 :] = vals
        sig_mask[i, pos] = True

    return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(sig_mask)


def make_induction_heads(
    n_samples: int,
    seq_len: int = 48,
    n_keys: int = 8,
    n_vals: int = 8,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-context associative recall (Induction Heads): insert key->val pair, fill with distractors, query key!

    Vocab:
        0..n_keys-1: keys
        n_keys..n_keys+n_vals-1: values
        n_keys+n_vals: noise/blank
    Target is evaluated solely at the final position (length `seq_len`).
    """
    rng = np.random.default_rng(seed)
    noise_tok = n_keys + n_vals
    xs = np.full((n_samples, seq_len + 1), noise_tok, dtype=np.int64)
    ys = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        # Put 2 distinct key-value pairs at random positions in prefix [0, seq_len-3], query one!
        p1 = int(rng.integers(0, max(1, seq_len // 2 - 2)))
        p2 = int(rng.integers(seq_len // 2, seq_len - 2))
        k1, k2 = rng.choice(n_keys, size=2, replace=False)
        v1, v2 = rng.integers(0, n_vals, size=2)
        xs[i, p1] = int(k1)
        xs[i, p1 + 1] = int(n_keys + v1)
        xs[i, p2] = int(k2)
        xs[i, p2 + 1] = int(n_keys + v2)
        # Mild distractor noise tokens (disjoint from keys/vals? keep simple noise token!).
        if rng.random() < 0.5:
            xs[i, seq_len] = int(k1)
            ys[i] = int(v1)
        else:
            xs[i, seq_len] = int(k2)
            ys[i] = int(v2)

    return torch.from_numpy(xs), torch.from_numpy(ys)
