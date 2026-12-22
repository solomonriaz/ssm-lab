# ssm-lab

**Mamba-style models against transformers, built from scratch and tested on sequences longer than they trained on.**

On a recall task at 4 times the training length, the Mamba-style model gets 96.2% right and the transformer 82.2%. S4D, an older state-space model, drops to 12.5%, which is chance.

The repo includes HiPPO-LegS, S4D, a selective state-space model and a transformer with rotary position embeddings.

![Selective Copying and Induction Heads OOD length extrapolation](assets/diagnostics.png)

## What It Tests

1. **Exact HiPPO-LegS compression:** Online bilinear recurrence projecting a continuous multi-frequency signal onto shifted Legendre polynomials $P_n(2t/T - 1)$ using only $N \in \{8, 16, 32\}$ scalars.
2. **Selective Copying (zero-shot OOD length extrapolation):** Trained strictly on `L=32` with 5 signal tokens separated by random blank gaps, then evaluated at `L=32, 48, 64, 96`. Tests whether content-based gating filters distractors instead of relying on fixed positional kernels.
3. **Induction Heads / In-Context Associative Recall:** Trained at `L=32`, evaluated zero-shot at `L=64, 96, 128` (`4×` training length; chance = `12.5%`).
4. **Hardware-aware latency scaling (`L = 64 → 2048` on CPU):** Compares asymptotic complexity against real wall-clock memory-bandwidth cost without fused SRAM kernels.

![HiPPO-LegS reconstruction and O(L) vs O(L^2) latency scaling](assets/hippo_and_scaling.png)

## Verified Results

All numbers come directly from [results/benchmark.json](results/benchmark.json) (seed `42`; training on MPS where available for Selective SSM/RoPE, CPU for S4D complex `rfft` and latency measurements).

### 1. Exact HiPPO-LegS Online Reconstruction

| State Dimension $N$ | Relative $L_2$ Error |
| :---: | :---: |
| `8` | `0.5110` |
| `16` | `0.1803` |
| `32` | **`0.0616`** |

### 2. Selective Copying (`train L=32`, Token Acc / Exact-Sequence Acc)

| Model | Params | `L=32` (ID) | `L=48` (OOD) | `L=64` (OOD) | `L=96` (OOD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| S4D (LTI FFT) | `12.3k` | `58.5% / 3.8%` | `35.4% / 0.7%` | `23.4% / 0.2%` | `20.3% / 0.2%` |
| RoPE Transformer | `38.6k` | `72.4% / 14.5%` | `32.1% / 0.0%` | `21.3% / 0.0%` | `13.4% / 0.0%` |
| **Selective SSM (Mamba)** | `55.6k` | **`97.2% / 88.0%`** | **`94.1% / 75.0%`** | **`85.4% / 49.5%`** | **`71.6% / 20.3%`** |

### 3. Induction Heads / Associative Recall (`train L=32`, Exact Recall, Chance = `12.5%`)

| Model | `L=32` (ID) | `L=64` (OOD) | `L=96` (OOD) | `L=128` (`4×` OOD) |
| :--- | :---: | :---: | :---: | :---: |
| S4D (LTI FFT) | `60.3%` | `15.0%` | `13.8%` | `12.5%` |
| RoPE Transformer | **`98.3%`** | `94.0%` | `88.0%` | `82.2%` |
| **Selective SSM (Mamba)** | `98.0%` | **`97.8%`** | **`97.0%`** | **`96.2%`** |

### 4. CPU Forward Latency Scaling (`batch=4`, ms, lower is faster)

| Model | `L=64` | `L=128` | `L=256` | `L=512` | `L=1024` | `L=2048` | `2048 / 64` Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S4D (LTI FFT)** | `2.03` | `3.36` | `6.12` | `10.68` | `20.77` | **`39.73`** | **`19.6×`** |
| RoPE Transformer (PyTorch SDPA) | `2.09` | `3.27` | `5.77` | `12.31` | `25.84` | `61.75` | `29.5×` |
| Selective SSM (unfused scan) | `10.03` | `19.80` | `41.24` | `91.09` | `183.22` | `367.26` | `36.6×` |

## Learned Selectivity Gate ($\Delta_t$)

Inspecting Layer 2's learned input-dependent discretization step $\Delta_t$ on a held-out `L=32` Selective Copying sequence shows the gate staying near baseline across blank gaps and spiking sharply in response to signal tokens (with a 3-step lag matching the causal depthwise `Conv1d(kernel_size=4)` placed immediately before `dt_proj`):

![Learned Mamba Delta_t selectivity gate](assets/selectivity_gate.png)

## Honest Findings & Limitations

- **Unfused parallel scan loses wall-clock to SDPA & FFT:** Pure-PyTorch Hillis–Steele scan achieves true linear scaling (`2×` length → `2.0×` ms from `L=128` to `2048`), yet runs `9.2×` slower than `S4D` and `5.9×` slower than fused `RoPE Transformer` SDPA at `L=2048` because materializing `(B, L, D_in, N)` across `log2(L)` allocations is memory-bandwidth bound. This quantitatively demonstrates *why* Mamba's hardware-aware fused SRAM scan kernel matters in production.
- **Unmatched parameter counts:** At fixed `d_model=48, n_layers=2`, `Selective SSM` has `55.6k` params (`expand=2`), `RoPE Transformer` has `38.6k`, and `S4D` has `12.3k`. While LTI failure on variable-gap copying and induction heads is structural (fixed convolution kernel), the exact accuracy gap between `Selective SSM` and `RoPE Transformer` reflects both inductive bias and capacity.
- **Single-seed short-horizon regime:** Results reflect one seed (`42`) on synthetic algorithmic tasks up to `L=128` accuracy / `L=2048` latency; full language-modeling perplexity and multi-seed variance bands are out of scope.
- **Exactness verified in unit tests:** `tests/test_ssm.py` checks parallel-scan vs. sequential-loop equivalence, autograd gradients, ZOH discretization stability, and HiPPO-LegS accuracy.

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/ruff check src tests
.venv/bin/pytest -v
.venv/bin/ssm-lab benchmark --out-json results/benchmark.json
.venv/bin/ssm-lab plot --report-json results/benchmark.json --assets-dir assets
```

## References

- Gu, A., Dao, T., Ermon, S., Rudra, A., & Ré, C. (2020). *HiPPO: Recurrent Memory with Optimal Polynomial Projections.* NeurIPS.
- Gu, A., Gupta, A., Goel, K., & Ré, C. (2022). *On the Parameterization and Initialization of Diagonal State Space Models (S4D).* NeurIPS.
- Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.*
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.*

## License

[MIT](LICENSE)
