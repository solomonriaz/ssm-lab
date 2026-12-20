"""Dark-slate publication figures for ssm-lab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#0d1117"
PANEL = "#161b22"
GRID_C = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
TEAL = "#3fb950"
AMBER = "#f0883e"
CORAL = "#f778ba"
PURPLE = "#bc8cff"

M_STYLE = {
    "s4d_lti": ("S4D (LTI FFT)", AMBER, "s", "--"),
    "selective_ssm": ("Selective SSM (Mamba)", TEAL, "D", "-"),
    "rope_transformer": ("RoPE Transformer", CYAN, "o", "-"),
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID_C,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID_C,
            "grid.alpha": 0.45,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID_C,
            "font.size": 10,
            "savefig.facecolor": BG,
            "savefig.dpi": 160,
        }
    )


def plot_diagnostics(report: dict[str, Any], out_path: str | Path) -> None:
    """2-panel: Selective Copying & Induction Heads across ID + OOD sequence lengths."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))

    copy_lens = sorted(int(k) for k in report["selective_copying"]["s4d_lti"])
    for m, (lbl, col, mk, ls) in M_STYLE.items():
        ys = [report["selective_copying"][m][str(L)]["tok_acc"] * 100.0 for L in copy_lens]
        axes[0].plot(copy_lens, ys, label=f"{lbl} ({report['meta']['params'][m]/1e3:.0f}k)", color=col, marker=mk, ls=ls, lw=2.3, markersize=6)
    axes[0].axvline(32, color=MUTED, ls=":", lw=1.3, label="Train length L=32")
    axes[0].set_title("Selective Copying (Token Accuracy vs. OOD Length)", fontweight="bold")
    axes[0].set_xlabel("Sequence Length L (random blank gaps)")
    axes[0].set_ylabel("Token Accuracy (%)")
    axes[0].set_xticks(copy_lens)
    axes[0].set_ylim(0, 106)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=8.0, loc="upper right")

    ind_lens = sorted(int(k) for k in report["induction_heads"]["s4d_lti"])
    for m, (lbl, col, mk, ls) in M_STYLE.items():
        ys = [report["induction_heads"][m][str(L)] * 100.0 for L in ind_lens]
        axes[1].plot(ind_lens, ys, label=lbl, color=col, marker=mk, ls=ls, lw=2.3, markersize=6)
    axes[1].axvline(32, color=MUTED, ls=":", lw=1.3, label="Train length L=32")
    axes[1].axhline(12.5, color=CORAL, ls=":", lw=1.2, alpha=0.7, label="Chance (12.5%)")
    axes[1].set_title("Induction Heads / Associative Recall (OOD Length)", fontweight="bold")
    axes[1].set_xlabel("Sequence Length L")
    axes[1].set_ylabel("Exact Recall Accuracy (%)")
    axes[1].set_xticks(ind_lens)
    axes[1].set_ylim(0, 108)
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(fontsize=8.0, loc="center right")

    fig.suptitle("ssm-lab: Why Input-Dependent Selectivity Matters (LTI vs. Selective SSM vs. RoPE Attention)", fontsize=12.6, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hippo_and_scaling(report: dict[str, Any], out_path: str | Path) -> None:
    """2-panel: Exact HiPPO-LegS online Legendre reconstruction + O(L) vs O(L^2) latency scaling."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))

    hd = report["hippo"]
    t = np.array(hd["t"])
    axes[0].plot(t, hd["true"], color=TEXT, lw=2.3, label="True signal u(t)")
    for ns, col, ls in [("8", AMBER, ":"), ("16", CYAN, "--"), ("32", TEAL, "-")]:
        d = hd["recons"][ns]
        axes[0].plot(t, d["u"], color=col, ls=ls, lw=1.9, label=f"HiPPO N={ns} (err {d['rel_err']*100:.1f}%)")
    axes[0].set_title("Exact HiPPO-LegS Online Memory Reconstruction", fontweight="bold")
    axes[0].set_xlabel("Normalized Time t / T")
    axes[0].set_ylabel("Signal u(t)")
    axes[0].set_ylim(-1.85, 2.55)
    axes[0].legend(fontsize=8.0, loc="upper left", ncol=2)
    axes[0].grid(True, alpha=0.35)

    sc = report["latency_scaling"]
    for m, (lbl, col, mk, ls) in M_STYLE.items():
        xs = [r["seq_len"] for r in sc[m]]
        ys = [r["latency_ms"] for r in sc[m]]
        axes[1].loglog(xs, ys, label=lbl, color=col, marker=mk, ls=ls, lw=2.3, markersize=6)
    axes[1].set_title("Forward Latency Scaling: O(L) vs. O(L^2)", fontweight="bold")
    axes[1].set_xlabel("Sequence Length L (log)")
    axes[1].set_ylabel("CPU Forward Latency ms (log)")
    axes[1].set_xticks([64, 128, 256, 512, 1024, 2048])
    axes[1].set_xticklabels(["64", "128", "256", "512", "1024", "2048"])
    axes[1].minorticks_off()
    axes[1].legend(fontsize=8.2, loc="upper left")
    axes[1].grid(True, alpha=0.35)

    fig.suptitle("Mathematical Foundations & Computational Scaling of State-Space Models", fontsize=12.6, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_selectivity_gate(report: dict[str, Any], out_path: str | Path) -> None:
    """Visualize the learned Mamba Delta_t selectivity gate snapping open on signal tokens only!"""
    _apply_style()
    ge = report["selectivity_gate"]
    hm = np.array(ge["gate_heatmap_l1"])  # (24, total_len)
    g1 = np.array(ge["gate_layer1"])
    sig_pos = ge["signal_positions"]
    cue_pos = ge["cue_position"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.6, 5.4), gridspec_kw={"height_ratios": [1.8, 1.0]}, sharex=True)
    im = ax1.imshow(hm, aspect="auto", cmap="magma", origin="lower", extent=[-0.5, hm.shape[1] - 0.5, -0.5, hm.shape[0] - 0.5])
    for p in sig_pos:
        ax1.axvline(p, color=TEAL, ls="--", lw=1.2, alpha=0.8)
    ax1.axvline(cue_pos, color=CYAN, ls="-", lw=1.6, alpha=0.9)
    ax1.set_ylabel("Inner Channel (Layer 2)")
    ax1.set_title("Learned Selective SSM Write-Gate Delta_t (Green = Signal, Blue = Cue; +3-step Conv1d k=4 lag)", fontweight="bold", fontsize=11.0)
    cbar = fig.colorbar(im, ax=[ax1, ax2], pad=0.015, aspect=26)
    cbar.set_label("Delta_t")

    xs = np.arange(len(g1))
    ax2.plot(xs, g1, color=TEAL, lw=2.2, label="Mean Delta_t across channels")
    ax2.fill_between(xs, g1, color=TEAL, alpha=0.18)
    for idx, p in enumerate(sig_pos):
        ax2.axvline(p, color=TEAL, ls="--", lw=1.2, alpha=0.75, label="Signal token" if idx == 0 else None)
    ax2.axvline(cue_pos, color=CYAN, ls="-", lw=1.6, alpha=0.9, label="COPY cue")
    ax2.set_xlim(-0.5, hm.shape[1] - 0.5)
    ax2.set_xlabel("Sequence Position t")
    ax2.set_ylabel("Mean Gate Delta_t")
    ax2.legend(fontsize=8.2, loc="upper center", ncol=3)
    ax2.grid(True, alpha=0.35)

    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_assets(report_json: str | Path = "results/benchmark.json", assets_dir: str | Path = "assets") -> None:
    out = Path(assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(report_json).read_text())
    plot_diagnostics(report, out / "diagnostics.png")
    plot_hippo_and_scaling(report, out / "hippo_and_scaling.png")
    if report.get("selectivity_gate"):
        plot_selectivity_gate(report, out / "selectivity_gate.png")
    print(f"[viz] saved all ssm-lab assets -> {out}")
