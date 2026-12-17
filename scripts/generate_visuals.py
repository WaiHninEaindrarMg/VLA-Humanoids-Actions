"""Lesson 6: Generate publication-style training & evaluation charts for GitHub README.

Reads results/train_history.json and results/eval_results.json and outputs:
  assets/fig1_vla_results.png
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    train_hist = json.loads(Path("results/train_history.json").read_text())
    eval_res = json.loads(Path("results/eval_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel A: Training Loss Curve
    epochs = train_hist["epoch"]
    losses = train_hist["loss"]
    ax1.plot(epochs, losses, color="#1f6feb", linewidth=2.4, label="Smooth L1 Action Loss")
    ax1.fill_between(epochs, losses, alpha=0.12, color="#1f6feb")
    ax1.set_title("Mini-VLA Training Convergence (RTX 5070 Ti)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Smooth L1 Loss", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.annotate(
        f"Final: {losses[-1]:.5f}",
        xy=(epochs[-1], losses[-1]),
        xytext=(epochs[-1] * 0.58, max(losses) * 0.45),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2),
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0f6fc", ec="#1f6feb"),
    )
    ax1.legend(frameon=True, fontsize=9)

    # Panel B: Live Closed-Loop Evaluation by Action & Condition
    actions = ["sit", "fight", "fall", "pick_phone"]
    action_labels = ["Sit", "Fight", "Fall", "Pick Phone"]
    cond_keys = ["clean_canonical", "unseen_paraphrase", "low_light"]
    cond_labels = ["Clean Prompt", "Unseen Paraphrase", "Low-Light (0.60x)"]
    colors = ["#2da44e", "#1f6feb", "#bf8700"]

    x = np.arange(len(actions))
    width = 0.25

    for idx, (ck, clabel, col) in enumerate(zip(cond_keys, cond_labels, colors)):
        rates = [eval_res[ck]["per_action"][a]["rate"] for a in actions]
        bars = ax2.bar(x + (idx - 1) * width, rates, width, label=clabel, color=col, edgecolor="white")
        for bar, r in zip(bars, rates):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                r + 1.5,
                f"{r:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax2.set_title("Live Closed-Loop Evaluation (10 Unseen Seeds / Action)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(action_labels, fontsize=10)
    ax2.set_ylabel("Success Rate (%)", fontsize=10)
    ax2.set_ylim(0, 118)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    out_path = Path("assets/fig1_vla_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved results figure to: {out_path}")


if __name__ == "__main__":
    main()
