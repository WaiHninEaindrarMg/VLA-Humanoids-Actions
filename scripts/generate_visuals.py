"""Lesson 6: Generate publication-style Train/Val Loss & 5-Condition Stress-Test Charts.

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel A: Train Loss vs. Held-Out Validation Loss (Episode-Level 80/20 Split)
    epochs = train_hist["epoch"]
    train_losses = train_hist["loss"]
    val_losses = train_hist.get("val_loss", None)

    ax1.plot(epochs, train_losses, color="#1f6feb", linewidth=2.2, label="Train Loss (64 episodes)")
    if val_losses is not None:
        ax1.plot(epochs, val_losses, color="#d97706", linewidth=2.2, linestyle="--", label="Val Loss (16 unseen episodes)")
        best_val = min(val_losses)
        best_ep = epochs[int(np.argmin(val_losses))]
        ax1.scatter([best_ep], [best_val], color="#d97706", zorder=5, s=36)
        annot_txt = f"Train: {train_losses[-1]:.5f}\nBest Val: {best_val:.5f}"
    else:
        annot_txt = f"Final: {train_losses[-1]:.5f}"

    ax1.set_title("Mini-VLA Train vs. Validation Loss (RTX 5070 Ti)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Smooth L1 Loss", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.annotate(
        annot_txt,
        xy=(epochs[-1], val_losses[-1] if val_losses else train_losses[-1]),
        xytext=(epochs[-1] * 0.52, max(train_losses) * 0.42),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2),
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#1f6feb"),
    )
    ax1.legend(frameon=True, fontsize=9)

    # Panel B: 5-Condition Stress-Test Evaluation (Randomized Scene Positions)
    actions = ["sit", "fight", "fall", "pick_phone"]
    action_labels = ["Sit", "Fight", "Fall", "Pick Phone"]
    cond_keys = ["clean_canonical", "unseen_paraphrase", "low_light", "cam_dropout", "ood_shift"]
    cond_labels = ["Clean (Rand Pos)", "Unseen Prompt", "Low-Light 0.6x", "Front-Cam Off", "OOD 2x Shift"]
    colors = ["#2da44e", "#1f6feb", "#bf8700", "#8250df", "#cf222e"]

    x = np.arange(len(actions))
    width = 0.155

    for idx, (ck, clabel, col) in enumerate(zip(cond_keys, cond_labels, colors)):
        if ck not in eval_res:
            continue
        rates = [eval_res[ck]["per_action"][a]["rate"] for a in actions]
        offset = (idx - (len(cond_keys) - 1) / 2) * width
        bars = ax2.bar(x + offset, rates, width, label=clabel, color=col, edgecolor="white")
        for bar, r in zip(bars, rates):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                r + 1.5,
                f"{r:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )

    ax2.set_title("5-Condition Stress Test (Randomized Positions, Unseen Seeds)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(action_labels, fontsize=10)
    ax2.set_ylabel("Success Rate (%)", fontsize=10)
    ax2.set_ylim(0, 120)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0, ncol=2)

    plt.tight_layout()
    out_path = Path("assets/fig1_vla_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved results figure to: {out_path}")


if __name__ == "__main__":
    main()
