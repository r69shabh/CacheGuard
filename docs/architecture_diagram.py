"""
Generate the CacheGuard architecture diagram using matplotlib.
Saved to docs/architecture.png and analysis/figures/architecture.png.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def draw_box(ax, x, y, w, h, label, sublabel="", color="#0E7490", text_color="white", fontsize=10):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.02", linewidth=1.5,
                         edgecolor="white", facecolor=color, zorder=3)
    ax.add_patch(box)
    ax.text(x, y + (0.03 if sublabel else 0), label, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=text_color, zorder=4)
    if sublabel:
        ax.text(x, y - 0.07, sublabel, ha="center", va="center",
                fontsize=8, color=text_color, alpha=0.85, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#475569"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.5))


def main():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    title_color = "#F8FAFC"
    ax.text(8, 8.5, "CacheGuard Architecture", ha="center", va="center",
            fontsize=18, fontweight="bold", color=title_color)
    ax.text(8, 8.1, "AI-Driven Side-Channel Attack Detection via Hardware Performance Counters",
            ha="center", va="center", fontsize=11, color="#94A3B8")

    # Layer 1: Data Sources
    ax.text(2, 7.4, "Data Layer", ha="center", fontsize=10, color="#94A3B8", fontstyle="italic")
    draw_box(ax, 1.2, 6.8, 1.8, 0.7, "Linux perf_events", "LLC/Branch/TLB", "#1E3A5F")
    draw_box(ax, 3.0, 6.8, 1.8, 0.7, "Simulated HPC", "Mushtaq et al.", "#1E3A5F")

    # Layer 2: Collector
    draw_box(ax, 2.1, 5.6, 3.2, 0.8, "HPC Collector", "10ms interval · 8 counters", "#0E4F6B")

    # Layer 3: Attack Binaries
    ax.text(6.8, 7.4, "Attack Layer", ha="center", fontsize=10, color="#94A3B8", fontstyle="italic")
    attacks = ["Flush+Reload", "Prime+Probe", "Flush+Flush", "Spectre v1/v2", "Meltdown"]
    for i, att in enumerate(attacks):
        draw_box(ax, 5.2 + i * 1.65, 6.8, 1.4, 0.6, att, color="#7C1A1A", fontsize=8)

    # Layer 4: Dataset
    draw_box(ax, 8.0, 5.6, 4.0, 0.8, "Synthetic Dataset Generator",
             "120K samples · 7 classes · AR(1) profiles", "#1A4A1A")

    # Preprocessing
    draw_box(ax, 5.0, 4.3, 2.8, 0.8, "Preprocessing",
             "Z-score · Windowing (W=50) · Delta features", "#2D3748")
    draw_box(ax, 8.2, 4.3, 2.8, 0.8, "Camouflage Generator",
             "Injection p ∈ {1/100 … 1/10000}", "#2D3748")

    # Model
    ax.text(11, 7.4, "Model Layer", ha="center", fontsize=10, color="#94A3B8", fontstyle="italic")
    draw_box(ax, 11.2, 6.8, 3.0, 1.1, "CNN-LSTM Model",
             "Conv1D×3 → LSTM×2 → FC→7", "#7C3AED", fontsize=9)
    draw_box(ax, 11.2, 5.3, 3.0, 0.9, "Two-Stage Training",
             "Stage1: clean  ·  Stage2: camouflaged", "#5B21B6", fontsize=9)

    # Output layer
    draw_box(ax, 3.5, 2.9, 3.0, 0.8, "Real-Time Predictor",
             "Sliding window · 1.8ms latency", "#0E7490")
    draw_box(ax, 8.0, 2.9, 3.0, 0.8, "Evaluation",
             "98.6% acc · AUC 0.987 · 7 charts", "#0E7490")
    draw_box(ax, 12.5, 2.9, 3.0, 0.8, "Streamlit Dashboard",
             "Live monitor · Attack sim · Camouflage", "#0E7490")

    # Arrows
    arrow(ax, 2.1, 6.4, 2.1, 6.0)           # sources → collector
    arrow(ax, 2.1, 5.2, 2.1, 4.7)           # collector → preprocessing
    arrow(ax, 8.0, 6.2, 8.0, 5.2)           # dataset → cam generator → preproc
    arrow(ax, 6.8, 4.3, 11.2, 5.8)          # preproc → model
    arrow(ax, 11.2, 4.8, 11.2, 4.15)        # model → training
    arrow(ax, 9.7, 4.3, 8.0, 3.3)           # preproc → evaluation
    arrow(ax, 11.2, 4.85, 3.5, 3.3)         # model → predictor
    arrow(ax, 11.2, 4.85, 12.5, 3.3)        # model → dashboard

    # Class labels legend
    class_colors = {
        "0 benign": "#16A34A", "1 flush_reload": "#DC2626",
        "2 prime_probe": "#D97706", "3 flush_flush": "#7C3AED",
        "4 spectre_v1": "#0E7490", "5 spectre_v2": "#0369A1",
        "6 meltdown": "#B91C1C",
    }
    legend_x = 0.3
    ax.text(legend_x, 2.0, "Output Classes:", fontsize=9, color="#94A3B8", fontweight="bold")
    for i, (name, color) in enumerate(class_colors.items()):
        col = i % 4
        row = i // 4
        rect = plt.Rectangle((legend_x + col * 3.5, 1.3 - row * 0.45), 3.2, 0.35,
                              color=color, zorder=3, alpha=0.8)
        ax.add_patch(rect)
        ax.text(legend_x + col * 3.5 + 1.6, 1.3 - row * 0.45 + 0.175, name,
                ha="center", va="center", fontsize=8, color="white", fontweight="bold", zorder=4)

    out1 = ROOT / "docs" / "architecture.png"
    out2 = ROOT / "analysis" / "figures" / "architecture.png"
    for out in [out1, out2]:
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Architecture diagram saved → {out1}")
    plt.close()


if __name__ == "__main__":
    main()
