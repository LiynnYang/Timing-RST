"""Show the first net from each degree-1,000 benchmark on the same scale."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.inference.data import inputs


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.75))
    fig.subplots_adjust(left=.03, right=.97, bottom=.04, top=.87, wspace=.07)
    for ax, kind, title in zip(axes, ("uniform", "cluster"), ("Uniform", "Clustered")):
        points = inputs(1000, 1, 720000, kind)[0]
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
        ax.set_facecolor("#F6F9FC")
        for spine in ax.spines.values():
            spine.set_color("#D9E4EF")
        ax.set_title(title, loc="left", pad=10, weight="bold", color="#172C44", fontsize=14)
        ax.scatter(*points[1:].T, s=7, color="#2463BC", alpha=.78, linewidths=0)
        ax.scatter(*points[0], s=90, color="#D95614", marker="D",
                   edgecolor="white", linewidth=1.5, zorder=3)
    root = Path(__file__).resolve().parents[1]
    fig.savefig(root / "results/degree1000/distributions.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
