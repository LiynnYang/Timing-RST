"""Render the two degree-1000 sweeps from the published means."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "degree1000"
STYLE = {
    "basement": ("#1f77b4", "o"),
    "enhancement": ("#ff7f0e", "^"),
    "SALT": ("#d62728", "s"),
}
EPS = [0, .01, .02, .03, .04, .05, .075, .1, .125, .15, .175, .2, .25,
       .3, .4, .5, .75, 1, 1.5, 2]
INK = "#172C44"


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def means(rows):
    a = np.array([[float(z["L"]), float(z["R"])] for z in rows])
    if not np.isfinite(a).all() or (a <= 0).any() or any(int(z["n"]) != 1000 for z in rows):
        raise ValueError("Each point requires positive, finite means over 1,000 nets")
    return a


def frontier(points):
    best = np.inf
    for x, y in sorted(map(tuple, points)):
        if y < best:
            yield x, y
            best = y


def panel(ax, groups, anchors, detail):
    ax.set_axisbelow(True)
    ax.grid(color="#DFE7EF", lw=.8)
    ax.tick_params(length=0, pad=7, labelsize=10, colors="#415570")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.xaxis.set_major_locator(MultipleLocator(.02 if detail else .05))
    ax.yaxis.set_major_locator(MultipleLocator(.04 if detail else .25))
    for name, xy in groups.items():
        color, symbol = STYLE[name]
        line = np.array(list(frontier(xy)))
        ax.plot(*line.T, lw=2, color=color, ls="--" if name == "SALT" else "-")
        ax.scatter(*xy.T, s=47 if detail else 33, marker=symbol,
                   facecolor=color, edgecolor="white", lw=.8, zorder=3)
    if detail:
        ax.set(xlim=(1.015, 1.105), ylim=(.992, 1.165))
        ax.set_xlabel("Normalized wirelength   L / L(FLUTE)", labelpad=10)
    else:
        for name, (x, y) in anchors.items():
            ax.scatter(x, y, s=70, marker="*" if name == "FLUTE" else "D",
                       facecolor="#2ca02c" if name == "FLUTE" else "#9467bd", edgecolor=INK, lw=1.5, zorder=4)
            ax.annotate(name, (x, y), xytext=(10, -3) if name == "FLUTE" else (-4, 18),
                        textcoords="offset points", color=INK, weight="bold", ha="left" if name == "FLUTE" else "right")
        ax.add_patch(Rectangle((1.015, .992), .09, .173, facecolor="#EDF4FB",
                               edgecolor="#7595B2", ls="--", lw=1, zorder=0))
        ax.margins(x=.065, y=.08)


def paper_figure(kind, title, groups, anchors):
    """Use the degree-30 figure's aspect ratio, labels and reference markers."""
    with mpl.rc_context({"text.color": "black", "axes.labelcolor": "black", "font.size": 10}):
        fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
        ax.set_axisbelow(True)
        ax.grid(alpha=.35)
        for name, (color, marker) in STYLE.items():
            xy = groups[name]
            line = np.array(list(frontier(xy)))
            salt = name == "SALT"
            label = "SALT_R3 (ε sweep)" if salt else f"{name} (λ=0…0.9)"
            ax.plot(*line.T, color=color, lw=2, ls="--" if salt else "-",
                    marker=marker, ms=5, label=label)
            ax.scatter(*xy.T, color=color, marker=marker, s=25, lw=0)
        for name, color, marker, size in [
            ("FLUTE", "#2ca02c", "*", 230), ("CL", "#9467bd", "D", 90)
        ]:
            x, y = anchors[name]
            ax.scatter(x, y, color=color, marker=marker, s=size,
                       edgecolors="black", lw=.6, zorder=5, label=name)
            ax.annotate(name, (x, y), xytext=(13, 5) if name == "FLUTE" else (5, 16),
                        textcoords="offset points", color=color, weight="bold")
        ax.set_xlabel(r"wirelength ratio $L/L_{\mathrm{FLUTE}}$")
        ax.set_ylabel(r"max path length ratio $R/R_{\mathrm{CL}}$")
        ax.set_title(f"Degree-1000 trade-off ({title}): OURS vs SALT")
        ax.margins(x=.075, y=.07)
        ax.legend(loc="upper right", framealpha=.95)
        fig.tight_layout()
        fig.savefig(ROOT / f"pareto_{kind}.png", dpi=150)
        plt.close(fig)


def main():
    curves = read("comparison.csv")
    refs = read("baselines.csv")
    if len(curves) != 80 or len(refs) != 4:
        raise ValueError("Expected two complete distributions")
    mpl.rcParams.update({"svg.hashsalt": "Timing-RST", "text.color": INK,
                         "axes.labelcolor": INK, "font.size": 11})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3), sharey="row",
                             gridspec_kw={"height_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.09, right=.975, top=.82, bottom=.125, hspace=.34, wspace=.12)
    for col, (kind, title) in enumerate([("uniform", "Uniform"), ("cluster", "Clustered")]):
        anchors = {}
        for name in ("FLUTE", "CL"):
            row, = [z for z in refs if z["distribution"] == kind and z["method"] == name]
            anchors[name] = means([row])[0]
        scale = [anchors["FLUTE"][0], anchors["CL"][1]]
        groups = {}
        for name in STYLE:
            rows = [z for z in curves if z["distribution"] == kind and z["method"] == name]
            expected = EPS if name == "SALT" else [j / 10 for j in range(10)]
            if sorted(float(z["parameter"]) for z in rows) != expected:
                raise ValueError(f"Incomplete sweep for {kind} / {name}")
            groups[name] = means(rows) / scale
        normalized = {k: v / scale for k, v in anchors.items()}
        paper_figure(kind, title, groups, normalized)
        for i in range(2):
            panel(axes[i, col], groups, normalized, i == 1)
        axes[0, col].set_title(title, loc="left", fontsize=14, weight="bold", pad=12)
        axes[1, col].set_title("Low-radius detail", loc="left", fontsize=11, pad=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalized radius   R / R(CL)", labelpad=10)
    fig.text(.053, .94, "Wirelength vs. radius", weight="bold", size=20)
    fig.text(.055, .9, "Degree 1,000   /   1,000 nets per distribution   /   Lower left is better", color="#435E77")
    handles = [Line2D([], [], marker=m, color=c, ls="--" if n == "SALT" else "-", lw=2, markersize=7, label=n)
               for n, (c, m) in STYLE.items()]
    fig.legend(handles=handles, ncol=3, loc="upper right", bbox_to_anchor=(.985, .98),
               frameon=False, columnspacing=1.3)
    fig.text(.055, .024, "Markers show all settings. Lines connect each method’s non-dominated points. Shaded regions are enlarged below.",
             color="#435E77", size=10)
    svg = ROOT / "pareto.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf8")
    fig.savefig(ROOT / "pareto.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
