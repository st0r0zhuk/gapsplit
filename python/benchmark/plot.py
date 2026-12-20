"""Plot cumulative sampling time from the published results or a new run."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager, patheffects, rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


def plot_series(ax, draws, minutes, seconds, label, color, position):
    ax.plot(draws, minutes, color=color, lw=2.65, zorder=3)
    end = draws[-1], minutes[-1]
    ax.plot(*end, marker="o", ms=8.5, color=color, mec="white", mew=1.35,
            zorder=5, clip_on=False)

    # Align the label with the slope on the page, accounting for the axis scales.
    center = draws[-1] * position
    span = center + np.array([-1, 1]) * draws[-1] / 16
    segment = ax.transData.transform(np.column_stack((span, np.interp(span, draws, minutes))))
    dx, dy = segment[1] - segment[0]
    angle = np.arctan2(dy, dx)
    offset = (-13 * np.sin(angle), 13 * np.cos(angle))
    style = dict(textcoords="offset points", color=color, zorder=6,
                 path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
    ax.annotate(label, (center, np.interp(center, draws, minutes)), xytext=offset,
                rotation=np.degrees(angle), rotation_mode="anchor", ha="center",
                va="center", fontsize=13.7, fontweight=600, **style)
    m, s = divmod(round(seconds), 60)
    ax.annotate(f"{m} min {s:02d} s", end, xytext=(-9, 2.4), ha="right",
                va="bottom", fontsize=13.5, fontweight=700, **style)


def plot(directory, output):
    summary = json.loads((directory / "comparison.json").read_text())
    rows = np.genfromtxt(directory / "time_by_draw.csv", delimiter=",", names=True)
    draws = np.r_[0, rows["draw"]]
    if not summary["exact"] or draws[-1] != summary["draws"] or not np.all(np.diff(draws) > 0):
        raise ValueError("Expected a complete run with matching samples")

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Avenir Next", "Helvetica Neue", "DejaVu Sans") if f in fonts)
    with rc_context({"font.family": font, "font.weight": 500, "path.simplify": False}):
        fig = Figure(figsize=(11.5, 6.65), dpi=120)
        ax = fig.add_axes([.098, .154, .853, .795])
        peak = max(summary["original_s"], summary["optimized_s"]) / 60
        ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, peak * 1.05)
        ax.set(xlim=(0, draws[-1]), ylim=(0, ticks[-1]), yticks=ticks)
        ax.set_xticks(np.linspace(0, draws[-1], 5))
        ax.set_xticks(np.linspace(0, draws[-1], 9)[1::2], minor=True)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set(color="#91A1AF", linewidth=.85)
        ax.tick_params(length=5, width=1.05, color="#74899A", pad=7,
                       labelcolor="#445D70", labelsize=11.4)
        ax.tick_params(axis="x", which="minor", length=3.1, width=.95, color="#74899A")
        ax.set_axisbelow(True)
        ax.grid(color="#D7E1E9", lw=.8)
        ax.grid(which="minor", axis="x", color="#E8EDF2", lw=.65, linestyle=(0, (3, 3)))
        style = dict(fontsize=12.7, fontweight=600, color="#142B3F")
        ax.set_xlabel("Number of draws", labelpad=10, **style)
        ax.set_ylabel("Elapsed time (min)", labelpad=12, **style)

        for key, label, color, position in [
            ("original", "Original GapSplit", "#21589D", .6425),
            ("optimized", "Indexed GapSplit", "#C74E17", .67),
        ]:
            minutes = np.r_[0, rows[f"{key}_elapsed_s"]] / 60
            if not np.all(np.diff(minutes) > 0) or minutes[-1] * 60 > summary[f"{key}_s"] + 1e-6:
                raise ValueError(f"Inconsistent timings for {label}")
            plot_series(ax, draws, minutes, summary[f"{key}_s"], label, color, position)
        fig.savefig(output, dpi=120, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).with_name("data"),
                        help="Directory containing time_by_draw.csv and comparison.json")
    parser.add_argument("--output", type=Path, default="cumulative.png")
    args = parser.parse_args()
    plot(args.directory, args.output)
