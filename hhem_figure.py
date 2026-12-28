"""Regenerate the comparison chart from aggregate results alone."""

from pathlib import Path
import json
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path("reports/detector_comparison")
if not (ROOT / "policies.csv").exists():
    ROOT = Path(__file__).parent / "experiments/hhem"


def read(path):
    src = ROOT / path
    return json.loads((src if src.exists() else ROOT / src.name).read_text())


def main():
    raw = read("evaluation/raw_metrics.json")
    fit = read("evaluation/calibrated.json")
    arms = read("exploratory.json")
    with (ROOT / "policies.csv").open() as f:
        releases = {
            (r["detector"], r["group"]): int(r["released"])
            for r in csv.DictReader(f)
            if (r["stage"], r["model"], r["rule"], r["budget"])
            == ("confirmation", "combined", "global", "15")
        }
    paired = read("evaluation/paired.json")
    navy, teal, orange, gray, paper = (
        "#17374A",
        "#00766C",
        "#B85025",
        "#50697C",
        "#F6F9FB",
    )
    colors = {"lettuce": teal, "hhem": orange}
    plt.rcParams.update(
        {
            "figure.facecolor": paper,
            "axes.facecolor": paper,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#C9D8DE",
            "text.color": navy,
            "xtick.color": gray,
            "ytick.color": navy,
            "axes.labelcolor": gray,
            "font.size": 11,
            "axes.titleweight": "bold",
        }
    )
    f, axs = plt.subplots(2, 2, figsize=(15.3, 10.2))
    f.subplots_adjust(
        left=0.137, right=0.96, top=0.812, bottom=0.145, wspace=0.43, hspace=0.55
    )
    f.text(
        0.048,
        0.935,
        "Does the reliability problem persist with another detector?",
        fontsize=22,
        weight="bold",
    )
    f.text(
        0.049,
        0.891,
        "RAG_HALL    /    Paired comparison on archived answers    •    100 confirmation articles    •    399 substantive responses",
        color=gray,
        fontsize=12,
    )
    f.legend(
        handles=[
            Line2D(
                [], [], color=c, marker="o", linestyle="none", label=label, markersize=9
            )
            for c, label in zip(colors.values(), ["LettuceDetect", "HHEM 2.1"])
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.958),
        ncol=2,
        frameon=False,
    )

    def panel(ax, title, labels, points, limits, fmt=".3f"):
        ax.set_title(title, loc="left", pad=16, fontsize=14)
        y = np.arange(len(labels))
        ax.set_yticks(y, labels)
        ax.set_xlim(*limits)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0, pad=12)
        ax.grid(axis="x", color="#E1E9ED", lw=1)
        ax.set_axisbelow(True)
        for j, det in enumerate(colors):
            values = points[det]
            yp = y + (j - 0.5) * 0.34
            ax.hlines(yp, limits[0], values, color=colors[det], lw=2, alpha=0.45)
            ax.scatter(values, yp, color=colors[det], s=56, clip_on=False)
            for row, value in zip(yp, values):
                ax.annotate(
                    format(value, fmt),
                    (value, row),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    size=10,
                    weight="bold",
                    color=colors[det],
                )

    panel(
        axs[0, 0],
        "A    Raw AUROC by population",
        ["Matched six", "Shifted Qwen3", "Confirmation", "Within groups¹"],
        {
            d: [raw[k][d]["auroc"] for k in ["matched", "shift", "confirm400"]]
            + [arms["raw"]["within"][d]]
            for d in colors
        },
        (0.5, 1.0),
    )
    panel(
        axs[0, 1],
        "B    Brier score after calibration   ↓",
        ["Score", "+ Length", "+ Generator", "Combined"],
        {
            d: [
                fit["summary"][d][k]["brier"]
                for k in ["score", "length", "generator", "combined"]
            ]
            for d in colors
        },
        (0, 0.21),
    )
    a = axs[1, 0]
    a.set_title(
        "C    Raw AUROC difference and 95% intervals", loc="left", pad=16, fontsize=14
    )
    vals = [paired["confirm400"]["auroc"]] + [
        arms["raw"][k]["hhem_minus_lettuce"]
        for k in [
            "within",
            "qwen short",
            "qwen detailed",
            "mistral short",
            "mistral detailed",
        ]
    ]
    a.axvline(0, ls="--", lw=1.3, color=gray)
    a.set_yticks(
        range(6),
        [
            "Confirmation",
            "Within groups¹",
            "Qwen3 short",
            "Qwen3 detailed",
            "Mistral short",
            "Mistral detailed",
        ],
    )
    a.tick_params(axis="y", length=0, pad=12)
    for i, r in enumerate(vals):
        v = r["delta"]
        lo, hi = r["ci95"]
        a.errorbar(
            v, i, xerr=[[v - lo], [hi - v]], color=navy, fmt="o", lw=2, capsize=4
        )
    a.set(xlim=(-0.24, 0.21), ylim=(5.6, -0.65), xlabel="HHEM minus LettuceDetect")
    a.grid(axis="x", color="#E1E9ED")
    panel(
        axs[1, 1],
        "D    Answers released at the 15% target",
        ["Qwen3 short", "Qwen3 detailed", "Mistral short", "Mistral detailed"],
        {
            d: [
                releases[d, k]
                for k in [
                    "qwen short",
                    "qwen detailed",
                    "mistral short",
                    "mistral detailed",
                ]
            ]
            for d in colors
        },
        (0, 100),
        "d",
    )
    f.text(
        0.048,
        0.05,
        "¹ Positive–negative pairs restricted to the same generator and assigned style. Intervals use 5,000 paired article resamples.",
        color=gray,
        fontsize=10.5,
    )
    f.text(
        0.048,
        0.028,
        "A uses 816 original and 136 matched Qwen3 answers before confirmation. D uses each detector’s frozen combined global policy. A release is a support decision.",
        color=gray,
        fontsize=10.5,
    )
    f.savefig(ROOT / "comparison.png", dpi=165)
    plt.close(f)


if __name__ == "__main__":
    main()
