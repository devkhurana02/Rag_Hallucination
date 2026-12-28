"""Plot human verdicts from the aggregate file, with one fixed 19-answer scale."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

BASE = Path("reports/claim_revision/human_final")
if not (BASE / "quality.csv").exists():
    BASE = Path(__file__).parent / "experiments/revision/human_final"


def plot():
    with (BASE / "quality.csv").open() as f:
        data = {
            r["method"]: r
            for r in csv.DictReader(f)
            if (r["rater"], r["group"]) == ("final", "all")
        }
    n = int(data["original"]["n"])
    navy, sub, muted, teal, blue, light = (
        "#112e40",
        "#455c6a",
        "#546775",
        "#006c60",
        "#325497",
        "#e2e9eb",
    )
    fig = plt.figure(figsize=(12, 7.2), facecolor="white")

    def rect(x, y, w, h, c):
        fig.add_artist(
            Rectangle(
                (x, y),
                w,
                h,
                transform=fig.transFigure,
                facecolor=c,
                edgecolor="none",
                zorder=1,
            )
        )

    def label(x, y, text, size=12, c=navy, bold=False, align="left"):
        fig.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            color=c,
            fontsize=size,
            weight="bold" if bold else "normal",
            zorder=3,
        )

    label(
        0.04,
        0.944,
        "HUMAN EVALUATION     /     19 MATCHED ANSWERS     /     18 QUESTIONS",
        10,
        teal,
        True,
    )
    label(
        0.04,
        0.87,
        "Shortening improved grounding but often removed the explanation",
        20,
        navy,
        True,
    )
    label(
        0.04,
        0.804,
        "Each bar counts answers out of 19. The two editing strategies returned identical text in 15 cases.",
        12,
        sub,
    )
    cols = [
        ("original", "Original", muted),
        ("selective", "Selective deletion", teal),
        ("first", "First sentence", blue),
    ]
    fields = [
        ("supported", "Supported by evidence"),
        ("complete", "Complete"),
        ("coherent", "Coherent"),
        ("joint", "Meets all three"),
        ("useful", "Useful explanation"),
    ]
    rect(0.03, 0.291, 0.94, 0.094, "#eef6f4")
    for j, (method, title, c) in enumerate(cols):
        x = 0.291 + j * 0.23
        label(x, 0.713, title, 12, c, True)
        for i, (field, name) in enumerate(fields):
            y = 0.633 - 0.098 * i
            count = int(data[method][field])
            if not j:
                label(0.04, y, name, 12, navy, i == 3)
            rect(x, y - 0.012, 0.154, 0.024, light)
            rect(x, y - 0.012, 0.154 * count / n, 0.024, c)
            label(x + 0.187, y, str(count), 13, c, True, "right")
    rect(0.04, 0.67, 0.92, 0.0015, light)
    rect(0.04, 0.17, 0.92, 0.0015, light)
    label(
        0.04,
        0.118,
        "“Meets all three” requires the same answer to be supported, complete and coherent.",
        11,
        sub,
    )
    label(
        0.04,
        0.071,
        "Detail was scored independently. A useful explanation can still contain unsupported claims.",
        11,
        sub,
    )
    dest = BASE / "comparison.png"
    with dest.open("xb") as stream:
        fig.savefig(stream, dpi=180, format="png")
    plt.close(fig)


if __name__ == "__main__":
    plot()
