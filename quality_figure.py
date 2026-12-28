"""Visualize available answers only. No detector score is shown as truth."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE = Path("reports/quality/comparison")
if not (BASE / "coverage.csv").exists():
    BASE = Path(__file__).parent / "experiments/quality"


def draw():
    with (BASE / "coverage.csv").open() as f:
        counts = {(r["group"], r["policy"]): r for r in csv.DictReader(f)}
    fig = plt.figure(figsize=(12, 7.4), facecolor="white")
    navy, grey, teal, blue, light, accent = (
        "#122b3e",
        "#506473",
        "#016b5f",
        "#305393",
        "#e7ecf0",
        "#a44220",
    )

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
        0.045,
        0.942,
        "FRESH REVISION STUDY     /     100 QUESTIONS     /     200 DRAFTS",
        10,
        teal,
        True,
    )
    label(0.045, 0.88, "How many answers would each strategy release?", 22, navy, True)
    label(
        0.045,
        0.814,
        "Counts before human review. Bars show releases per 100 drafts for each generator.",
        12,
        grey,
    )
    for j, (model, name) in enumerate([("qwen", "Qwen3"), ("mistral", "Mistral")]):
        x = 0.30 + 0.345 * j
        label(x, 0.734, name, 13, navy, True)
        for i, (key, text, c) in enumerate(
            [
                ("frozen", "Original gate", grey),
                ("quality_natural", "Quality-aware revision", teal),
                ("first_natural", "First sentence", blue),
            ]
        ):
            y = 0.665 - 0.071 * i
            r = int(counts[model, key]["released"])
            if not j:
                label(0.045, y, text, 12, navy, True)
            rect(x, y - 0.013, 0.245, 0.026, light)
            rect(x, y - 0.013, 0.245 * r / 100, 0.026, c)
            label(x + 0.289, y, str(r), 13, c, True, "right")
    rect(0.045, 0.453, 0.91, 0.002, light)
    n = int(counts["all", "quality"]["released"])
    label(
        0.045,
        0.399,
        f"At equal coverage, each strategy releases {n} of 200 answers",
        15,
        navy,
        True,
    )
    for x, col in [
        (0.045, "Strategy"),
        (0.39, "Originals"),
        (0.55, "Edits"),
        (0.69, "Median words"),
        (0.85, "70–100 words"),
    ]:
        label(x, 0.328, col, 10, grey, True)
    for j, (m, title) in enumerate(
        [
            ("quality", "Quality-aware revision"),
            ("first", "First sentence"),
            ("ranked", "Confidence ranking"),
        ]
    ):
        r = counts["all", m]
        y = 0.27 - 0.061 * j
        label(0.045, y, title, 12, navy, True)
        for x, val in [
            (0.39, int(r["released"]) - int(r["edits"])),
            (0.55, r["edits"]),
            (0.69, r["median_words"]),
            (0.85, r["in_requested_length"]),
        ]:
            label(x, y, str(val), 12)
    label(
        0.045,
        0.062,
        "Length describes the output. Reviewers will judge support, completeness, coherence and useful detail.",
        10,
        grey,
    )
    with (BASE / "availability.png").open("xb") as f:
        fig.savefig(f, dpi=190, format="png")
    plt.close(fig)


if __name__ == "__main__":
    draw()
