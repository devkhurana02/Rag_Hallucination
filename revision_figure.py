"""Redraw the aggregate comparison without any model, answer text or human reviews."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path("reports/claim_revision")
if not (ROOT / "evaluation" / "overall.csv").exists():
    ROOT = Path(__file__).parent / "experiments/revision"


def read(name):
    file = ROOT / "evaluation" / name
    with (file if file.exists() else ROOT / name).open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["budget"] == "15" and r["cohort"] == "confirm400"
        ]


def render():
    rows = {r["method"]: r for r in read("overall.csv")}
    groups = {
        (r["model"], r["style"]): r
        for r in read("subgroups.csv")
        if r["method"] == "selective"
    }
    navy, sub, teal, rust, gray, paper = (
        "#142e42",
        "#465f70",
        "#067669",
        "#b74726",
        "#ccd7dc",
        "#f7f9f8",
    )
    f = plt.figure(figsize=(12, 7.3), facecolor=paper)

    def t(x, y, s, size=11, color=navy, bold=False, ha="left"):
        f.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
        )

    def rect(x, y, w, h, color):
        f.add_artist(
            Rectangle(
                (x, y), w, h, transform=f.transFigure, facecolor=color, edgecolor="none"
            )
        )

    t(0.045, 0.935, "What happens when withheld answers are shortened?", 21, navy, True)
    t(
        0.045,
        0.874,
        "399 substantive answers  /  Reused confirmation set  /  Frozen 15% policy  /  Original releases stay in place",
        11,
        sub,
    )
    rect(0.045, 0.832, 0.91, 0.002, gray)
    t(0.045, 0.785, "Newly released answers", 14, navy, True)
    for x, col, label in [
        (0.38, teal, "No original mark left"),
        (0.655, rust, "Original mark remains"),
    ]:
        rect(x, 0.775, 0.013, 0.02, col)
        t(x + 0.02, 0.785, label, 10, sub)
    orders = [
        ("selective", "Selective deletion"),
        ("prefix", "Clean prefix"),
        ("clause", "Prefix with clause trim"),
        ("first", "First sentence only"),
        ("fixed_length", "Fixed length feature"),
    ]
    scale = max(int(rows[m]["added"]) for m, _ in orders)
    for i, (m, label) in enumerate(orders):
        r = rows[m]
        y = 0.703 - i * 0.071
        added = int(r["added"])
        bad = int(r["added_bad_known"])
        t(0.045, y, label, 11, navy, i == 0)
        rect(0.267, y - 0.017, 0.36 * (added - bad) / scale, 0.034, teal)
        rect(
            0.267 + 0.36 * (added - bad) / scale,
            y - 0.017,
            0.36 * bad / scale,
            0.034,
            rust,
        )
        t(0.646, y, f"{added} added", 10, navy, True)
        t(0.795, y, f"{bad} with marks", 10, rust)
    rect(0.045, 0.365, 0.91, 0.002, gray)
    t(0.045, 0.316, "Selective deletion by generator and prompt", 14, navy, True)
    for x in [0.045, 0.51]:
        for pos, head in [
            (x, "Prompt"),
            (x + 0.145, "Original"),
            (x + 0.239, "Revised¹"),
            (x + 0.341, "Marks²"),
        ]:
            t(pos, 0.251, head, 10, sub, True)
    for (m, s), r in groups.items():
        x = 0.045 if m == "qwen" else 0.51
        y = 0.199 if s == "short" else 0.149
        old = int(r["released"]) - int(r["added"])
        t(x, y, ("Qwen3" if m == "qwen" else "Mistral") + " " + s, 10)
        t(x + 0.145, y, f'{old}/{r["n"]}', 10)
        t(x + 0.239, y, f'{r["released"]}/{r["n"]}', 10, teal, True)
        t(
            x + 0.341,
            y,
            f'{r["added_bad_known"]}/{r["added"]}' if int(r["added"]) else "—",
            10,
            rust,
        )
    t(
        0.045,
        0.087,
        "¹ All releases after revision.   ² Newly released answers retaining at least one originally marked span, out of all added.",
        9,
        sub,
    )
    t(
        0.045,
        0.048,
        "Absence of a mark measures deletion of flagged wording. Revised grounding, completeness and coherence require fresh review.",
        9,
        sub,
    )
    dest = ROOT / "revision.png"
    if dest.exists():
        raise FileExistsError(dest)
    f.savefig(dest, dpi=180)
    plt.close(f)


if __name__ == "__main__":
    render()
