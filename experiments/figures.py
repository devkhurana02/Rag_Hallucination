"""Render figures from published aggregate measurements only."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

D = Path("docs/results")
D.mkdir(exist_ok=True)
d = json.loads(Path("experiments/summary.json").read_text())
navy, green, orange, blue, grey = "#122F46", "#007C72", "#BD5428", "#355CAE", "#64788B"
plt.rcParams.update(
    {
        "figure.facecolor": "#F7FAFC",
        "axes.facecolor": "#F7FAFC",
        "text.color": navy,
        "axes.labelcolor": grey,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD9E2",
        "axes.titleweight": "bold",
        "font.size": 11,
        "legend.frameon": False,
        "axes.titlepad": 14,
        "axes.labelpad": 9,
        "axes.axisbelow": True,
    }
)


def page(title, subtitle, n=2):
    f, ax = plt.subplots(1, n, figsize=(14, 5.65))
    f.subplots_adjust(left=0.09, right=0.97, top=0.72, bottom=0.16, wspace=0.34)
    f.text(0.047, 0.895, title, weight="bold", size=21)
    f.text(0.048, 0.82, subtitle, color=grey, size=12)
    for a in ax:
        a.grid(axis="y", color="#DEE7ED")
    return f, ax


def save(name):
    plt.savefig(D / (name + ".png"), dpi=165)
    plt.close()


def ratio(a):
    a.set(xlim=(0, 1), ylim=(0, 1.025))
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_formatter(PercentFormatter(1, 0))


def pair(a, labels, l, r, caption, names):
    x = np.arange(len(l))
    for offset, values, color, name in zip([-0.18, 0.18], [l, r], [blue, green], names):
        bars = a.bar(x + offset, values, width=0.34, color=color, label=name)
        a.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    a.set_xticks(x, labels)
    a.set_ylim(0, max(l + r) * 1.34)
    a.set_title(caption)
    a.legend(ncol=2, loc="upper center", fontsize=9)


b = d["benchmark"]["response"]
f, (a, c, e) = page(
    "How well does the detector rank unsupported answers?",
    "01   /   RAGTruth QA    •    900 test answers    •    160 unsupported    •    LettuceDetect base",
    3,
)
matrix = np.array([[b["tn"], b["fp"]], [b["fn"], b["tp"]]])
a.grid(False)
a.imshow(matrix, cmap="Blues")
for (i, j), v in np.ndenumerate(matrix):
    a.text(
        j,
        i,
        str(v),
        ha="center",
        va="center",
        weight="bold",
        fontsize=20,
        color="white" if v > 400 else navy,
    )
for func in (a.set_xticks, a.set_yticks):
    func([0, 1], ["Supported", "Unsupported"], fontsize=9)
a.set(title="Native decision", xlabel="Predicted", ylabel="Gold")
for ax, key, label, x, y in [
    (
        c,
        "roc",
        f"ROC   /   AUC {b['auroc']:.3f}",
        "False positive rate",
        "True positive rate",
    ),
    (e, "pr", f"Precision–recall   /   AP {d['ap']:.3f}", "Recall", "Precision"),
]:
    ratio(ax)
    ax.plot(*d[key], lw=2.3, color=green)
    ax.set(title=label, xlabel=x, ylabel=y)
c.plot([0, 1], [0, 1], "--", color=grey)
e.axhline(160 / 900, color=grey, ls="--")
save("benchmark")
f, (a, c) = page(
    "Changing the generator changes detection performance",
    "02   /   Matched RAGTruth QA    •    136 questions    •    816 original answers and 136 Qwen3 answers",
)


def shift(g, m, keys):
    return [d["shift"][g][m][k] for k in keys]


pair(
    a,
    ["Recall", "F1", "AUROC"],
    *[shift(g, "raw", ["recall", "f1", "auroc"]) for g in ("original", "qwen")],
    "Native detection",
    ["Original six", "Qwen3"],
)
pair(
    c,
    ["Brier ↓", "ECE ↓", "F1 ↑"],
    *[shift("qwen", m, ["brier", "ece", "f1"]) for m in ("raw", "calibrated")],
    "Qwen3 after logistic calibration",
    ["Raw", "Calibrated"],
)
save("shift")
f, (a, c) = page(
    "Probability quality and the cost of abstaining",
    "03   /   Reliability on 399 confirmatory answers    •    Threshold sweep on 136 shifted Qwen3 answers",
)
ratio(a)
a.plot([0, 1], [0, 1], ls="--", color=grey, label="Perfect alignment")
for k, color in [("score", blue), ("combined", green)]:
    vals = [r for r in d["bins"][k] if r["n"]]
    a.plot(
        [r["total"] / r["n"] for r in vals],
        [r["positive"] / r["n"] for r in vals],
        marker="o",
        color=color,
        label=k.title(),
    )
a.set(
    title="Reliability by probability bin",
    xlabel="Mean predicted probability",
    ylabel="Observed unsupported rate",
)
a.legend(fontsize=9)
for k, color in [("raw", blue), ("calibrated", green)]:
    vals = [r for r in d["risk"][k] if r["risk"] is not None]
    c.plot(
        [r["coverage"] for r in vals],
        [r["risk"] for r in vals],
        marker=".",
        color=color,
        label=k.title(),
        lw=2,
    )
c.set(
    title="Selective risk vs. decision coverage",
    xlabel="Fraction classified",
    ylabel="Error among classifications",
    xlim=(0, 1.03),
    ylim=(0, None),
)
for axis in (c.xaxis, c.yaxis):
    axis.set_major_formatter(PercentFormatter(1, 0))
c.legend(fontsize=9)
save("reliability")
f, (a, c) = page(
    "Lower Brier error does not guarantee more usable answers",
    "04   /   Frozen evaluation    •    100 fresh articles    •    399 substantive answers    •    One refusal excluded",
)
names = ["Score", "Length", "Generator", "Combined"]
v = [d["models"][k.lower()]["brier"] for k in names]
bars = a.bar(names, v, color=[grey, blue, grey, green], width=0.63)
a.bar_label(bars, fmt="%.4f", padding=5)
a.set(title="Brier score   /   lower is better", ylim=(0, 0.15))
groups = ["qwen short", "qwen detailed", "mistral short", "mistral detailed"]
left = np.zeros(4)
for k, color, label in [
    ("released", green, "Released"),
    ("flags", orange, "Flagged"),
    ("abstained", "#DBE4ED", "Abstained"),
]:
    values = np.array([d["groups"][g][k] for g in groups])
    bars = c.barh(range(4), values, left=left, height=0.6, color=color, label=label)
    c.bar_label(
        bars,
        labels=[str(x) if x else "" for x in values],
        label_type="center",
        color=navy if k == "abstained" else "white",
        fontsize=10,
        weight="bold",
    )
    left += values
c.set_yticks(
    range(4), ["Qwen3 short", "Qwen3 detailed", "Mistral short", "Mistral detailed"]
)
c.invert_yaxis()
c.set(title="Combined model   /   15% global policy", xlim=(0, 100))
c.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=10)
save("confirmation")
f, (a, c) = page(
    "Where the model places its probability mass",
    "05   /   Confirmatory study    •    399 answers    •    Ten equal-width bins    •    Counts per bin",
)
for ax, k in zip([a, c], ["score", "combined"]):
    vals = d["bins"][k]
    pos = np.array([r["positive"] for r in vals])
    neg = np.array([r["n"] for r in vals]) - pos
    x = np.arange(10) * 0.1 + 0.05
    ax.bar(x, neg, width=0.084, label="Supported", color=green)
    ax.bar(x, pos, bottom=neg, width=0.084, label="Unsupported", color=orange)
    ax.set(
        title=k.title() + " model",
        xlabel="Estimated probability of unsupported content",
        ylabel="Answers",
        xlim=(0, 1),
        ylim=(0, max(r["n"] for rows in d["bins"].values() for r in rows) * 1.15),
    )
    ax.legend(fontsize=9)
save("distribution")

runs = json.loads(Path("experiments/browser.json").read_text())
f, (a, c) = page(
    "Time to a visible decision in the local application",
    "06   /   17 browser submissions    •    Elapsed seconds, including retrieval, model startup and rendering    •    Two sessions",
)
stages = {"scored": green, "refusal": orange, "retrieval gate": blue}
for stage, color in stages.items():
    points = [(i, row["seconds"]) for i, row in enumerate(runs, 1) if row["stage"] == stage]
    a.bar(*zip(*points), color=color, label=stage.title())
a.axvline(14.5, linestyle="--", color=grey, linewidth=1)
a.set(xticks=range(1, 18, 2), title="Browser elapsed time", xlabel="Submission order", ylabel="Seconds", ylim=(0, 21))
a.legend(ncol=3, fontsize=9, loc="upper center")
scored = [r["seconds"] for r in runs if r["stage"] == "scored"]
c.plot(sorted(scored), np.arange(1, len(scored)+1), "o-", color=green)
c.axvline(np.median(scored), color=orange, linestyle="--", label=f"Median {np.median(scored):.2f} s")
c.set(title="Completed detector runs", xlabel="Seconds", ylabel="Cumulative number of answers", ylim=(0, len(scored)+1))
c.legend(loc="lower right")
save("latency")
