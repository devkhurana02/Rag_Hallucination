"""Audit individual decisions and compare untouched development and confirmation files."""

import csv
import numpy as np
from sklearn.metrics import f1_score
from confirm400 import OUT, DEV, LOCK, load, verify, check, write
from calibration400 import BANDS

check()
d = OUT / "evaluation"
for folder in (d, DEV):
    verify(load(folder / "provenance.json"))
result = load(d / "results.json")
dev = load(DEV / "metrics.json")
test = result["metrics"]
data = load(d / "responses.json")
frozen = load(LOCK / "models.json")
articles, idx = np.unique([r["article"] for r in data], return_inverse=True)
assert len(articles) == 100 and len(data) + len(load(d / "refusals.json")) == 400
y = np.array([r["label"] == "Unsupported" for r in data])
weights = np.random.default_rng(42).multinomial(100, [0.01] * 100, size=5000)


def boot(a, b):
    v = (weights @ np.bincount(idx, weights=a)) / (
        weights @ np.bincount(idx, weights=b)
    )
    return np.quantile(v, [0.025, 0.975]).tolist()


loss = {}
audit = {}
for name, t in test.items():
    p = np.array([r["predictions"][name]["probability"] for r in data])
    loss[name] = (p - y) ** 2
    assert np.isclose(loss[name].mean(), t["all"]["brier"])
    assert np.isclose(f1_score(y, p >= 0.5), t["all"]["f1"])
    for kind, table in t["all"]["policies"].items():
        for budget, m in table.items():
            z = []
            for r, prob in zip(data, p):
                band = (
                    "all"
                    if kind == "global"
                    else r["model"] + (" <=25" if r["words"] <= 25 else " >25")
                )
                rule = frozen[name]["rules"][kind][band][budget]
                action = (
                    -1
                    if rule is None or max(prob, 1 - prob) < rule["cut"]
                    else int(prob >= 0.5)
                )
                assert r["predictions"][name]["decisions"][kind][budget] == action
                z.append(action)
            z = np.array(z)
            keep = z != -1
            sent = z == 0
            assert (
                keep.sum(),
                (keep & (z != y)).sum(),
                sent.sum(),
                (sent & y).sum(),
            ) == tuple(
                m[k] for k in ("decided", "errors", "released", "unsupported_releases")
            )
            if (name, kind, budget) == ("combined", "global", "15"):
                audit["decision_error_15"] = boot(keep & (z != y), keep)
                audit["release_error_15"] = boot(sent & y, sent)
for ref in ("score", "length", "generator"):
    delta = loss["combined"] - loss[ref]
    audit[ref] = [float(delta.mean()), *boot(delta, np.ones(len(data)))]
assert np.allclose(audit["score"][1:], result["primary"]["ci95"])
print(audit)
lines = [
    "# Confirmatory evaluation",
    "",
    "The combined model improved Brier score relative to the score-only baseline on fresh questions. No policy satisfied every subgroup requirement. At the 15% global threshold the combined model flagged 94 detailed Qwen3 answers and abstained on six, leaving none available for release.",
    "",
    "## Design and denominators",
    "",
    "Development used 400 answers to 100 questions from 35 articles with nested article-grouped cross-validation. Confirmation used frozen full-development models on 100 new articles with one question each and identical evidence across four generation conditions. The SQuAD source split also changed. Absolute performance differences can reflect case mix. Compare models within each cohort.",
    "",
    "All 144 disagreements were resolved. One pure Mistral short refusal was excluded from binary metrics, leaving 186 unsupported and 213 supported answers. Pre-adjudication agreement was 92%, with κ of 0.8396. Detector inference occurred after receipt and agreement analysis of the exports, independently of the labels. Calibration parameters and policies were frozen before generation.",
    "",
    "## Development → confirmation",
    "",
    "Lower Brier score and ten-bin expected calibration error (ECE) are better. F1 uses the 0.5 threshold before abstention.",
    "",
    "| Model | Brier | ECE | F1 |",
    "|---|---:|---:|---:|",
]
for name in test:
    lines.append(
        "| "
        + name
        + " | "
        + " | ".join(
            f"{dev[name]['all'][k]:.4f} → {test[name]['all'][k]:.4f}"
            for k in ("brier", "ece", "f1")
        )
        + " |"
    )
lines += [
    "",
    "## Paired inference",
    "",
    "The prespecified comparison is combined minus score-only Brier. Other comparisons are exploratory. Percentile intervals use 5,000 paired bootstrap draws of 100 articles with replacement, seed 42. Each article retains all eligible answers. Negative values favor combined.",
    "",
]
for name in ("score", "length", "generator"):
    v, lo, hi = audit[name]
    lines.append(
        f"- Combined minus {name} {v:+.5f} (95% interval {lo:+.5f} to {hi:+.5f})"
    )
lines += [
    "",
    "Most of the gain was already present with length alone. Its F1 was highest. The score-only model had the lowest confirmation ECE, so the primary Brier finding does not imply better calibration on every measure.",
    "",
    "## Unsupported answers by assigned prompt",
    "",
    "| Condition | Development | Confirmation | Score Brier | Combined Brier |",
    "|---|---:|---:|---:|---:|",
]
for g in [
    "qwen short",
    "qwen detailed",
    "mistral short",
    "mistral detailed",
    "short",
    "detailed",
    "all",
]:
    a, b = dev["combined"][g], test["combined"][g]
    lines.append(
        f"| {g} | {a['positives']}/{a['n']} | {b['positives']}/{b['n']} | {test['score'][g]['brier']:.4f} | {b['brier']:.4f} |"
    )
lines += [
    "",
    "An answer counts as unsupported if any claim lacks support. Detailed prompts can change claim count and content as well as length. These rates do not isolate a per-word effect.",
    "",
    "## All frozen policies",
    "",
    "Each decision is a release or a flag. A pass requires both decision error and unsupported fraction of releases at or below budget, at least ten decisions, at least five releases and at least 10% release coverage. The last column counts passing groups by generator and actual length (up to 25 words or longer). A missing threshold forces abstention. No releases means undefined release error.",
    "",
]
records = []
for kind in ["global", "subgroup"]:
    lines += [
        f"### {kind.title()} thresholds",
        "",
        "| Budget | Model | Coverage, dev → confirm | Decision error, dev → confirm | Release error, dev → confirm | Overall pass, dev → confirm | Groups passing, confirm |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for b in ["10", "15", "20", "25"]:
        for name in test:

            def pair(k):
                return " → ".join(
                    f"{t[name]['all']['policies'][kind][b][k]:.2%}" for t in [dev, test]
                )

            passed = " → ".join(
                (
                    "yes"
                    if t[name]["all"]["policies"][kind][b][
                        "meets_empirical_constraints"
                    ]
                    else "no"
                )
                for t in [dev, test]
            )
            n = sum(
                test[name][g]["policies"][kind][b]["meets_empirical_constraints"]
                for g in BANDS
            )
            lines.append(
                f"| {b}% | {name} | {pair('coverage')} | {pair('risk')} | {pair('release_error')} | {passed} | {n}/4 |"
            )
            for stage, t in [("development", dev), ("confirmation", test)]:
                for g, v in t[name].items():
                    records.append(
                        dict(
                            stage=stage,
                            model=name,
                            policy=kind,
                            budget_percent=b,
                            group=g,
                            **{k: x for k, x in v.items() if k != "policies"},
                            **v["policies"][kind][b],
                        )
                    )
    lines.append("")
lines += [
    "## What the 15% policy delivers",
    "",
    "The global combined rule made 298 decisions, including 136 flags and 162 releases. Of those releases 15 were unsupported. The 101 abstentions are separate from the one generator refusal. Of the 200 detailed prompts, only ten answers were released, all from Mistral. The subgroup-specific rule released just two detailed answers.",
    "",
]
for k, title in [
    ("decision_error_15", "Decision error"),
    ("release_error_15", "Release error"),
]:
    lo, hi = audit[k]
    lines.append(f"- {title} 95% article bootstrap interval from {lo:.2%} to {hi:.2%}")
lines += [
    "",
    "The global rule released only 2/107 Qwen3 answers longer than 25 words. This fails the release floor despite no observed unsupported releases there. Treat budget passes as sample results. Any redesigned release policy needs a new held-out evaluation.",
    "",
    "[All subgroup counts and metrics](comparison.csv) · [Locked analysis plan](../../../data/confirm400/frozen/protocol.json)",
]
with (d / "comparison.csv").open("x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
with (d / "report.md").open("x") as f:
    f.write("\n".join(lines) + "\n")
write(d / "intervals.json", audit)
