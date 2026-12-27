"""Verify saved outer-fold decisions and summarize the development experiment."""

import csv
from calibration400 import REPORT, BANDS, load, digest, Path, np
from sklearn.metrics import brier_score_loss, f1_score

d = REPORT / "development"
for path, checksum in load(d / "provenance.json").items():
    assert digest(Path(path)) == checksum
rows = load(d / "held_out.json")
metrics = load(d / "metrics.json")
folds = load(d / "folds.json")
assert len(rows) == len(set((r["id"], r["model"], r["style"]) for r in rows)) == 400
articles, index = np.unique([r["article"] for r in rows], return_inverse=True)
assert len(articles) == 35
y = np.array([r["target"] for r in rows])
loss = {}
lines = [
    "# Calibration and selective abstention on 400 answers",
    "",
    "All 124 disputes were resolved. The 100 questions come from 35 articles. The 400 answers include 203 with unsupported content, 197 supported and no pure refusals. Every prediction below comes from an outer fold that excluded the entire article. Four inner folds chose confidence thresholds within each of five outer training partitions. These are development estimates.",
    "",
    "## Probability and classification metrics",
    "",
    "All models use the maximum LettuceDetect score. Length adds log word count, generator adds a Mistral indicator, and combined adds both with generator interactions. Lower Brier and ten-bin expected calibration error (ECE) are better. F1 uses a 0.5 cutoff before abstention.",
    "",
    "| Model | Brier | ECE | F1 |",
    "|---|---:|---:|---:|",
]
result = []
for name, groups in metrics.items():
    assert sorted(a for f in folds[name] for a in f["held_articles"]) == list(articles)
    p = np.array([r["held_out"][name]["probability"] for r in rows])
    m = groups["all"]
    assert np.isclose(brier_score_loss(y, p), m["brier"]) and np.isclose(
        f1_score(y, p >= 0.5), m["f1"]
    )
    loss[name] = (p - y) ** 2
    lines.append(f"| {name} | {m['brier']:.4f} | {m['ece']:.4f} | {m['f1']:.4f} |")
    for group, vals in groups.items():
        for policy, table in vals["policies"].items():
            for budget, r in table.items():
                if group == "all":
                    z = np.array(
                        [v["held_out"][name]["decisions"][policy][budget] for v in rows]
                    )
                    assert ((z != -1) & (z != y)).sum() == r["errors"] and (
                        z != -1
                    ).sum() == r["decided"]
                    assert (z == 0).sum() == r["released"] and y[z == 0].sum() == r[
                        "unsupported_releases"
                    ]
                result.append(
                    dict(
                        model=name,
                        group=group,
                        n=vals["n"],
                        positives=vals["positives"],
                        policy=policy,
                        budget_percent=budget,
                        **r,
                    )
                )
lines += [
    "",
    "## Paired differences in Brier score",
    "",
    "Percentile intervals resample 35 whole articles with replacement 5,000 times using seed 42. They condition on saved predictions and omit refitting and model-selection uncertainty.",
    "",
]
weights = np.random.default_rng(42).multinomial(35, [1 / 35] * 35, size=5000)
for ref in ("score", "length", "generator"):
    delta = loss["combined"] - loss[ref]
    samples = (weights @ np.bincount(index, weights=delta)) / (
        weights @ np.bincount(index)
    )
    lo, hi = np.percentile(samples, [2.5, 97.5])
    lines.append(
        f"- Combined minus {ref} {delta.mean():+.4f} (95% interval {lo:+.4f} to {hi:+.4f})"
    )
    print(lines[-1])
lines += [
    "",
    "## Generator and prompt differences",
    "",
    "| Prompt group | Unsupported | Score-only mean risk | Combined mean risk |",
    "|---|---:|---:|---:|",
]
for g in ("qwen short", "qwen detailed", "mistral short", "mistral detailed"):
    t = metrics["combined"][g]
    lines.append(
        f"| {g} | {t['positives']}/{t['n']} | {metrics['score'][g]['mean_probability']:.1%} | {t['mean_probability']:.1%} |"
    )
lines += [
    "",
    "## Abstention results",
    "",
    "Decisions include both flags and releases. Decision errors include incorrect flags and unsupported releases. A pass requires both errors within budget, at least ten decisions and at least five releases covering at least 10% of eligible answers. The last column counts passing generator × actual word-count groups (up to 25 or above 25). These are distinct from assigned prompts.",
    "",
]
for policy in ("global", "subgroup"):
    lines += [
        "### " + policy.title() + " thresholds",
        "",
        "| Budget | Model | Coverage | Errors / decisions | Unsupported / released | Overall pass | Passing groups |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for b in ["10", "15", "20", "25"]:
        for name, t in metrics.items():
            r = t["all"]["policies"][policy][b]
            passed = sum(
                t[g]["policies"][policy][b]["meets_empirical_constraints"]
                for g in BANDS
            )
            assert passed < 4
            lines.append(
                f"| {b}% | {name} | {r['coverage']:.2%} | {r['errors']}/{r['decided']} ({r['risk']:.2%}) | {r['unsupported_releases']}/{r['released']} ({r['release_error']:.2%}) | {'Yes' if r['meets_empirical_constraints'] else 'No'} | {passed}/4 |"
            )
    lines.append("")
lines += [
    "## Interpretation",
    "",
    "Combined improves Brier over score alone. Its advantage over length alone is small. At 15%, the pooled combined policy misses the release budget with 22 unsupported answers in 141 releases. The subgroup version passes overall but releases only one of 200 detailed answers. At 20%, the pooled combined policy releases 184 answers with 36 unsupported. Only 16 releases come from detailed prompts and four are unsupported.",
    "",
    "All 16 subgroup-specific configurations released zero of the 110 Qwen3 answers above 25 words. Only the length model at 25% made any decisions in that group, flagging 21 answers. An absent feasible threshold counts as abstention. A zero denominator leaves error undefined. No configuration passed in all four groups. Keep the live policy unchanged pending fresh evaluation and more supported long answers.",
    "",
    "[Full results by subgroup](policy_results.csv) · [Protocol](../../../docs/EXPERIMENTS.md) · [Saved models for future evaluation](models.json)",
]
with (d / "policy_results.csv").open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(result[0]))
    writer.writeheader()
    writer.writerows(result)
with (d / "report.md").open("x") as f:
    f.write("\n".join(lines) + "\n")
print(len(result))
