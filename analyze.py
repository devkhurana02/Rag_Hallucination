"""Audit saved predictions and bootstrap matched source groups."""
import json
from pathlib import Path
import numpy as np
from prepare import read
from metrics import summarize


def analyze():
    directory = Path("reports")
    rows = list(read(Path("data/test.jsonl")))
    predictions = list(read(directory / "test_predictions.jsonl"))
    summary = json.loads((directory / "test_metrics.json").read_text())
    groups = {}
    for row, result in zip(rows, predictions, strict=True):
        assert all(row[k] == result[k] for k in ("id", "source_id", "model", "target"))
        assert result["predicted"] == int(result["score"] > 0.5)
        for span in result["spans"]:
            assert 0 <= span["start"] < span["end"] <= len(row["response"])
            assert span["text"] == row["response"][span["start"]:span["end"]]
        groups.setdefault(row["source_id"], []).append(result)
    assert len(groups) == 150
    assert all(len({r["model"] for r in group}) == len(group) == 6 for group in groups.values())
    assert summarize(predictions) == summary["response"]
    rng = np.random.default_rng(42)
    units = list(groups.values())
    draws = [summarize([r for i in rng.integers(0, len(units), len(units)) for r in units[i]])
             for _ in range(2000)]
    intervals = {metric: np.percentile([d[metric] for d in draws], [2.5, 97.5]).tolist()
                 for metric in ("precision", "recall", "f1", "auroc")}
    (directory / "intervals.json").write_text(json.dumps(intervals, indent=2))
    lines = ["# LettuceDetect English base on RAGTruth QA", "",
             "Official test split · 150 questions · 900 responses · six original generators", "",
             "| Response metric | Estimate | 95% interval |", "|---|---:|---:|"]
    for metric, (lo, hi) in intervals.items():
        lines.append(f"| {metric.upper()} | {summary['response'][metric]:.3f} | {lo:.3f}–{hi:.3f} |")
    v = summary["response"]
    lines += ["", f"Correct flags {v['tp']}, false flags {v['fp']}, missed positives {v['fn']}, correct negatives {v['tn']}.",
              "", f"Character overlap micro F1 was {summary['character']['f1']:.3f}.",
              "", "| Generator | Gold positives | Precision | Recall | F1 | AUROC |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, m in summary["generators"].items():
        lines.append(f"| {name} | {m['tp']+m['fn']} / {m['n']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['auroc']:.3f} |")
    lines += ["", "Intervals use 2,000 percentile bootstrap samples of whole source groups with seed 42.",
              "Each generator answered the same questions. Differences are descriptive. The new-generator experiment remains separate.",
              "", "Any annotated span counts as unsupported, including implicit_true. Any positive answer token flags the response. AUROC uses the maximum raw positive-class token score, excluding the separator. Scores are uncalibrated.",
              "", f"Longest encoded input was {summary['max_input_tokens']} of 4096 tokens. No context was truncated.",
              "", f"Checkpoint `{summary['checkpoint']}` at `{summary['revision']}`. RAGTruth at `{summary['dataset']}`."]
    (directory / "baseline.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    analyze()
