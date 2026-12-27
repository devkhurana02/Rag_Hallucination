import json
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_auc_score
from benchmark import MODEL, REV


def counts(tp, fp, fn):
    return dict(precision=tp / max(tp+fp, 1), recall=tp / max(tp+fn, 1),
                f1=2*tp / max(2*tp+fp+fn, 1))


def summarize(results):
    y = [r["target"] for r in results]
    pred = [r["predicted"] for r in results]
    scores = [r["score"] for r in results]
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(n=len(y), tp=tp, fp=fp, tn=tn, fn=fn, **counts(tp, fp, fn),
                auroc=float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None)


def chars(spans):
    return {i for s in spans for i in range(s["start"], s["end"])}


def report(split, rows, results, device):
    tp = fp = fn = 0
    for row, result in zip(rows, results, strict=True):
        if row["id"] != result["id"] or not row["span_alignment"]:
            raise ValueError("Invalid alignment")
        gold, pred = chars(row["labels"]), chars(result["spans"])
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    summary = dict(split=split, checkpoint=MODEL, revision=REV, device=device,
                   dataset=Path("reports/dataset_revision.txt").read_text().strip(),
                   max_input_tokens=max(r["input_length"] for r in results),
                   response=summarize(results), character=counts(tp, fp, fn),
                   generators={m: summarize([r for r in results if r["model"] == m])
                               for m in sorted({r["model"] for r in results})})
    Path(f"reports/{split}_metrics.json").write_text(json.dumps(summary, indent=2))
    print(summary["response"])
