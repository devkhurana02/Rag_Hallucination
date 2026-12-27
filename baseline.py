"""Development smoke run only. Never tunes on test responses."""
import argparse
import json
from pathlib import Path
from prepare import read

MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"


def evaluate(detector, rows):
    for row in rows:
        spans = detector.predict(context=[row["context"]], question=row["question"],
                                 answer=row["response"], output_format="spans")
        yield dict(id=row["id"], source_id=row["source_id"], model=row["model"],
                   target=row["target"], predicted=int(bool(spans)), spans=spans)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=int, default=1)
    args = parser.parse_args()
    if args.sources < 1:
        parser.error("positive source count required")
    rows = list(read(Path("data/train.jsonl")))
    ids = sorted({r["source_id"] for r in rows})[:args.sources]
    from lettucedetect.models.inference import HallucinationDetector
    detector = HallucinationDetector(method="transformer", model_path=MODEL)
    results = list(evaluate(detector, (r for r in rows if r["source_id"] in ids)))
    with Path("reports/development.jsonl").open("w") as output:
        for result in results:
            print(json.dumps(result), file=output)
    from sklearn.metrics import precision_recall_fscore_support
    print("Development precision, recall, F1", precision_recall_fscore_support(
        [r["target"] for r in results], [r["predicted"] for r in results],
        average="binary", zero_division=0)[:3])
