"""Fixed LettuceDetect baseline on RAGTruth QA."""
import argparse
import json
from pathlib import Path
from prepare import read
from baseline import MODEL

REV = "bbd77832f52f9bd87546a3924c032467921f5c34"


def score(tokens, offsets, answer):
    if len(tokens) != len(offsets) + 1 or not offsets:
        raise ValueError("Unexpected token alignment")
    spans = []
    probs = []
    active = False
    for tok, (start, end) in zip(tokens, offsets):
        if start == end:
            continue
        p = tok["prob"]
        if not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        probs.append(p)
        if tok["pred"]:
            if not active:
                spans.append(dict(start=start, end=end, confidence=p))
            spans[-1]["end"] = end
            spans[-1]["confidence"] = max(spans[-1]["confidence"], p)
        active = bool(tok["pred"])
    for span in spans:
        span["text"] = answer[span["start"]:span["end"]]
    return max(probs), spans


def infer(detector, row):
    from lettucedetect.detectors.prompt_utils import PromptUtils
    answer = row["response"]
    context = [row["context"]]
    question = row["question"]
    engine = detector.detector
    prompt = PromptUtils.format_context(context, question, engine.lang)
    length = len(engine.tokenizer(prompt, answer)["input_ids"])
    if length > engine.max_length:
        raise ValueError("Context too long")
    offsets = engine.tokenizer(answer, add_special_tokens=False,
                               return_offsets_mapping=True)["offset_mapping"]
    tokens = detector.predict(context=context, question=question, answer=answer,
                              output_format="tokens")
    value, spans = score(tokens, offsets, answer)
    result = dict(source_id=row["source_id"], model=row["model"],
                  predicted=int(bool(spans)), score=value, spans=spans, input_length=length)
    return result, tokens, offsets


def predict(detector, row):
    result, _, _ = infer(detector, row)
    return dict(id=row["id"], target=row["target"], **result)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    from lettucedetect.models.inference import HallucinationDetector
    path = snapshot_download(MODEL, revision=REV,
                             allow_patterns=["*.json", "model.safetensors", "vocab.txt"])
    detector = HallucinationDetector(method="transformer", model_path=path, device=args.device)
    split = "test" if args.test else "train"
    rows = list(read(Path(f"data/{split}.jsonl")))
    if not args.test:
        key = min(x["source_id"] for x in rows)
        rows = [r for r in rows if r["source_id"] == key]
    dest = Path(f"reports/{split}_predictions.jsonl")
    with dest.open("w") as out:
        for i, row in enumerate(rows, 1):
            result = predict(detector, row)
            print(json.dumps(result), file=out, flush=True)
            if i <= 6 or i % 50 == 0:
                print(i, result["id"], result["score"], flush=True)
    from metrics import report
    report(split, rows, list(read(dest)), args.device)


if __name__ == "__main__":
    run()
