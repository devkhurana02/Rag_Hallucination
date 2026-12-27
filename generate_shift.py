"""Generate from the preselected source prompts without reading labels into prompts."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from prepare import ROOT, read

MODEL = "mlx-community/Qwen3-1.7B-4bit"
REV = "3b1b1768f8f8cf8351c712464f906e86c2b8269e"
OUT = Path("data/shift")
CONFIG = dict(model=MODEL, revision=REV, max_tokens=256, temperature=0,
              thinking=False, batch_size=8, prompt="original RAGTruth QA prompt v1")


def inputs():
    sources = {r["source_id"]: r for r in read(ROOT/"source_info.jsonl")}
    manifest = json.loads(Path("reports/shift_manifest.json").read_text())
    splits = {}
    counts = Counter()
    for r in read(ROOT/"response.jsonl"):
        if r["split"] == "train":
            counts[r["model"]] += 1
        assert splits.setdefault(r["source_id"], r["split"]) == r["split"]
    assert len(counts) == 6 and not any("qwen" in m.lower() for m in counts)
    assert len({r["source_id"] for r in manifest}) == 250
    assert Counter(r["role"] for r in manifest) == {"evaluation":150, "calibration":100}
    rows = []
    for item in manifest:
        key = item["source_id"]
        source = sources[key]
        info = source["source_info"]
        assert source["task_type"] == "QA"
        assert splits[key] == item["split"] == ("train" if item["role"] == "calibration" else "test")
        assert all(info[k] in source["prompt"] for k in ("question","passages"))
        rows.append(dict(item, question=info["question"], context=info["passages"],
                         prompt=source["prompt"]))
    return rows, counts


def main():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    from huggingface_hub import snapshot_download
    rows, counts = inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = dict(CONFIG, train_generators=counts,
                    ragtruth=Path("reports/dataset_revision.txt").read_text().strip(),
                    inputs_sha256=sha256(json.dumps(rows).encode()).hexdigest())
    path = OUT/"run.json"
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError("Run metadata changed")
    path.write_text(json.dumps(metadata, indent=2))
    model, tok = load(snapshot_download(MODEL, revision=REV, allow_patterns=[
        "*.json","*.safetensors","*.jinja","*.txt"]))
    mx.random.seed(42)
    size = CONFIG["batch_size"]
    for i in range(0, len(rows), size):
        batch = rows[i:i+size]
        dest = OUT/f"batch_{i:03d}.jsonl"
        if dest.exists():
            continue
        prompts = [tok.apply_chat_template([{"role":"user","content":r["prompt"]}],
                    add_generation_prompt=True, tokenize=False, enable_thinking=False) for r in batch]
        ids = [tok.encode(p, add_special_tokens=False) for p in prompts]
        result = batch_generate(model, tok, ids, max_tokens=CONFIG["max_tokens"],
                                sampler=make_sampler(temp=0), return_token_ids=True)
        with dest.with_suffix(".tmp").open("w") as f:
            for r, p, tokens, answer in zip(batch, ids, result.token_ids, result.texts, strict=True):
                if not answer.strip():
                    raise ValueError(r["source_id"])
                print(json.dumps(dict(r, response=answer, model=MODEL, revision=REV,
                      input_tokens=len(p), output_tokens=len(tokens),
                      at_limit=len(tokens)==CONFIG["max_tokens"])), file=f)
        dest.with_suffix(".tmp").replace(dest)
        print(i+len(batch), flush=True)


if __name__ == "__main__":
    main()
