"""Frozen Vectara HHEM-2.1 inference, using just the premise and hypothesis.

Run from the research workspace. Inputs are projected to text and IDs, with
no target passed to the model or written to the prediction file.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

MODEL = "vectara/hallucination_evaluation_model"
REV = "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"
BASE = "google/flan-t5-base"
TOKENIZER_REV = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
STORE = Path("data/hhem_v1")
OUT = Path("reports/detector_comparison")
RAW = OUT / "predictions.jsonl"
LOCK = OUT / "inference.json"
SIZES = {
    "benchmark": 900,
    "shift": 250,
    "verbosity": 128,
    "calibration400": 400,
    "confirm400": 400,
}
PROMPT = "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {text1}\n\nHypothesis: {text2}"
HASHES = {
    "model/model.safetensors": "634de18a38cf1e991c1acd0f7a9e0d30f7ea187fba42bb4798f862d3edd31e72",
    "model/config.json": "773139fe764fe20e146ab14e627b188ccafae35f93cf6f5258dc6c237016b870",
    "tokenizer/config.json": "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
    "tokenizer/special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "tokenizer/spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer/tokenizer.json": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    "tokenizer/tokenizer_config.json": "4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d",
}


def digest(path):
    with Path(path).open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(hashes):
    for f, expected in hashes.items():
        if digest(f) != expected:
            raise ValueError(f"Input changed: {f}")


def load(f):
    return json.loads(Path(f).read_text())


def lines(f):
    with Path(f).open() as stream:
        for line in stream:
            yield json.loads(line)


def save(f, data):
    with Path(f).open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def text_hash(text):
    return sha256(text.encode()).hexdigest()


def examples():
    for r in lines("data/test.jsonl"):
        yield ("benchmark", r["id"]), r["context"], r["response"]
    for r in lines("data/shift/answers.jsonl"):
        yield ("shift", r["source_id"]), r["context"], r["response"]
    for stage in ("verbosity", "calibration400", "confirm400"):
        root = Path("data") / stage
        sources = {s["id"]: s["context"] for s in load(root / "sources.json")}
        for r in load(root / "responses.json"):
            premise = sources[r["id"]]
            if (
                text_hash(premise) != r["evidence_hash"]
                or text_hash(r["response"]) != r["response_hash"]
            ):
                raise ValueError("Evidence or response changed")
            yield (stage, r["id"], r["model"], r["style"]), premise, r["response"]


def prepare():
    pairs = {}
    for key, premise, answer in examples():
        if key in pairs or not premise or not answer:
            raise ValueError(key)
        pairs[key] = PROMPT.format(text1=premise, text2=answer)
    if Counter(k[0] for k in pairs) != SIZES:
        raise ValueError("Incomplete source groups")
    return pairs


def verify(path):
    required = prepare()
    out = {}
    for r in lines(path):
        key = tuple(r["key"])
        if (
            key in out
            or set(r) != {"key", "sha256", "tokens", "score", "consistent"}
            or r["sha256"] != text_hash(required[key])
            or r["tokens"] <= 0
            or not 0 <= r["score"] <= 1
            or not 0 <= r["consistent"] <= 1
            or abs(r["score"] + r["consistent"] - 1) > 2e-6
        ):
            raise ValueError(key)
        out[key] = r
    if out.keys() != required.keys():
        raise ValueError("Incomplete inference")
    return out


def download():
    from huggingface_hub import snapshot_download

    for folder, repo, rev in [
        ("model", MODEL, REV),
        ("tokenizer", BASE, TOKENIZER_REV),
    ]:
        files = [Path(f).name for f in HASHES if f.startswith(folder + "/")]
        snapshot_download(
            repo, revision=rev, local_dir=STORE / folder, allow_patterns=files
        )
    check({STORE / f: h for f, h in HASHES.items()})


def detector(device):
    import torch
    from safetensors.torch import load_file
    from transformers import T5Config, T5ForTokenClassification, AutoTokenizer

    check({STORE / f: h for f, h in HASHES.items()})
    if load(STORE / "model/config.json")["id2label"] != {
        "0": "hallucinated",
        "1": "consistent",
    }:
        raise ValueError("Wrong score direction")
    config = T5Config.from_pretrained(STORE / "tokenizer", local_files_only=True)
    net = T5ForTokenClassification(config)
    # Mirror Vectara's wrapper without executing downloaded Python. The
    # tied input embedding is stored once in the safetensors checkpoint.
    state = {
        k.removeprefix("t5."): v
        for k, v in load_file(STORE / "model/model.safetensors").items()
    }
    state.setdefault(
        "transformer.encoder.embed_tokens.weight", state["transformer.shared.weight"]
    )
    net.load_state_dict(state, strict=True)
    net.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        STORE / "tokenizer", local_files_only=True
    )
    if tokenizer.padding_side != "right":
        raise ValueError("Position zero must be the prompt token")
    return net, tokenizer


def predict(net, tokenizer, texts, device):
    import torch

    # FLAN-T5 uses relative positions. Preserve the complete sequence even
    # when it exceeds the tokenizer's nominal training length of 512.
    x = tokenizer(
        texts, padding=True, truncation=False, return_tensors="pt", verbose=False
    )
    if not torch.all(x["input_ids"][:, 0] == tokenizer.pad_token_id) or not torch.all(
        x["attention_mask"][:, 0]
    ):
        raise ValueError("Unexpected leading prompt token")
    lengths = x["attention_mask"].sum(1).tolist()
    with torch.inference_mode():
        logits = net(**x.to(device)).logits[:, 0, :]
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
    return lengths, probs


def run(device, batch_size):
    import torch, transformers

    if batch_size < 1:
        raise ValueError("Invalid batch size")
    OUT.mkdir(parents=True, exist_ok=True)
    temp = OUT / "predictions.partial"
    if RAW.exists() or LOCK.exists():
        raise FileExistsError("Raw scores are locked")
    pairs = prepare()
    net, tok = detector(device)
    smoke = [
        PROMPT.format(
            text1="The museum opened in 2015.",
            text2="The museum opened in " + year + ".",
        )
        for year in ["2015", "2018"]
    ]
    _, probe = predict(net, tok, smoke, device)
    print("Control class scores", probe, flush=True)
    if not probe[0][0] < 0.5 < probe[1][0]:
        raise ValueError("Control polarity")
    encoded = tok(list(pairs.values()), truncation=False, verbose=False)["input_ids"]
    sizes = {k: len(v) for k, v in zip(pairs, encoded, strict=True)}
    keys = sorted(pairs, key=sizes.get)
    print("Answers and max length", len(keys), max(sizes.values()), flush=True)
    cfg = dict(
        model=MODEL,
        revision=REV,
        tokenizer=BASE,
        tokenizer_revision=TOKENIZER_REV,
        hashes=HASHES,
        torch=torch.__version__,
        transformers=transformers.__version__,
        device=device,
        batch_size=batch_size,
        source=digest(__file__),
        prompt=PROMPT,
        control=probe,
    )
    manifest = OUT / "run.json"
    if manifest.exists():
        if load(manifest) != cfg:
            raise ValueError("Run parameters changed")
    else:
        save(manifest, cfg)
    start = monotonic()
    done = 0
    if temp.exists():
        for r in lines(temp):
            k = keys[done]
            if (
                tuple(r["key"]) != k
                or r["sha256"] != text_hash(pairs[k])
                or r["tokens"] != sizes[k]
            ):
                raise ValueError("Changed batch")
            done += 1
    with temp.open("a") as f:
        for i in range(done, len(keys), batch_size):
            group = keys[i : i + batch_size]
            n, probs = predict(net, tok, [pairs[k] for k in group], device)
            for k, m, (p, c) in zip(group, n, probs, strict=True):
                if m != sizes[k]:
                    raise ValueError("Truncation")
                print(
                    json.dumps(
                        dict(
                            key=k,
                            sha256=text_hash(pairs[k]),
                            tokens=m,
                            score=p,
                            consistent=c,
                        ),
                        allow_nan=False,
                    ),
                    file=f,
                )
            f.flush()
            if i % (batch_size * 10) == 0 or i + batch_size >= len(keys):
                print(i + len(group), max(n), round(monotonic() - start, 1), flush=True)
    results = verify(temp)
    temp.rename(RAW)
    save(
        LOCK,
        dict(
            created=datetime.now(timezone.utc).isoformat(),
            hashes={str(f): digest(f) for f in (RAW, manifest)},
            counts=SIZES,
            max_tokens=max(sizes.values()),
            over_512=sum(n > 512 for n in sizes.values()),
            n=len(results),
        ),
    )
    print("Verified", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.download:
        download()
    else:
        run(args.device, args.batch_size)
