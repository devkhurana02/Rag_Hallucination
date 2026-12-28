"""Compute isolated hashes, detectors and relevance features without any human ratings."""

import gc
import json
from pathlib import Path
import sys
from contextlib import contextmanager
from quality_common import (
    OUT,
    ROOT,
    N,
    REPO,
    STUDY,
    guard,
    lock,
    verify_stage,
    load,
    save,
    check,
    lines,
    text_hash,
    digest,
)
from quality_policy import assess, choose, options, explicit_refusal, select
from revision_policy import gate, annotate, fingerprint, render
import revision_claims as hh
import revision_recheck as ld
from retrieval import ENCODER, REVISION


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def records(model):
    verify_stage(model)
    src = load(ROOT / "sources.json")
    responses = load(ROOT / (model + ".json"))
    require(len(src) == N and len(set(r["id"] for r in src)) == N, "Missing questions")
    for s, r in zip(src, responses, strict=True):
        require(
            (
                s["id"],
                model,
                "detailed",
                text_hash(s["context"]),
                text_hash(r["response"]),
            )
            == (
                r["id"],
                r["model"],
                r["style"],
                r["evidence_hash"],
                r["response_hash"],
            ),
            "Mismatched generation",
        )
        yield dict(
            source_id=r["id"],
            question=s["question"],
            context=s["context"],
            article=s["article"],
            **r
        )


@contextmanager
def isolated(folder):
    # The archived adapters use module-level paths. Keep the private study completely separate.
    old = (hh.OUT, ld.OUT)
    try:
        hh.OUT = ld.OUT = folder
        yield
    finally:
        hh.OUT, ld.OUT = old


def collect(rows):
    prompts = {}
    originals = {}
    spans = {}
    texts = {}
    for r in rows:
        t = r["response"]
        orig = fingerprint(r)
        originals[orig] = r
        for s in [r["question"], r["context"]]:
            texts[s] = None
        units = []
        for a, b in hh.sentences(t):
            x = t[a:b]
            texts[x] = None
            p = hh.prompt(r["context"], x)
            prompts[text_hash(p)] = p
            units.append(dict(start=a, end=b, sha256=text_hash(p)))
        require(bool(units), "Missing sentence group")
        spans[orig] = units
        for x in [t] + [p["response"] for p in options(t, units)]:
            prompt = hh.prompt(r["context"], x)
            prompts[text_hash(prompt)] = prompt
    return prompts, originals, spans, list(texts)


def embeddings(texts, folder):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    vec = folder / "vectors.npy"
    meta = folder / "minilm.json"
    signature = text_hash(json.dumps(texts))
    if meta.exists():
        cfg = load(meta)
        require(
            cfg["input"] == signature and cfg["hash"] == digest(vec),
            "Embedding mismatch",
        )
        vectors = np.load(vec, allow_pickle=False)
    else:
        path = Path(
            snapshot_download(
                ENCODER,
                revision=REVISION,
                allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
                local_files_only=True,
            )
        )
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        net = AutoModel.from_pretrained(path, local_files_only=True).eval()
        require(
            load(path / "1_Pooling/config.json")["pooling_mode_mean_tokens"],
            "Pooling changed",
        )
        # Mean over all content. Split at the package training window, no discarded tail.
        cap = load(path / "sentence_bert_config.json")["max_seq_length"] - 2
        parts = []
        for i, t in enumerate(texts):
            ids = tok.encode(t, add_special_tokens=False, truncation=False)
            for j in range(0, len(ids), cap):
                part = ids[j : j + cap]
                parts.append(
                    (i, len(part), [tok.cls_token_id] + part + [tok.sep_token_id])
                )
        parts.sort(key=lambda x: len(x[2]))
        pooled = np.zeros((len(texts), 384), dtype="float32")
        with torch.inference_mode():
            for j in range(0, len(parts), 16):
                batch = parts[j : j + 16]
                maxlen = max(len(p[2]) for p in batch)
                ids = torch.tensor(
                    [x + [tok.pad_token_id] * (maxlen - len(x)) for _, _, x in batch]
                )
                mask = (ids != tok.pad_token_id).long()
                output = net(input_ids=ids, attention_mask=mask).last_hidden_state
                means = (output * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                for (i, n, _), v in zip(batch, means.numpy(), strict=True):
                    pooled[i] += n * v
        vectors = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        with vec.open("xb") as f:
            np.save(f, vectors, allow_pickle=False)
        save(
            meta,
            dict(
                model=ENCODER,
                revision=REVISION,
                input=signature,
                texts=len(texts),
                chunks=len(parts),
                cap=cap,
                hash=digest(vec),
            ),
        )
    require(
        len(vectors) == len(texts) and np.isfinite(vectors).all(), "Invalid embedding"
    )
    idx = dict(zip(texts, vectors, strict=True))
    return lambda x, y: float(idx[x] @ idx[y])


def generate_decisions(rows, spans, hh_scores, ld_originals, cosine):
    trace = []
    todo = {}
    for r in rows:
        k = ("quality", r["id"], r["model"], "detailed")
        orig = fingerprint(r)
        t = r["response"]
        raw = ld_originals[orig]
        for u in spans[orig]:
            u["hhem"] = hh_scores[u["sha256"]]["score"]
        parts = annotate(dict(r, spans=raw["spans"]), spans[orig])
        old = gate(k, raw["score"], r["words"])
        refuse = explicit_refusal(t)
        accepted = old["decisions"]["15"] == 0 and not refuse
        draft = dict(
            id=r["id"],
            model=r["model"],
            article=r["article"],
            words=r["words"],
            at_limit=r["at_limit"],
            original=orig,
            lettuce=raw["score"],
            hhem=hh_scores[text_hash(hh.prompt(r["context"], t))]["score"],
            risk=old["p"],
            refusal=refuse,
            base=accepted,
            original_decision=old["decisions"]["15"],
            units=parts,
            candidates=[],
            policies={},
        )
        if not accepted and not refuse:
            for p in options(t, parts):
                candidate = dict(r, response=p["response"])
                h = fingerprint(candidate)
                reason, quality_score = assess(r, parts, p, cosine)
                score = hh_scores[text_hash(hh.prompt(r["context"], p["response"]))][
                    "score"
                ]
                p.update(
                    id=h,
                    quality_check=reason,
                    relevance_score=quality_score,
                    hhem=score,
                )
                if reason == "eligible" or len(p["indices"]) == 1:
                    todo[h] = candidate
                draft["candidates"].append(p)
        trace.append(draft)
    return trace, todo


def apply_gates(trace, predictions):
    for r in trace:
        for p in r["candidates"]:
            if p["id"] not in predictions:
                continue
            score = predictions[p["id"]]["score"]
            key = ("quality", r["id"], r["model"], "detailed")
            length = gate(key, score, len(p["response"].split()))
            p.update(
                lettuce=score,
                length_risk=length["p"],
                length_gate=length["decisions"]["15"] == 0,
            )
        for method in ["quality", "first"]:
            r[method] = choose([p for p in r["candidates"] if "lettuce" in p], method)
    select(trace)


def cleanup():
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run(name, device):
    guard()
    rows = list(records(name))
    d = OUT / name
    d.mkdir(exist_ok=True)
    if (d / "actions.json").exists():
        raise FileExistsError("Already complete")
    settings = dict(
        device=device,
        hashes={
            str(REPO / f): digest(REPO / f)
            for f in ("quality_infer.py", "revision_recheck.py")
        },
    )
    cfg = d / "inference.json"
    if cfg.exists():
        require(load(cfg) == settings, "Different processing code")
    else:
        save(cfg, settings)
    prompts, originals, spans, texts = collect(rows)
    with isolated(d):
        if (d / "hhem.lock.json").exists():
            hh_scores = hh.get_cache("hhem")
        else:
            hh_scores = hh.score_unique(prompts, {}, "hhem", device)
        require(hh_scores.keys() == prompts.keys(), "Incomplete HHEM")
        cleanup()
    for stage in ("originals", "rechecks"):
        sub = d / stage
        sub.mkdir(exist_ok=True)
        with isolated(sub):
            if stage == "originals":
                raw = ld.lettuce(originals, device)
                cleanup()
                cosine = embeddings(texts, d)
                trace, todo = generate_decisions(rows, spans, hh_scores, raw, cosine)
                print("Distinct rechecks", len(todo), flush=True)
            else:
                predictions = ld.lettuce(todo, device)
                apply_gates(trace, predictions)
    guard()
    verify_stage(name)
    save(d / "actions.json", trace)
    lock(
        name + "_inference",
        [
            OUT / (name + ".lock.json"),
            *sorted(
                p for p in d.rglob("*") if p.is_file() and not p.name.startswith(".")
            ),
        ],
    )
    print("Locked", name, len(rows))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "mps")
