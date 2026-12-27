"""Pilot with protocol-locked prompts, generated locally from identical evidence."""

import json, sys
from pathlib import Path
from hashlib import sha256
from generate_shift import MODEL, REV

ROOT = Path("data/verbosity")
MODELS = {
    "qwen": (MODEL, REV),
    "mistral": (
        "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        "a4b8f870474b0eb527f466a03fbc187830d271f5",
    ),
}
LENGTHS = {
    "short": "Give a short answer in one sentence (10–25 words).",
    "detailed": "Give a detailed answer in 70–100 words. Explain the answer with relevant supporting details from the passage.",
}


def digest(text):
    return sha256(text.encode()).hexdigest()


def prompt(row, style):
    return (
        f"Answer the question using only the evidence below. {LENGTHS[style]} "
        "Do not invent facts or repeat information to reach a length target. "
        "If the evidence is insufficient, reply exactly: Unable to answer based on given passages.\n\n"
        f"Evidence:\n{row['context']}\n\nQuestion: {row['question']}"
    )


def main(name, loader=None):
    from huggingface_hub import snapshot_download
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    model_id, rev = MODELS[name]
    rows = json.loads((ROOT / "sources.json").read_text())
    batch_size = 4 if name == "qwen" else 2
    jobs = [(r, style, prompt(r, style)) for style in LENGTHS for r in rows]
    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    config = dict(
        model=model_id,
        revision=rev,
        temperature=0,
        max_tokens=256,
        batch_size=batch_size,
        seed=42,
        prompts=digest(json.dumps(jobs)),
        thinking=False if name == "qwen" else None,
    )
    path = folder / "config.json"
    if path.exists() and config != json.loads(path.read_text()):
        raise ValueError("Config changed")
    path.write_text(json.dumps(config, indent=2))
    if loader:
        model, tok = loader()
    else:
        model, tok = load(
            snapshot_download(
                model_id,
                revision=rev,
                local_files_only=True,
                allow_patterns=[
                    "*.json",
                    "*.safetensors",
                    "*.jinja",
                    "*.txt",
                    "tokenizer.model",
                ],
            )
        )
    mx.random.seed(42)
    for i in range(0, len(jobs), batch_size):
        out = folder / f"batch_{i:03}.json"
        if out.exists():
            continue
        batch = jobs[i : i + batch_size]
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for _, _, p in batch
        ]
        ids = [tok.encode(t, add_special_tokens=False) for t in texts]
        result = batch_generate(
            model,
            tok,
            ids,
            max_tokens=config["max_tokens"],
            sampler=make_sampler(temp=0),
            return_token_ids=True,
        )
        answers = []
        for (r, style, p), tokens, a in zip(
            batch, result.token_ids, result.texts, strict=True
        ):
            if not a.strip():
                raise ValueError(r["id"])
            answers.append(
                dict(
                    id=r["id"],
                    model=name,
                    style=style,
                    evidence_hash=r["evidence_hash"],
                    prompt_hash=digest(p),
                    response=a,
                    output_tokens=len(tokens),
                    at_limit=len(tokens) == config["max_tokens"],
                )
            )
        out.with_suffix(".tmp").write_text(json.dumps(answers, indent=2))
        out.with_suffix(".tmp").replace(out)
        print(name, i + len(batch), flush=True)
        mx.clear_cache()


if __name__ == "__main__":
    main(sys.argv[1])
