"""Load a pinned MLX model one tensor at a time without caching a second copy on disk."""

from pathlib import Path
import json, struct, hashlib, subprocess, time
from verbosity_generate import main, MODELS, ROOT

EXPECTED = "d7182d886f93a9efa73d6d556ee33ffe839a4e09e15965eeef46f295ab5b503d"
SIZE = 4077480215


class Stream:
    def __init__(self):
        self.at = 0
        self.hash = hashlib.sha256()
        self.proc = None
        self.attempts = 0

    def read(self, n):
        buf = bytearray(n)
        view = memoryview(buf)
        while len(view):
            if self.proc is None:
                self.attempts += 1
                if self.attempts > 10:
                    raise RuntimeError("Retry limit")
                repo, rev = MODELS["mistral"]
                cmd = [
                    "curl",
                    "-fsSL",
                    "--speed-time",
                    "75",
                    "--speed-limit",
                    "1024",
                    "--connect-timeout",
                    "30",
                ]
                if self.at:
                    cmd += ["-C", str(self.at)]
                self.proc = subprocess.Popen(
                    cmd
                    + [
                        f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors"
                    ],
                    stdout=subprocess.PIPE,
                )
            size = self.proc.stdout.readinto(view)
            if not size:
                self.proc.wait()
                self.proc = None
                time.sleep(2)
                continue
            self.hash.update(view[:size])
            view = view[size:]
            self.at += size
        return buf


def loader():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.utils import _get_classes, load_tokenizer
    import numpy as np

    root = ROOT / "mistral_files"
    config = json.loads((root / "config.json").read_text())
    tok = load_tokenizer(root, eos_token_ids=[2])
    print(
        tok.apply_chat_template(
            [dict(role="user", content="Test")],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ),
        flush=True,
    )
    mx.set_cache_limit(64 * 1024**2)
    s = Stream()
    n = struct.unpack("<Q", s.read(8))[0]
    if n > 10000000:
        raise ValueError("Header too long")
    meta = json.loads(s.read(n))
    meta.pop("__metadata__", None)
    arrays = {}
    print(len(meta), set(x["dtype"] for x in meta.values()), flush=True)
    try:
        for key, desc in sorted(meta.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = desc["data_offsets"]
            assert s.at == 8 + n + start and 0 < end - start < 200000000
            dtype = desc["dtype"]
            raw = s.read(end - start)
            value = mx.array(
                np.frombuffer(
                    raw,
                    dtype={"U32": "<u4", "F16": "<f2", "BF16": "<u2", "F32": "<f4"}[
                        dtype
                    ],
                ).reshape(desc["shape"])
            )
            if dtype == "BF16":
                value = value.view(mx.bfloat16)
            mx.eval(value)
            arrays[key] = value
            del raw
            if s.at // 250000000 != (8 + n + start) // 250000000:
                print("Loaded MB", s.at // 1000000, flush=True)
            if s.at > 1500000000 and not (ROOT / "qwen" / "batch_060.json").exists():
                for _ in range(240):
                    if (ROOT / "qwen" / "batch_060.json").exists():
                        break
                    time.sleep(2)
        if s.at != SIZE or s.hash.hexdigest() != EXPECTED:
            raise ValueError("Weight digest mismatch")
    finally:
        if s.proc:
            s.proc.stdout.close()
            s.proc.wait()
    print("Verified weights", EXPECTED, flush=True)
    cls, args = _get_classes(config)
    model = cls(args.from_dict(config))
    if hasattr(model, "sanitize"):
        arrays = model.sanitize(arrays)
    nn.quantize(
        model,
        **config["quantization"],
        class_predicate=lambda p, m: hasattr(m, "to_quantized")
        and p + ".scales" in arrays,
    )
    model.load_weights(list(arrays.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model, tok


if __name__ == "__main__":
    main("mistral", loader)
