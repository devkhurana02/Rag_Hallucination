"""One local MLX request. Keep generation dependencies isolated."""

import json
import sys
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from generate_shift import CONFIG, MODEL, REV


def main():
    model, tok = load(
        snapshot_download(
            MODEL,
            revision=REV,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
            local_files_only=True,
        )
    )
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": sys.stdin.read()}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    tokens = tok.encode(prompt, add_special_tokens=False)
    pieces = []
    for item in stream_generate(
        model,
        tok,
        tokens,
        max_tokens=CONFIG["max_tokens"],
        sampler=make_sampler(temp=0),
    ):
        pieces.append(item.text)
    print(
        json.dumps(
            dict(
                answer="".join(pieces).strip(), truncated=item.finish_reason == "length"
            )
        )
    )


if __name__ == "__main__":
    main()
