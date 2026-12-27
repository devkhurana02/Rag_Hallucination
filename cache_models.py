"""Fetch the exact online snapshots once before starting the offline UI."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from benchmark import MODEL, REV
from retrieval import ENCODER, REVISION
from generate_shift import MODEL as QWEN, REV as QREV


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="use existing cache only")
    args = parser.parse_args()
    for repo, revision in [(ENCODER, REVISION), (MODEL, REV), (QWEN, QREV)]:
        folder = snapshot_download(repo, revision=revision, local_files_only=args.check,
                                   allow_patterns=["*.json", "model.safetensors", "*.jinja", "*.txt"])
        for name in ["config.json", "tokenizer.json", "model.safetensors"]:
            if not (Path(folder) / name).is_file():
                raise FileNotFoundError(f"{repo} needs {name}")
        print(repo, revision, "found")


if __name__ == "__main__":
    main()
