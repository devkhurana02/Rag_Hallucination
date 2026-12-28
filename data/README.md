# Data and checkpoint access

Run the commands from the repository root. Dataset files, indexes, model caches, private mappings, drafts and reviewer exports stay outside Git. Check the applicable upstream terms before redistributing examples or weights. This project does not grant a license to those materials.

## RAGTruth QA

```sh
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw
git -C data/raw checkout --detach "$(cat reports/dataset_revision.txt)"
.venv/bin/python prepare.py
.venv/bin/python sample.py
```

The [pinned dataset](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset) provides `source_info.jsonl` and `response.jsonl`. QA contributes 5,034 training and 900 test responses. The preparation script joins official source groups, preserves span offsets and writes `data/train.jsonl`, `data/test.jsonl` and `reports/audit.json`. Sampling writes a separate shift manifest. RAGTruth carries an [MIT notice](../docs/RAGTruth-NOTICE.txt). Source passages may have their own terms. See [Niu et al.](https://arxiv.org/abs/2401.00396).

## SQuAD v1.1 for controlled generation only

The [SQuAD site](https://rajpurkar.github.io/SQuAD-explorer/) distributes data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep attribution and applicable share-alike obligations with redistributed adaptations. This project uses questions and paragraphs for evidence, without treating SQuAD answer strings as hallucination labels. See [Rajpurkar et al.](https://arxiv.org/abs/1606.05250).

```sh
mkdir -p data/verbosity data/confirm400 reports/verbosity reports/confirm400
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -o data/verbosity/dev-v1.1.json
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json -o data/confirm400/train-v1.1.json
```

The nested JSON contains articles, paragraphs and question IDs. Sampling uses 32 pilot questions, 100 development questions and 100 confirmation questions. See the [leakage checks and design](../docs/EXPERIMENTS.md).

## Models

| Snapshot and upstream card | Role | Revision | Card license |
|---|---|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Small sentence encoder for CPU retrieval | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache-2.0 |
| [LettuceDetect English base](https://huggingface.co/KRLabsOrg/lettucedect-base-modernbert-en-v1) | ModernBERT token classification and offsets | `bbd77832f52f9bd87546a3924c032467921f5c34` | MIT |
| [Qwen3 1.7B MLX 4-bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) | Compact local autoregressive generator, [upstream](https://huggingface.co/Qwen/Qwen3-1.7B) | `3b1b1768f8f8cf8351c712464f906e86c2b8269e` | Apache-2.0 |
| [Mistral 7B Instruct v0.3 MLX 4-bit](https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit) | Second model family for the crossed study, [upstream](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | `a4b8f870474b0eb527f466a03fbc187830d271f5` | Apache-2.0 |

Use `.venv/bin/python cache_models.py` for the live snapshots. Mistral is only needed for offline generation. See [reproduction steps](../docs/REPRODUCIBILITY.md). The spelling `lettucedect` is the actual checkpoint identifier.

## Offline verification studies

The [HHEM comparison](../experiments/hhem/README.md) uses [Vectara HHEM-2.1-Open](https://huggingface.co/vectara/hallucination_evaluation_model/tree/de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8). The [run manifest](../experiments/hhem/run.json) records model and tokenizer revisions, file hashes, prompt and software versions. The [opening verification protocol](../experiments/opening/protocol.md) explains how later studies use both detectors. These modules run offline.

The [frozen parameter fixture](confirm400/frozen/models.json) duplicates [the published calibrators](../configs/confirmatory.json) byte for byte for the policy tests. It contains fitted coefficients and thresholds only. Study-specific drafts, generation batches, raw detector output, review keys and individual ratings stay local. Start a new training run in a [separate study directory](../docs/REPRODUCIBILITY.md).
