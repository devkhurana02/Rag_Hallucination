# Reproducing the fresh comparison

Run from a fresh copy of the private research workspace, with the code checkout in `Rag_Hall/`. Preserve all original studies and file paths referenced by their manifests. The output directories are `data/quality/` and `reports/quality/`. Completed stages reject replacement. The checked-in materials contain only protocol, code and aggregate results.

## Inputs and environment

The source pool is the verified SQuAD v1.1 training archive from the preceding confirmation study. Reference answers do not enter the prompts, detectors, selection rule or review packets. Historical RAGTruth QA data and all earlier controlled sources support the freshness audit. Reviewers' original files are needed only to validate the preceding archive checksums. The original calibrator and both detectors remain frozen.

Use the existing generator environment with MLX on Apple silicon and the study's detector environment with PyTorch, Transformers, NumPy, SciPy and scikit-learn. The pinned Qwen3-1.7B 4-bit, LettuceDetect and MiniLM caches and the local HHEM-2.1 weights are required. The Mistral-7B-Instruct-v0.3 4-bit loader streams the pinned checkpoint and verifies the 4,077,480,215 bytes by SHA-256 before generation. Reuse the tokenizer under `data/verbosity/mistral_files`. This avoids caching an additional complete Mistral copy. Only model weights are requested over the network. Answers and reviews stay local.

## Order of operations

```sh
PY=Rag_Hall/.venv/bin/python
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$PY" -B Rag_Hall/quality_setup.py
HF_HUB_OFFLINE=1 .generator/bin/python -B Rag_Hall/quality_generate.py qwen
.generator/bin/python -B Rag_Hall/quality_generate.py mistral
export HF_HUB_OFFLINE=1
"$PY" -B Rag_Hall/quality_infer.py qwen mps
"$PY" -B Rag_Hall/quality_infer.py mistral mps
"$PY" -B Rag_Hall/quality_compare.py
"$PY" -B Rag_Hall/quality_review.py
PYTHONPATH="$PWD/Rag_Hall" "$PY" -B -P -m unittest tests.test_quality
```

Each generator writes separate resumable batches. The detectors can also run with `cpu`. Numerical differences near a threshold can affect release counts. The replay checks the stored predictions, embeddings and output ranges before assembling the comparison. All decisions are made before reviewer labels exist.

## What each policy does

The frozen model estimates unsupported probability from the LettuceDetect maximum, response length, generator and their interactions. At the global 15% setting intact answers with at least 0.72 confidence in the supported class are retained, subject to the explicit-refusal rule. A flag or abstention allows a revision attempt. A pure refusal stays withheld. All 200 inputs remain in the denominator.

- **Quality-aware revision** considers the original first sentence alone and that sentence plus one later sentence. Only strictly shorter, punctuated extracts are eligible. Each retained sentence must pass the original token-span and individual HHEM checks. A rule rejects missing-evidence language, unanchored numbers or degree terms, and vague lead-ins. The opening must add at least two content terms beyond the question and share at least one of those with the evidence. Its MiniLM cosine must reach 0.32 with the question and 0.22 with the passage. A second sentence must add at least two new evidence terms. It must reach 0.20 with the question, 0.22 with the evidence and 0.30 to 0.90 with the opening. A skipped sentence activates a check for dangling references. Among passing extensions, select the highest weighted score using 40% question similarity, 30% opening similarity, 20% passage similarity and 10% HHEM support. Prefer a qualifying extension, then a qualifying opening, then abstain.
- **First sentence** proposes only a shorter intact opening and uses the same whole-edit evidence checks. It skips the additional quality tests.
- **Native checks on edits** require a LettuceDetect maximum at most 0.5 and HHEM unsupported score below 0.5. The separate length-gate rows add the old global confidence constraint as a sensitivity check. The ordinary edit arms make no claim to inherit that constraint. MiniLM uses normalized mean pooling and token-weighted aggregation of chunks over the 256-token training window.
- **Confidence ranking** retains the common original releases and adds the lowest estimated risk unmodified substantive drafts. It uses no response rewriting or new labels. The primary comparison uses the smaller available number of edits per generator in the two editing policies. For each editing method, order eligible edits by HHEM unsupported score, then LettuceDetect score and question ID. This matches release count while allowing the answered cases to differ. The natural variants report every qualifying edit, with ranking matched to the natural quality-aware count.

## Reading the outputs

`coverage.csv` reports actual output counts and length, and `overlap.csv` distinguishes changed text from answering different inputs. `summary.json` records candidate checks, distinct items and workload. The private `comparison/ledger.json` maps each input to an output hash or null for each policy. `comparison/items.json` stores every exact question, evidence and answer triple in the review union. Each individual detector output and all candidates, including rejected ones, remain in generator-specific directories. The reviewer files omit source IDs, strategies, rejection reasons, model names and scores. Length and writing style may nevertheless offer clues.

## After independent review

Give each reviewer only their own standalone HTML file. Each form saves progress locally and can download a portable draft. Keep each reviewer's notes and ratings independent. Do not share the analysis or mapping before both reviews finish. Two completed exports are required. The following commands operate in the private workspace, with the downloaded files placed at the given paths.

```sh
"$PY" -B Rag_Hall/quality_human.py quality-A.json quality-B.json
"$PY" -B Rag_Hall/quality_human.py quality-A.json quality-B.json --resolved quality-resolved.json
```

The first command checks both runs and computes agreement for each of the four fields. Any disagreements or unsure ratings generate a separate adjudicator form. If there are none, the first command scores the study directly. The second command validates the completed adjudication, preserves agreed fields and then computes quality, release risk, paired differences and outcomes for common edits. The primary outcome is supported, complete and coherent releases divided by all inputs. Withholding contributes zero to that outcome. Human ratings are reused for the same text only when both the evidence and question match exactly. Paired bootstrap resampling groups both model responses under the same source article, holds release decisions fixed and uses 5,000 draws with seed 42.
