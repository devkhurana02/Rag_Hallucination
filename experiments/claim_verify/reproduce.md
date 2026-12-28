# Reproduce claim verification

Run from the private study workspace with the repository in `Rag_Hall/`. The data, models, previous archive and annotation keys remain local. This experiment reuses the immutable quality-study modules. Run each command in its own process so the output paths stay specific to this experiment.

## Inputs

Use the previous detector and MLX generator environments, pinned configurations, SQuAD v1.1 training JSON, earlier source lists and historical file manifests. The cached Qwen3, MiniLM, LettuceDetect and local HHEM weights are used offline. The pinned Mistral loader reads the weights from Hugging Face in verified byte ranges and checks the entire checkpoint against the original SHA-256. The loader sends requests for model bytes only. It keeps the checkpoint in memory.

The private archive uses a new `data/claim_verify` and `reports/claim_verify` pair. Each completed stage refuses to replace its output. Generation resumes from batches with an unchanged prompt configuration. Leave the earlier study folders in place. Setup checks the old manifests and requires a fresh destination.

## Order of operations

```sh
export PYTHONPATH="$PWD/Rag_Hall"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
PY=Rag_Hall/.venv/bin/python
GEN=.generator/bin/python
"$PY" -B -P Rag_Hall/verify_study.py setup
"$PY" -B -P Rag_Hall/verify_pipeline.py freeze
HF_HUB_OFFLINE=1 "$GEN" -B -P Rag_Hall/verify_study.py generate qwen
"$GEN" -B -P Rag_Hall/verify_study.py generate mistral
export HF_HUB_OFFLINE=1
"$PY" -B -P Rag_Hall/verify_study.py detect qwen mps
"$PY" -B -P Rag_Hall/verify_study.py detect mistral mps
"$PY" -B -P Rag_Hall/verify_study.py baseline
"$GEN" -B -P Rag_Hall/verify_pipeline.py extract
"$PY" -B -P Rag_Hall/verify_pipeline.py score mps
"$PY" -B -P Rag_Hall/verify_pipeline.py finish
# Preserve the failed demonstration run and reproduce the corrected experiment.
"$PY" -B -P Rag_Hall/verify_no_example.py freeze
"$GEN" -B -P Rag_Hall/verify_no_example.py extract
"$PY" -B -P Rag_Hall/verify_no_example.py score mps
"$PY" -B -P Rag_Hall/verify_no_example.py finish
"$PY" -B -P Rag_Hall/verify_review.py
"$PY" -B -P Rag_Hall/verify_report.py
```

The sampling and comparison design must be fixed before drafting. The implementation lock must precede claim extraction. In the initial run the Qwen3 baseline was computed while the Mistral checkpoint streamed. The lock on the detailed claim verification code was written after the Qwen3 baseline and before any claim decomposition or new manual ratings. The earlier quality study informed the method. No new target labels were used.

The first decomposition prompt copied its example. The [correction note](correction.md) records the intervention. Use `clean_claims/` and `clean_results/` for the corrected outputs and `claims/` and `results/` only for auditing the contaminated run. The files under `comparison/` describe the original three baselines before matching to the fourth strategy.

## Implementation

The three baselines and the global 15% rule reuse the previous quality study. For each proposed two-sentence answer the new strategy requires the initial sentence to pass its separate LettuceDetect and HHEM checks. If that sentence is unavailable the strategy abstains. Otherwise, Qwen3-1.7B with thinking disabled, temperature zero, a 256-token cap and seed 42 receives the two sentences only. It proposes standalone statements from the second sentence. It does not see the passage, scores, question or generator name. These diagnostic statements never appear in released text.

A valid list has one to ten statements with 2–90 words each. Empty, truncated, malformed and clearly unsplit compound outputs fail closed. Exact duplicate claims are collapsed. The list must cover at least 80% of the extra sentence’s distinct content terms. Numeric, polarity and degree checks guard against dropped or invented qualifications. Each claim must contain some terms from the extra sentence. The code uses the expressions and stop words in `verify_claims.py` and `quality_policy.py`.

For each claim, choose the one- or two-sentence passage window with the greatest fraction of its content terms, favoring a shorter window then the earliest match. Require at least 35% overlap. Require an HHEM unsupported score below 0.20 on both the window and the whole passage, and a LettuceDetect maximum score at most 0.50 on the full passage. Also assess the unmodified extra sentence independently with both detectors on the full passage at these thresholds. The original two-sentence quality revision already passed dual verification. If any additional check fails, use the exact verified opening. Failed or missing inference files halt the run.

For matched coverage, preserve original acceptances and rank edits by HHEM score, LettuceDetect score and question ID, in ascending order. Use the scores of the actually returned version. Rank unmodified drafts by the frozen unsupported estimate and ID. Keep the minimum available count for each generator across the four methods. The natural ranking baseline remains aligned with the old quality-aware method. The length-aware sensitivity applies the old combined rule to edited wording without matching counts.

## Review and evaluation

Only give each reviewer their own HTML form. Each sees every unique input, passage and response triple once, with repeated versions spaced apart and their relative order reversed across reviewers. Do not share the key, automatic scores or summary during review. After both exports arrive, use the exact file paths locally.

```sh
D=reports/claim_verify/review
"$PY" -B -P Rag_Hall/verify_human.py "$D/claims-A.json" "$D/claims-B.json"
"$PY" -B -P Rag_Hall/verify_human.py "$D/claims-A.json" "$D/claims-B.json" --resolved claims-resolved.json
```

The first command validates IDs and label completeness, calculates agreement and prepares adjudication if needed. The second validates the final labels and writes policy outcomes, paired differences and transitions. Use it only after adjudication, with the actual export path. A resolution cannot change a previously agreed field.

Run `"$PY" -B -P -m unittest tests.test_verify_claims tests.test_verify_review` for the synthetic checks. The review tests use Node and temporary files. No fabricated review is written to the study archive.
