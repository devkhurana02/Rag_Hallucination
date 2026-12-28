# Reproducing selective revision

Run from a **fresh private workspace copy** with the checkout in `Rag_Hall/`. The public summary contains only aggregate outputs. The original research data, individual decisions, human exports, model weights and review keys stay in the private workspace. A published table alone cannot reproduce model inference.

## Inputs

- Preserve the original directory structure, including the QA test split and benchmark predictions, archived 250-answer generator shift, controlled pilot, calibration and confirmation sources, answers, predictions, adjudications and provenance files. The pilot reviews must resolve at their recorded local paths for character offsets. The shift study can replay from the archived answer labels.
- The previous detector comparison must be complete in `reports/detector_comparison`. The experiment verifies its original hashes and reuses HHEM scores only on identical prompts.
- Use the checkout's pinned Python environment and the local checkpoints from the original studies. See `hhem_predict.py` for the verified T5 checkpoint and tokenizer files and `benchmark.py` for the cached LettuceDetect revision. The CPU and MPS paths use the same feature and decision logic. Floating-point differences near a threshold can affect releases.
- The parent folder contains original versions of the research scripts. Their hashes are part of the archive. Keep those files in place and execute the new scripts from the checkout. The report directory is created once. Completed inference and evaluation files reject replacement.

## Run order

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
PY=Rag_Hall/.venv/bin/python
"$PY" -B Rag_Hall/revision_snapshot.py
cp -n Rag_Hall/experiments/revision/clause_addendum.md reports/claim_revision/
"$PY" -B Rag_Hall/revision_claims.py mps
"$PY" -B Rag_Hall/revision_recheck.py mps
"$PY" -B Rag_Hall/revision_evaluate.py
"$PY" -B Rag_Hall/revision_diagnostics.py
"$PY" -B Rag_Hall/revision_audit.py
"$PY" -B Rag_Hall/revision_review.py
```

Use `cpu` in both inference commands for machines without Metal. Run `revision_figure.py` with Matplotlib installed to redraw the plot from the aggregate CSV files. Tests can run from the checkout with `.venv/bin/python -B -m unittest discover -s tests`. Tests requiring private artifacts will skip there.

## How to audit a release

1. Find the dataset, original response key and budget in `selective_answers.jsonl`. A withheld answer has a null text. Each budget is a separate hypothetical release policy.
2. The matching line in `decisions.jsonl` includes every proposal, half-open Unicode character ranges into the original text, new scores, thresholds applied through the stored decisions, and rejection reasons. The primary arm is `selective`. For controlled answers, keys contain cohort, question ID, model and assigned prompt style. Benchmark and shift keys use answer ID and question ID respectively.
3. Original decisions use 0 for release, 1 for a flag and −1 for abstention. A revised text passes only if the new decision is 0, the new LettuceDetect maximum is at most 0.5 and HHEM is below 0.5. Original releases bypass revision. A failed check withholds the original and the draft.
4. `evaluation/outcomes.jsonl` joins only the primary actions to the human proxy. The other methods have separate aggregate rows. An unknown residual has no available original span or no release. It must never be counted as a successful correction.
5. `audit.json` records replay counts and hashes. The audit checks prior files, rebuilds candidate ranges, replays both lengths, checks the saved model outputs and ensures only passed drafts appear in the primary output.

## Human follow-up

Give one offline HTML file from `review/` to each independent reviewer. Keep the key and all experiment outputs separate. Each form has a different item order and aliases. The review intentionally includes original answers and edited controls, so length may give clues. Ask reviewers to work independently. The forms record grounding, completeness, coherence and detail. A final export is enabled only after every field is filled in. Draft export and import work without a server.

After both final exports arrive, run `"$PY" -B Rag_Hall/revision_review.py path/to/revision-A.json path/to/revision-B.json`. The command validates the exports, computes agreement by question dimension and writes a new disputes file for adjudication. The review subset covers primary edits at the 15% setting and their controls. It cannot establish a full-policy human error rate for all methods and budgets.
