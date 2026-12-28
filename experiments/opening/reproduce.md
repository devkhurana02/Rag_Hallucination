# Reproducing the opening verification experiment

## Scope

This experiment evaluates a refusal and revision policy on supplied evidence. Retrieval is held fixed. The [protocol](protocol.md) describes the sample, decision rules and primary comparison. Generation, selection and detector scores are independent of the two new human reviews. The frozen confidence model was fitted earlier on whole responses, so calibration on revised answers is an empirical question.

Run from the private research workspace containing the repository in `Rag_Hall/`. The archived models, inputs, scores, blind IDs and annotations stay in that workspace. The aggregate report and tables contain no passages, generated responses, private keys or human ratings.

## Execution

Setup requires a fresh pair of directories at `data/opening` and `reports/opening`. Keep the earlier studies, their checksums, the SQuAD v1.1 training JSON, RAGTruth histories and the pinned local environments in place. Each stage runs in its own process. On the original Mac, Qwen3, LettuceDetect, HHEM and MiniLM use cached weights. The pinned Mistral loader reads verified byte ranges from Hugging Face into memory and validates the checkpoint digest. Generation uses temperature zero, seed 42 and at most 256 new tokens. Both generators receive the same user message. Their chat templates differ.

```sh
export PYTHONPATH="$PWD/Rag_Hall"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
PY=Rag_Hall/.venv/bin/python
GEN=.generator/bin/python
"$PY" -B -P Rag_Hall/opening_study.py setup
HF_HUB_OFFLINE=1 "$GEN" -B -P Rag_Hall/opening_study.py generate qwen
"$GEN" -B -P Rag_Hall/opening_study.py generate mistral
export HF_HUB_OFFLINE=1
"$PY" -B -P Rag_Hall/opening_study.py detect qwen mps
"$PY" -B -P Rag_Hall/opening_study.py detect mistral mps
"$PY" -B -P Rag_Hall/opening_study.py baseline
"$GEN" -B -P Rag_Hall/opening_pipeline.py extract
"$PY" -B -P Rag_Hall/opening_pipeline.py score mps
"$PY" -B -P Rag_Hall/opening_pipeline.py finish
"$PY" -B -P Rag_Hall/opening_review.py
"$PY" -B -P Rag_Hall/opening_report.py
```

The original run overlapped Qwen3 work with Mistral checkpoint loading. The study manifest seals the source sample, protocol, baseline and policy code before drafting. Stage manifests bind raw generations, detector scores, claim decompositions, selected text and forms. A stage with completed outputs refuses to replace them. The report command can be repeated on the sealed archive to verify the saved comparison without new inference. Its form checks use Node. Run the form and policy tests with the commands below. The last command exercises both real offline forms with temporary synthetic ratings, including deliberate disagreement and uncertainty. It writes nothing to the review directory.

```sh
"$PY" -B -P -m unittest tests.test_opening tests.test_opening_review
"$PY" -B -P -m tests.test_opening_archive
```

## Reading the outputs

Use `reports/opening/results` for the five-way comparison. The intermediate `comparison` directory replays just the three older baselines. The Qwen3 splitter uses the corrected example-free prompt. It receives no evidence and never contributes generated text to an answer. A malformed split, a failed check and an unsupported answer are distinct events. Human ratings determine the last one.

* `ledger.json` contains one row per generator and question, the original and candidate IDs, decision for each policy and reason for abstention or fallback. A null decision is an abstention.
* `items.json` maps exact response IDs to the question, evidence and answer. `checks.json` contains full and local support checks on each sentence and claim. Keep these files private.
* In `coverage.csv`, the five main policy IDs without suffixes are matched to the adaptive count separately for each generator. Matching can change which questions are answered. The two wording groups are descriptive subsets, with no additional matching. `_natural` uses the original release count for each strategy. Ranking borrows the quality-aware count. `frozen` uses only the old unedited gate. `_length_gate` applies the historical confidence rule to revisions.
* `opening_only_check` removes prior offers failing the new opening check. `claims_only` adds verification of remaining sentences and allows fallback. The fixed controls use uniform thresholds of 0.72 and 0.84 on those candidates. Adaptive changes the cutoff with support margins. The number of returned drafts differs from the number of distinct questions reached because each question has two generators.
* `overlap.csv` distinguishes changes to the released text from changes in which drafts receive an answer. In `summary.json` reasons can overlap. The opening diagnostics cover all drafts, while offered openings include only ones the previous verifier would release.

## Independent review

Give each person only the matching standalone HTML in `reports/opening/review`. They work independently using the provided passage, save drafts as needed and export the completed JSON. Versions are spaced apart and the order within each question is reversed between forms. Do not share summaries, mappings or system decisions with reviewers.

After the two exports arrive, substitute the actual paths if necessary. The first command checks run IDs, complete and unique responses, labels and prior checksums. It reports raw agreement and Cohen’s kappa per dimension and prepares a blinded adjudication form for every disagreement or unsure field. If all decisions agree without uncertainty, the first command completes scoring. Otherwise run the second command only after exporting the resolution in the matching human review folder.

```sh
D=reports/opening/review
"$PY" -B -P Rag_Hall/opening_human.py "$D/opening-A.json" "$D/opening-B.json"
"$PY" -B -P Rag_Hall/opening_human.py "$D/opening-A.json" "$D/opening-B.json" --resolved reports/opening/human-*/opening-resolved.json
```

The primary endpoint is supported, complete and coherent answers per input. Abstentions contribute zero to this endpoint and are excluded from the risk denominator. An empty denominator is left undefined. Paired percentile intervals resample articles with both generators together and hold policy decisions fixed. `outcomes.csv` contains totals, `paired.csv` gives differences with the reference subtracted, `transitions.csv` describes the opening and prior answer under each route, and `tradeoffs.csv` counts gains and losses on the same inputs. These files are created only after all ratings are final.

The automatic run also motivated an exploratory check before human review. In `opening_diagnostics.csv` the previously offered openings fall into four groups. They passed, failed only local HHEM, failed local HHEM alongside another check, or failed other checks alone. Ratings for the opening and previous offer are summarized separately. These groups describe the observed decisions and do not change any threshold or primary endpoint.
