# Does the reliability problem persist with another detector?

**Retrospective paired comparison · LettuceDetect vs. Vectara HHEM-2.1-Open**

**Keep LettuceDetect as the primary detector.** It had higher overall ranking performance on the 399 substantive confirmation answers. HHEM provides a useful second measurement. Both detectors lost recall on short Qwen3 answers, both benefited from length-aware calibration, and both released **zero of 100 detailed Qwen3 answers** under their respective 15% combined policies. Substituting a full-answer detector did not solve the availability problem.

![Ranking, calibration, uncertainty and released answers](comparison.png)

[Protocol](protocol.md) · [Raw metrics](raw.csv) · [Paired intervals](intervals.csv) · [All policies](policies.csv) · [Exploratory checks](exploratory.json)

## 1. What changed

The only new model inference was detection. All questions, passages, answers, generator settings and verdicts come from the existing studies. Every answer received a new HHEM score before fitting. The [prediction manifest](inference.json) identifies the separate label-free file by SHA-256.

- **LettuceDetect** uses the question, evidence and response to predict token classes with [ModernBERT](https://huggingface.co/KRLabsOrg/lettucedect-base-modernbert-en-v1). Its original answer score is the maximum valid positive token probability. Native flags and scores were replayed from the original archive.
- **HHEM-2.1-Open** uses [Vectara's full-answer classifier](https://huggingface.co/vectara/hallucination_evaluation_model/tree/de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8). Each unchanged passage string serves as the premise and the complete response as the hypothesis. The native interface omits the standalone question. The [reference implementation](https://huggingface.co/vectara/hallucination_evaluation_model/blob/de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8/modeling_hhem_v2.py) reads the first position of a T5 encoder classifier. Softmax class 0 measures lack of support. Flag at or above 0.50. No sentence splitting or max pooling. HHEM provides no comparable token spans.
- The two checkpoints differ in architecture, input format and training. [Vectara confirms using RAGTruth train](https://huggingface.co/vectara/hallucination_evaluation_model/discussions/16). [LettuceDetect also uses RAGTruth](https://arxiv.org/abs/2502.17125). This tests transfer across implementations with a shared training resource. Independent training data and absence of pretraining overlap cannot be established.

All 2,078 inputs were scored locally in batches of eight without truncation. Of these, 436 exceeded the tokenizer's nominal 512-token limit. The longest was 1,017 tokens. The [model card](https://huggingface.co/vectara/hallucination_evaluation_model) documents the inherited T5 warning. The shortest, median and longest inputs from each of five cohorts were checked individually against Vectara's pinned implementation on CPU. All 15 decisions agreed, with maximum absolute consistency-score difference below 0.000001. This verifies numerical agreement on those examples, without establishing long-context accuracy. [Run metadata](run.json) · [Spot check](adapter_check.json)

## 2. Raw detection before calibration

AUROC measures ranking across supported and unsupported answers. F1 and recall depend on the native decision threshold. All paired cells below use **LettuceDetect / HHEM**.

| Population | Scored for comparison | Unsupported | AUROC | F1 | Recall |
|---|---:|---:|---:|---:|---:|
| RAGTruth QA test | 900 | 160 | .9013 / .8514 | .6551 / .6000 | .7063 / .5438 |
| Same sources as non-refusing Qwen3, original six | 816 | 147 | .9031 / .8564 | .6645 / .6136 | .6939 / .5510 |
| Matched Qwen3 | 136 | 30 | .7063 / .7274 | .2703 / .1667 | .1667 / .1000 |
| Two-generator pilot | 128 | 60 | .8831 / .7779 | .6452 / .3947 | .5000 / .2500 |
| Development | 400 | 203 | .8560 / .7932 | .5675 / .3707 | .4039 / .2365 |
| Reused confirmation | 399 | 186 | .9000 / .8285 | .6209 / .3697 | .4624 / .2366 |

The 816 are a subset of the 900. The total number of scored records is 900 + 250 + 128 + 400 + 400. Of the 250 Qwen3 answers, 88 of 100 training-source responses went into shift calibration and 136 of 150 test responses into evaluation. Pure refusals account for the other 26. One short Mistral refusal was excluded from confirmation. The multi-generator calibration studies use separate SQuAD questions and human grounding labels.

**Main comparison.** HHEM minus LettuceDetect AUROC was −.0715 on the 399 answers (paired 95% interval −.1123 to −.0328). At their native cutoffs LettuceDetect caught 86 of 186 positives with 5 false alarms. HHEM caught 44 with 8 false alarms. Both missed 92 positives. HHEM alone caught 8 and LettuceDetect alone caught 50. This overlap limits the added value of a simple second screening step.

**Why accuracy can mislead.** On the 900 benchmark answers HHEM had slightly higher accuracy, 87.11% vs. 86.78%. It made 29 fewer false alarms but missed 26 additional positives. For review workflows, the relative cost of these errors matters.

## 3. Generator shift and the 25 original misses

On 136 matched question groups, Qwen3 minus original-six AUROC changed by −.1968 for LettuceDetect (−.3116 to −.0857) and −.1290 for HHEM (−.2509 to −.0150). The difference between these two changes was +.0678 (−.0376 to +.1760). Both showed deterioration. The sample cannot establish that one is more resistant to generator shift. Length, quantization, refusal behavior and annotation differences are possible explanations.

The original LettuceDetect misses were checked against the same case IDs. HHEM caught **2/25** at its raw cutoff, one unsupported addition and one altered procedure. It caught none of the eight scope changes or four evidence conflicts. Of the 30 unsupported Qwen3 answers, 23 escaped both detectors. These categories describe selected misses only.

Refitting a score-only logistic calibration on the same 88 training-source answers gave matched Qwen3 F1 of .3600 for LettuceDetect and .4800 for HHEM, with Brier .1601 and .1526. The uncalibrated F1 ordering reversed after fitting. The raw AUROC difference on this small sample was +.0211 (−.0836 to +.1316), so a universal detector ranking would be unwarranted.

| Qwen3 shift policy | LettuceDetect decisions and errors | HHEM decisions and errors |
|---|---:|---:|
| 10% | 0 decisions, risk undefined | 78 decisions, 13 errors (16.67%) |
| 15% | 95 decisions, 14 errors (14.74%) | 96 decisions, 14 errors (14.58%) |
| 20% | 117 decisions, 22 errors (18.80%) | 118 decisions, 18 errors (15.25%) |
| 25% | 136 decisions, 32 errors (23.53%) | 136 decisions, 26 errors (19.12%) |

The original five-fold selection rule required at least ten decisions and a decision error within budget. The HHEM 10% policy exceeded its target on evaluation. A feasible training threshold does not guarantee the target after transfer. [Full transfer results](shift_transfer.json)

## 4. Does verbosity still matter?

The reviewers marked 150 of 200 detailed and 36 of 199 short answers unsupported. These prevalence rates are fixed by the labels. Changing the detector cannot change them. What changes is the ability to find those failures.

| Assigned condition | Gold positives | LettuceDetect caught | HHEM caught | Raw AUROC, LettuceDetect / HHEM |
|---|---:|---:|---:|---:|
| Qwen3 short | 24/100 | 4 | 4 | .770 / .779 |
| Qwen3 detailed | 90/100 | 55 | 27 | .688 / .734 |
| Mistral short | 12/99 | 0 | 1 | .808 / .791 |
| Mistral detailed | 60/100 | 27 | 12 | .868 / .743 |

The raw thresholds missed many short-answer errors even when ranking was useful. Detailed Qwen3 had high prevalence and was difficult to rank within the condition. Its ten supported examples limit precision.

**Exploratory check.** Restricting positive–negative pairs to the same generator and assigned style gave pair-weighted concordance .8027 vs. .7604. The HHEM difference narrowed to −.0423 (−.1003 to +.0117). This removes comparisons between conditions, where prevalence differs substantially. The largest observed gap favored LettuceDetect on Mistral detailed answers. The overall result does not establish a uniform within-group advantage.

## 5. Four calibrators per detector

Each detector had its own fit, thresholds and probabilities. The development procedure used the same 35 articles, five outer folds and four inner folds. A score-only logistic model uses the logit of the clipped detector score. Length adds log words. Generator adds a Mistral indicator. Combined adds both and their interactions with generator identity. Full-development models were locked before applying the policies to the reused confirmation labels. The policy grid ran from .50 to 1.00 in .01 steps.

| Model | Development Brier, L / H | Confirmation Brier, L / H | Confirmation F1, L / H | Confirmation ECE, L / H |
|---|---:|---:|---:|---:|
| Score | .1545 / .1904 | .1275 / .1723 | .8011 / .7422 | .0338 / .0857 |
| Length | .1415 / .1525 | .1156 / .1356 | .8370 / .8000 | .0446 / .0435 |
| Generator | .1541 / .1883 | .1266 / .1689 | .7989 / .7430 | .0526 / .0715 |
| Combined | .1389 / .1471 | .1125 / .1283 | .8274 / .7978 | .0512 / .0538 |

Lower Brier and ten-bin ECE are better. Brier measures squared probability error, which also depends on discrimination. It is not an isolated calibration measure.

- **LettuceDetect** had a combined minus score-only Brier difference of −.01507 (−.02622 to −.00420), an 11.8% relative reduction.
- **HHEM** had a difference of −.04395 (−.06123 to −.02721), a 25.5% relative reduction. Length alone accounted for most of this gain. Combined minus length was −.00729 (−.01356 to −.00123), compared with −.00316 (−.00783 to +.00141) for LettuceDetect.
- **Between detectors**, combined HHEM Brier remained .01584 higher (+.00588 to +.02632). Length-only had the highest F1 for both. Combined had the lowest Brier for both. Neither achieved its lowest ECE with the combined model.

The improvement with HHEM weakens an explanation based solely on having more token scores to maximize. Length can also signal how many claims were attempted or which prompt was used. These data do not establish a causal effect of adding words.

## 6. Selective abstention and practical availability

The later policies require at least ten decisions, at least five releases, at least 10% release coverage, and both decision error and unsupported share of releases at or below budget. Separate global and generator-by-actual-length rules were evaluated. A null cutoff means abstain. Values below are for the combined global model.

| Budget | Threshold L / H | Decision coverage L / H | Decision error L / H | Unsupported share of releases L / H |
|---|---:|---:|---:|---:|
| 10% | .84 / .81 | 52.13% / 52.88% | 6.73% / 6.16% | 8.08% / 5.83% |
| 15% | .72 / .74 | 74.69% / 67.92% | 7.72% / 8.49% | 9.26% / 7.80% |
| 20% | .56 / .56 | 93.73% / 92.98% | 13.37% / 15.90% | 13.40% / 14.65% |
| 25% | .50 / .50 | 100% / 100% | 15.79% / 18.80% | 15.91% / 17.76% |

At 15%, LettuceDetect flagged 136, deferred 101 and released 162. HHEM flagged 130, deferred 128 and released 141. Each made 23 incorrect decisions. HHEM released 11 unsupported answers vs. 15, while releasing 21 fewer answers overall. The release-error difference was −1.46 percentage points (−5.83 to +2.95). A safety advantage is uncertain. At a descriptive matched coverage of 299 decisions each, LettuceDetect made 23 errors and HHEM made 34. This last comparison ranks by confidence on the test cohort and is not a deployable threshold.

**Zero detailed Qwen3 releases.** LettuceDetect flagged 94 of 100 and deferred six. HHEM flagged 93 and deferred seven. Both withheld all ten supported detailed Qwen3 answers. Release error is undefined for this condition. For detailed Mistral, the release counts were 10 and eight.

Across four models, two threshold schemes and four budgets, 30 of 32 LettuceDetect configurations and 29 of 32 HHEM configurations passed overall. **Neither detector passed all four actual-length groups under any configuration.** The Qwen3 group above 25 words failed every policy for both detectors. It contains 107 answers, distinct from the 100 assigned detailed prompts.

## 7. Scope of the evidence

The main comparison was recorded before HHEM scoring. This is a retrospective robustness check on previously inspected labels. It adds a new detector, without adding independent questions or human judgments. The term “confirmation” identifies the original cohort. Intervals are percentile intervals from 5,000 paired question or article resamples, seed 42. Every draw keeps related answers together and uses fixed predictions and rules. The comparison does not include uncertainty from refitting or adjudication. Secondary contrasts are exploratory and unadjusted for multiple comparisons.

The old temporary grounding-review export was unavailable. The 88 calibration verdicts and 136 evaluation verdicts were recovered from the preserved analyses and checked against the respective original prediction records and refusal sets. All four original shift rules, the matched results, every development fold and all original confirmation decisions were reproduced. For the controlled cohorts, the original review exports and resolutions were checked. No new labels were assigned.

**Next experiment.** Freeze a claim-verification or revision strategy on development data. On fresh articles, audit whether it retains supported explanations while lowering unsupported releases at a matched release rate. Report the number of supported answers withheld in addition to error rates. Test retrieval separately. The live application and historical policies remain unchanged.

## 8. Reproduction and verification

This directory contains aggregate data and frozen policies only. [LettuceDetect](lettuce_models.json) and [HHEM](hhem_models.json) each have four separate multi-generator fits. The earlier shift fits are in [lettuce_shift.json](lettuce_shift.json) and [hhem_shift.json](hhem_shift.json). The [calibration summary](calibrated.json) includes matched-coverage diagnostics. The [raw summary](raw_metrics.json) includes paired error counts. The [paired results](paired.json) include all raw detector contrasts. CSV files contain overlapping groups, so avoid summing across groups.

To replot the aggregate data from the source checkout, use a Python environment with Matplotlib and NumPy. Run the tests in the live dependency environment.

```sh
python hhem_figure.py
.venv/bin/python -B -m unittest tests.test_hhem
```

For the full study use a **separate copy of the original research archive**, with its historical directory structure and provenance paths intact. The original scripts, matching raw inputs and label exports, hidden review mappings, frozen policies, prediction files, and length-study archives are required. The code checkout below is a subdirectory named Rag_Hall. The scripts use the working directory to locate the archive. The pinned live environment provides the detector and analysis dependencies. Inference used Apple Silicon MPS with float32. The download command needs network access. The scoring command uses local files only.

```sh
PY=Rag_Hall/.venv/bin/python
"$PY" -B Rag_Hall/hhem_snapshot.py
"$PY" -B Rag_Hall/hhem_predict.py --download
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$PY" -B Rag_Hall/hhem_predict.py --device mps --batch-size 8
"$PY" -B Rag_Hall/hhem_evaluate.py fit
"$PY" -B Rag_Hall/hhem_evaluate.py evaluate
"$PY" -B Rag_Hall/hhem_tables.py
"$PY" -B Rag_Hall/hhem_diagnostics.py
"$PY" -B Rag_Hall/hhem_audit.py
python Rag_Hall/hhem_figure.py
```

The downloader targets the exact file revisions and expected digests. This run obtained the weights by checksum-verified HTTP ranges after an interrupted transfer. The wrapper spot check was separate from ordinary inference. The original local run has already finished. To verify it without refitting or replacing files, run only the audit command. The before-and-after scan covers 608 historical files plus the new analysis plan. The audit independently recomputes ranking, average precision, F1, Brier score, within-condition comparisons and the counts of all 64 multi-generator policies.
