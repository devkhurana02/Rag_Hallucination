# Results · what transfers when the generator changes?

[Study design](EXPERIMENTS.md) · [Metric definitions](METHODOLOGY.md) · [Verification record](VERIFICATION.md)

[Cross-study summary](../experiments/opening/human_final/study-summary.md) · [Final five-strategy comparison](../experiments/opening/human_final/README.md) · [Download the report](../experiments/opening/human_final/opening-evaluation.pdf)

The question with the clearest answer is whether a lower average probability error implies a useful release policy for every group. On fresh questions the combined calibrator had the lowest Brier score, yet its 15% global rule released **zero of 100 detailed Qwen3 drafts**.

All historical estimates come from the original experiments. The [verification record](VERIFICATION.md) distinguishes new runs, replayed calculations and archived results. The figures are new renders of these measurements. The browser timings are new observations.

## 1 · Official RAGTruth QA test

![Confusion matrix, ROC and precision–recall curves](results/benchmark.png)

The fixed English base detector scored 900 answers from 150 sources. Rows are gold verdicts. There were 113 true positives, 72 false positives, 47 false negatives and 668 true negatives. Accuracy was **781/900 = 86.78%**. With 740 negatives, an always-supported rule would already achieve 82.22% accuracy while missing every positive.

| Native response metric | Estimate | 95% source bootstrap |
|---|---:|---:|
| Precision | 0.6108 | 0.525–0.700 |
| Recall | 0.7063 | 0.625–0.782 |
| F1 | 0.6551 | 0.582–0.724 |
| AUROC | 0.9013 | 0.869–0.930 |

The curves sweep thresholds on the maximum answer token probability. Dashed references are chance ranking and positive prevalence. Average precision was 0.7202. Pooling character overlap gave precision 0.6295, recall 0.6054 and F1 0.6172. All offsets aligned. Maximum input length was 1,075 tokens. The 2,000 percentile bootstrap draws sampled whole questions with seed 42. Several original generators have very few positives, making their individual estimates unstable. RAGTruth is also a documented detector training resource.

## 2 · Matched generator shift

![Native detection and the effect of Qwen3 calibration](results/shift.png)

After removing 14 Qwen3 refusals and the corresponding original groups, 136 questions retained six original answers each and one Qwen3 answer. Native decisions use token classes. Calibrated decisions use a 0.5 cutoff before abstention. Raw probability metrics treat the maximum as a diagnostic estimate.

| Evaluation | N | Precision | Recall | F1 | AUROC | ECE ↓ | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original six, raw | 816 | .6375 | .6939 | .6645 | .9031 | .0859 | .1010 |
| Original six, Qwen3 fit transferred | 816 | .3851 | .9116 | .5414 | .9031 | .3154 | .1954 |
| Qwen3, raw | 136 | .7143 | .1667 | .2703 | .7063 | .1827 | .1838 |
| Qwen3, calibrated | 136 | .4500 | .3000 | .3600 | .7063 | .0964 | .1601 |

Native Qwen3 character F1 was .2504. Relative to the original pool, answer F1 changed by −.3942 (95% interval −.6057 to −.1933) and AUROC by −.1968 (−.3187 to −.0823). The paired question bootstrap used 2,000 draws with the calibration fit fixed. Qwen3 calibration reduced observed Brier by .0237, but the difference interval ran from −.0655 to +.0157. The ECE difference interval also crossed zero. Transferring the same fit back to the original six made both estimates worse.

<details>
<summary>Why the study moved to controlled verbosity</summary>

Median original versus Qwen3 length was 104.5 versus 18 words. No same-question pair matched word count exactly. A 1.25× tolerance retained just three sources. Within each arm, restricting positive–negative pairs to a 1.25× word ratio gave concordance .886 versus .678. This diagnostic still compares different length populations.

| Raw pooling method | Qwen3 AUROC | F1 after separate calibration |
|---|---:|---:|
| Maximum | .7063 | .3600 |
| Mean | .6950 | .3673 |
| Top three mean | .7129 | .3922 |
| Top tenth mean | .7035 | .4000 |
| Fraction over .5 | .5733 | .2703 |

Top three versus maximum AUROC changed by +.0066 (−.0070 to +.0209). These exploratory comparisons on reused data did not justify changing the live aggregator. See [length_study.py](../length_study.py).

In a separate 32-question, 128-answer prompt pilot, Qwen3 had 7 unsupported short and 29 unsupported detailed answers. Mistral had 1 and 23. Applying a Qwen3 score-only rule yielded 9 errors in 83 decisions. Adding log words and length-specific thresholds produced 16 errors in 110 decisions and **no detailed releases**. Higher coverage can come from more flags.

</details>

## 3 · Reliability and abstention

![Ten-bin reliability on the confirmatory set and risk on the shifted sample](results/reliability.png)

**Left** — each nonempty confirmation bin plots the average estimated probability against the observed positive share. The diagonal is equality. Bin counts vary. The two curves compare frozen score-only and combined models on 399 responses.

**Right** — for 136 matched Qwen3 answers, sweep confidence from .50 to 1.00 in .01 steps and plot both kinds of error divided by classified answers against the fraction classified. Omit undefined zero-coverage risk. The sweep describes the test sample. The operating points below were selected on 88 calibration answers.

| Live policy | Decisions | Errors | Coverage | Abstention | Risk with 95% Wilson interval |
|---|---:|---:|---:|---:|---|
| 10% | 0 | 0 | 0% | 100% | Undefined |
| 15% | 95 | 14 | 69.9% | 30.1% | 14.7% (9.0–23.2%) |
| 20% | 117 | 22 | 86.0% | 14.0% | 18.8% (12.8–26.8%) |
| 25% | 136 | 32 | 100% | 0% | 23.5% (17.2–31.3%) |

These are supplied-evidence results. Each nonzero interval extends beyond its target. The 15% policy flagged two of the 25 native misses, deferred 12 and released 11. Descriptive coding found eight changes of scope or relation, seven added details or inferences, six altered procedures or quantities and four conflicts. All four conflicts passed the 15% filter. This follow-up reused an inspected dataset.

## 4 · Frozen confirmation

![Brier scores and decisions by generator and assigned style](results/confirmation.png)

| Model | Development Brier → confirmation | ECE | F1 at .50 |
|---|---:|---:|---:|
| Score | .1545 → .1275 | .0407 → .0338 | .7775 → .8011 |
| Length | .1415 → .1156 | .0326 → .0446 | .7990 → .8370 |
| Generator | .1541 → .1266 | .0275 → .0526 | .7747 → .7989 |
| Combined | .1389 → .1125 | .0453 → .0512 | .7949 → .8274 |

Development uses article-held-out predictions on 400 answers. Confirmation uses 399 substantive answers after one short Mistral refusal. Absolute changes also reflect different source splits and case mix. Compare models **within** each column's cohort.

The prespecified difference in mean squared probability error, combined minus score-only, was **−0.01507** (95% interval **−0.02622 to −0.00420**). A paired bootstrap resampled 100 articles 5,000 times with seed 42. Combined minus length was −.00316 (−.00783 to +.00141). The additional benefit over length alone remains uncertain. Length had the highest F1, while score-only had the lowest ECE.

| Combined global budget | Decision coverage | Decision error | Unsupported share of releases | Actual-length groups passing |
|---|---:|---:|---:|---:|
| 10% | 52.13% | 6.73% | 8.08% | 1/4 |
| 15% | 74.69% | 7.72% | 9.26% | 3/4 |
| 20% | 93.73% | 13.37% | 13.40% | 3/4 |
| 25% | 100% | 15.79% | 15.91% | 3/4 |

The stacked bars count **assigned styles** at the 15% global cutoff of .72. The policy made 298 decisions (136 flags and 162 releases), committed 23 errors and deferred 101 answers (25.31%). Fifteen releases were unsupported. Only 40.60% of all drafts qualified for release. Of the 100 detailed Qwen3 drafts, 94 were flagged and six deferred. Their release error is undefined.

Across four models, four budgets and two threshold schemes, **0/32** passed all four generator-by-actual-length groups. These groups use a 25-word boundary. [All 832 rows](../experiments/comparison.csv) include both studies and overlapping reporting groups. Avoid adding counts across groups.

## 5 · Probability distributions and error locations

![Observed class counts by probability bin](results/distribution.png)

The histogram stacks observed labels in ten equal-width probability intervals for the same 399 answers. The combined model concentrates more predictions near the extremes. A wrong answer in a low-risk bin can still pass the release rule. Counts depend on this study's prevalence of 186/399.

| Prompt | Unsupported | Marked clause units | First marked sentence after the opener |
|---|---:|---:|---:|
| Qwen3 short | 24/100 | 26/133 | 0 |
| Qwen3 detailed | 90/100 | 245/635 | 56 |
| Mistral short | 12/99 | 14/158 | 1 |
| Mistral detailed | 60/100 | 107/513 | 39 |

Both generators failed on 57 of the same detailed questions. Qwen3 alone failed on 33 and Mistral alone on three. The 30-point gap had an exploratory paired interval of 20 to 40 points. A clause counts if a non-space character overlaps a human span. Automated units approximate propositions, and longer answers contribute more units. [Claim summaries](../experiments/claim_summary.json) · [Segmentation](../claim_analysis.py)

## 6 · Local latency

![Observed browser elapsed times and cumulative completed scores](results/latency.png)

Two Chrome sessions submitted 17 convenience queries. Ten reached scoring, six stopped at retrieval and one produced a refusal. For the ten scored queries the median was **8.27 seconds** (range 6.94–16.06). The timer ran from just before clicking to the first poll showing the current question, verification record and evidence. Polls were approximately 650 ms apart with capture overhead on the first query. These are end-to-end observations including loading, rendering and local contention. They cannot isolate model inference or predict production throughput. [Individual timings](../experiments/browser.json)

## 7 · Detector comparison and revision

The [independent HHEM implementation](../experiments/hhem/README.md) scored 2,078 existing responses. On the 399 substantive confirmation answers, the AUROC difference for HHEM minus LettuceDetect was −0.0715 (paired 95% interval −0.1123 to −0.0328). Both detectors missed 92 of the 186 unsupported answers at their native thresholds. This retrospective analysis reused the original labels and both detectors have a documented connection to RAGTruth training data.

Human review of [selective deletion](../experiments/revision/human_final/README.md) showed that editing repaired some drafts. On fresh cohorts, [quality-aware revision](../experiments/quality/human_final/README.md) retained more useful explanations than first-sentence extraction, while [checking extra sentences](../experiments/claim_verify/human_final/README.md) improved the number of passing answers relative to quality-aware revision. Each study used a different release quota. The latter analysis used the [corrected splitter](../experiments/claim_verify/correction.md).

## 8 · Opening verification and adaptive abstention

The final study required support, completeness and coherence for a pass. The primary comparison used all 200 inputs, counting abstentions as zero. At a matched quota of 37 returns, adaptive verification gave 31 passes and the previous verifier gave 30. The difference was +0.5 percentage points with a paired 95% interval from −6.0 to +7.0. There was no clear primary improvement. Passing explanations fell from eight to zero.

![Paired pass-rate differences by comparator](../experiments/opening/human_final/paired-effects.png)

At their original coverage levels, the previous verifier returned 152 answers including 108 passes. Adaptive verification returned 37 including 31 passes. Of 29 fewer unsupported returns, 28 came from abstention and one from shortening an answer. All four responses withheld by adaptive verification relative to a fixed 72% cutoff were supported. The sample is too small to establish a safe threshold.

[Detailed outcomes](../experiments/opening/human_final/outcomes.csv) · [Paired intervals](../experiments/opening/human_final/paired.csv) · [Opening diagnostics](../experiments/opening/human_final/opening_diagnostics.csv) · [Review agreement](../experiments/opening/human_final/agreement_intervals.csv)

## Regenerate the six original figures

From the root with the [figure environment](REPRODUCIBILITY.md) run `python experiments/figures.py`. The first five figures read [summary.json](../experiments/summary.json), the last reads [browser.json](../experiments/browser.json). The [archive reducer](../experiments/summarize_archive.py) checks native AUROC and all four confirmation Brier scores against row-level predictions before exporting plot inputs. Figures can be rebuilt without labels. Re-estimating the human-reviewed studies requires the original private records or new review.
