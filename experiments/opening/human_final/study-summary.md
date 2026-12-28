# Research findings across the project

The studies address three questions. Does the detector transfer to new generators? Does calibration improve probability estimates and answer availability? Can selective revision preserve useful explanations? The evidence supports a distinction between estimating risk, deciding whether to return an answer, and delivering a useful response.

## 1. Detection under generator shift

On the official RAGTruth QA test, LettuceDetect achieved response F1 of 0.655 and AUROC of 0.901 across 900 answers from 150 sources. Character overlap F1 was 0.617. The separate Vectara HHEM detector achieved response F1 of 0.600 and AUROC of 0.851 on those answers.

The initial matched shift comparison used 136 questions after excluding refusals. LettuceDetect response F1 was 0.6645 on the 816 original responses and 0.2703 on the 136 Qwen3 responses. The paired difference was −0.3942 (95% interval −0.6057 to −0.1933). HHEM also showed lower observed F1 on the Qwen3 sample, 0.167 against 0.614 on the original responses. The samples differed in length and content. Treat these as observed shifts. The paired design holds the question and evidence constant but cannot isolate all causes.

## 2. Better probability estimates can coexist with very low availability

A 128-response pilot motivated the controlled comparison. Development used 400 answers. Four frozen calibrators were applied to 399 substantive confirmatory answers on 100 fresh articles, excluding one refusal. The table compares the same confirmatory inputs across models.

| Features | Brier error | Expected calibration error | F1 at 0.5 |
|---|---:|---:|---:|
| Score | 0.1275 | 0.0338 | 0.8011 |
| Score and length | 0.1156 | 0.0446 | 0.8370 |
| Score and generator | 0.1266 | 0.0526 | 0.7989 |
| Score, length, generator and interactions | 0.1125 | 0.0512 | 0.8274 |

The combined fit reduced mean squared probability error by 0.0151 versus score alone (combined minus score, 95% interval −0.0262 to −0.0042). Its advantage over adding length alone was uncertain (−0.0032, interval −0.0078 to +0.0014). The score-only model had the smallest expected calibration error. Model preferences depend on the metric.

At the 15% global target the combined policy made 298 decisions, including 136 flags and 162 releases. It abstained 101 times. The decision error was 23/298 and the unsupported share of releases was 15/162. Of 100 detailed Qwen3 drafts, 94 were flagged and six deferred. No answer was released in that group, so its release risk is undefined. The combined global policy met the empirical criteria in three of four generator-by-actual-length groups at this target. None of the 32 configurations met them in all four groups.

Detailed prompts produced more answers with unsupported content than short prompts in this study. Qwen3 had 90/100 versus 24/100, and Mistral had 60/100 versus 12/99. For detailed prompts the first human-marked issue appeared after the opening sentence on 56 Qwen3 and 39 Mistral answers. The results motivated checking both openings and additional content.

## 3. Revision, coverage and explanation quality

Each row below describes a separate cohort or subset. Compare strategies horizontally within each row. Question composition, the number of strategies and release quotas changed across rounds. Counts cannot establish improvement from one study to the next.

| Adjudicated study | Evaluation set | Passes | Passes with useful detail |
|---|---|---|---|
| Early selective revision | 19 selected revision cases from confirmation | Original 3, selective 12, first sentence 13 | Original 3, selective 2, first sentence 0 |
| Quality-aware revision | 147 returns per strategy from 200 drafts | Quality 73, first 101, ranking 34 | Quality 33, first 9, ranking 26 |
| Extra-sentence verification | 142 returns per strategy from 200 drafts | Verified 91, quality 71, first 95, ranking 33 | Verified 14, quality 28, first 8, ranking 24 |
| Opening verification | 37 returns per strategy from 200 drafts | Adaptive 31, verified 30, quality 30, first 30, ranking 22 | Adaptive 0, verified 8, quality 11, first 6, ranking 6 |

A pass requires support, completeness and coherence. The fourth rating measures useful explanatory detail. The extra-sentence results use the corrected, example-free splitter after a demonstration-copy problem was discovered. That corrected analysis is exploratory. The opening study fixed its rules and pre-specified its primary comparison on fresh questions before collecting outcomes.

## Interpretation for the paper

The most defensible central claim is that **average probability error, subgroup answer availability and explanatory usefulness must be evaluated together**. A calibrated policy can return nothing in one condition. Stricter verification can also withhold many supported answers. For the final five-way comparison, 28 of 29 avoided unsupported answers relative to the earlier verifier at natural coverage came from withholding the entire answer. At matched coverage the primary gain was one answer and uncertain. Both independent reviews found zero useful explanations that passed the adaptive policy's full evaluation.

The experiments assess support against supplied evidence. The application separately demonstrates live retrieval. The results do not establish a universal error bound or performance with new retrieval systems. Subgroup, diagnostic and sensitivity analyses are secondary. The study did not change the live policy or choose new thresholds from the final evaluation.

## Audit and evidence

The [replay record](replay.json) covers 428 previous report files and 229 files protected by the opening-study manifest. The local audit passed 95 research tests and 10 application or aggregate tests. It recomputed benchmark and shift estimates, development fits, confirmatory predictions, the primary interval, and earlier revision analyses. It also checked the six paired detector cohorts and all 64 detector-policy configurations. The [final human report](README.md) describes the additional adjudication audit. The replay used saved model outputs. No new generation, inference, reviewer ratings or threshold searches on the adjudicated opening set were needed.

The aggregate evidence tables include [detector metrics](project-detectors.csv), [development and confirmation](project-calibration.csv), [the early revision analysis](project-revision.csv), [quality-aware evaluation](project-quality.csv), [corrected extra-sentence verification](project-verified.csv) and [the final matched comparison](matched.csv).
