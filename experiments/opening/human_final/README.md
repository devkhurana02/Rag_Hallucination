# Opening verification and selective abstention

**Final human evaluation · 100 fresh questions · 200 drafts · 453 unique texts · 2 independent reviews**

Adaptive opening verification gave one more supported, complete and coherent answer than the previous extra-sentence verifier at the same coverage. This small difference is inconclusive. All 31 adaptive passes were bare answers. The earlier verifier provided eight passing explanations. For a task requesting a detailed response, the evidence favors retaining useful context over applying the new rule as the default.

![Human outcomes for each of the five methods at matched coverage](matched-outcomes.png)

## Question and design

Can verifying every opening claim and adapting the confidence threshold improve how many good answers reach users? The earlier verifier checks additional explanatory content and can fall back to a screened opening. The new policy also checks the opening sentence and its extracted claims. It rejects an answer if its opening fails. It checks subsequent content, allowing a shorter fallback, and increases the required estimated support from 72% to 84% for weaker signals. All filters and thresholds were fixed before human review.

Qwen3-1.7B and Mistral-7B-Instruct-v0.3 each received the same 100 questions, evidence passages and request for 70–100 words. Each question came from a separate SQuAD v1.1 training article screened against the earlier project samples. Only 31 fresh articles met the old wording filter. The new cohort includes 51 how-or-why and 49 what questions. Its two generators produced different median draft lengths, 78.5 and 58 words respectively. The comparison holds the evidence and prompts fixed. It cannot isolate model identity from the response characteristics it induces.

## Matched coverage

All methods returned 37 of 200 drafts (18.5%) and withheld 163. Each returned 13 Qwen3 and 24 Mistral answers. Each comparator retained previously accepted originals first, then filled its remaining quota using the preselected ordering. Extraction and revision applied only to eligible drafts. The quota controls how many answers each generator contributes. The questions and the text can differ.

| Strategy | Pass / 200 | Pass with useful detail / 200 | Unsupported / 37 | Complete / 37 | Coherent / 37 | Median words |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive opening verification | 31 (15.5%) | 0 | 5 (13.5%) | 36 | 35 | 16 |
| Extra-sentence verification | 30 (15.0%) | 8 | 6 (16.2%) | 36 | 33 | 22 |
| Quality-aware revision | 30 (15.0%) | 11 | 6 (16.2%) | 36 | 34 | 27 |
| First-sentence extraction | 30 (15.0%) | 6 | 5 (13.5%) | 35 | 33 | 17 |
| Confidence ranking | 22 (11.0%) | 6 | 14 (37.8%) | 35 | 29 | 35 |

A pass requires full support from the supplied passage, completeness and coherence. The primary endpoint is passes divided by all inputs, so an abstention earns zero. A passing explanation must also receive a useful-detail rating. The unsupported share uses only returns. Support, completeness and coherence can overlap. The one adaptive answer rated useful was unsupported. All 31 adaptive passes were rated bare. Both adaptive answers longer than the opening were unsupported, a sample of only two.

The 37 adaptive returns covered 28 unique questions. Twenty-four had at least one pass. For extra-sentence verification those counts were 32 and 25. The same question contributes twice when both generators answer it.

### Uncertainty in the comparisons

![Paired 95% intervals for changes in passing answers per input](paired-effects.png)

The table shows **adaptive minus comparator**, in percentage points with 95% paired percentile intervals. Positive values favor adaptive verification for passes. Negative values favor it for unsupported share. The first row's pass outcome is the pre-specified primary comparison.

| Comparator | Passes per input | Passing explanations per input | Unsupported share of returns |
|---|---:|---:|---:|
| Extra-sentence verification | +0.5 [−6.0, +7.0] | −4.0 [−6.5, −1.5] | −2.7 [−18.4, +12.6] |
| Quality-aware revision | +0.5 [−5.5, +6.5] | −5.5 [−9.0, −2.5] | −2.7 [−17.9, +12.4] |
| First-sentence extraction | +0.5 [−6.0, +7.0] | −3.0 [−5.5, −1.0] | 0.0 [−14.9, +14.4] |
| Confidence ranking | +4.5 [−2.0, +11.0] | −3.0 [−5.5, −1.0] | −24.3 [−42.3, −5.6] |

We resampled 100 articles with replacement 5,000 times, using seed 42. Resampling kept all methods and both generators together. The frozen decisions were held fixed, so a resample can contain unequal numbers of returns. Intervals for the primary outcome include zero against every comparator. The secondary evidence for fewer unsupported releases versus ranking is encouraging. No correction was applied for multiple comparisons. An observed zero for passing explanations cannot establish zero population probability.

### Where the one extra pass came from

Against the earlier verifier, both strategies abstained on 142 inputs. Both answered 16. Among those, the same ten texts yielded nine passes each and the six different texts yielded five passes each. On the 21 inputs unique to each strategy, adaptive produced 17 passes versus 16 for its comparator. The net change therefore came from selecting different drafts. At the individual input level, adaptive gained 18 passes and lost 17.

## Results at each strategy's own coverage

| Strategy | Returned / 200 | Unsupported / returned | Passes | Passing explanations |
|---|---:|---:|---:|---:|
| Adaptive | 37 (18.5%) | 5 (13.5%) | 31 | 0 |
| Extra-sentence verification | 152 (76.0%) | 34 (22.4%) | 108 | 16 |
| Quality-aware revision | 152 (76.0%) | 48 (31.6%) | 98 | 28 |
| First-sentence extraction | 171 (85.5%) | 35 (20.5%) | 122 | 7 |
| Confidence ranking | 152 (76.0%) | 109 (71.7%) | 41 | 21 |

Ranking borrows the quality-aware release count within each generator. These counts reflect distinct policy choices and illustrate the cost of stricter selection.

Of the 152 offers from extra-sentence verification, adaptive kept 29 unchanged, shortened eight and withheld 115. Of those withheld, 77 would have passed and 28 were unsupported. Shortening the eight removed one additional unsupported response while leaving the aggregate pass count at seven and removing four passing explanations. Overall, 28 of the 29 avoided unsupported returns came from abstention. The change in unsupported share was −8.9 percentage points (95% interval −19.2 to +3.1). Passes per input fell 38.5 points (−46.0 to −31.0).

### Why did so many answers disappear?

* Opening checks removed 103 of the 152 prior offers. Human reviewers judged 79 of these 103 standalone openings supported and 70 passed all three checks. Of the prior responses on these same inputs, 69 passed. Distinguish the exact opening from the potentially longer offer.
* In an exploratory breakdown, 34 rejections were attributable only to HHEM on a one- or two-sentence passage selected by lexical overlap. Reviewers supported 23 of these openings. Context omitted by the window is one possible explanation. This analysis cannot separate that mechanism from claim decomposition errors or detector mistakes.
* Confidence thresholds removed 12 more prior offers, eight of which passed. Of eight fallbacks to an opening, three followed a failed support check and five followed insufficient confidence in the longer response.
* The frozen verifier accepted 35 opening-only responses. One supported fallback merely restated the question, which illustrates why support alone is insufficient. None of the 37 adaptive returns met the requested length range.

### Does adapting the cutoff help?

| Rule after claim verification | Returns | Passes | Unsupported | Passing explanations |
|---|---:|---:|---:|---:|
| No confidence rule | 49 | 40 | 8 (16.3%) | 2 |
| Fixed 72% | 41 | 34 | 5 (12.2%) | 0 |
| Adaptive 72% or 84% | 37 | 31 | 5 (13.5%) | 0 |
| Fixed 84% | 32 | 28 | 3 (9.4%) | 0 |

The fixed 72% rule included all 37 adaptive returns unchanged plus four supported answers, three of which passed. Adaptive therefore withheld four supported answers without preventing any extra observed unsupported return versus fixed 72%. Compared with fixed 84%, adaptive released five additional answers, three passes and two errors. These small differences do not justify selecting a new production threshold from this test.

## Subgroups and review sensitivity

| Matched strategy | Qwen3 passes / 13 | Mistral passes / 24 | Qwen3 unsupported | Mistral unsupported |
|---|---:|---:|---:|---:|
| Adaptive | 11 | 20 | 1 | 4 |
| Extra-sentence verification | 11 | 19 | 2 | 4 |
| Quality-aware revision | 11 | 19 | 2 | 4 |
| First-sentence extraction | 11 | 19 | 1 | 4 |
| Confidence ranking | 4 | 18 | 9 | 5 |

Adaptive returned 19 of 102 how-or-why drafts with 18 passes and one unsupported answer. It returned 18 of 98 what drafts with 13 passes and four unsupported answers. Matching was by generator, so the question-family comparisons are descriptive.

Both independent forms covered the same 453 unique question, evidence and text combinations, including withheld openings. The two reviewers agreed on 1,677 of 1,812 ratings (92.55%). All 135 disagreements across 128 answers were resolved, preserving every prior agreement. Cohen’s κ was 0.851 for grounding, 0.792 for completeness, 0.891 for coherence and 0.776 for detail. Of 34 disputed grounding ratings, 30 adjudications matched reviewer B and four matched A. Under A's original scores, adaptive trailed extra-sentence verification 31 to 33. Under B's scores, it led 30 to 29. Both reviewers independently gave adaptive zero passing explanations.

## Research conclusion

For concise responses, first-sentence extraction remains a strong reference. For detailed responses, quality-aware revision produced the most passing explanations at equal coverage, with six unsupported answers against five for adaptive. The one-answer primary margin is uncertain and sensitive to reviewer judgments. Under its own thresholds adaptive was too restrictive to recommend as the default. Keep the thresholds frozen for reporting. The estimated adaptive unsupported share of 13.5% has a wide 95% interval of 3.1% to 26.3%. No error guarantee follows.

The task measures grounding in supplied passages. It does not establish external factual accuracy or performance under live retrieval. The calibrated probabilities were learned on earlier whole responses. This study tests downstream selection and revision, without establishing calibration of shortened responses.

## Evidence and reproduction

- [Matched outcomes and question counts](matched.csv) · [All policies and groups](outcomes.csv) · [Per-policy intervals](intervals.csv) · [Paired differences](paired.csv)
- [Changes in text and selected inputs](selection.csv) · [Gains and losses](tradeoffs.csv) · [Routing outcomes](transitions.csv) · [Opening checks](opening_diagnostics.csv)
- [Agreement intervals](agreement_intervals.csv) · [Adjudication counts](adjudications.csv) · [Separate reviewer results](sensitivity.csv)
- [Reproducibility audit](replay.json) · [Results across studies](study-summary.md)

For an archived run, execute the following from the parent of the repository. It expects the original private study files, local software environments and stored scores. The independent check rebuilds the response mapping from displayed text and verifies the resolution, all decision counts, paired comparisons and diagnostic tables. The full audit checks the original benchmark, matched shift, controlled development and confirmation, both detector cohorts and the earlier human review studies. It uses stored predictions and does not regenerate the answers.

```sh
export PYTHONPATH="$PWD/Rag_Hall"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY="$PWD/Rag_Hall/.venv/bin/python"
D=reports/opening/human-cab54f6d9254
"$PY" -B -P Rag_Hall/research_agreement.py "$D"
"$PY" -B -P Rag_Hall/opening_final.py "$D/final"
"$PY" -B -P Rag_Hall/research_audit.py
```

The initial scoring command was `"$PY" -B -P Rag_Hall/opening_human.py reports/opening/review/opening-A.json reports/opening/review/opening-B.json --resolved "$D/opening-resolved.json"`. It refuses to replace final results. The rendering script `Rag_Hall/opening_publication.py` takes an output directory and uses ReportLab with local Arial and Georgia fonts. The two standalone figures are available in vector PDF and 300 dpi PNG format. Shared results contain no raw annotations, private identifiers or answer texts.
