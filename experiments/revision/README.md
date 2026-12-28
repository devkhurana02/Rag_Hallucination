# Can a withheld answer be salvaged by deleting suspect claims?

**Selective deletion recovered 19 of 237 withheld answers on the reused confirmation set.** The system released 181 of 399 answers instead of 162 at the frozen 15% setting. Among those 19 additions, 16 originally contained a human-marked error. The edit removed all marked text from 14 of them. The two remaining errors were single words that overstated the evidence.

**The strongest result concerns availability.** The overall share of releases containing an original mark moved from 9.26% to 9.39%. The experiment does not demonstrate lower risk or preservation of answer quality. The simpler clean-prefix strategy released 14 more answers than selective deletion with a similar observed rate of remaining marks.

![Added answers, marked text and generator differences](revision.png)

[Protocol](protocol.md) · [Clause addendum](clause_addendum.md) · [Reproduction](reproduce.md) · [Overall results](overall.csv) · [Subgroups](subgroups.csv) · [Paired intervals](intervals.csv)

## How to read the results

The previous human reviews identify specific unsupported text in **original answers**. For each deletion, we trace surviving text back to original Unicode offsets. Any retained non-whitespace character from a marked span counts as a residual error, even for a partially deleted span. Unchanged releases keep their original verdicts. Removing every mark can still change meaning, discard the answer or leave a broken reference. All revised error rates below use this **retained-mark proxy**. Fresh human assessment of revised answers is pending.

Coverage is the fraction of substantive inputs that receive an answer. Flags and abstentions both withhold an answer. Risk is the share of released answers with at least one residual mark. A group with no releases has undefined risk. The budget identifies the original threshold setting. Neither its calibration nor the constraint on original classification errors is guaranteed to transfer to edited text.

## What the experiment ran

1. Preserve every release from the frozen LettuceDetect policy. Attempt revision only for withheld answers. Keep the evidence, question and original response fixed. The experiment performs extractive deletion without generating new facts.
2. Split text into sentence groups and approximate clauses. Map archived LettuceDetect positive token spans to the clauses. Check each sentence against the full evidence with HHEM-2.1-Open. Mark a sentence suspect if any of its clauses has a LettuceDetect flag or HHEM gives it an unsupported score of at least 0.5. A sentence may contain several claims. The segmentation is heuristic.
3. The primary method requires an unflagged opening, deletes suspect sentences and skips obvious dependent continuations after a gap. A candidate must be shorter and end in a complete sentence. The controls keep a clean prefix, try a narrower clause cut or take only the first sentence. The clause extension was added during inference before scoring edits.
4. Verify the whole candidate again. LettuceDetect uses the question and evidence. HHEM uses evidence and answer. Require both native checks to pass and the original release policy to accept the new text. Recalculate word count in the frozen combined calibrator. No thresholds were fitted to revisions.
5. Lock candidate scores and actions before joining the original reviews. Use the original refusal exclusions. The study is retrospective. Prior analyses of the same answers motivated this design.

The pipeline processed 2,078 inputs, 7,747 sentence groups and 10,386 approximate clauses. It checked 1,086 distinct proposed answers across all strategies and budgets. Identical HHEM prompts reuse verified scores. The original model and review files were preserved. No live policy changed.

## Primary comparison

The 399 substantive answers come from 100 questions with the same evidence for Qwen3 and Mistral, each prompted for short and detailed answers. A Mistral short refusal is excluded. The frozen combined model uses the detector score, length, generator and interactions. The global 15% rule requires confidence of at least 0.72 in a supported classification.

| Strategy | Released | Coverage | With marks | Risk | With marks among additions |
|---|---:|---:|---:|---:|---:|
| Frozen original | 162 | 40.60% | 15 | 9.26% | — |
| Selective deletion | 181 | 45.36% | 17 | 9.39% | 2/19 |
| Clean prefix before first suspect sentence | 195 | 48.87% | 18 | 9.23% | 3/33 |
| Prefix with trailing clause trim | 195 | 48.87% | 20 | 10.26% | 5/33 |
| First sentence with the same final checks | 275 | 68.92% | 31 | 11.27% | 16/113 |
| Selective deletion scored at original length | 167 | 41.85% | 15 | 8.98% | 0/5 |

The coverage increase was **4.76 percentage points** with a paired 95% bootstrap interval of **2.75 to 6.80**. The change in released risk was **+0.13 points** with an interval of **−1.15 to +1.74**. The number released without an original mark rose from 147 to 164. Among the new releases alone, 2/19 retained a mark, or 10.53% with a wide 95% interval of 0 to 27.27%. These data cannot certify the 15% target for edits.

Intervals use 5,000 paired bootstrap draws by article with seed 42, holding the policies fixed. The benchmark uses question clusters. Comparisons beyond the main endpoint are exploratory. Bootstrap ranges represent sampling variation under the retained-mark definition and omit uncertainty from reannotation, model fitting and study design.

### What produced the change?

- **Selection versus editing.** Releasing the very same 181 originals without edits would expose 31 marked answers. Editing brings that to 17. A stronger alternative of taking the lowest-risk 181 originals would expose 20. Against this ranked comparison the difference is −1.66 points, with a 95% interval from −4.28 to +0.85. A benefit over confidence ranking at equal coverage remains uncertain. Rankings are fixed at the matched full-sample count for resampling.
- **Length dependence.** Fourteen of the 19 releases disappear if the edited text keeps the original word count in the calibrator. All five Qwen3 additions depend on the update. This diagnostic isolates the effect of the length feature on acceptance. A shorter input can receive better predicted support without a corresponding improvement in usefulness.
- **Content loss.** The median answer shrank from 80 to 24 words. The 19 edits kept 438 of 1,452 words, including 436 of the 1,075 words that had no original mark. On these same 19 answers, the first-sentence and clean-prefix controls retained 375 unmarked words each with the same two residual errors. Selective deletion preserved 61 additional unmarked words across four multi-sentence cases. The other 15 reduced to the first sentence. Unmarked words are an imperfect measure of useful information. [Paired content counts](shared_edits.csv)
- **Clause editing.** A narrower cut was proposed in eight confirmation answers and passed in four at 15%. The other candidates used the prefix rule when no clause cut applied. The clause arm released the same total as the prefix arm with two more marked releases. This small comparison gives little evidence for adding the extra complexity.

### Why did most answers stay withheld?

Of 237 withheld answers, 46 were single sentences, 33 had a suspect opening, and 72 had no local trigger. The other 86 yielded candidates. Three failed a detector recheck and 64 failed the final calibrated gate. Of the 19 releases, 16 had previously been flagged and three had been abstentions. Only two of 27 originally marked spans survived. The pipeline leaves the 15 original erroneous releases untouched by design. [Decision counts](funnel.csv)

Across all 990 sentence groups in the confirmation set, the combined trigger caught 151 of 338 marked groups (44.7% recall) and 151 of its 219 alerts overlapped a mark (68.9% precision). It caught 24 of 88 marked openings and 127 of 250 marked later groups. Single-sentence checks can lose the context needed to resolve pronouns. Splitting at punctuation followed by a closing quotation mark moved two Qwen3 marks into later sentences. This explains the 97 unmarked openings among 150 unsupported detailed answers here compared with 95 in the earlier analysis. No gold verdict changed. [Localization](localization.csv)

## Generator and prompt differences

| Assigned prompt | Original releases | After selective deletion | Added | Marked additions |
|---|---:|---:|---:|---:|
| Qwen3 short | 63/100 | 63/100 | 0 | — |
| Qwen3 detailed | 0/100 | 5/100 | 5 | 1/5 |
| Mistral short | 89/99 | 89/99 | 0 | — |
| Mistral detailed | 10/100 | 24/100 | 14 | 1/14 |

Every added release came from a detailed prompt. Median length fell from 81 to 14 words in the Qwen3 additions and from 73 to 26.5 in Mistral. The assigned prompt identifies where an answer came from. An edited response may no longer satisfy a request for detail.

Qwen3 had 58 proposed detailed edits. The frozen policy withheld 51 after the detector checks and the detectors rejected two. Mistral had 28 proposed edits, with 13 withheld by the final policy and one rejected at recheck. Among the five Qwen3 releases, one retained a mark. The observed 20% exceeds the 15% setting and the denominator is small. The availability gap persists.

## Sensitivity to the original policy setting

| Budget | Original releases | Revised releases | Original risk | Revised risk | Marked additions |
|---|---:|---:|---:|---:|---:|
| 10% | 99 | 108 | 8.08% | 7.41% | 0/9 |
| 15% | 162 | 181 | 9.26% | 9.39% | 2/19 |
| 20% | 209 | 239 | 13.40% | 13.81% | 5/30 |
| 25% | 220 | 259 | 15.91% | 16.60% | 8/39 |

These are separate applications of fixed thresholds to the same answers. The incremental pool becomes riskier at more permissive settings. Zero observed marks in nine additions at 10% provides limited evidence.

## Transfer across the archived datasets

| Cohort | Eligible | Original releases | Revised releases | Original risk | Revised risk |
|---|---:|---:|---:|---:|---:|
| RAGTruth QA, original six generators | 900 | 715 | 850 | 6.57% | 7.18% |
| Qwen3 shift calibration | 88 | 62 | 62 | 12.90% | 12.90% |
| Qwen3 shift evaluation | 136 | 85 | 86 | 12.94% | 12.79–13.95% |
| Two-generator pilot | 128 | 51 | 57 | 9.80% | 10.53% |
| Two-generator development | 400 | 140 | 165 | 13.57% | 13.33% |
| Reused confirmation | 399 | 162 | 181 | 9.26% | 9.39% |

The six original generators use the native LettuceDetect flag because the combined model was fitted for Qwen3 and Mistral. Shift uses its own frozen 15% rule. The original shift annotation export was unavailable, so the one edited unsupported shift evaluation response is counted both ways. Twenty-six shift refusals and one confirmation refusal were excluded from evaluation. The shift and original benchmark share sources. Development uses the full fitted model in sample, unlike its earlier out-of-fold analysis. These rows should not be pooled or treated as independent replications.

## Implications for the project

The clean prefix deserves a place in the next comparison. It released more answers than selective deletion with similar proxy risk. First-sentence shortening achieved the widest coverage, with 16 marked additions and no guarantee that it still addressed the question. Neither result supports a claim of superior human-rated quality.

Both residual errors in the primary edits came from intensified wording. A phrase meaning low became **very low**, and an unspecified number became a **high number**. Other unmarked edits included a generic opening that omitted the requested explanation and an answer followed by a refusal. A gate that checks factual grounding alone can miss both problems.

**Keep the live policy unchanged.** Have two reviewers assess the 42 unique blinded items covering all 19 primary edits, their unedited sources and their first-sentence controls. A comparison of whole strategies would also need reviews of their additional releases. For a prospective study, define success as an answer that is grounded, coherent and sufficiently complete. Fit any revised-answer gate on separate reviewed development edits, predefine the operating point, and test it once on new questions.
