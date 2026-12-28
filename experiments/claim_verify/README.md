# Claim verification with opening-sentence fallback

**Exploratory automated comparison · Independent human ratings pending**

The previous quality-aware method proposed 84 additional sentences. The new policy kept **17**, returned the independently checked opening in **64** cases and withheld **3** edits whose opening did not pass. These are decisions made by the system. The human evaluation will establish how often they helped.

### Correction before review

The first splitter copied a worked example into 72 of 84 outputs. The example was absent from the study data. That invalid run was archived. Its three retained extensions are excluded from this comparison. The corrected prompt used no example. The example appeared in 0 corrected outputs. The program excluded 11 repeated opening statements from the additional claims. All drafts, thresholds and detectors stayed fixed. Because the prompt was revised after inspecting automatic outputs, treat these results as exploratory. See the [correction note](correction.md).

## Four strategies on the same drafts

Each strategy returned 142 of 200 answers (71.0%) after matching counts separately for each generator. The methods may answer different questions. The natural counts use all eligible revisions before matching. Confidence ranking uses the previous quality-aware count as its natural quota.

| Strategy | Natural returns | Matched Qwen3 | Matched Mistral | Matched extensions | Median words |
|---|---:|---:|---:|---:|---:|
| Claim verification | 142 | 74 | 68 | 17 | 22.0 |
| Quality-aware revision | 145 | 74 | 68 | 82 | 35.0 |
| First sentence | 158 | 74 | 68 | 0 | 21.0 |
| Confidence ranking | 145 | 74 | 68 | 0 | 76.0 |

All methods preserve 12 original releases. Explicit refusals (0) remain withheld. 0 drafts reached the token cap. The extension column counts two-sentence edits, excluding unmodified drafts.

At matched coverage, verification and first-sentence extraction returned answers for 133 of the same inputs. The wording was identical for 119 pairs and different for only 14. The overall methods can differ both in what they say and in which inputs they answer. The natural comparison includes every fallback on the same draft, including those dropped to match coverage.

Applying the original length-aware confidence rule to edited answers separately would return 97 answers with verification, 57 with prior quality-aware revision and 124 with extraction. This sensitivity analysis uses unmatched counts.

## What changed on the same inputs

| Generator | Extensions proposed | Kept | Fell back | Opening failed | Opening only from the start |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 54 | 11 | 42 | 1 | 21 |
| Mistral-7B-Instruct-v0.3 | 30 | 6 | 22 | 2 | 28 |
| Both | 84 | 17 | 64 | 3 | 49 |

Qwen3 produced 195 diagnostic claims. 69 extra sentences yielded multiple distinct claims. 2 yielded no valid list. Of the diagnostic claims, 95 passed the full and local evidence checks. 45 extra sentences passed their own detector checks but contained a proposed claim that failed a check. In **42** cases the opening, intact extra sentence and decomposition safeguards all passed, so the separate claim check alone triggered fallback.

### Reasons for rejecting extensions

Counts are per proposed sentence and may overlap. They include checks on proposals whose openings were withheld.

| Check | Sentences flagged |
|---|---:|
| Claim against local evidence (HHEM) | 57 |
| Claim against the passage (HHEM) | 34 |
| Limited overlap with local evidence | 21 |
| Intact extra sentence (HHEM) | 18 |
| Claim against the passage (LettuceDetect) | 7 |
| Claim with no shared content words | 2 |
| Intact extra sentence (LettuceDetect) | 2 |
| No valid claim list | 2 |
| Missing content words | 1 |
| Possible unsplit compound | 1 |
| Changed polarity or modality | 1 |

## Interpretation and limits

Only the original, an exact opening or an exact two-sentence extract can be released. The splitter receives the two sentences without the passage. Each proposed claim must pass HHEM on the full passage and on a one- or two-sentence evidence window, plus LettuceDetect on the full passage. The untouched extra sentence is checked separately to limit damage from omissions during splitting. An unchecked opening is never used as a fallback.

A failed check can reflect a missed paraphrase, a poor local window or an incorrect decomposition. A pass can miss unsupported material. Some split statements were fragments or repeated information. The same Qwen3 checkpoint generated half of the drafts and split both generators’ edits. The detectors are reused across stages. These dependencies and lexical safeguards make independent human judgments important. The original 15% release setting does not guarantee a 15% error rate for these edits.

## Sample and review

The study used 100 fresh SQuAD v1.1 how or why questions from 100 unused training articles, screened against 332 earlier controlled questions and 989 RAGTruth sources. 92 contexts met the previous 110–205 word limit. 8 had 90–109 words. The generators received identical passages and detailed prompts. Freshness is relative to the project archive.

The 479 original and edited versions reduced to **427 distinct answers per reviewer**. Fallback uses an existing opening, so it introduces no duplicate review burden. Related versions are separated by at least 59 positions. The two offline forms use different IDs and orders, with model names, policies and predictions hidden.

The primary endpoint is the number of supported, complete and coherent returns per 200 inputs. The secondary endpoint also requires useful detail. Unsupported share uses returned answers as its denominator. Reviewers must complete both forms and adjudicate disagreements before policy accuracy or statistical comparisons are reported.

[Coverage by generator](coverage.csv) · [Paired overlap](overlap.csv) · [Verification summary](summary.json) · [Study protocol](protocol.md) · [Reproduction](reproduce.md)
