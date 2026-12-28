# Quality-aware revision on fresh questions

**Status** · Generation, automated checks, policy comparison and blinded review packaging are complete. Human verdicts are pending.

The quality-aware strategy would release **147 of 200 answers (73.5%)**. Keeping just the first sentence would release **172 (86.0%)** before matching. The comparison gives all three methods the same number of releases per generator. At equal coverage the median answer length was 34 words for quality-aware revision, 20 for first-sentence extraction and 75 for confidence ranking. Reviewers will establish how often the retained words actually help.

![Availability and length comparison](availability.png)

[Study plan](protocol.md) · [Release counts](coverage.csv) · [Paired overlap](overlap.csv) · [Candidate audit](summary.json) · [Reproduction guide](reproduce.md)

## What changed

In the previous human evaluation, only four of 19 matched pairs differed between selective deletion and first-sentence extraction. Some edits retained unsupported qualifiers, inconsistent refusals or empty lead-ins. This run tests explicit safeguards for those failures. It also includes every unedited draft and every distinct released edit in the independent review, so strategies can be compared even when they answer different questions.

The sample consists of 100 fresh how or why questions, one per previously unused SQuAD v1.1 article. Screening covered 232 earlier controlled questions and 989 RAGTruth sources. The maximum similarity to historical questions was 0.632 and to historical contexts was 0.573, below the fixed cutoffs of 0.75 and 0.65. Freshness is relative to the project archive. Overlap with pretraining is unknown.

Qwen3-1.7B and Mistral-7B-Instruct-v0.3 each received the same evidence and detailed prompt for every question. The study focused on detailed prompts because all additional releases in the previous review came from that condition. It cannot estimate an effect of short versus detailed prompting. None of the 200 answers reached the 256-token cap. One response matched the refusal rule and was withheld. All 200 cases remain in the denominator.

## Interpreting the policies

The original global 15% rule would release 13 unchanged answers, all from Mistral. Every strategy preserves them. Quality-aware revision evaluates the opening sentence alone and with one later sentence. It uses evidence overlap, MiniLM similarity, a check for new facts expressed as numbers or degree terms, and rules for uninformative or disconnected wording. Sentence-level HHEM scores and LettuceDetect flags screen retained sentences. Both edit methods check the complete candidate with LettuceDetect and HHEM. Confidence ranking selects lower predicted-risk original drafts without changing their words.

**The 15% setting does not guarantee a 15% error rate for edits.** The primary comparison uses the original calibrator on intact drafts and the two detectors' native thresholds on edits. The restored length-gate sensitivity below applies the old confidence rule to the edited wording as well. These two evaluations answer different questions. No threshold was tuned on the new outputs.

| Rule before matching | Qwen3 / 100 | Mistral / 100 | Total / 200 |
|---|---:|---:|---:|
| Frozen original policy | 0 | 13 | 13 |
| Quality-aware revision | 72 | 75 | 147 |
| First sentence | 87 | 85 | 172 |
| Quality-aware with original length-based gate | 19 | 55 | 74 |
| First sentence with original length-based gate | 59 | 69 | 128 |

Adding the length-based gate to quality-aware edits withholds 73 further answers, including 53 from Qwen3. A large part of the availability difference therefore depends on how edits are authorized for release. Raw coverage alone cannot establish an improvement in factual reliability.

## A fair comparison at equal coverage

The primary analysis fixes 72 releases from Qwen3 and 75 from Mistral for each strategy. The two edit methods rank verified additions by HHEM score, LettuceDetect score and source ID. Confidence ranking uses the frozen combined model's estimate for original drafts. The resulting 147 releases per strategy are generator–question cases. Some questions have answers from both generators.

| Strategy | Unchanged | Edited | Distinct questions answered | Median words | Within 70–100 words |
|---|---:|---:|---:|---:|---:|
| Quality-aware revision | 13 | 134 | 86 | 34 | 3 |
| First-sentence extraction | 13 | 134 | 90 | 20 | 1 |
| Confidence ranking | 147 | 0 | 89 | 75 | 80 |

The quality-aware policy kept an additional sentence in **81 of its 134 edits**. Of these, 42 kept the adjacent sentence and 39 skipped intervening text. The other 53 retained only the opening. Only three of its releases reached the requested length range. An explanation may still be complete when short, and human review must assess that separately.

At equal coverage, quality-aware revision and first-sentence extraction both answer 127 of the same generator–question cases. Their text differs in 67 of those, and each answers 20 cases the other withholds. Quality-aware revision and ranking share 117 cases with 104 different outputs. This separates two effects of a policy, which inputs it serves and how it revises their text.

Before matching, both edit methods produce edits for 133 common cases. Their wording differs in **80** and is identical in 53. The common-case assessment will compare the two editing choices without changing the underlying draft. The full-policy assessment will also capture which inputs each method leaves unanswered.

## Review design and validation

There are 200 drafts, 134 quality-aware edits and 159 first-sentence edits. These 493 versions reduce to **436 unique question, evidence and answer combinations**. Each reviewer rates every unique combination once in a separate randomized order. Versions of the same question appear in opposite relative order across the two forms, at least 65 positions apart. IDs, model names, scores and policy decisions are hidden. Writing style and length may still offer clues.

Reviewers score grounding, completeness, coherence and usefulness of detail independently. The primary human endpoint is the number of supported, complete and coherent answers delivered per 200 inputs at matched coverage. A second endpoint also requires useful explanation. The evaluation will report unsupported share among releases, unsupported share among additions and paired intervals from 5,000 bootstrap draws grouped by article. All disagreements and uncertain judgments are routed to adjudication.

The automated pipeline scored 728 sentence groups, considered 671 shorter candidates and ran 317 full candidate rechecks with LettuceDetect in addition to its 200 original checks. HHEM handled 1,413 distinct premise–hypothesis inputs across drafts, sentences and candidate edits. The comparison replayed the locked outputs and verified exact retained character ranges. A temporary end-to-end scoring check used simulated labels in an isolated directory. Human outcomes remain unfilled. No changes were made to the live application or earlier study results.
