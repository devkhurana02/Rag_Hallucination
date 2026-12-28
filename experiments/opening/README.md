# Can the system verify the opening before answering?

**Stage — automatic comparison, before independent review.**

The adaptive policy returns **37 of 200 drafts (18.5%)** and abstains on 163. The previous extra-sentence verifier offers 152. Among these offers, 103 fail the new opening checks and 12 do not clear the confidence requirement. These decisions do not establish how many errors the system prevented or how many good answers it withheld.

## Design

Each of 100 previously unused SQuAD v1.1 training articles supplies one question and one passage. Qwen3-1.7B and Mistral-7B-Instruct-v0.3 each received the same user prompt requesting 70–100 words. There are 100 pairs of drafts. The number of returned answers counts drafts, so a question can count twice.

Median draft length was 78.5 words for Qwen3 and 58 for Mistral. The requested length was met by 59 of 100 Qwen3 drafts and 38 of 100 Mistral drafts. Because length enters the confidence estimate, generator differences in coverage can reflect both length and detector scores. We retained all drafts regardless of length.

We checked exact matches and near duplicates against 432 earlier controlled inputs and 989 historical RAGTruth sources. Only 31 articles met the earlier wording filter and the freshness criteria. The sample adds 20 other how questions, 38 explanatory what questions and 11 broader what questions. Comparisons between experiments can therefore reflect differences in the questions. Model pretraining exposure is unknown.

## Coverage under each strategy's own rules

| Strategy | Qwen3 / 100 | Mistral / 100 | Total / 200 | Coverage | Questions reached / 100 | Opening alone | Longer | Median words | 70–100 words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Opening verification + adaptive abstention | 13 | 24 | 37 | 18.5% | 28 | 35 | 2 | 16 | 0 |
| Extra-sentence verification | 74 | 78 | 152 | 76.0% | 90 | 114 | 38 | 21.0 | 2 |
| Quality-aware revision | 74 | 78 | 152 | 76.0% | 90 | 70 | 82 | 31.0 | 3 |
| First-sentence extraction | 85 | 86 | 171 | 85.5% | 96 | 160 | 11 | 19 | 1 |
| Confidence ranking | 74 | 78 | 152 | 76.0% | 92 | 13 | 139 | 67.0 | 63 |

Confidence ranking retains unedited drafts at the quality-aware method's count per generator. It has no independent natural cutoff. Opening alone means exact equality to the first sentence, including single-sentence originals. All older editing methods keep previously accepted originals intact, so first-sentence extraction can also return a longer answer. Length is descriptive. A short answer may still fully answer the question.

## Where the decisions change

The previous verifier already abstained on 48 inputs. Of its 152 offers, 49 passed all opening checks. The intact sentence alone passed on 134, including 85 rejected by decomposition or claim checks. 9 of the 152 offered openings had a problem with decomposition. A failed split counts as a rejection even if the answer could be supported.

The local HHEM check failed on 93 of 103 rejected openings. For 34 it was the only failed check. A one- or two-sentence window may omit evidence elsewhere in the passage. We will examine human ratings on these cases separately as an exploratory diagnostic. We have kept the decision rules unchanged.

Across all 200 openings the splitter produced 500 claims. It produced multiple claims for 164 openings and no usable claims for 3. The pipeline also checked 71 proposed extra sentences and 15 subsequent sentences from previously accepted originals.

The policy first checks each sentence and its claims against the passage with HHEM and LettuceDetect. Each claim must also pass HHEM on a local evidence window and meet a minimum word overlap. Warnings from either detector or weak local overlap raise required estimated support from 72% to 84%. The frozen estimate uses the generator, answer length and LettuceDetect score for the exact candidate. The thresholds carry no guarantee of error rates on revised text.

The stricter threshold applied to 24 of 49 eligible opening candidates. The system returned just the opening in 3 cases after a failed content check on the longer answer and 5 after a failed confidence check. Each fallback must qualify independently.

| Decision rule | Qwen3 | Mistral | Total | Coverage |
|---|---:|---:|---:|---:|
| Prior extra-sentence verification | 74 | 78 | 152 | 76.0% |
| Add the opening check | 20 | 29 | 49 | 24.5% |
| Check all sentences, allow fallback | 20 | 29 | 49 | 24.5% |
| All checks + fixed 72% | 16 | 25 | 41 | 20.5% |
| All checks + fixed 84% | 11 | 21 | 32 | 16.0% |
| All checks + adaptive 72% or 84% | 13 | 24 | 37 | 18.5% |

Compared with fixed 72%, adaptation changes 4 decisions and returns 4 fewer answers. Compared with fixed 84%, it changes 5 decisions and returns 5 more answers. A decision changes when the selected text changes or only one policy returns an answer.

## Like-for-like comparison at matched coverage

Each strategy returns 13 Qwen3 drafts and 24 Mistral drafts. The release counts match within each generator. The selected questions can differ. The table counts inputs by what each pair of policies returns.

| Compared with adaptive | Same text | Different text | Adaptive only | Comparator only | Both abstain | Longer than opening |
|---|---:|---:|---:|---:|---:|---:|
| Extra-sentence verification | 10 | 6 | 21 | 21 | 142 | 16 |
| Quality-aware revision | 11 | 6 | 20 | 20 | 143 | 20 |
| First-sentence extraction | 13 | 3 | 21 | 21 | 142 | 11 |
| Confidence ranking | 7 | 5 | 25 | 25 | 138 | 25 |

The last column counts longer responses from the comparator. At the same coverage, adaptive returned 2 longer responses and extra-sentence verification returned 16. Reviewers will determine whether the shorter answers remain complete and useful. Small differences between confidence rules involve few drafts, so estimates of their relative benefit may be imprecise.

## Breakdown by question type without matching

| Questions | Drafts | Previous offers | Opening rejected | Confidence rejected | Adaptive returns | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| How or why | 102 | 79 | 53 | 7 | 19 | 18.6% |
| What | 98 | 73 | 50 | 5 | 18 | 18.4% |

## What the human study will test

Each reviewer independently rates the same 453 distinct answers in different orders. Exact repetitions across drafts and policies appear only once. The review includes every original and standalone opening, even when withheld. It covers eligible edits as well. Reviewers see the question, passage and answer. They rate grounding, completeness, coherence and explanatory detail. Keep these comparisons and the mapping key private until both reviews are complete.

The primary comparison is adaptive versus extra-sentence verification at equal coverage. The endpoint counts supported, complete and coherent releases per input. An abstention contributes zero. Secondary outcomes include the share of returned answers with unsupported content, useful explanations and the quality of rejected openings. We will resolve disagreements and uncertainty before scoring, then use 5,000 paired bootstrap samples by article for 95% intervals. Detector scores alone cannot identify the better strategy.

See [coverage by policy](coverage.csv), [pairwise overlap](overlap.csv) and [diagnostics](summary.json). All results here are descriptive. The live application and earlier experiments remain unchanged.
