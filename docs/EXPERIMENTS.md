# Experimental design

[Results](RESULTS.md) · [Methods](METHODOLOGY.md) · [Commands](REPRODUCIBILITY.md) · [Dataset and model revisions](../data/README.md)

## Which observations answer which question?

| Stage | Evidence and generator | Observations | Role |
|---|---|---:|---|
| Benchmark | Official RAGTruth QA test answers, six original generators | 150 × 6 = 900 | Native detector baseline |
| Shift calibration | RAGTruth QA train sources, Qwen3 | 100 generated, 88 substantive | Learn score mapping and choose confidence thresholds |
| Shift evaluation | Official QA test sources, Qwen3 | 150 generated, 136 substantive | Compare to 816 matched originals |
| Verbosity pilot | SQuAD v1.1 dev, two models × two prompts | 32 × 4 = 128 | Explore prompt sensitivity and length transfer |
| Development | Different SQuAD dev questions from 35 articles | 100 × 4 = 400 | Fit and compare four calibrators |
| Confirmation | SQuAD train, 100 new articles | 400 generated, 399 substantive | Evaluate frozen fits and policies |
| Error localization | Same confirmation responses | 399, including 200 detailed | Explore marked spans and approximate clauses |
| [Second detector](../experiments/hhem/README.md) | Reuse the benchmark, shift, pilot, development and confirmation answers | 2,078 scored before exclusions | Retrospective paired detector comparison |
| [Selective revision](../experiments/revision/human_final/README.md) | Selected confirmation cases | 19 drafts, 42 distinct response texts | Compare original and extractive variants |
| [Quality-aware revision](../experiments/quality/human_final/README.md) | 100 new questions, both generators | 200 drafts, 436 distinct response texts | Three methods at 147 returns each |
| [Extra-sentence verification](../experiments/claim_verify/human_final/README.md) | 100 new questions, both generators | 200 drafts, 427 distinct response texts | Four methods at 142 returns each |
| [Opening verification](../experiments/opening/human_final/README.md) | 100 new questions, both generators | 200 drafts, 453 distinct response texts | Five methods at 37 returns each |
| Live demo | Retrieved RAGTruth train passages | 17 browser queries | Functional illustration and elapsed time only |

The original generator IDs are GPT-3.5 Turbo 0613, GPT-4 0613, Llama-2 Chat 7B, 13B and 70B, and Mistral-7B-Instruct. They are stored answers. No API calls recreate them. The [LettuceDetect paper](https://arxiv.org/abs/2502.17125) and [model card](https://huggingface.co/KRLabsOrg/lettucedect-base-modernbert-en-v1) associate training with RAGTruth. Qwen3 is absent from those six dataset generators. The exact detector training manifest is unavailable, so this is a generator configuration shift without a guarantee of unseen training data.

## What stayed fixed

The [shift generator](../generate_shift.py) uses the original RAGTruth source prompt with its question and three passages, greedy decoding, seed 42, batches of eight and a 256-token cap. Qwen3 thinking is disabled. The fixed detector receives identical source evidence for all answers on that question. The [live pipeline](../live.py) instead builds its prompt from three search results. These are separate evaluation populations.

The crossed experiments use the same paragraph and question in all four conditions. The [prompt builder](../verbosity_generate.py) uses the following template, followed by the evidence and question.

```text
Answer the question using only the evidence below. {style} Do not invent facts or repeat information to reach a length target. If the evidence is insufficient, reply exactly: Unable to answer based on given passages.

Evidence:
{context}

Question: {question}
```

- **Short** — Give a short answer in one sentence (10–25 words).
- **Detailed** — Give a detailed answer in 70–100 words. Explain the answer with relevant supporting details from the passage.

Both models use temperature zero, seed 42 and up to 256 generated tokens with their own chat templates. Batch sizes are four for Qwen3 and two for Mistral. The model variants differ in size, templates and family. Compliance is imperfect. Assigned instruction and observed word-count band are analyzed separately.

## Leakage checks and inference units

1. [prepare.py](../prepare.py) rejects source IDs that cross the official split. [sample.py](../sample.py) also checks normalized question–evidence pairs. An audit of all 839 training and 150 test sources found zero exact normalized question or full-context overlaps. A new Qwen3 refusal removes the entire six-answer comparison group. Bootstrap draws keep each question together.
2. [Pilot](../verbosity_sources.py), [development](../calibration_sources.py) and [confirmation](../confirm_sources.py) sampling filter prior material using character 3–5 gram TF-IDF cosine similarity. Candidate question similarity must be below .75 and evidence similarity below .65. These filters can miss semantic paraphrases. Sampling targets how/why questions and passages of 110–205 words.
3. Development uses a balanced article selection with distinct questions and paragraphs. Pilot and development come from the same SQuAD split. Article independence between those two is not assumed. Nested GroupKFold keeps all outputs from an article together in five outer and four inner folds.
4. Confirmation excludes prior article titles and selects one question per article. The development–confirmation audit found no shared article, exact normalized question or full context. Switching the SQuAD source split also changes the sample distribution.
5. [confirm400.py](../confirm400.py) checks development hashes and replays model fitting before freezing full-development estimates and rules. The primary comparison is combined minus score-only Brier. The 5,000 resamples preserve the four answers per article where eligible. Other comparisons and post-hoc error analyses are exploratory.

## Human review and independence

RAGTruth uses any annotated unsupported span, including `implicit_true`, as a positive. The 250-answer study uses a completed human review export. Double annotation was introduced for the subsequent controlled studies. Reviewers see evidence and drafts under aliases with counterbalanced ordering. [Packet checks](../verify_packets.py) verify fields and pairing. [Reconciliation](../verbosity_review.py) checks run identity, complete coverage, non-overlapping offsets and exact substrings. Disagreements include differing character masks even with matching labels. Unsure items also require resolution.

| Cohort | Verdict agreement | Cohen's κ | Character micro F1 | Items sent for adjudication |
|---|---:|---:|---:|---:|
| Pilot | 96.1% | .921 | .977 | 16 |
| Development | 92.0% | .8404 | .9202 | 124 |
| Confirmation | 92.0% | .8396 | .9175 | 144 |

All listed disputes were resolved before the final analyses. A pure refusal is tracked separately, while mixed answers can still carry unsupported claims. One Mistral short refusal left 186 unsupported and 213 supported confirmation answers.

The **models and thresholds** were frozen before confirmation generation. **Detector predictions** for confirmation were produced after receipt and agreement analysis of the exports. [Inference](../confirm_predict.py) reads generation inputs independently of labels and checks its own frozen artifacts. This timing is weaker than depositing predictions before any review. There was no refitting on confirmation labels.

## Human evaluation of revisions

Later studies rated exact question, passage and answer combinations for grounding, completeness, coherence and detail. Each reviewer saw each distinct combination once under a different alias. The [final protocol](../experiments/opening/protocol.md) included withheld openings so that false rejection could be measured. Among 453 answers, the reviewers agreed on all four dimensions for 325. All 135 disputed fields across the remaining 128 answers were adjudicated before scoring.

The final cohort contains 51 how-or-why and 49 what questions. This broader selection preserved article freshness after the older wording filter yielded only 31 eligible articles. Compare methods within each cohort. The [earlier splitter correction](../experiments/claim_verify/correction.md) documents a failed prompt and the separate corrected run. The opening study used the corrected prompt from the start.

## Exploratory branches

[collect_tokens.py](../collect_tokens.py) restores baseline token scores for [length_study.py](../length_study.py). [probe_length.py](../probe_length.py) adds evidence excerpts to test sensitivity to context. These probes cannot isolate natural verbosity. [length_aware.py](../length_aware.py) and [length_transfer.py](../length_transfer.py) test earlier Qwen3 policies. [claim_analysis.py](../claim_analysis.py) and [claim_checks.py](../claim_checks.py) locate annotated errors using sentence and clause boundaries. Category codes summarize factual detail, relation, explanation and strength of claim. These are exploratory interpretations of existing labels.
