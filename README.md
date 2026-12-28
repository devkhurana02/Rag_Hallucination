# RAG hallucination detection and selective answering

**Reliable Hallucination Detection in RAG Systems Under Generator Shift Using Confidence Calibration and Selective Abstention**

![Python 3.11](https://img.shields.io/badge/Python-3.11-325C80) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-C44138) ![FAISS](https://img.shields.io/badge/Search-FAISS-08766F) ![MLX](https://img.shields.io/badge/Generation-MLX-253949) ![ModernBERT](https://img.shields.io/badge/Detector-ModernBERT-604792)

A local RAG application shows **what evidence was retrieved, which words may lack support, and when to defer a decision**. The research compares two detectors and tests whether calibration, abstention and answer revision help when the generator or requested level of detail changes.

**Better probability estimates can still leave users without an answer.** On 399 independently reviewed responses, adding length, generator and interaction terms lowered Brier error from **0.1275 to 0.1125**. At a 15% global error target, the policy released **0 of 100 detailed Qwen3 answers**. In a separate five-strategy study, stricter verification produced 31 passing answers, but all 31 were bare answers.

[Run locally](docs/REPRODUCIBILITY.md) · [Live RAG demo](docs/screenshots/walkthrough.gif) · [Human review demo](docs/screenshots/review-walkthrough.gif) · [Research summary](experiments/opening/human_final/study-summary.md) · [Final evaluation PDF](experiments/opening/human_final/opening-evaluation.pdf) · [Verification](docs/VERIFICATION.md)

## Final human evaluation

Two reviewers independently rated **453 distinct answers** for grounding, completeness, coherence and useful detail. They agreed on 1,677 of 1,812 ratings (92.55%). Adjudication resolved all 135 disputed ratings across 128 answers.

We supplied identical evidence for 100 fresh SQuAD questions to Qwen3 and Mistral, yielding 200 detailed drafts. At **18.5% matched coverage**, each strategy returned 13 Qwen3 and 24 Mistral answers. The strategies could choose different drafts. A pass requires support from the passage, a complete answer and coherent wording. A passing explanation also requires useful detail.

![Adjudicated outcomes for five strategies, each returning 37 answers](experiments/opening/human_final/matched-outcomes.png)

| Strategy | Passes per 200 inputs | Passing explanations | Unsupported among 37 returns |
|---|---:|---:|---:|
| Adaptive opening verification | 31 (15.5%) | 0 | 5 (13.5%) |
| Extra-sentence verification | 30 (15.0%) | 8 | 6 (16.2%) |
| Quality-aware revision | 30 (15.0%) | 11 | 6 (16.2%) |
| First-sentence extraction | 30 (15.0%) | 6 | 5 (13.5%) |
| Confidence ranking | 22 (11.0%) | 6 | 14 (37.8%) |

**The primary comparison was inconclusive.** Adaptive verification gained 0.5 percentage points in passes per input over extra-sentence verification. The paired 95% interval was −6.0 to +7.0 points across 5,000 article bootstrap draws. On the 16 inputs both methods answered, each produced 14 passes. The one-pass difference came from which other drafts the methods selected.

**Abstention explained most of the drop in unsupported answers.** Under their own rules, the earlier verifier returned 152 answers and the adaptive method returned 37. Of 29 fewer unsupported returns, 28 came from withholding an answer and one from shortening it. The stricter method also lost 77 passes. We kept the live application’s original policy.

[Full analysis](experiments/opening/human_final/README.md) · [Matched outcomes](experiments/opening/human_final/matched.csv) · [Paired intervals](experiments/opening/human_final/paired.csv) · [Protocol](experiments/opening/protocol.md)

<details>
<summary>Watch two reviewers disagree about a claim and see how adjudication works</summary>

The offline forms use a fictional museum notice in this demo. The passage confirms late hours in June. The answer extends them to the whole year. The last frame shows the actual study results.

![Two simulated reviewers disagree on grounding. An adjudicator checks the dates, marks the claim unsupported and preserves the other three ratings.](docs/screenshots/review-walkthrough.gif)

[Review form](docs/screenshots/14_review_example.png) · [Adjudication form](docs/screenshots/15_adjudication_example.png) · [Both walkthroughs and stills](docs/DEMO.md)

</details>

## Research studies

| Study | Finding |
|---|---|
| [LettuceDetect and HHEM](experiments/hhem/README.md) | On 399 reused confirmation answers, AUROC was 0.9000 and 0.8285 respectively. Both combined 15% policies released zero detailed Qwen3 answers. |
| [Selective deletion](experiments/revision/human_final/README.md) | Deletion repaired 11 of 16 unsupported drafts in a selected 19-case analysis. At 181 releases its unsupported share equaled confidence ranking at 11.05%. |
| [Quality-aware revision](experiments/quality/human_final/README.md) | At 147 returns, the quality-aware method gave 33 passing explanations versus nine for extraction. Extraction gave more overall passes, 101 versus 73. |
| [Extra-sentence verification](experiments/claim_verify/human_final/README.md) | At 142 returns, checking explanatory claims increased passes from 71 to 91 versus quality-aware revision. Passing explanations fell from 28 to 14. See the [splitter correction](experiments/claim_verify/correction.md). |
| [Opening verification and abstention](experiments/opening/human_final/README.md) | Reviewers supported 79 of 103 rejected openings. A fixed 72% cutoff returned four more supported answers than the adaptive rule, with the same five unsupported answers. |

The revision studies used different cohorts and release quotas. Compare strategies **within each study**. The supplied-evidence experiments measure grounding against the given passages. The Streamlit application demonstrates the separate live retrieval workflow.

Run `python3 experiments/check_results.py` from the repository root to check the published tables using only the Python standard library. [What the checks cover](docs/VERIFICATION.md)

## Live application

![Live Evidence desk showing a flagged Qwen3 draft, its highlighted unsupported passage, calibrated score and retrieved sources](docs/screenshots/07_highlighted_spans.png)

*Actual local run. The draft lists disadvantages of solar energy. LettuceDetect marks the list in orange. The 93.5% estimate concerns the entire answer.*

## Overview and problem statement

A retrieval-augmented generation system finds relevant text and asks a language model to answer from it. Even when retrieval succeeds, the model can add a plausible explanation, swap two entities or turn a possibility into a certainty. A reviewer needs to know where to check the evidence and when to withhold a draft.

**Research question** — Does a pretrained detector stay reliable when the answer generator changes? Can calibration and selective abstention improve decisions under that shift?

Rag_Hall compares existing RAGTruth answers with Qwen3 on matched questions, then crosses Qwen3 and Mistral with short and detailed prompts. This separates an observed shift from a stronger claim that model identity alone caused it. The application demonstrates assisted evidence review. The offline experiments measure support against supplied evidence.

<details>
<summary>Technical overview for engineers</summary>

MiniLM maps a question and corpus passages into normalized 384-dimensional vectors. FAISS searches by exact inner product. A local 4-bit Qwen3 worker receives the three highest-ranked passages. LettuceDetect scores answer tokens in context. Adjacent positive tokens form character spans. A logistic model transforms the maximum token score into an estimated probability of any unsupported content. A threshold on the larger class probability determines whether to decide or abstain.

The live fit uses Qwen3 with supplied RAGTruth evidence. Separate frozen research models add actual answer length, generator identity and interactions. The study measures both decision error and the share of released answers that contain unsupported claims. Neither a high cosine similarity nor a low estimated risk proves a statement true.

</details>

## Architecture

```mermaid
flowchart TD
    Q["User question"] --> M["MiniLM query embedding"]
    C["RAGTruth training passages"] --> V["Normalized passage vectors"]
    M --> F["FAISS top three"]
    V --> F
    F --> G{"Evidence gate"}
    G -->|Pass| A["Qwen3 draft"]
    G -->|Fail| X["Abstain"]
    A -->|Valid draft| L["LettuceDetect"]
    A -->|Refusal or truncation| X
    L --> H["Highlight unsupported spans"]
    L --> P["Maximum token score and calibration"]
    P --> D{"Confidence policy"}
    D --> S["Supported"]
    D --> R["Flagged"]
    D --> X
    H --> U["Streamlit evidence desk"]
    S --> U
    R --> U
    X --> U
```

[Download the architecture PNG](docs/architecture/live.png) · [Five detailed diagrams](docs/ARCHITECTURE.md) cover retrieval, verification, decision logic, generator shift and model freezing.

## Features and implementation status

| Capability | How it works | Technology | Status |
|---|---|---|---|
| Ingestion and segmentation | Join official QA splits and split existing numbered passages | Python, JSONL | Fixed corpus only |
| Embeddings and search | Cache 2,512 unique vectors and retrieve the top three | Sentence Transformers, FAISS CPU | Implemented |
| Answer generation | Local greedy generation with a refusal instruction | MLX-LM, Qwen3 1.7B | Implemented |
| Evidence verification | Score each answer token against passages and question | LettuceDetect, ModernBERT | Implemented |
| Span highlighting | Validate offsets, escape HTML and mark contiguous positives | Python, Streamlit | Implemented |
| Confidence and abstention | Transform the maximum score and apply one of four policies | Logistic regression | Implemented |
| Generator and verbosity study | Matched prompts, blinded packets and adjudication | Qwen3, Mistral 7B, HTML/JS | Completed offline |
| Detector comparison | Replay identical responses and evaluate calibration and release decisions | LettuceDetect, HHEM-2.1-Open | Completed offline |
| Selective revision | Verify extracted sentences and claims, fall back to a shorter answer or abstain | Qwen3, HHEM, LettuceDetect | Completed offline |
| Evaluation | Article-grouped validation, paired intervals and release audit | NumPy, SciPy, scikit-learn | Completed offline |
| Interactive review | Query, evidence, policy selection and drafts | Streamlit | Local application |
| Evaluation charts | Calibration, release coverage and adjudicated comparisons | Matplotlib, Pillow, ReportLab | Offline |
| Arbitrary uploads and live multi-generator routing | Possible extensions | — | Unimplemented |

## Quick start

For the full local app use Apple Silicon macOS, Python 3.11, Git and uv. Run from the repository root after cloning. Initial downloads need network access. There are no required API keys.

```sh
git clone https://github.com/devkhurana02/Rag_Hallucination.git Rag_Hall
cd Rag_Hall
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-live.txt
uv venv --python 3.11 .generator
uv pip install --python .generator/bin/python -r requirements-generator.txt
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw
git -C data/raw checkout --detach "$(cat reports/dataset_revision.txt)"
.venv/bin/python prepare.py
.venv/bin/python cache_models.py
.venv/bin/python retrieval.py
./run_live.sh
```

Open `http://127.0.0.1:8517`. Try **What are the benefits and disadvantages of solar energy?** Inspect the first passage, then change the budget. The original 10% rule defers every answer. The default 15% rule is exploratory.

[Full setup, benchmark commands and troubleshooting](docs/REPRODUCIBILITY.md) · [Local test evidence](docs/VERIFICATION.md) · [Data and model cards](data/README.md)

<details>
<summary>Two more real decisions</summary>

![Bluetooth answer classified as supported](docs/screenshots/08_supported_answer.png)

*The estimated unsupported probability is 17.9%. The first retrieved passage describes file sharing.*

![Solar applications answer deferred for review](docs/screenshots/10_abstain_decision.png)

*The model's 68.4% confidence narrowly misses the required 69%. The draft stays visible for review.*

[All screenshots and worked examples](docs/DEMO.md)

</details>

## Evidence and results

| Experiment | Eligible answers | Result | Interpretation |
|---|---:|---|---|
| RAGTruth QA test | 900 | AUROC .9013 · F1 .6551 · character F1 .6172 | Good ranking can coexist with missed claims |
| Matched original six → Qwen3 | 816 → 136 | F1 .6645 → .2703 · recall .6939 → .1667 | Native detection performance changed materially |
| Qwen3 logistic fit | 136 | Brier .1838 → .1601 · AUROC unchanged | The Brier difference interval included zero |
| Qwen3 15% policy | 136 | 95 decisions · 14 errors · 41 abstentions | Eleven unsupported answers still passed |
| Frozen combined vs score-only | 399 | Brier difference −.01507, 95% interval −.02622 to −.00420 | Lower error on fresh articles |
| Frozen combined 15% policy | 399 | 74.69% classified · 40.60% released | No detailed Qwen3 answer released |

![Four frozen calibrators and the complete decision breakdown at the 15 percent global operating point](docs/results/confirmation.png)

The right-hand bars separate **release**, **flag** and **abstain**. A policy can make many decisions by flagging almost everything. For an evidence-review assistant, availability of supported answers matters too.

| For a closer look | Contents |
|---|---|
| [Methodology](docs/METHODOLOGY.md) | Equations, token aggregation, exact thresholds, abstention and release metrics |
| [Experiments](docs/EXPERIMENTS.md) | Source splits, prompts, leakage checks, review agreement and timing |
| [Results](docs/RESULTS.md) | Curves, confidence intervals, sensitivity, misses, latency and claim analysis |
| [Aggregate data](experiments/comparison.csv) | Four models × two threshold schemes × four budgets × thirteen groups × two cohorts |
| [Frozen parameters](configs/confirmatory.json) | Coefficients and confidence cutoffs by model and group |

## Technology stack

| Layer | Tools and rationale |
|---|---|
| Runtime and interface | Python 3.11 for pipeline logic. Streamlit handles UI and backend execution in one process. HTML and JavaScript support offline annotation |
| Retrieval | MiniLM-L6-v2 embeddings and FAISS IndexFlatIP for exact search over a small evidence corpus |
| Generation | MLX and MLX-LM for quantized Qwen3 and offline Mistral on Apple Silicon |
| Detection | PyTorch, Transformers and LettuceDetect for contextual token classification and offsets |
| Data | RAGTruth provides labeled responses. SQuAD v1.1 provides fresh questions and paragraphs |
| Evaluation | NumPy and SciPy for numerical analysis, scikit-learn for calibration, grouping and metrics, Matplotlib for figures |
| Development | uv, pinned requirement files, unittest, Streamlit AppTest and Node for review-form checks |

Source entry points remain at the root to preserve research imports and provenance checks. See the [repository map](docs/ARCHITECTURE.md).

## Engineering challenges and solutions

- **Dependency isolation.** MLX runs in a separate interpreter. The UI caches search and detector state and caps generation time.
- **Misleading highlights.** The UI shows native spans and calibrated answer probability separately. A flag can appear without an orange mark.
- **Leakage.** Split by source, then validate by article. Freeze the calibrators before generating confirmation answers and resample paired units together.
- **Reproducibility and privacy.** Keep review aliases, labels, raw predictions and checkpoints local. Ship aggregate measurements, fitted parameters, tests and rendering code.

## Key findings

1. The shift to Qwen3 coincided with lower recall and much shorter answers. Natural length overlap was too limited to isolate generator identity.
2. Length alone captured much of the combined model's Brier gain and had the best confirmation F1. Score-only had the lowest ECE.
3. None of 32 frozen policies passed every generator-by-length group. Many detailed-answer errors first appeared after the opening sentence.
4. On fresh answers, the stricter opening check rejected many supported responses. At equal coverage, quality-aware revision yielded the most passing explanations. The estimated advantage of adaptive verification on total passes remained uncertain.

## Limitations

The benchmark supplies evidence, while the live app retrieves it. Live risk is unmeasured. Detector training overlap cannot be ruled out. Raw human reviews remain private. The local prototype has no production service or uploaded-document workflow. [Full limitations](docs/LIMITATIONS.md)

## Future improvements

Evaluate complete retrieval runs with fresh human judgments. Test whether broader evidence windows preserve supported opening claims, and set minimum availability and explanation targets by generator before collecting new labels. The current 37-answer matched sample leaves substantial uncertainty.

## Research references

- [RAGTruth, Niu et al.](https://arxiv.org/abs/2401.00396) · [Dataset](https://github.com/ParticleMedia/RAGTruth)
- [LettuceDetect](https://arxiv.org/abs/2502.17125) · [Detector checkpoint](https://huggingface.co/KRLabsOrg/lettucedect-base-modernbert-en-v1)
- [Vectara HHEM-2.1-Open](https://huggingface.co/vectara/hallucination_evaluation_model/tree/de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8) · [Scoring protocol](experiments/hhem/protocol.md)
- [SQuAD, Rajpurkar et al.](https://arxiv.org/abs/1606.05250) · [Dataset](https://rajpurkar.github.io/SQuAD-explorer/)
- [Exact model revisions and upstream licenses](data/README.md)

## Acknowledgements

Thanks to the human reviewers and the maintainers of RAGTruth, SQuAD, LettuceDetect, Vectara HHEM, Sentence Transformers, FAISS, MLX, Qwen, Mistral and Streamlit. The [RAGTruth notice](docs/RAGTruth-NOTICE.txt) applies to upstream material.

## Author

**Dev Khurana** · [@devkhurana02](https://github.com/devkhurana02)
