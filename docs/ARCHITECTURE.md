# Architecture

[Overview](../README.md) · [Scoring](METHODOLOGY.md) · [Study design](EXPERIMENTS.md)

There are two execution paths. Online, a local Streamlit process retrieves passages, runs a generator subprocess and scores its output. Offline, studies supply fixed evidence so two generators see the same text. The UI reads the original Qwen3 policies. The later multi-generator models are research artifacts.

## Retrieval and generation

```mermaid
flowchart TD
    A["RAGTruth QA train"] --> B["Split passage markers and deduplicate"]
    B --> C["MiniLM normalized vectors"]
    C --> D["Cache keyed by encoder and text"]
    D --> E["FAISS IndexFlatIP"]
    Q["Question"] --> F["MiniLM normalized query"]
    F --> E
    E --> G{"Three hits and best cosine at least 0.45?"}
    G -->|No| X["Skip generation"]
    G -->|Yes| H["Numbered passages and prompt"]
    H --> I["MLX Qwen3 draft"]
```

[prepare.py](../prepare.py) joins source and response records. [retrieval.py](../retrieval.py) takes only training passages, splits numbered delimiters, strips whitespace and uses the first ID for each unique string. An NPZ cache stores embeddings with a corpus and encoder signature. FAISS constructs a fresh in-memory index at startup. This is exact nearest-neighbor search over 2,512 vectors. No server, document uploader, reranker or sliding-window chunker is involved.

[app.py](../app.py) caches one [Pipeline](../live.py) and keeps the latest result in session state. A lock serializes requests. The [MLX worker](../live_generate.py) gets the prompt via stdin and returns JSON via stdout, with a 180-second subprocess timeout. This isolates generation dependencies but reloads weights for each eligible question. A refusal, empty draft or token cap prevents classification.

## Detection and interpretation

```mermaid
flowchart TD
    A["Evidence, question and answer"] --> B["Length and alignment checks"]
    B --> C["LettuceDetect positive-class token scores"]
    C --> D["Merge adjacent positive predictions"]
    D --> E["Validate offsets and escape text"]
    E --> F["Highlight character spans"]
    C --> G["Maximum valid answer score"]
    G --> H["Frozen logistic calibration"]
    H --> I["Three-way decision"]
    I --> J["Verification record"]
    F --> J
```

[benchmark.py](../benchmark.py) supplies the same scoring function to live and offline inference. [live.py](../live.py) initializes the detector lazily on MPS. It verifies that every highlighted substring matches its offsets and escapes the generated text before adding mark elements. Model failures defer the decision. A top-level retrieval error results in an explicit UI error without a score.

## Live decision path

```mermaid
flowchart TD
    A{"Valid scored draft?"} -->|No| B["Defer without probability"]
    A -->|Yes| C["Compute p and confidence"]
    C --> D{"Policy has a threshold?"}
    D -->|No| E["Abstain"]
    D -->|Yes| F{"Confidence meets threshold?"}
    F -->|No| E
    F -->|Yes| G{"p at least 0.50?"}
    G -->|Yes| H["Flagged"]
    G -->|No| I["Supported"]
```

The UI checks that the 10% policy in [live.json](../configs/live.json) agrees with [original.json](../configs/original.json). Historical output folders can therefore stay empty until a new study runs.

## Matched generator comparison

```mermaid
flowchart TD
    A["150 RAGTruth test questions"] --> B["Six existing answers per question"]
    A --> C["Qwen3 with original prompts"]
    C --> D["136 substantive answers"]
    D --> E["Select matching source IDs"]
    B --> E
    E --> F["816 original answers"]
    D --> G["Compare detector performance"]
    F --> G
    H["88 training-source answers"] --> I["Calibrate and freeze policy"]
    I --> G
    G --> J["Resample questions together"]
```

## Calibration and independent evaluation

```mermaid
flowchart TD
    D["35 development articles"] --> A["400 answers and independent reviews"]
    A --> B["Reconcile verdicts and spans"]
    B --> C["Five outer article folds"]
    C --> I["Four inner folds for cutoffs"]
    I --> O["Outer validation estimates"]
    B --> F["Full development fit and out-of-fold cutoffs"]
    F --> L["Freeze four models and rules"]
    L --> Q["100 new articles times four conditions"]
    Q --> H["Review A and B plus adjudication"]
    Q --> P["Independent detector scores"]
    H --> M["Join by question, generator and prompt"]
    P --> M
    L --> M
    M --> R["Brier contrasts and release audit"]
```

Arrows describe data dependencies. Confirmation scoring occurred after the review exports arrived. The scoring script reads no review labels. [confirm400.py](../confirm400.py) checks development provenance, [confirm_predict.py](../confirm_predict.py) validates the prediction archive and [confirm_evaluate.py](../confirm_evaluate.py) applies the frozen models. The [published parameters](../configs/confirmatory.json) are a portable copy of the full-development fit.

## Offline answer revision

The [second detector](../experiments/hhem/README.md) scores a passage and response with HHEM. Later experiments use that score alongside LettuceDetect to check candidate sentences. The [final policy](../opening_policy.py) tests the opening and its claims before retaining an answer, falling back to the exact opening, or withholding it. A Qwen3 splitter supplies diagnostic statements only. Reviewers judge the text actually available to the user.

The [analysis](../opening_human.py) joins the frozen choices to separately adjudicated labels. [Independent checks](../opening_final.py) reconstruct the joins from the displayed forms and verify the totals and intervals. These offline modules leave the Streamlit inference path unchanged.

## Repository map

| Location | Responsibility |
|---|---|
| Top-level Python entry points | Shared imports and working-directory paths preserved to keep study commands and source integrity checks compatible |
| `review.template.html`, `verbosity_restore.js` | Local annotation interface and review-state handling |
| `tests/` | Unit, consistency and conditional archive tests |
| `configs/`, `.streamlit/` | Fitted parameters, operating policies and interface settings |
| `data/`, `reports/` | Local inputs and generated outputs. Tracked files include the guide, a copy of the public calibration coefficients for tests and the dataset revision |
| `experiments/` | Aggregate evidence, model comparisons, protocols, adjudicated results, figures and [public checks](../experiments/check_results.py) |
| `docs/` | Technical guides, captures and figures |
