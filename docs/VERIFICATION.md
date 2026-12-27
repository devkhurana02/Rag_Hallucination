# Verification record

[Overview](../README.md) · [Run the checks](REPRODUCIBILITY.md) · [Results](RESULTS.md)

## What was executed for this repository

| Check | Result |
|---|---|
| Dependency installation | New Python 3.11 environments from the live and generator pins on Apple Silicon macOS. Package consistency checked separately |
| QA preparation | Official pinned files yielded 5,034 training and 900 test answers. Zero misaligned annotated rows. Regenerated 250-source manifest matched the original |
| Cache and search | Verified local snapshots of the three live models. Rebuilt 2,512 normalized passage vectors and searched them |
| Application | Real Qwen3 generation and LettuceDetect scoring through Streamlit. AppTest passed the three-passage check, score display, 10% policy switch and low-similarity skip |
| Browser | Two local Chrome sessions. 17 queries, all three outcomes and an actual highlighted span. [Captures](DEMO.md) |
| Benchmark | Fresh MPS inference for all 900 answers in a separate output tree. Every parsed prediction record matched the archived record, including scores and spans. JSON object key order differed. Metrics and 2,000-draw bootstrap intervals matched byte for byte |
| Confirmation | Reconciled existing review exports, checked the frozen inputs and replayed the evaluation from stored predictions. Primary comparison and metrics matched the saved evaluation |
| Aggregate evidence | Checked AUROC and all four Brier scores during extraction. Rebuilt six figures. Unit tests check score bins, constraint counts and release arithmetic |
| Documentation | Rendered six Mermaid graphs in a local Chrome session. Verified relative targets and decoded image assets |

### Test runs

Executed `.venv/bin/python -B -m unittest` from the project root in each layout with the same code. These are different environments for the same 49 tests, so the counts should not be added.

| Inputs available | Passed | Skipped | Failed |
|---|---:|---:|---:|
| Tracked files only | 40 | 9 | 0 |
| Prepared data and shift manifest, no private labels | 41 | 8 | 0 |
| Local archive including reviewed packets and frozen outputs | 49 | 0 | 0 |

The full suite ran against a separate source copy with the original local data and reports available. Its test of the historical length lock initially failed on the absolute path to the unchanged script. The test now normalizes only that script's path, rejects duplicate keys and compares all original digests. Research inputs and historical locks stayed unchanged.

```text
Ran 49 tests in 1.063s

OK
```

The unit suite includes synthetic fixtures for invalid inputs, unavailable generation, refusals, truncation, offset validation, confidence boundaries, grouping and sparse policies. They complement the separate integration runs. The following lines are from the real Streamlit AppTest run.

```text
None 0.48966169357299805 3
Streamlit smoke passed
```

### SHA-256 of regenerated benchmark outputs

```text
a975dad0aec9ed0b36fbc4d3e8f1b2a8baea0ffe2265bec0caa032f8849ffe72  reports/test_metrics.json
641f0f4949004514d5310090a54ae12fd6a1ddf4ef17f03953f16265c48eb806  reports/intervals.json
```

Use `shasum -a 256 reports/test_metrics.json reports/intervals.json` after the baseline steps. Platform differences can affect exact hashes. Compare decoded values and device metadata as well.

## Boundaries of the verification

The dependencies were installed in isolation. Dataset files and model weights used the local pinned copies. A cold download on another machine, CPU parity and a Windows/Linux full app were not tested. The 250, 128, 400 and 400 response studies use earlier generations and human annotations. Only the benchmark and live browser queries were freshly inferred here. The original shift sensitivity, length, pilot and exploratory claim findings are historical. No new human judgments were substituted.

This is a local verification record without hosted CI, a deployed application or an external replication. No private reviews, original research PDFs, raw model outputs, local credentials, downloaded weights or full datasets are distributed. Review the [limitations](LIMITATIONS.md) before using the reported estimates.
