# Reproduction guide

[Verification record](VERIFICATION.md) · [Study design](EXPERIMENTS.md) · [Raw data sources](../data/README.md)

Choose a path. **Public checks** need only Python 3.11 and the published tables. **Benchmark** needs RAGTruth and the detector. **Live application** adds the encoder and Qwen3. **Human studies** need fresh review or access to the matching private archive. Some scripts replace generated files and others reject existing destinations. Do not run over a completed study.

## Verify the published findings

From a checkout, run `python3 experiments/check_results.py`. This checks aggregate arithmetic, the five release quotas, outcome counts, selection breakdowns, paired point estimates and consistency between the study tables and consolidated copies. Recomputing the bootstrap distributions requires the original article-level records.

The [study summary](../experiments/opening/human_final/study-summary.md) links the cross-study tables. The [human evaluation](../experiments/opening/human_final/README.md) links the detailed results and audit commands. The final figures are available as vector PDFs for [outcomes](../experiments/opening/human_final/matched-outcomes.pdf) and [paired effects](../experiments/opening/human_final/paired-effects.pdf). The [report renderer](../opening_publication.py) uses the private archive layout, ReportLab and the local Arial and Georgia fonts. ReportLab is optional for the application and public checks.

## 1 · Clone and install

Use Git, [uv](https://docs.astral.sh/uv/), Python 3.11 and a terminal. Private clones require GitHub access. The full application was tested on Apple Silicon macOS. It needs Metal for MLX and PyTorch MPS. Allow several GB for dependencies and models. No minimum RAM or disk benchmark was established. Node.js is required for annotation packet checks. The local UI has no hosted endpoint or mandatory API credentials.

```sh
git clone https://github.com/devkhurana02/Rag_Hallucination.git Rag_Hall
cd Rag_Hall
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-live.txt
uv pip check --python .venv/bin/python
uv venv --python 3.11 .generator
uv pip install --python .generator/bin/python -r requirements-generator.txt
uv pip check --python .generator/bin/python
.venv/bin/python -m unittest -v
```

The main environment runs tests, detection, analysis and Streamlit. `requirements.txt` is the original research environment snapshot. The live lock adds the UI, encoder and FAISS. Keep the MLX dependencies in `.generator`. Examples invoke each interpreter explicitly. If preferred, activate the main environment on macOS/Linux with `source .venv/bin/activate` or in Windows PowerShell with `.\.venv\Scripts\Activate.ps1` after creating it with uv. These activation commands do not port the MPS/MLX app to Windows or Linux.

### Rebuild charts without model downloads

```sh
uv venv --python 3.11 .figures
uv pip install --python .figures/bin/python -r requirements-figures.txt
.figures/bin/python experiments/figures.py
.figures/bin/python -m unittest tests.test_evidence
```

On Windows use `.\.figures\Scripts\python.exe` in place of `.figures/bin/python`. Plots go to [docs/results](results/benchmark.png). Their input data are the committed aggregates. Font and library differences can change pixels.

## 2 · Prepare the QA corpus and app

```sh
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw
git -C data/raw checkout --detach "$(cat reports/dataset_revision.txt)"
.venv/bin/python prepare.py
.venv/bin/python sample.py
.venv/bin/python cache_models.py
.venv/bin/python cache_models.py --check
.venv/bin/python retrieval.py
./run_live.sh
```

Open `http://127.0.0.1:8517` on the same machine. Stop the server with Ctrl+C. Then run `./run_live.sh --test` for a real Streamlit check or `.venv/bin/python smoke_live.py` for the pipeline probes. The latter writes a local report. The tests use local models and may take time on first load.

The launcher defaults to the standard Hugging Face cache and forces offline use. For another cache, export `HF_HOME` in the same shell **before** downloading models and launching. See [.env.example](../.env.example). No dotenv loader is required. The app stores its local runtime home below ignored `data/`.

## 3 · Reproduce the original baseline

Run after data preparation. The benchmark can fetch just the detector when online. The recorded run used MPS. `--device cpu` is also accepted by the benchmark. CPU parity was not tested.

```sh
.venv/bin/python benchmark.py --test --device mps
.venv/bin/python analyze.py
.venv/bin/python -m unittest -v
```

Expect 900 entries in `reports/test_predictions.jsonl`, plus `test_metrics.json`, `intervals.json` and `baseline.md` in that directory. Without `--test` the benchmark runs a six-answer training smoke sample. Do not use Python optimization flags that disable research assertions.

## 4 · Run a new matched study

After the baseline and model setup, run the following in order.

```sh
.generator/bin/python generate_shift.py
.venv/bin/python package_review.py
.venv/bin/python predict_shift.py
```

Complete the blind `reports/review.html` locally. Keep the exported file in the ignored reports directory. The run ID is bound to the generated answers. Never reuse labels from a different run.

```sh
.venv/bin/python validate_review.py reports/grounding-review-completed.json
.venv/bin/python evaluate_shift.py reports/grounding-review-completed.json
.venv/bin/python evaluate_shift.py reports/grounding-review-completed.json --final
```

The default budget is 10%. The last command creates `reports/shift_final/`. It does not change the live configs.

## 5 · Controlled generation and two-reviewer studies

For **new training**, use a separate study directory from the start. The normal checkout ships a copy of the historical coefficients for tests, while `confirm400.py freeze` requires a new output directory. Export a clean source tree without the test fixture, then run the installation, data preparation and generation steps there. This keeps the published coefficients intact.

```sh
study=$(mktemp -d)
git archive HEAD -- . ':(exclude)data/confirm400' | tar -x -C "$study"
cd "$study"
```

First follow the [SQuAD download instructions](../data/README.md). The historical streamed Mistral loader needs pinned metadata in `data/verbosity/mistral_files`. It uses curl to stream and checksum approximately 4.08 GB of weights during loading. It requires network access even after the live cache is populated.

```sh
.venv/bin/python -c 'from huggingface_hub import snapshot_download; from verbosity_generate import MODELS; repo,rev=MODELS["mistral"]; snapshot_download(repo,revision=rev,allow_patterns=["*.json","tokenizer.model"],local_dir="data/verbosity/mistral_files")'
.venv/bin/python verbosity_sources.py
.generator/bin/python verbosity_generate.py qwen
.generator/bin/python stream_mistral.py
.venv/bin/python verbosity_package.py
.venv/bin/python verify_packets.py
.venv/bin/python verbosity_predict.py
.venv/bin/python calibration_sources.py
.generator/bin/python calibration_generate.py qwen
.generator/bin/python calibration_generate.py mistral
.venv/bin/python calibration_review.py
.venv/bin/python calibration_predict.py
```

In `reports/calibration400/` use `Reviewer_A.html` and `Reviewer_B.html` in separate reviewer sessions. Save both completed exports there under the names below. If disputes exist, create the adjudication form, resolve all disputes independently and export its completed JSON before training.

```sh
D=reports/calibration400
.venv/bin/python calibration400.py "$D/calibration400-A.json" "$D/calibration400-B.json"
.venv/bin/python calibration_adjudicate.py
# After completing Adjudicator.html
.venv/bin/python calibration400.py "$D/calibration400-A.json" "$D/calibration400-B.json" --resolved "$D/calibration400-resolved.json" --train
.venv/bin/python confirm400.py freeze
.venv/bin/python confirm_sources.py
.generator/bin/python confirm400.py qwen
.generator/bin/python confirm400.py mistral
.venv/bin/python confirm_review.py
```

For a unanimous development review omit the adjudication command and `--resolved` argument. For confirmation complete both reviewer packets in `reports/confirm400/`. With disputed items, the original sequence was as follows.

```sh
C=reports/confirm400
.venv/bin/python confirm_review.py "$C/confirm400-A.json" "$C/confirm400-B.json"
.venv/bin/python confirm_adjudicate.py
.venv/bin/python confirm_predict.py
# After completing Adjudicator.html
.venv/bin/python confirm_evaluate.py "$C/confirm400-resolved.json"
```

The original confirmation evaluator expects a resolution file and the specified design. A different number of non-refusals or no disagreements can require adapting archive-specific assertions before starting a new protocol. Never change labels to meet those expectations. Inspect machine-readable `metrics.json` in development and `results.json` in confirmation. New reviews need not reproduce the historical numbers.

### Historical archive only

The study-specific report writers `report_calibration400.py` and `report_confirm400.py` contain original counts and narrative and assume particular cohort sizes. They are for the original design only. Other archive-dependent analyses require intact hashes, private exports, case coding or review keys. For example, `sensitivity.py` checks `cases.tsv` and `original.sha256`, `verbosity_eval.py` checks `review.sha256`, and `claim_analysis.py` uses `reports/claims/codes.txt`. The historical length lock records an absolute script key. Keep the original workspace for exact provenance checks.

With access to an already completed archive, the reducer below reads it without altering the original. Supply an unused output filename.

```sh
.venv/bin/python experiments/summarize_archive.py /path/to/completed/reports reports/rebuilt-summary.json
```

The committed summaries allow independent plotting and aggregate consistency checks. Reconstructing human judgments, paired bootstrap samples or arbitrary new thresholds from aggregates alone is impossible.

## 6 · Offline detector and revision studies

The follow-up scripts reuse previous sealed runs. Their command guides use a private workspace containing the repository at `Rag_Hall/`, alongside the historical `data/` and `reports/` trees. The public tables support result checks without these inputs. Exact replay depends on the private inputs and matching versions.

| Study | Protocol or commands | Published results |
|---|---|---|
| HHEM | [Paired design](../experiments/hhem/protocol.md) | [Detector comparison](../experiments/hhem/README.md) |
| Selective revision | [Reproduce](../experiments/revision/reproduce.md) | [Human assessment](../experiments/revision/human_final/README.md) |
| Quality-aware selection | [Reproduce](../experiments/quality/reproduce.md) | [Three strategies](../experiments/quality/human_final/README.md) |
| Extra-sentence checks | [Reproduce](../experiments/claim_verify/reproduce.md) · [Correction](../experiments/claim_verify/correction.md) | [Four strategies](../experiments/claim_verify/human_final/README.md) |
| Opening verification | [Reproduce](../experiments/opening/reproduce.md) | [Five strategies](../experiments/opening/human_final/README.md) |

## Troubleshooting

| Symptom | Check |
|---|---|
| Local snapshot unavailable | Run `cache_models.py` online with the same `HF_HOME` and clear any shell-level offline override during downloads |
| Missing JSONL or index | Confirm the dataset is under `data/raw/dataset`, then rerun preparation and retrieval |
| MLX or MPS error | Use native Apple Silicon Python and the correct environment. Check `.generator/bin/python` exists |
| Every answer deferred | Check the 10% policy, retrieval gate, refusal and inference status. A diagnostic reason appears in the app |
| Directory or hash mismatch | Use a new checkout for another run. Preserve existing packets and outputs together |
| Port 8517 busy | Stop the prior local session before relaunching |
| Tests skipped | Use verbose output to see the absent archive or manifest. A skipped integration check supplies no evidence of success |
