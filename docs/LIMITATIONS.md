# Limits and next experiments

[Results](RESULTS.md) · [Demo](DEMO.md)

| What could go wrong | Evidence here | Stronger test |
|---|---|---|
| A plausible detail is missing from the passages | The verifier measures support relative to supplied text. The solar demo highlights plausible disadvantages | Collect a separate factual-correctness judgment and a passage-support judgment |
| Search returns weak or misleading evidence | Only the best cosine must reach .45. Other hits may be poor. The benchmark supplies its own evidence | Label relevance, answerability and unsupported releases on fresh retrieved queries |
| A confident support decision hides a conflict | All four conflict cases in the exploratory miss audit passed the 15% policy | Add contradiction and relation checks and compare at matched release coverage |
| More decisions mask fewer useful answers | The combined 15% rule released no detailed Qwen3 answers | Prespecify minimum releases per condition and report uncertainty for release risk |
| Differences reflect several changes at once | Models differ in scale, prompts, quantization, refusals and annotation protocol | Use more generators and paired claim-preserving rewrites at controlled lengths |
| Labels and boundaries vary | Adjudication involved 144 confirmation items, including span-only disagreements | Replicate with independent reviewers and atomic-claim judgments |
| Benchmark performance overstates transfer | Training provenance is incomplete, source selection is narrow and there are only 100 confirmation articles | Test another domain and detector against a frozen plan, with a sample size justified by subgroup precision |
| The local application cannot serve concurrent production traffic | One serialized pipeline, a new MLX worker per request, no access control or service monitoring | Profile per-stage latency, test a persistent worker and evaluate privacy before deployment |

The Brier result is evidence for a specific comparison. It does not establish a universal safe operating point, an isolated generator effect, a per-word causal mechanism or superiority over unrelated detectors. The study has no public row-level annotation release, external replication or production traffic evaluation. A conference submission should include a shareable protocol and permitted replication data, a second detector baseline, and evaluation with actual retrieval. No new intervention should be selected on the existing confirmation set and then presented as confirmed by that same set.
