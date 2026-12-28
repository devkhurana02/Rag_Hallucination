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
| Benchmark performance overstates transfer | LettuceDetect and HHEM both use RAGTruth as a training resource. The HHEM comparison reused existing evidence and judgments | Test another domain against a frozen plan, with a sample size justified by subgroup precision |
| Shortening removes useful context | All 31 passing adaptive answers were bare answers. Of the 34 openings rejected only by local HHEM, reviewers supported 23 | Compare evidence selection methods on fresh inputs with a minimum useful-explanation rate |
| Matched coverage masks selection differences | The two main strategies answered only 16 drafts in common out of 37 returns each | Report passes per input, shared-input behavior, explanatory detail and the share of returns with unsupported content |
| The local application cannot serve concurrent production traffic | One serialized pipeline, a new MLX worker per request, no access control or service monitoring | Profile per-stage latency, test a persistent worker and evaluate privacy before deployment |

The Brier result applies to a specific comparison. It cannot establish a universal safe operating point, an isolated generator effect or a causal effect per word. The [detector comparison](../experiments/hhem/README.md) is retrospective. The [final opening study](../experiments/opening/human_final/README.md) used 100 fresh articles, with only 37 returns per matched policy. Its adaptive unsupported share of 13.5% has a 95% interval of 3.1% to 26.3%.

The repository includes aggregate evidence, study protocols and analysis code. Individual reviews remain private. Independent replication and a labeled evaluation of actual retrieval would strengthen deployment claims. Any policy selected from these results needs a separate evaluation on fresh data.
