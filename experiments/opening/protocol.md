# Opening claims and adaptive abstention

## Fresh sample

Use 100 questions from 100 previously unused SQuAD v1.1 training articles. Exclude all 432 earlier controlled examples and 989 historical RAGTruth sources at the previous exact-match and character TF-IDF limits of 0.75 for questions and 0.65 for passages. Apply the same limits within the new sample. Require 90–205 words of evidence. Prioritize the old how/why wording, then other non-quantity how questions, explanatory what questions and finally broader what questions, using fixed hashes to order ties. Analyze how/why and what separately. No reference answers or reviewer labels enter selection. Do not compare absolute rates across cohorts as a treatment effect.

Use identical detailed prompts and evidence for Qwen3-1.7B and Mistral-7B-Instruct-v0.3 under the archived deterministic settings. Replay the frozen first-sentence extraction, quality-aware revision, corrected extra-sentence verification and confidence ranking. Preserve earlier studies and live settings.

## Decision rules fixed before generation

The adaptive method starts with the previous extra-sentence verifier's natural offers. Never reinstate an earlier abstention. Independently split the opening of every draft, including original acceptances, for auditing. Use the previous corrected example-free Qwen3 prompt with a blank background for openings. Verify every remaining sentence of a previously accepted original using the preceding sentences as background. For two-sentence edits use the existing corrected verification of the proposed extra sentence. The splitter never sees the passage. It never writes an answer.

For each tested sentence require the intact sentence and every split claim to have HHEM unsupported score below 0.20 and LettuceDetect maximum at most 0.50 against the full evidence. Each claim must also have HHEM score below 0.20 against its best one- or two-sentence evidence window, with content overlap at least 35%. Keep the earlier parse, number, polarity, degree and 80% content coverage checks. Invalid or empty decomposition fails closed. Pipeline corruption or missing scores stop the run.

Abstain if the opening fails. For a multi-sentence offer require all later checks plus whole-answer HHEM below 0.50 and LettuceDetect at most 0.50. Apply the archived combined confidence model using the generator, exact returned text length and its own LettuceDetect score. Require supported confidence at least 0.72. Raise the threshold to 0.84 when any retained sentence or claim has an HHEM score at least 0.10, LettuceDetect score at least 0.25, or a claim has local overlap below 50%. If a longer offer fails, try its exact checked opening, recomputing confidence and threshold on that opening alone. Otherwise abstain. These thresholds reuse two earlier confidence settings. The adaptive rule is experimental and confers no error guarantee.

## Outcomes

Report natural coverage, matched coverage and ablations for the opening check by itself, all checks without the confidence rule, and uniform 0.72 and 0.84 cutoffs. Match the four baselines to the adaptive release count within each generator using the previous ordering. Prioritize earlier original acceptances in predicted-risk order, then use HHEM, LettuceDetect and ID for edited offers or estimated risk and ID for unedited ranking.

Primary comparison is adaptive versus previous extra-sentence verification. Primary endpoint is supported, complete and coherent releases per input at matched coverage. Also report passing explanations, unsupported share of returned answers, uncontrolled coverage, errors among additions, generator and question-family results, and the effect of rejecting openings on the same drafts. Use 5,000 paired article bootstrap draws with seed 42. Treat comparisons to the remaining controls and diagnostic variants as secondary. Report risk and coverage together.

Two independent blinded forms must cover the union of all exact question, evidence and response triples among originals, eligible edits and every standalone opening, including withheld openings. Rate grounding, completeness, coherence and detail. Require adjudication for disagreements and uncertainty before final evaluation. Do not infer accuracy from detector agreement.
