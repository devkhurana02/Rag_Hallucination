# When does shortening a RAG answer help?

**Final human assessment of selective revision · 15% policy setting · 19 matched cases**

Selective deletion turned **11 of 16 unsupported drafts** into supported answers. It preserved grounding on the other three drafts. Among the resulting 19 answers, 14 were supported and **12 were also complete and coherent**. Keeping just the opening sentence passed all three checks in 13 cases. Only four pairs differed in wording, so these data give little basis for preferring one editing method overall.

The practical benefit was more answers. The frozen policy released 162 of 399 substantive answers. Selective revision increased that to 181. Human judgments put the unsupported share at **11.05%**, up from 9.26%. Simply taking the 181 highest-confidence originals also yielded 11.05%. The evidence supports repairing some individual answers. It does not establish that selective deletion outperforms confidence ranking at equal coverage.

![Human ratings for three versions of the same 19 answers](comparison.png)

[Counts and reviewer sensitivity](quality.csv) · [Paired changes](paired_differences.csv) · [Release policies](policies.csv) · [Policy intervals](policy_intervals.csv) · [Generator breakdown](subgroups.csv)

## What was reviewed

The earlier study held 237 of 399 substantive confirmation answers back at the 15% setting. Selective deletion passed the frozen checks on 19 of them. All 19 came from prompts requesting detailed answers. They are the entire set of additions under this policy and a selected subset of the broader experiment. No model or threshold was refitted.

For each addition, reviewers judged the original, the selectively edited answer and the first sentence alone against the same evidence. The 57 answer versions reduce to **42 distinct texts across 18 questions** because the two edits were identical in 15 cases. Blinded packets used separate orderings and aliases. Scoring reused a judgment for an exact match within a case. The 19 cases comprise five Qwen3 and 14 Mistral responses.

Both reviewers completed all ratings. They agreed on 158 of 168 fields, with exact agreement on all four fields for 32 of 42 items. Cohen’s κ was 0.9050 for grounding, 0.8993 for completeness, 0.8065 for coherence and 0.8125 for detail. The adjudicator resolved ten disputed fields. All agreed ratings were preserved. No rating remains uncertain. The new grounding judgments for the 19 unedited drafts agreed with the earlier verdicts in every case.

## Answer quality on the same cases

| Human judgment | Original draft | Selective deletion | First sentence |
|---|---:|---:|---:|
| Supported | 3/19 (15.8%) | 14/19 (73.7%) | 15/19 (78.9%) |
| Complete | 18/19 | 16/19 | 16/19 |
| Coherent | 16/19 | 15/19 | 17/19 |
| **Supported, complete and coherent** | **3/19 (15.8%)** | **12/19 (63.2%)** | **13/19 (68.4%)** |
| Useful explanation | 7/19 | 2/19 | 0/19 |
| Bare answer | 0/19 | 15/19 | 19/19 |
| Distracting detail | 12/19 | 2/19 | 0/19 |
| All three checks plus useful explanation | 3/19 | 2/19 | 0/19 |
| Median words | 80 | 24 | 19 |

**What counts as a good answer depends on the task.** The three-check measure requires simultaneous support, completeness and coherence. A concise answer can pass. For a user who requested an explanation, the stricter measure also requires useful detail. A useful explanation can contain an unsupported claim, which is why the detail row alone cannot stand in for overall quality. Both combined measures are descriptive analyses of the four human ratings.

Selective deletion gained ten passes and lost one on the three-check measure versus the original, a net increase of 47.4 percentage points (paired 95% interval +16.7 to +73.7). Support alone increased by 57.9 points (+33.3 to +80.0). Against the first sentence, selective deletion lost one pass and gained none, a change of −5.3 points (−16.7 to 0.0). Both individual reviewers independently counted 12 selective passes and 13 first-sentence passes before adjudication.

### The four cases that distinguish the editing methods

| Question topic | Effect of retaining later sentences |
|---|---|
| Syria’s economy | The added policy context was supported and useful. Both versions passed all three checks. |
| Mexico City borough elections | The earlier appointment system clarified the change to elections. Both versions passed. |
| Mate guarding in birds | A direct answer was followed by a contradictory refusal. The first sentence passed, the longer edit failed grounding and coherence. |
| Plant-root communication | An abrupt switch to plant stress broke coherence. Both versions were judged supported but incomplete. |

These four edits retained 61 words beyond the opening sentences. Two additions helped explain the answer, and two disrupted coherence. This is why retained word count alone cannot measure how much helpful information survived.

## What the earlier span estimate missed

The earlier analysis traced old unsupported spans through each edit. It identified **2 of the 5** selectively edited answers that humans judged unsupported. Both retained exaggerated wording about the degree of a claim. The new review found three more, bringing the error rate **among the 19 additions** from 10.53% to **26.32%**.

- The bird answer retained a refusal after answering the question.
- A historical answer inferred that a person did not react because the evidence described no reaction. It also relied on a questionable premise.
- An answer on scent marking used “primarily,” implying a comparison absent from the evidence.

The new assessment evaluates the full surviving text. A newly identified issue can have been present in the original draft. Deletion itself need not have introduced it. Two further revisions were grounded but failed the combined quality check. One was the plant example. The other promised several ways to keep floor leaders informed and omitted every mechanism. That original had passed all three checks.

## Effect on the frozen release policy

The 399-answer denominator excludes one refusal, as in the original study. Existing releases keep their archived human grounding verdicts. The 19 added releases use the new adjudicated judgments. Only the matched cases have all four quality dimensions. The table reports factual grounding for the full policy.

| Policy or diagnostic comparison | Released | Coverage | Unsupported among releases |
|---|---:|---:|---:|
| Frozen original | 162 | 40.60% | 15/162 (9.26%) |
| Selective deletion | 181 | 45.36% | 20/181 (11.05%) |
| First sentence on those same 19 additions | 181 | 45.36% | 19/181 (10.50%) |
| Unedited drafts on those same 19 additions | 181 | 45.36% | 31/181 (17.13%) |
| 181 originals with the lowest predicted risk | 181 | 45.36% | 20/181 (11.05%) |
| Selective edits scored with original length | 167 | 41.85% | 15/167 (8.98%) |

- **Access.** The system delivered 161 supported answers versus 147 before editing, an increase of 14. Coverage rose by 4.76 points (95% interval +2.75 to +6.80). The unsupported share rose by 1.79 points (−0.24 to +4.20). The interval admits both a small reduction and an increase in risk.
- **Equal coverage.** Selective revision reduced errors by 11 relative to releasing the same unedited drafts. Relative to confidence ranking, the difference was zero (−3.14 to +3.05 points). The matched-count ranking is a retrospective comparator. A tie in observed errors does not establish equivalence.
- **Length.** Only five edits passed when the word-count feature stayed at the original value. All five were supported. The other 14 edits account for all five unsupported additions. This sensitivity check motivates calibration on independently reviewed revisions. It does not establish a causal effect of shortening.
- **Subgroups.** Qwen3 detailed releases went from 0 to 5 per 100, with 2/5 unsupported. Mistral detailed releases went from 10 to 24 per 100, with 3/14 additions unsupported and 3/24 unsupported overall. Across detailed answers, 5/29 releases (17.24%) were unsupported. Neither short-answer group changed. These small selected samples cannot establish a stable generator ordering.

The overall rate is below the nominal 15% setting, while the added answers and detailed subgroup each exceeded it. This is an empirical finding on reused data. The original threshold cannot certify an error ceiling for edited answers.

## How far the reviews extend

The review set covers every selective edit released at 15%. Only part of the broader alternatives was rated. The following ranges count every unreviewed edit as supported at the low end and unsupported at the high end. They are missing-label bounds, separate from sampling intervals.

| Strategy at 15% | Total released | Reviewed additions | Unreviewed additions | Full-policy unsupported share |
|---|---:|---:|---:|---:|
| Selective deletion | 181 | 19/19 | 0 | 11.05% |
| Clean prefix | 195 | 19/33 | 14 | 9.74–16.92% |
| Prefix with clause trim | 195 | 18/33 | 15 | 9.23–16.92% |
| First sentence on every eligible input | 275 | 19/113 | 94 | 6.91–41.09% |

For clean prefixes, all 19 reviewed cases matched the first-sentence text. One additional Mistral opening outside the selected cases also matched the text of a Qwen3 opening on the same question. It was excluded from the matched set because its source draft was different. The bounds conservatively leave that out-of-sample release unrated.

At the 10% setting, the nine selective additions were a subset of the reviewed outputs. All nine were supported, giving 8/108 unsupported overall (7.41%). At 20% and 25%, there were 12 and 21 unreviewed additions respectively. Full-policy risk is bounded at 13.81–18.83% and 15.44–23.55%. Eligibility changes with the threshold as more original drafts are released unchanged. No ratings were imputed.

## Research conclusion

The strongest supported claim is that **shortening can repair factual grounding on selected withheld answers, while sometimes losing the information the question asks for**. The results do not establish superiority over a first-sentence control or an equal-coverage confidence ranking. The earlier estimate from surviving marks overstated repair success. A first-sentence control should remain in the study, especially for direct questions. For explanation requests, a policy also needs to check that the answer retained a useful, relevant explanation.

Keep the live policy unchanged. A prospective comparison should freeze the revision and release rules on separate reviewed development edits, evaluate every distinct output from competing policies on fresh questions, and report supported, complete and coherent releases per input alongside risk at the same coverage. For detailed prompts, predefine a separate explanation requirement. Check contradictions, ungrounded qualifiers and empty lead-ins before release.

### Method and reproducibility

Paired percentile intervals use 5,000 draws with seed 42. The matched analysis resamples 18 source articles, keeping the two generators on a shared source together. The policy analysis resamples all 100 confirmation articles. Estimates are weighted by answers. The fitted policies and the selected set for confidence ranking remain fixed in every draw. The intervals describe sampling variation conditional on this design. With four distinct edit pairs, small subgroups and several exploratory comparisons, the intervals are descriptive and can be narrow for rare outcomes. They omit reviewer and model-fitting uncertainty.

Run `Rag_Hall/.venv/bin/python -B Rag_Hall/revision_human.py` from a fresh private research workspace with the locked experiment and the three review exports in place. The script refuses to overwrite a completed run. Use `revision_human_figure.py` with Matplotlib to redraw the chart from the aggregate counts. The private run retains the reconciled labels, matched case ledger, file checksums and adjudication audit. The checkout summary contains aggregates only.
