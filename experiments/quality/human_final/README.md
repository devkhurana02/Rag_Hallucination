# When does keeping a second sentence help?

**Final human evaluation · 100 fresh questions · 200 drafts · 436 distinct answers**

First-sentence extraction delivered the most supported, complete and coherent answers. It passed all three checks on **101 of 200 inputs**, compared with **73** for quality-aware revision and **34** for confidence ranking. Each method returned exactly 147 answers.

The result changes when a useful explanation is required as well. Quality-aware revision delivered **33** such answers, versus **9** for first-sentence extraction and **26** for confidence ranking. The advantage over extraction was clear in this sample. The comparison with ranking was inconclusive for this stricter outcome.

![Human outcomes at matched coverage](comparison.png)

## What the experiment measured

Each question came from a different SQuAD v1.1 article unused in earlier project experiments. Qwen3-1.7B and Mistral-7B-Instruct-v0.3 received identical evidence and a request for a detailed answer. The experiment counts each generator–question combination as one input. An answer was unsupported if **any** factual claim went beyond the supplied passage. A short answer could be complete.

The frozen 15% policy accepted 13 unedited drafts. All strategies retained those answers. Quality-aware revision kept the opening sentence of an eligible draft and, where possible, one additional sentence selected for relevance and evidence support. The extraction control kept the opening alone. Both editing methods checked the resulting text with LettuceDetect and HHEM. Confidence ranking selected unchanged drafts by estimated risk. Each method added 134 answers for a total of 72 Qwen3 and 75 Mistral releases. One refusal remained withheld.

The primary outcome counts answers passing grounding, completeness and coherence together, divided by **all 200 inputs**. Abstention contributes zero. The secondary outcome also requires useful explanatory detail. The unsupported rate divides unsupported answers by **returned answers**. These are distinct measures. For example, a supported fragment can fail completeness.

## Equal coverage, different outcomes

| Measure | First sentence | Quality-aware | Confidence ranking |
|---|---:|---:|---:|
| Returned | 147 | 147 | 147 |
| Supported | 117 | 87 | 34 |
| Complete | 120 | 125 | 143 |
| Coherent | 146 | 134 | 121 |
| Useful detail considered separately | 11 | 60 | 88 |
| **Passes all three checks / 200** | **101 (50.5%)** | **73 (36.5%)** | **34 (17.0%)** |
| Also gives a useful explanation / 200 | 9 (4.5%) | 33 (16.5%) | 26 (13.0%) |
| Unsupported / 147 | 30 (20.4%) | 60 (40.8%) | 113 (76.9%) |
| Unsupported among the 134 additions | 29 (21.6%) | 59 (44.0%) | 112 (83.6%) |
| Median words | 20 | 34 | 75 |
| Within requested 70–100 words | 1 | 3 | 80 |

The improvement in useful explanations over extraction is meaningful even though just three quality-aware responses met the requested word range. Usefulness assesses the substance of the explanation. Word count measures adherence to the prompt.

### Paired differences

Each cell gives the first method minus the comparison method in percentage points, followed by its 95% paired bootstrap interval. A positive number favors the first method for the pass outcomes. For the unsupported rate, a negative number is better.

| Comparison | Passes per input | Also useful per input | Unsupported among returns |
|---|---:|---:|---:|
| Quality-aware minus first sentence | −14.0 [−21.0, −7.0] | +12.0 [+7.5, +17.5] | +20.4 [+13.2, +27.7] |
| Quality-aware minus ranking | +19.5 [+12.0, +27.0] | +3.5 [−2.0, +9.0] | −36.1 [−43.9, −28.5] |
| First sentence minus ranking¹ | +33.5 [+26.0, +41.0] | −8.5 [−12.5, −5.0] | −56.5 [−64.5, −48.7] |

¹ Supplementary comparison. The pre-specified comparisons were the two involving quality-aware revision. All intervals use 5,000 paired draws of 100 source articles with replacement, seed 42. Each draw keeps the two generators and every policy for an article together. Decisions stay fixed. Intervals are pointwise and do not adjust for multiple comparisons.

## Why the primary outcome fell

At matched coverage the two editing strategies returned answers on 127 of the same inputs. They gave identical text on 60 and differed on 67. In all 67 different pairs, the quality-aware version retained the same opening and added one sentence.

| On the 67 different pairs | First sentence only passes | Both pass | Quality-aware only passes | Neither passes |
|---|---:|---:|---:|---:|
| Grounding | 25 | 32 | 0 | 10 |
| Completeness | 0 | 48 | 6 | 13 |
| Coherence | 9 | 58 | 0 | 0 |
| All three | 26 | 19 | 2 | 20 |
| All three plus useful detail | 0 | 0 | 21 | 46 |

Retaining the extra sentence lost 26 passes and gained two, a **net loss of 24**. Each strategy also returned answers for 20 inputs that the other withheld. Extraction passed 10 of those and quality-aware revision passed six. Together, wording and selection account for the full 28-answer gap. Of the 24 extra passes with useful explanations, 21 came from the different wordings on common inputs and three from selection.

Two examples illustrate the decisions.

- **Glaciers.** Mistral correctly attributed the rigidity of the upper ice to low pressure. The extra sentence said that rigidity prevents crevasses. The passage explicitly described crevasses forming in that region. This longer answer passed both detectors and failed human grounding.
- **New York City’s Board of Estimate.** Both generators named the constitutional clause in the opening. The additional sentence explained the unequal representation of boroughs with very different populations. That made the answers complete. Both gains on the three-check outcome came from this one question.

Before matching release counts, the two methods edited **133 common drafts**, including 80 with different wording. On those 80, the original, quality-aware and first-sentence versions passed all three checks 10, 24 and 51 times respectively. The additional sentence improved completeness on seven pairs and lost grounding on 28. This separate comparison includes all eligible shared edits, even those removed to equalize coverage.

### Why confidence ranking had so many unsupported answers

After the refusal was excluded, only **35 of 199 eligible unedited drafts** were fully supported. Ranking selected 34 of those 35. With the same per-generator quotas, even a selector that knew the final labels could have returned at most 35 supported originals. That leaves a minimum of 112 unsupported answers out of 147, versus 113 observed. This retrospective bound explains why the large difference from revision cannot be attributed to poor ordering alone. Revision could remove unsupported material while ranking had to keep each answer intact.

## Generator differences

Each generator contributed 100 inputs. The last two columns use all 100 as the denominator.

| Generator | Method | Unsupported / returned | Passes | Also useful |
|---|---|---:|---:|---:|
| Qwen3 | First sentence | 18/72 (25.0%) | 45 | 0 |
| Qwen3 | Quality-aware | 41/72 (56.9%) | 25 | 13 |
| Qwen3 | Ranking | 70/72 (97.2%) | 2 | 1 |
| Mistral | First sentence | 12/75 (16.0%) | 56 | 9 |
| Mistral | Quality-aware | 19/75 (25.3%) | 48 | 20 |
| Mistral | Ranking | 43/75 (57.3%) | 32 | 25 |

The primary difference between quality-aware revision and extraction was −20 points for Qwen3 (95% interval −29 to −11) and −8 for Mistral (−16.0 to 0.0). The latter includes zero. Quality-aware revision delivered more passing explanations than extraction for both generators. Compared with ranking, it delivered 12 more for Qwen3 and five fewer for Mistral. Only three Qwen3 originals and 32 substantive Mistral originals were supported. These subgroup results describe the tested checkpoints and prompts.

## Coverage and the 15% error budget

The main editing rules used native detector thresholds on edits. The original 15% confidence rule was fitted to unedited drafts. Applying it again to the edited answers was a planned sensitivity analysis. The following comparisons use each rule’s full output without matching release counts.

| Policy | Returned / 200 | Unsupported among returns | 95% interval | Passes | Also useful |
|---|---:|---:|---:|---:|---:|
| Original frozen rule | 13 (6.5%) | 1/13 (7.7%) | 0.0–25.0% | 12 | 7 |
| First sentence | 172 (86.0%) | 44/172 (25.6%) | 18.9–32.6% | 111 | 9 |
| Quality-aware | 147 (73.5%) | 60/147 (40.8%) | 33.3–48.4% | 73 | 33 |
| First sentence plus original confidence rule | 128 (64.0%) | 15/128 (11.7%) | 6.7–17.3% | 100 | 8 |
| Quality-aware plus original confidence rule | 74 (37.0%) | 10/74 (13.5%) | 5.7–22.2% | 57 | 18 |

**No matched strategy met the 15% target.** Both stricter editing variants fell below 15% in aggregate, but their intervals extend above it. Their Qwen3 unsupported rates were 11/59 (18.6%) for extraction and 3/19 (15.8%) for quality-aware revision. Mistral rates were 4/69 (5.8%) and 7/55 (12.7%). An overall point estimate below 15% cannot establish a reliable bound for either generator.

For a concise-answer setting, the strongest candidate for further testing is extraction with the original confidence rule. It returned 100 passing answers while keeping the observed unsupported rate at 11.7%. For detailed explanations, a next experiment could check the new claim in each extra sentence against the passage and fall back to the supported opening if that check fails. Any new rule needs separate development and fresh evaluation before a deployment claim.

## Review quality and limitations

Two independently ordered, blinded forms covered 493 output versions deduplicated to 436 question–passage–answer combinations. Reviewers agreed on 1,605 of 1,744 ratings (92.03%). Cohen’s κ was 0.875 for grounding, 0.744 for completeness, 0.855 for coherence and 0.757 for detail. Adjudication resolved 139 fields on 127 answers. All other ratings were preserved. The primary ranking held for each reviewer before adjudication. In extraction, quality-aware and ranking order, reviewer A counted 102, 81 and 39 passes. Reviewer B counted 104, 75 and 32.

The fixed design tests detailed how and why questions on supplied evidence. It cannot determine performance with live retrieval, short prompts or other domains. A single unsupported statement fails the whole answer, so long drafts have more opportunities to fail. The paired edit breakdown and ranking bound are explanatory analyses on these data. They do not establish how a new sentence selector would perform.

## Results and checks

- [Scores by strategy and generator](quality.csv) · [Paired differences](paired.csv) · [Shared edits](common_edits.json)
- [Individual intervals](supplement/policy_intervals.csv) · [First sentence versus ranking](supplement/first_vs_ranked.csv)
- [Edit transitions](supplement/edit_transitions.csv) · [Eligible originals](supplement/ranking_pool.csv) · [Reviewer sensitivity](supplement/reviewer_sensitivity.csv)

The audit replayed decisions from the archived detector outputs, joined blinded reviews using the displayed text, checked every resolution and recomputed all policy counts and paired intervals. The review files, earlier experiments, model thresholds and live settings were left unchanged.
