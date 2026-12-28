# Project walkthrough

[Live Evidence desk](#live-evidence-desk) · [Human review](#human-review-and-adjudication) · [Run locally](REPRODUCIBILITY.md) · [Decision rules](METHODOLOGY.md) · [Overview](../README.md)

Follow one question through the live app, compare three decisions, then see how the research team evaluates answers offline. The [one-minute GIF](screenshots/walkthrough.gif) loops automatically. Use the stills below to inspect each step.

![Live retrieval, generation and verification followed by a fictional review exercise and the five-strategy study results](screenshots/walkthrough.gif)

| Start | Stage | What to look for |
|---|---|---|
| 0:00 | [Question and retrieval](screenshots/01_homepage.png) | The app searches RAGTruth for three passages about ocean waves. |
| 0:06 | [Generation and verification](screenshots/09_flagged_answer.png) | Qwen3 drafts the answer. LettuceDetect checks it against the passages. |
| 0:12 | [Decisions](#live-evidence-desk) | Compare flags with and without [highlighted text](screenshots/07_highlighted_spans.png), a [supported answer](screenshots/08_supported_answer.png) and an [abstention](screenshots/10_abstain_decision.png). |
| 0:28 | [Independent review](screenshots/14_review_example.png) | A fictional example shows how a complete answer can overstate the evidence. |
| 0:43 | [Adjudication](screenshots/15_adjudication_example.png) | The adjudicator resolves the grounding dispute and keeps three agreed ratings. |
| 0:53 | [Study results](screenshots/16_matched_results.png) | Compare the five strategies at 37 returns each, including how often a passing answer includes useful detail. |

## Live Evidence desk

Choose a calibration budget, type a question, then select **Ask and verify**. Expand each passage to check the draft. Switching policies reuses the same inference record. The browser shows flagged and deferred drafts for inspection, so a user can still read an unsafe answer.

The opening sequence uses Chrome captures from the wave query with shorter loading pauses for playback. The solar and Bluetooth examples use separate Streamlit runs at the same exploratory 15% budget. These are model decisions without independent human verdicts. The expandable records list all three passage IDs and cosine scores.

### Supported · connecting devices

**Question** — how do wireless bluetooth adapter work

> Wireless Bluetooth adapters connect devices via Bluetooth, allowing wireless communication and file transfer.

Passage 14413.2 describes pairing two adapters to share a file or connect an earpiece. The other hits were 15205.2 and 14413.1. No raw spans were marked. The maximum score was **0.00018087**. Estimated unsupported probability was **17.9%**. Confidence in support was 82.1%, above the 69% requirement.

![Bluetooth response with retrieved pairing evidence](screenshots/08_supported_answer.png)

### Flagged · claims about solar energy

**Question** — What are the benefits and disadvantages of solar energy?

> Benefits: Renewable, versatile, reduces fossil fuel use.\
> Disadvantages: High initial cost, energy storage challenges, potential environmental impact.

Passage 15263.1 discusses renewable energy, heat and electricity. The other hits were 15263.3 and 14359.3. The detector marked the text after “Disadvantages:” including its leading space, from character 73 through 150. The maximum score **0.9941** mapped to **93.5%** unsupported probability, above 69%. A flag calls for checking whether the passages establish those disadvantages.

![Orange token span, offsets, estimated risk and evidence](screenshots/07_highlighted_spans.png)

### Abstain · a close decision

**Question** — What is solar power used for?

> Solar power is used for converting energy from the sun into electricity or heat for various applications like heating water, space heating, and cooling.

Passage 15263.1 describes conversion and thermal applications. The other hits were 15263.3 and 15263.2. No token was marked. The maximum score **0.0021156** became **31.6%** unsupported probability. The higher class probability was 68.4%, just below 69%. The system deferred to the reader.

![Solar applications draft awaiting review](screenshots/10_abstain_decision.png)

### Flagged without a highlighted span

**Question** — How do ocean waves work?

> Ocean waves are formed by wind transferring energy to water, creating a wave that extends from the surface down to the ocean floor.

Passage 15232.3 discusses waves through the water column, with 15232.2 and 15232.1 also retrieved. The maximum score **0.48966** produced no positive token but mapped to **74.8%** unsupported probability. This explains the flag in the walkthrough. The score transformation cannot locate the suspected error.

![Wave query with answer-level flag only](screenshots/09_flagged_answer.png)

### Gallery

| View | What to look for |
|---|---|
| [Homepage](screenshots/01_homepage.png) | Local models, budget selector and question form |
| [Question entered](screenshots/03_query_input.png) | Solar power query before submission |
| [Retrieved passages](screenshots/04_retrieved_evidence.png) | Island query with top similarity 0.403. The gate skipped generation |
| [Generated answer](screenshots/05_generated_answer.png) | Greenhouse gas answer and evidence |
| [Detection](screenshots/06_hallucination_detection.png) | Wave height query with a calibrated flag |
| [Confidence](screenshots/11_confidence_scores.png) | Uncertain wave response with raw and calibrated scores |
| [End to end](screenshots/13_end_to_end_demo.png) | Solar power query, decision and retrieved source |

The application uses a prepared corpus. There is no upload screen (02) or in-app evaluation dashboard (12). See the [offline figures](RESULTS.md). Screenshots include brief [RAGTruth](https://github.com/ParticleMedia/RAGTruth) excerpts under the [upstream notice](RAGTruth-NOTICE.txt).

## Human review and adjudication

**Can an answer fully address the question and still contain a hallucination?** A museum notice promises late hours on Fridays in June. The answer correctly explains why the museum changed its hours, then extends the promise to every Friday of the year.

The museum, ratings and notes are fictional. The walkthrough uses the study's offline forms in Chrome. The closing chart and study counts come from the [final human evaluation](../experiments/opening/human_final/README.md).

### Follow the example at your own pace

| [1. Independent review](screenshots/14_review_example.png) | [2. Adjudication](screenshots/15_adjudication_example.png) | [3. Study results](screenshots/16_matched_results.png) |
|---|---|---|
| [![Review form with four separate ratings](screenshots/14_review_example.png)](screenshots/14_review_example.png) | [![Adjudicator comparing notes and resolving grounding](screenshots/15_adjudication_example.png)](screenshots/15_adjudication_example.png) | [![Matched comparison of five strategies and the uncertainty interval](screenshots/16_matched_results.png)](screenshots/16_matched_results.png) |
| Each reviewer rates grounding, completeness, coherence and useful detail without seeing the generator or strategy. | The adjudicator marks the year-round claim unsupported. The three agreed ratings stay locked. | Each strategy returned 37 answers. Adaptive verification produced 31 passes, none with a useful explanation. |

In the actual study, two reviewers rated 453 distinct answers. They disagreed on 135 ratings across 128 answers. The [paired estimates](../experiments/opening/human_final/paired.csv) show why the one extra pass over extra-sentence verification is inconclusive. These offline decisions do not change the live app's thresholds.
