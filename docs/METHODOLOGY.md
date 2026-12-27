# From a token score to a review decision

[Architecture](ARCHITECTURE.md) · [Experiment design](EXPERIMENTS.md) · [Results](RESULTS.md)

A positive label means at least one assertion lacks support in the supplied evidence. It can be true elsewhere. Retrieval relevance, factual truth and evidence support answer different questions.

## Data and inference

| Stage | Inputs and transformation | Output and purpose | Implementation |
|---|---|---|---|
| Prepare | Join QA rows by source, enforce official split and unique IDs, compare gold strings with offsets | JSONL rows with labels, passages and alignment indicators | [prepare.py](../prepare.py) |
| Select | Sort source IDs by deterministic SHA-256 rank and reject repeated normalized question–passage pairs | 100 calibration and 150 test prompts, selected without detector scores | [sample.py](../sample.py) |
| Retrieve online | Segment existing numbered passages, deduplicate, encode with 384-dimensional MiniLM and L2 normalize | Top three inner products, equal to cosine similarities. The best must reach 0.45 | [retrieval.py](../retrieval.py) |
| Generate | Use numbered retrieval results online or fixed evidence offline. Greedy decoding with up to 256 new tokens | Draft and stop status. No extra chain of thought requested | [live_generate.py](../live_generate.py), [generate_shift.py](../generate_shift.py), [verbosity_generate.py](../verbosity_generate.py) |
| Verify | Format question and context with LettuceDetect, encode with the answer and reject lengths above 4,096 | ModernBERT token predictions and positive-class probabilities | [benchmark.py](../benchmark.py) |
| Localize | Pair tokens with answer offsets, ignore trailing separator and zero-width tokens, merge adjacent positives | Half-open character ranges with maximum span score. The UI checks offsets and escapes HTML | [live.py](../live.py) |
| Evaluate | Compare native flags and union of character positions against labels | Binary metrics and micro character overlap, with source-level resampling | [metrics.py](../metrics.py), [analyze.py](../analyze.py) |

## Live calibration

For valid answer positions $T$, the uncalibrated maximum $s$ and the transformed feature $z$ are

$$
s=\max_{i\in T} s_i,\qquad u=\mathrm{clip}(s,10^{-6},1-10^{-6}),\qquad z=\log\frac{u}{1-u}.
$$

Native span predictions come from the detector's token classes. The benchmark checks that any positive token agrees with $s>0.5$ on all 900 examples. The number of opportunities for a large maximum depends on answer length. A token score near zero can coexist with an unsupported sentence.

[evaluate_shift.py](../evaluate_shift.py) fits scikit-learn logistic regression on 88 non-refusals with 24 positives. A stratified five-fold split shuffled with seed 42 supplies out-of-fold predictions for threshold selection. The final fit uses all 88. The coefficients below are rounded for display.

$$
p=\sigma(1.1001969712+0.3043627598z),\qquad c=\max(p,1-p).
$$

Here $p$ estimates the probability of at least one unsupported claim and $c$ is confidence in the more likely class. A positive slope preserves rank, so improved probability estimates alone cannot resolve ranking errors.

For each budget choose the lowest feasible confidence threshold in 0.50, 0.51, …, 1.00. Require at least ten classified calibration answers with observed error at or below budget. No feasible threshold means abstain on every answer. The live decision uses the exact comparison $c<t$. Equality qualifies. For retained answers, $p\geq0.5$ flags and $p<0.5$ supports.

| Calibration budget | Required confidence | Supported probability region | Flagged probability region | Other valid drafts |
|---|---:|---|---|---|
| 10% original | None feasible | Empty | Empty | Abstain |
| 15% exploratory, UI default | 0.69 | $p\leq0.31$ | $p\geq0.69$ | Abstain |
| 20% exploratory | 0.61 | $p\leq0.39$ | $p\geq0.61$ | Abstain |
| 25% exploratory | 0.50 | $p<0.50$ | $p\geq0.50$ | None |

The UI applies retrieval and generation checks first. A weak match, missing passage, refusal, truncation or failed verification can stop even a 25% policy. The table uses unrounded probabilities. [Full coefficients](../configs/live.json) · [Sensitivity analysis](../sensitivity.py)

## Four offline calibrators

[calibration400.py](../calibration400.py) fits regularized logistic regressions with a maximum of 1,000 iterations. Let $\ell$ be the natural logarithm of the whitespace word count and $m$ equal one for Mistral and zero for Qwen3. Each fit includes an intercept. Style assignment is distinct from actual length.

| Model | Predictors | Global cuts for 10%, 15%, 20%, 25% |
|---|---|---|
| Score | $z$ | 0.84, 0.75, 0.58, 0.50 |
| Length | $z,\ell$ | 0.84, 0.72, 0.59, 0.50 |
| Generator | $z,m$ | 0.86, 0.77, 0.59, 0.50 |
| Combined | $z,\ell,m,\ell m,zm$ | 0.84, 0.72, 0.56, 0.50 |

The same grid is searched globally or by generator crossed with actual length (up to 25 words versus longer). Now require at least ten decisions, at least five releases, at least 10% release coverage and both decision error and release error within budget. If a subgroup threshold is null the policy abstains in that subgroup. See [all rules](../configs/confirmatory.json). Development uses nested article-grouped validation. Full-development parameters stay fixed during confirmation.

## Reading the metrics

- **Precision** is the share of flags that are correct. **Recall** is the share of unsupported answers flagged. **F1** is their harmonic mean. **Accuracy** includes correct negatives.
- **AUROC** measures ranking across positive–negative pairs, counting ties as half. **Average precision** sums precision weighted by recall increments. Both depend on the evaluation population.
- **Span evaluation** pools true, false and missed character positions across answers. It gives partial credit for overlap. Exact span matching is a different task.
- **Brier score** averages $(p_i-y_i)^2$. **ECE** weights the absolute gap between mean prediction and observed unsupported fraction in each of ten equal-width bins by its sample share. Small bins can be noisy.
- **Decision coverage** is $(R+F)/N$ with $R$ releases and $F$ flags. **Selective risk** is errors divided by decisions. **Abstention rate** is one minus coverage. **Release error** is unsupported releases divided by $R$. A zero denominator gives an undefined rate. Here releases mean decisions that would allow answers through a support filter.

Empirical error budgets describe model selection on finite data. They confer no guarantee under retrieval or generator changes.
