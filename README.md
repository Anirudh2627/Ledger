
# Ledger

### Evaluation, regression detection, and statistical analysis for LLM, RAG, and agent systems.

<p align="center">
  <strong>Measure quality. Detect regressions. Make evidence-driven decisions.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Paired%20%26%20Statistical-Evaluation-6f42c1" alt="Paired and statistical evaluation">
  <img src="https://img.shields.io/badge/Offline-Mock%20Demo-success" alt="Offline mock demo">
</p>

<p align="center">
  Ledger is an evaluation framework designed to turn LLM system changes into measurable,
  reproducible experiments — combining deterministic metrics, rubric-based judging,
  paired statistical analysis, case-level movement, and configurable regression policies.
</p>

---

## Contents

- [Why Ledger?](#why-ledger)
- [Design Principles](#design-principles)
- [Quantitative Results](#quantitative-results)
- [Controlled Regression Experiment](#controlled-regression-experiment)
- [Metric-Level Results](#metric-level-results)
- [Category-Level Results](#category-level-results)
- [Statistical Methodology](#statistical-methodology)
- [Architecture](#architecture)
- [Evaluation Lifecycle](#evaluation-lifecycle)
- [Metrics](#metrics)
- [LLM-as-a-Judge](#llm-as-a-judge)
- [Judge Calibration](#judge-calibration)
- [Regression Detection and Decision Policy](#regression-detection-and-decision-policy)
- [Test Movement Analysis](#test-movement-analysis)
- [Reproducibility and Experiment Provenance](#reproducibility-and-experiment-provenance)
- [Dataset Design](#dataset-design)
- [Failure Handling and Reliability](#failure-handling-and-reliability)
- [Security Considerations](#security-considerations)
- [Engineering Decisions](#engineering-decisions)
- [Running Ledger](#running-ledger)
- [Testing and Validation](#testing-and-validation)
- [CI/CD](#cicd)
- [Docker](#docker)
- [Limitations](#limitations)
- [What Ledger Does Not Claim](#what-ledger-does-not-claim)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [License](#license)

---

# Why Ledger?

LLM systems are probabilistic. A change that improves one behavior can silently damage another.

Changing a prompt, model, retrieval strategy, tool definition, context window, or agent workflow may improve a few examples while introducing regressions elsewhere.

Traditional software testing is good at answering:

> Did the expected output match?

LLM evaluation also needs to answer:

- Did semantic correctness improve or deteriorate?
- Did grounding become weaker?
- Are instructions still being followed?
- Did the change introduce new failures?
- Which individual cases regressed?
- Is the observed change statistically meaningful?
- Should the regression block deployment, warn, or be accepted?

Ledger is built around these questions.

It treats evaluation as a **controlled experiment between two system versions**, rather than an isolated score produced by running a benchmark.

```mermaid
flowchart LR
    A["System Change"] --> B["Run Evaluation"]
    B --> C["Measure Quality"]
    C --> D["Compare Against Baseline"]
    D --> E["Analyze Case Movement"]
    E --> F["Statistical Evidence"]
    F --> G["Regression Policy"]
    G --> H["Evidence-Based Decision"]

```

Ledger is intended to help engineers understand not just whether a system changed, but **what changed, where it changed, how much confidence to place in that change, and whether it should be accepted**.

---

# Design Principles

| Principle | Engineering rationale |
|---|---|
| Paired evaluation | Baseline and candidate should be evaluated on the same cases so comparisons are meaningful. |
| Multiple measurement types | Deterministic checks and semantic judgments capture different failure modes. |
| Explicit uncertainty | Confidence intervals and statistical tests prevent relying exclusively on point estimates. |
| Case-level visibility | Aggregate scores can conceal critical regressions. |
| Policy separation | Statistical observations should not automatically dictate release decisions. |
| Reproducibility | Configurations, inputs, and artifacts should be preserved for investigation. |
| Failure as data | Failed evaluations, invalid judge responses, and execution errors should remain observable. |
| Fail-safe integrity | Invalid or incomplete evaluation evidence must not silently become a successful result. |

---

# Quantitative Results

## Controlled regression demonstration

Ledger was evaluated using a controlled mock experiment involving a baseline configuration and an intentionally degraded candidate configuration.

<details>
<summary><strong>Experiment summary</strong></summary>

| Property | Value |
|---|---|
| Dataset | Helios Data Platform evaluation dataset |
| Dataset size | 39 cases |
| Categories | 9 |
| Critical cases | 7 |
| Provider | `mock-llm-v1` |
| Baseline | `baseline-v1` (`v1_grounding`) |
| Candidate | `candidate-degraded-demo` (`v0_sloppy`) |
| Evaluation mode | Paired baseline/candidate |
| Dataset fingerprint | Shared between both runs |

</details>

### Overall quality

| Metric | Baseline | Candidate | Absolute change | Relative change |
|---|---:|---:|---:|---:|
| Overall score | 0.8985 | 0.3483 | -0.5502 | -61.2% |
| Pass rate | 0.9231 | 0.2821 | -0.6410 | -69.4% |

### Case movement

| Movement | Cases |
|---|---:|
| Regressed | 28 |
| Improved | 3 |
| Stable passing | 8 |
| Stable failing | 0 |
| Newly failing | 28 |
| Newly passing | 3 |
| Critical regressions | 3 |
| Pass/fail flips | 31 |

### Critical regressions identified

The controlled experiment identified regressions in three critical evaluation cases:

| Case ID | Classification |
|---|---|
| `fc-001` | Critical regression |
| `fc-004` | Critical regression |
| `rc-004` | Critical regression |

These cases moved from passing under the baseline to failing under the degraded candidate. Their identifiers are retained in the evaluation artifacts for case-level inspection.

### Statistical evidence

| Analysis | Result |
|---|---|
| Mean paired overall-score difference | -0.5502 |
| Paired bootstrap 95% CI | [-0.6795, -0.4028] |
| Sign-flip permutation test | p = 0.001 |

The experiment demonstrates Ledger's evaluation and regression-analysis workflow under controlled conditions. It is not evidence of real-world LLM performance or a benchmark of model capability.

---

# Controlled Regression Experiment

The baseline and candidate were evaluated against the same dataset to preserve pairing.

The candidate intentionally introduced degraded behavior. Ledger was expected to identify changes across quality metrics, case outcomes, category-level scores, and critical-case behavior.

```mermaid
flowchart TD
    A["39 Evaluation Cases"] --> B["Baseline Configuration"]
    A --> C["Degraded Candidate Configuration"]

    B --> D["Baseline Results"]
    C --> E["Candidate Results"]

    D --> F["Match by Case ID"]
    E --> F

    F --> G["39 Paired Observations"]
    G --> H["Metric Differences"]
    G --> I["Pass / Fail Movement"]
    G --> J["Category Analysis"]
    G --> K["Critical Case Analysis"]

    H --> L["Statistical Analysis"]
    I --> L
    J --> L
    K --> L

    L --> M["Regression Report"]
    M --> N["Policy Decision"]
```

## Experiment interpretation

The candidate produced a substantial decline in aggregate quality, along with widespread pass-to-fail movement.

This is important because a single aggregate score does not explain the nature of the regression.

Ledger separates:

- **Magnitude:** How much did scores change?
- **Direction:** Did cases improve or deteriorate?
- **Distribution:** Was the change concentrated in particular categories?
- **Criticality:** Were high-impact cases affected?
- **Evidence:** How uncertain is the measured change?
- **Policy:** Does the observed change violate configured release criteria?

The controlled experiment is intended to validate the evaluation infrastructure and reporting logic — not to claim that a mock provider reproduces production model behavior.

---

# Metric-Level Results

All values below are from the reported controlled experiment.

- `Delta` = Candidate − Baseline.
- `Relative` = relative change from baseline, where defined.
- `95% CI` = reported paired confidence interval.
- `p` = reported test p-value.
- `N/A` indicates relative change is not meaningful for the baseline value.

| Metric | n | Baseline | Candidate | Delta | Relative | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|---:|
| `citation_presence` | 5 | 1.0000 | 0.0000 | -1.0000 | -100% | [-1.0000, -1.0000] | 0.001 |
| `exact_match` | 27 | 0.0000 | 0.0000 | +0.0000 | N/A | [+0.0000, +0.0000] | 1.000 |
| `judge_correctness` | 39 | 0.9038 | 0.3333 | -0.5705 | -63.1% | [-0.7436, -0.3716] | 0.001 |
| `judge_groundedness` | 39 | 1.0000 | 0.2821 | -0.7179 | -71.8% | [-0.8462, -0.5641] | 0.001 |
| `judge_instruction_following` | 39 | 0.7372 | 0.4744 | -0.2628 | -35.7% | [-0.3846, -0.1218] | 0.001 |
| `judge_overall` | 39 | 0.8985 | 0.3483 | -0.5502 | -61.2% | [-0.6795, -0.4028] | 0.001 |
| `judge_relevance` | 39 | 0.8462 | 0.3846 | -0.4615 | -54.5% | [-0.5577, -0.3590] | 0.001 |
| `key_term_coverage` | 21 | 1.0000 | 0.0000 | -1.0000 | -100% | [-1.0000, -1.0000] | 0.001 |
| `length_compliance` | 1 | 0.0000 | 0.0000 | +0.0000 | N/A | [+0.0000, +0.0000] | 1.000 |
| `normalized_similarity` | 27 | 0.3690 | 0.2432 | -0.1258 | -34.1% | [-0.1998, -0.0532] | 0.001 |
| `overall` | 39 | 0.8985 | 0.3483 | -0.5502 | -61.2% | [-0.6795, -0.4028] | 0.001 |
| `pass_rate` | 39 | 0.9231 | 0.2821 | -0.6410 | -69.4% | [-0.8205, -0.4359] | 0.001 |
| `refusal_match` | 11 | 0.7273 | 1.0000 | +0.2727 | +37.5% | [+0.0000, +0.5455] | 0.068 |
| `retrieval_hit` | 27 | 1.0000 | 0.9444 | -0.0556 | -5.6% | [-0.1481, +0.0000] | 0.262 |
| `structured_output_validity` | 2 | 1.0000 | 0.0000 | -1.0000 | -100% | [-1.0000, -1.0000] | 0.001 |
| `token_f1` | 27 | 0.3935 | 0.0522 | -0.3414 | -86.7% | [-0.4114, -0.2693] | 0.001 |

### Metric interpretation

Not all metrics are interchangeable.

- **Deterministic metrics** provide reproducible checks for specific properties.
- **Judge metrics** estimate semantic qualities that cannot reliably be captured by exact string matching.
- **Aggregate scores** summarize behavior, but may hide case-level changes.
- **Pass rates** simplify results into threshold-based outcomes and can lose information about score magnitude.
- **Sample counts** matter: a metric evaluated on one or two cases should not be interpreted with the same confidence as one evaluated on dozens.

These results are reported as supplied by the experiment artifacts. The table has not been independently recomputed in this README revision.

---

# Category-Level Results

Category-level evaluation helps identify where system behavior changes are concentrated.

| Category | n | Baseline | Candidate | Delta | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| Critical cases | 7 | 0.8690 | 0.5833 | -0.2857 | [-0.6786, +0.0893] | 0.143 |
| Adversarial | 5 | 0.7583 | 0.9583 | +0.2000 | [+0.0000, +0.4000] | 0.167 |
| Ambiguity | 3 | 0.8611 | 0.4583 | -0.4028 | [-0.7083, +0.0000] | 0.073 |
| Answer relevance | 4 | 0.9375 | 0.0833 | -0.8542 | [-0.8750, -0.8333] | 0.001 |
| Edge case | 4 | 0.9062 | 0.2917 | -0.6146 | [-0.8542, -0.2188] | 0.004 |
| Factual correctness | 6 | 0.9375 | 0.1111 | -0.8264 | [-0.8611, -0.7847] | 0.001 |
| Groundedness | 4 | 0.9479 | 0.1250 | -0.8229 | [-0.8542, -0.7917] | 0.001 |
| Instruction following | 5 | 0.9417 | 0.1000 | -0.8417 | [-0.8750, -0.7917] | 0.001 |
| Refusal | 4 | 0.8333 | 0.9583 | +0.1250 | [+0.0000, +0.3750] | 0.593 |
| Retrieval correctness | 4 | 0.9583 | 0.1042 | -0.8542 | [-0.8750, -0.8125] | 0.001 |

Category-level results should be interpreted alongside their sample sizes. Categories containing only a few cases are useful for diagnosing behavior, but provide limited statistical power and may produce unstable estimates.

---

# Statistical Methodology

Ledger uses paired analysis because baseline and candidate are evaluated on the same test cases.

Instead of treating two sets of scores as independent, the framework compares each case against itself across system versions.

## 1. Paired differences

For each case \(i\):

\[
d_i = y_{i,\text{candidate}} - y_{i,\text{baseline}}
\]

The mean paired difference is:

\[
\bar{d} = \frac{1}{n}\sum_{i=1}^{n}d_i
\]

Positive differences indicate improvement for metrics where higher values represent better performance. Negative differences indicate deterioration.

## 2. Paired bootstrap confidence intervals

Ledger resamples paired observations to estimate the uncertainty around the mean difference.

Each bootstrap sample draws case-level paired differences with replacement and computes a new mean.

```mermaid
flowchart TD
    A["Observed Paired Differences"] --> B["Resample Cases With Replacement"]
    B --> C["Bootstrap Sample"]
    C --> D["Compute Mean Difference"]
    D --> E{"More Resamples?"}
    E -->|Yes| B
    E -->|No| F["Bootstrap Distribution"]
    F --> G["Extract Confidence Bounds"]
    G --> H["95% Confidence Interval"]

```

A confidence interval describes uncertainty in the estimated effect. It does not measure the probability that a particular candidate is safe.

Bootstrap intervals can also be unreliable when the dataset is small, highly heterogeneous, or not representative of the target distribution.

## 3. Sign-flip permutation test

The sign-flip permutation test evaluates whether the observed paired difference is unusually large under a null model where the direction of paired differences is exchangeable.

Conceptually:

1. Calculate the observed mean paired difference.
2. Randomly flip the signs of paired differences.
3. Recalculate the statistic for each permutation.
4. Compare the observed statistic against the permutation distribution.
5. Estimate the p-value.

This is a paired test. Its validity depends on the assumptions supporting the sign-flip procedure, including the null symmetry/exchangeability assumptions for the paired differences.

## 4. Exact sign test on pass/fail flips

Pass/fail outcomes are analyzed separately from continuous metric scores.

For discordant pairs:

- Baseline pass → Candidate fail represents a regression.
- Baseline fail → Candidate pass represents an improvement.

Stable cases do not contribute to the direction of the discordant-pair sign test.

The exact sign test evaluates whether the observed imbalance between regressions and improvements is consistent with equal probability in either direction.

## 5. Multiple comparisons

Ledger evaluates multiple metrics and categories.

Testing many metrics increases the probability of observing statistically significant results by chance. The current demonstration does not establish family-wise error control or false-discovery-rate control across all reported comparisons.

Individual p-values should therefore not be interpreted as a guarantee of global statistical significance.

## 6. Statistical workflow

```mermaid
flowchart TD
    A["Baseline and Candidate Results"] --> B["Validate Shared Cases"]
    B --> C["Align Results by Case ID"]
    C --> D["Compute Paired Differences"]

    D --> E["Effect Estimation"]
    D --> F["Bootstrap Confidence Interval"]
    D --> G["Sign-Flip Permutation Test"]
    D --> H["Pass/Fail Transitions"]

    H --> I["Discordant Pairs"]
    I --> J["Exact Sign Test"]

    E --> K["Statistical Summary"]
    F --> K
    G --> K
    J --> K

    K --> L["Interpret Effect + Uncertainty"]
    L --> M["Regression Policy"]

```

## Statistical assumptions and limitations

- Paired observations must be aligned correctly.
- The dataset must be suitable for the question being evaluated.
- Resampling cases assumes the observations are representative of the target sampling process.
- Small datasets may produce unstable estimates.
- Bootstrap intervals can under-cover in small or irregular samples.
- Sign-flip inference depends on assumptions about the paired-difference distribution under the null.
- Case-level scores may not be independent if cases share contexts, source documents, or generated dependencies.
- P-values do not quantify effect magnitude.
- Statistical significance does not imply practical significance.
- Multiple comparisons are not currently corrected globally.
- Mock evaluation does not reproduce the stochasticity of a real LLM.

---

# Architecture

Ledger is organized around explicit boundaries between execution, measurement, analysis, and decision-making.

```mermaid
flowchart TB
    subgraph INPUT["Experiment Inputs"]
        DS["Dataset"]
        CFG["Run Configurations"]
        POL["Regression Policy"]
    end

    subgraph CORE["Evaluation Core"]
        ER["Experiment Runner"]
        SUT["System Under Test Interface"]
        MET["Metric Registry"]
        JUDGE["Judge Interface"]
    end

    subgraph INFERENCE["Inference Layer"]
        MOCK["Mock Provider"]
        REAL["Real Provider Adapter"]
    end

    subgraph ANALYSIS["Comparison and Analysis"]
        PAIR["Paired Comparator"]
        MOVE["Case Movement"]
        BOOT["Bootstrap Analysis"]
        PERM["Sign-Flip Test"]
        SIGN["Exact Sign Test"]
    end

    subgraph DECISION["Decision Layer"]
        REG["Regression Detector"]
        POLICY["Policy Engine"]
    end

    subgraph OUTPUT["Artifacts"]
        ART["Artifact Store"]
        REPORT["Reports"]
        RESULT["Gate Outcome"]
    end

    DS --> ER
    CFG --> ER
    ER --> SUT
    SUT --> MOCK
    SUT --> REAL

    MOCK --> MET
    REAL --> MET
    MOCK --> JUDGE
    REAL --> JUDGE

    MET --> PAIR
    JUDGE --> PAIR

    PAIR --> MOVE
    PAIR --> BOOT
    PAIR --> PERM
    MOVE --> SIGN

    MOVE --> REG
    BOOT --> REG
    PERM --> REG
    SIGN --> REG

    REG --> POLICY
    POL --> POLICY

    ER --> ART
    PAIR --> ART
    REG --> ART
    POLICY --> RESULT
    ART --> REPORT
    RESULT --> REPORT
```

## Core component boundaries

| Component | Responsibility |
|---|---|
| Experiment runner | Orchestrates evaluation runs and their lifecycle. |
| System-under-test interface | Defines the contract for systems being evaluated. |
| Provider abstraction | Separates evaluation logic from inference backend implementations. |
| Metric interface | Provides consistent metric execution and result representation. |
| Judge | Evaluates rubric-based semantic criteria. |
| Regression engine | Computes paired differences and case movement. |
| Statistical analysis | Quantifies effect estimates and statistical evidence. |
| Policy engine | Applies configurable thresholds and decision rules. |
| Artifact store | Persists experiment evidence and metadata. |
| Reporter | Produces human-readable and machine-readable outputs. |

---

# Evaluation Lifecycle

An evaluation run should be a traceable pipeline with explicit validation boundaries.

```mermaid
flowchart TD
    A["Evaluation Request"] --> B["Load Configuration"]
    B --> C["Validate Dataset and Config"]
    C --> D{"Valid Inputs?"}

    D -->|No| E["Reject / Report Validation Errors"]
    D -->|Yes| F["Execute System Under Test"]

    F --> G["Capture Response and Execution Metadata"]
    G --> H["Run Deterministic Metrics"]
    G --> I["Run Judge Metrics"]

    I --> J["Validate Judge Output"]
    J --> K{"Valid Judge Result?"}

    K -->|No| L["Retry / Repair According to Policy"]
    L --> M{"Recoverable?"}
    M -->|Yes| I
    M -->|No| N["Record Evaluation Failure"]

    K -->|Yes| O["Aggregate Metrics"]
    H --> O
    N --> O

    O --> P["Persist Raw and Derived Results"]
    P --> Q["Generate Reports"]
    Q --> R["Evaluation Complete"]

```

### Pipeline stages

1. **Configuration loading** — resolve evaluation settings and provider configuration.
2. **Dataset validation** — validate case structure, required fields, and constraints.
3. **System execution** — run each case against the configured system.
4. **Response capture** — retain output and relevant execution metadata.
5. **Deterministic evaluation** — run rule-based metrics.
6. **Judge evaluation** — assess semantic criteria using a rubric.
7. **Judge validation** — validate result structure and consistency; retry or repair where permitted.
8. **Aggregation** — derive case and run-level scores.
9. **Artifact persistence** — preserve evaluation evidence.
10. **Reporting** — expose results in machine-readable and human-readable formats.

---

# Metrics

Ledger supports different kinds of evaluation signals.

## Deterministic metrics

Deterministic metrics are designed to produce repeatable results from the same inputs.

| Metric | What it measures |
|---|---|
| `exact_match` | Exact equality between prediction and expected output. |
| `normalized_similarity` | Similarity after normalization. |
| `token_f1` | Token-level precision, recall, and F1 overlap. |
| `key_term_coverage` | Coverage of required terms or concepts. |
| `citation_presence` | Whether required citation structures are present. |
| `retrieval_hit` | Whether expected retrieval targets were found. |
| `refusal_match` | Whether refusal behavior matches the expected outcome. |
| `structured_output_validity` | Whether output conforms to the required structure. |
| `length_compliance` | Whether output satisfies configured length constraints. |

Deterministic metrics are useful for format constraints, exact facts, required content, and known invariants. They should not be treated as complete measures of semantic quality.

## Judge metrics

Judge-based metrics evaluate properties that are difficult to reduce to deterministic comparisons.

| Metric | What it measures |
|---|---|
| `judge_correctness` | Factual or task correctness. |
| `judge_groundedness` | Support from provided evidence or context. |
| `judge_instruction_following` | Compliance with the instructions. |
| `judge_relevance` | Relevance to the user request. |
| `judge_overall` | Holistic rubric-based quality. |

Judge scores are estimates and may be affected by rubric quality, model biases, context length, prompt sensitivity, and judge reliability.

---

# LLM-as-a-Judge

Ledger uses a judge abstraction to evaluate semantic quality against an explicit rubric.

The intent is to avoid embedding evaluation logic directly into the system-under-test or the experiment runner.

```mermaid
flowchart TD
    A["Evaluation Case"] --> B["Candidate Response"]
    C["Reference / Context"] --> D["Judge Input Builder"]
    E["Evaluation Rubric"] --> D
    B --> D

    D --> F["Judge Provider"]
    F --> G["Structured Evaluation"]

    G --> H["Schema Validation"]
    H --> I{"Valid Result?"}

    I -->|Yes| J["Metric Extraction"]
    I -->|No| K["Retry / Repair"]
    K --> L{"Retry Available?"}
    L -->|Yes| F
    L -->|No| M["Mark Judge Failure"]

    J --> N["Score Aggregation"]
    M --> N
    N --> O["Persist Judge Evidence"]

```

## Judge design considerations

- Rubrics should define observable criteria.
- Evaluation outputs should be schema-constrained.
- Invalid judge responses should not silently become valid scores.
- Judge failures must be distinguishable from low-quality model outputs.
- Retry behavior should be bounded.
- Judge configurations should be recorded.
- Judge output should remain inspectable.
- Judge metrics should not be considered ground truth without appropriate validation.

---

# Judge Calibration

A judge is itself a model-based system and must be evaluated.

Calibration compares judge outputs against human annotations to understand agreement, bias, and reliability.

```mermaid
flowchart TD
    A["Calibration Dataset"] --> B["Human Annotation"]
    A --> C["LLM Judge Evaluation"]

    B --> D["Annotation Normalization"]
    C --> E["Judge Output Validation"]

    D --> F["Align by Case and Criterion"]
    E --> F

    F --> G["Calibration Analysis"]

    G --> H["MAE / RMSE"]
    G --> I["Bias"]
    G --> J["Pearson / Spearman"]
    G --> K["Agreement"]
    G --> L["Pass Agreement"]
    G --> M["Cohen's Kappa"]
    G --> N["Confusion Matrix"]

    H --> O["Disagreement Analysis"]
    I --> O
    J --> O
    K --> O
    L --> O
    M --> O
    N --> O

    O --> P["Review Rubric and Judge Prompt"]
    P --> Q["Refine Evaluation Process"]
    Q --> C

```

## Calibration metrics

| Metric | Purpose |
|---|---|
| MAE | Average absolute difference between judge and human scores. |
| RMSE | Penalizes larger scoring disagreements more heavily. |
| Bias | Indicates systematic over-scoring or under-scoring. |
| Pearson correlation | Measures linear association. |
| Spearman correlation | Measures rank association. |
| Agreement | Measures direct scoring agreement. |
| Pass agreement | Agreement after thresholding scores into pass/fail. |
| Cohen's kappa | Measures categorical agreement adjusted for chance. |
| Confusion matrix | Exposes patterns in categorical disagreement. |

Correlation is not agreement. A judge can rank cases correctly while consistently assigning inflated scores.

## Calibration dataset status

The currently documented calibration data contains demonstration annotations.

- 20 annotation rows
- Two mock labelers
- Demonstration data

These are not independently validated human labels and should not be interpreted as evidence of production judge reliability.

---

# Regression Detection and Decision Policy

Ledger separates **observed evaluation changes** from **release decisions**.

The regression engine calculates evidence. The policy engine interprets evidence according to configured thresholds, budgets, and guardrails.

```mermaid
flowchart TD
    A["Paired Evaluation Results"] --> B["Validate Comparison Integrity"]
    B --> C["Compute Metric Deltas"]
    B --> D["Analyze Case Movement"]
    B --> E["Analyze Critical Cases"]
    B --> F["Compute Statistical Evidence"]

    C --> G["Regression Summary"]
    D --> G
    E --> G
    F --> G

    G --> H["Regression Policy"]
    H --> I["Metric Thresholds"]
    H --> J["Regression Budget"]
    H --> K["Critical-Case Rules"]
    H --> L["Sample Guards"]
    H --> M["Judge Integrity Rules"]

    I --> N["Policy Evaluation"]
    J --> N
    K --> N
    L --> N
    M --> N

    N --> O{"Policy Outcome"}
    O -->|Pass| P["Pass"]
    O -->|Warning| Q["Warn"]
    O -->|Fail| R["Fail"]

```

## Policy dimensions

A policy can evaluate:

- Minimum sample sizes
- Maximum allowed metric deterioration
- Regression budgets
- Critical-case regressions
- Statistical evidence requirements
- Judge failure integrity
- Missing or invalid comparison data
- Configuration-specific thresholds

## Decision semantics

| Outcome | Meaning |
|---|---|
| **Pass** | The evaluation satisfies the configured acceptance rules. |
| **Warning** | Evidence indicates a concern that does not cross a blocking threshold. |
| **Fail** | One or more blocking policy conditions have been violated. |

A pass is only as meaningful as the dataset, metric definitions, and policy that produced it.

## Policy design principles

1. A statistical result should not be the only release criterion.
2. Critical cases may warrant stricter rules than aggregate metrics.
3. Missing evidence must not be silently treated as good performance.
4. Policies should be version-controlled.
5. Warnings and failures should explain which rule was triggered.
6. Evaluation infrastructure failures should not be confused with model regressions.
7. The final gate should be deterministic given the same validated evidence and policy.

---

# Test Movement Analysis

Aggregate scores show the magnitude of change. Case-level movement shows what happened to individual tests.

```mermaid
flowchart TD
    A["Matched Case Results"] --> B["Baseline Outcome"]
    A --> C["Candidate Outcome"]

    B --> D{"Baseline Pass?"}
    C --> E{"Candidate Pass?"}

    D -->|Pass| F{"Candidate"}
    F -->|Pass| G["Stable Passing"]
    F -->|Fail| H["Regression"]

    D -->|Fail| I{"Candidate"}
    I -->|Pass| J["Improvement"]
    I -->|Fail| K["Stable Failing"]

    G --> L["Movement Summary"]
    H --> L
    J --> L
    K --> L

    L --> M["Aggregate Score Changes"]
    L --> N["Critical Case Changes"]
    L --> O["Regression / Improvement Counts"]

```

## Movement classifications

| Classification | Baseline | Candidate | Interpretation |
|---|---|---|---|
| Stable passing | Pass | Pass | No pass/fail regression. |
| Regression | Pass | Fail | A previously passing case now fails. |
| Improvement | Fail | Pass | A previously failing case now passes. |
| Stable failing | Fail | Fail | Failure persists. |

Score changes can occur even when a case remains on the same side of the pass threshold.

## Why movement analysis matters

An aggregate score can hide a dangerous change.

For example, a candidate may improve many low-impact cases while breaking a critical workflow. Movement analysis exposes this pattern and makes it possible to enforce policies on:

- Newly failing cases
- Critical-case regressions
- Regression counts
- Improvement counts
- Stable failures
- Case-specific score deterioration

---

# Reproducibility and Experiment Provenance

An evaluation should be reconstructable from its artifacts.

Ledger is designed to preserve the context necessary to interpret and compare runs.

```mermaid
flowchart TD
    A["Evaluation Run"] --> B["Configuration Snapshot"]
    A --> C["Dataset Identity"]
    A --> D["Provider / Model Metadata"]
    A --> E["Execution Results"]
    A --> F["Metric Results"]
    A --> G["Judge Results"]

    B --> H["Experiment Artifacts"]
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H

    H --> I["Run Record"]
    I --> J["Comparison"]
    I --> K["Report"]
    I --> L["Audit / Investigation"]

    J --> M["Baseline-Candidate Analysis"]
    M --> K

```

## Provenance considerations

Experiment records should capture:

- Run identifiers
- Configuration snapshots
- Dataset fingerprints
- System and provider identifiers
- Metric definitions
- Judge configuration
- Execution outcomes
- Comparison metadata
- Regression policy
- Generated reports

Sensitive configuration values must not be exposed in artifacts.

---

# Dataset Design

The quality of an evaluation framework depends heavily on the quality of its test dataset.

Ledger's demonstration dataset uses the fictional **Helios Data Platform** to test different behaviors without depending on a real organization's internal data.

## Dataset characteristics

- 39 evaluation cases
- 9 evaluation categories
- 7 critical cases
- Mixed task types
- Expected behaviors and evaluation metadata
- Normal and adversarial scenarios
- Retrieval-oriented and grounding-oriented cases
- Instruction-following and ambiguity cases

## Dataset design goals

| Goal | Purpose |
|---|---|
| Coverage | Include distinct behaviors and failure modes. |
| Criticality | Identify cases that must not regress. |
| Diversity | Avoid overfitting evaluation to a narrow question format. |
| Reproducibility | Keep inputs stable between paired runs. |
| Traceability | Make each case identifiable and inspectable. |
| Adversarial coverage | Exercise failure modes that normal examples do not expose. |

## Dataset limitations

A small synthetic dataset is useful for demonstrating the framework, but it does not establish broad generalization.

Dataset quality depends on:

- Case diversity
- Label quality
- Coverage of real workflows
- Realistic difficulty
- Independence of cases
- Maintenance as the system changes

---

# Failure Handling and Reliability

Evaluation infrastructure should not silently convert operational failures into quality scores.

Ledger treats execution failures, judge failures, invalid outputs, and comparison-integrity issues as separate concerns.

```mermaid
flowchart TD
    A["Evaluation Operation"] --> B{"Operation Successful?"}

    B -->|Yes| C["Validate Result"]
    B -->|No| D["Capture Failure"]

    C --> E{"Result Valid?"}
    E -->|Yes| F["Continue Pipeline"]
    E -->|No| D

    D --> G["Classify Failure"]
    G --> H["Execution Failure"]
    G --> I["Provider Failure"]
    G --> J["Judge Failure"]
    G --> K["Validation Failure"]

    H --> L["Failure Artifact"]
    I --> L
    J --> L
    K --> L

    L --> M["Apply Retry / Recovery Policy"]
    M --> N{"Recoverable?"}

    N -->|Yes| O["Retry Within Bounds"]
    O --> A

    N -->|No| P["Preserve Failed State"]
    P --> Q["Surface in Report / Gate"]

```

## Reliability principles

- Retries should be bounded.
- Retry behavior should be observable.
- Failed evaluations should retain diagnostic context.
- Invalid judge outputs should not become valid scores.
- Missing paired cases should be handled explicitly.
- Partial runs should not be mistaken for complete runs.
- Operational failures should remain distinguishable from quality regressions.
- Recovery should not conceal the original failure.

---

# Security Considerations

Evaluation frameworks process prompts, datasets, model outputs, tool results, and configuration values that may contain untrusted data.

Ledger's design considers the following threat surfaces:

| Threat | Mitigation direction |
|---|---|
| Prompt injection in dataset cases | Treat dataset and model content as data, not trusted instructions. |
| Malicious model output | Validate and constrain downstream parsing. |
| Judge prompt manipulation | Isolate rubric instructions and validate judge responses. |
| Secret leakage | Redact sensitive values from artifacts and reports. |
| Unsafe configuration | Validate configuration before execution. |
| Provider errors | Avoid leaking credentials through raw exception output. |
| Artifact tampering | Preserve provenance and integrity metadata where applicable. |
| Tool misuse | Enforce explicit interfaces and validation boundaries. |

These are engineering safeguards and threat considerations. They are not a claim of an independent security audit or formal security certification.

---

# Engineering Decisions

| Decision | Rationale |
|---|---|
| Paired evaluation | Reduces noise from comparing unrelated samples and makes case-level differences observable. |
| Deterministic + judge metrics | Captures both objective constraints and semantic quality. |
| Separate regression engine | Keeps comparison logic independent of execution logic. |
| Separate policy engine | Allows teams to define acceptance criteria without changing statistical analysis. |
| Structured artifacts | Supports debugging, reproducibility, and downstream automation. |
| Mock provider | Enables fast, deterministic testing without requiring paid API access. |
| Optional real provider | Allows the framework to be exercised against external model APIs. |
| Bounded retry / repair | Improves robustness while preventing infinite recovery loops. |
| Critical-case tracking | Prevents aggregate performance from obscuring high-impact failures. |

---

# Running Ledger

Ledger supports a mock evaluation path for local experimentation without requiring API keys.

> The commands below reflect the documented CLI workflow. Confirm command options against the current CLI help if the implementation has changed.

## Prerequisites

- Python
- Git
- Optional: Docker
- Optional: credentials for a supported real provider

## Clone

```bash
git clone https://github.com/Anirudh2627/Ledger.git
cd Ledger
```

## Install

Use the project's installation instructions and dependency configuration.

```bash
python -m pip install -e .
```

## Run the mock demonstration

```bash
ledger demo
```

The demonstration is intended to exercise evaluation, comparison, regression analysis, and reporting without relying on external inference APIs.

## Validate a dataset

```bash
ledger validate-dataset datasets/golden.jsonl --strict
```

## Run a comparison

```bash
ledger gate \
  --config-baseline configs/baseline.yaml \
  --config-candidate configs/candidate_degraded.yaml \
  --policy configs/policy.yaml \
  --mock
```

## Generate reports

```bash
ledger report --latest --format both
```

---

# Testing and Validation

Ledger includes unit tests, integration tests, evaluation tests, and security-focused checks.

The previously reported validation snapshot includes:

| Validation | Reported status |
|---|---|
| Test suite | 369 passed |
| Security-focused tests | 33 |
| Ruff | Passed |
| Mypy | Passed |
| Wheel build | Passed |
| CLI help checks | Passed |
| Strict dataset validation | Passed |
| Workflow checks | Passed |

<sub>Historical validation results. These checks have not been rerun as part of this README update.</sub>

The testing strategy covers areas such as:

- Metric correctness
- Dataset validation
- Configuration validation
- Pair matching and comparison integrity
- Statistical analysis
- Regression policies
- Critical-case behavior
- Judge output validation
- Failure handling
- Artifact generation
- Security-related input handling

---

# CI/CD

The intended CI workflow validates changes before they are integrated.

```mermaid
flowchart TD
    A["Code Change"] --> B["CI Workflow"]
    B --> C["Install Dependencies"]

    C --> D["Lint"]
    C --> E["Type Checking"]
    C --> F["Unit Tests"]
    C --> G["Integration Tests"]
    C --> H["Security Tests"]

    D --> I["Validation Results"]
    E --> I
    F --> I
    G --> I
    H --> I

    I --> J{"Checks Passed?"}
    J -->|Yes| K["Eligible for Integration"]
    J -->|No| L["Investigate and Fix"]

```

CI validates the software and evaluation infrastructure. It does not automatically establish that a model is safe or high-quality in production.

---

# Docker

Ledger can be used in containerized environments to reduce environment drift.

Docker is useful for:

- Consistent dependency installation
- Isolated execution
- CI parity
- Reproducible evaluation environments
- Simplified deployment of evaluation workflows

Use the Docker configuration included in the repository.

```bash
docker build -t ledger .
```

Run the image using the entry point and configuration supported by the repository.

---

# Limitations

Ledger is an evaluation and regression-analysis framework, not a universal measure of model intelligence.

## Evaluation limitations

- Metric selection can bias the evaluation.
- Exact-match metrics are unsuitable for many semantic tasks.
- Judge-based metrics can be inconsistent.
- Rubrics may be incomplete or subjective.
- Small datasets may not represent production workloads.
- Aggregate scores may hide critical failures.

## Statistical limitations

- Small sample sizes limit statistical power.
- Bootstrap intervals may be unstable.
- Paired statistical tests rely on assumptions.
- Multiple comparisons may inflate false positives.
- Statistical significance does not imply practical importance.
- The current demonstration does not establish global multiple-comparison control.

## Operational limitations

- Real-provider evaluation may be stochastic.
- Provider availability and rate limits may affect runs.
- Local artifacts do not provide a complete hosted multi-user experiment platform.
- Reproducibility is constrained when external models or services change.

## Dataset limitations

- The demonstration dataset is synthetic.
- Dataset coverage is limited.
- Demonstration annotations are not validated ground truth.
- Evaluation results should not be extrapolated directly to production.

---

# What Ledger Does Not Claim

Ledger does not claim:

- That a mock experiment demonstrates real LLM performance.
- That passing a regression gate guarantees production safety.
- That an LLM judge is equivalent to human evaluation.
- That statistical significance proves a change is useful.
- That a small synthetic dataset represents all real user behavior.
- That all reported metrics are independent.
- That evaluation eliminates hallucinations.
- That the current implementation is a complete observability or monitoring platform.

The objective is to make system changes more measurable and the evidence behind them more transparent.

---

# Roadmap

Potential future directions:

- [ ] Richer experiment comparison interface
- [ ] Additional statistical methods
- [ ] Multiple-comparison correction strategies
- [ ] More advanced dataset coverage analysis
- [ ] Judge reliability and calibration workflows
- [ ] Improved failure diagnostics
- [ ] Expanded provider integrations
- [ ] Experiment history and trend analysis
- [ ] More sophisticated critical-case policy controls
- [ ] Evaluation of agent and tool-use trajectories
- [ ] Support for cost, latency, and reliability trade-offs
- [ ] Better visualization of score distributions and paired differences

Roadmap items are exploratory and are not necessarily implemented.

---

# Documentation

Ledger's documentation is organized around the core evaluation workflow.

## Evaluation Workflow

1. **Define an evaluation dataset** — establish test cases, expected behavior, and criticality.
2. **Configure the system under test** — specify the system and evaluation configuration.
3. **Run baseline and candidate evaluations** — execute both versions against the same dataset.
4. **Inspect metric results** — understand deterministic and judge-based measurements.
5. **Analyze paired changes** — investigate score differences and case-level movement.
6. **Evaluate statistical evidence** — quantify effects and uncertainty.
7. **Apply regression policy** — determine whether changes pass, warn, or fail.
8. **Review artifacts and reports** — preserve evidence and investigate individual cases.

## Technical Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System components, boundaries, and design |
| [Evaluation Methodology](docs/evaluation-methodology.md) | Metrics, paired comparisons, and statistical methods |
| [CI/CD](docs/ci-cd.md) | Continuous integration and validation workflows |
| [Dataset Documentation](datasets/README.md) | Dataset structure, cases, and conventions |
| [Regression Policy](configs/policy.yaml) | Configurable regression and acceptance rules |

---

# License

See the [LICENSE](LICENSE) file for licensing details.

---

# Summary

Ledger brings together deterministic evaluation, rubric-based judging, paired comparisons, statistical analysis, case-level regression detection, and configurable release policies.

Its central premise is simple:

**An LLM system change should be evaluated with evidence, not intuition alone.**

Instead of relying on a single score, Ledger makes quality changes measurable, individual failures inspectable, statistical uncertainty visible, and release decisions explicit.
