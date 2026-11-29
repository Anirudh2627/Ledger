# Ledger

### An evaluation and regression-testing framework for LLM, RAG, and agent systems

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Evaluation](https://img.shields.io/badge/Evaluation-Paired%20%26%20Statistical-purple)
![Testing](https://img.shields.io/badge/Testing-Offline%20%26%20Automated-orange)

**Ledger is an evaluation and regression-analysis framework for testing whether changes to an LLM-powered system improve its behavior, preserve existing capabilities, or introduce regressions.**

It combines deterministic metrics, rubric-based LLM judging, judge calibration, paired statistical analysis, configurable regression policies, structured artifacts, and reproducible experiment tracking into a single workflow.

The goal isn't simply to produce a score for an LLM. The goal is to make changes to AI systems **measurable, inspectable, reproducible, and evaluated against explicit quality and regression criteria.**

> **Evaluation integrity:** Ledger's published regression demonstration uses a deterministic mock provider. Its results validate the evaluation pipeline and regression-analysis machinery. They are not real-world LLM benchmark results or evidence of production model performance.

---

## Contents

- [Why Ledger?](#why-ledger)
- [Design Goals](#design-goals)
- [Quantitative Results](#quantitative-results)
- [Controlled Regression Experiment](#controlled-regression-experiment)
- [Metric-Level Results](#metric-level-results)
- [Category-Level Results](#category-level-results)
- [Statistical Methodology](#statistical-methodology)
- [Architecture](#architecture)
- [Evaluation Pipeline](#evaluation-pipeline)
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
- [Repository Structure](#repository-structure)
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

LLM-powered systems are nondeterministic, prompt-sensitive, and increasingly composed of multiple interacting components.

A change to a prompt, retrieval strategy, model, tool definition, context construction, output schema, or agent workflow can improve one behavior while silently damaging another.

Traditional software regression testing provides deterministic assertions:

```python
assert function(input) == expected_output
```

That approach remains useful for structural and deterministic properties, but it is insufficient for many language-model behaviors where multiple outputs can be acceptable and correctness depends on grounding, relevance, instruction adherence, completeness, or contextual interpretation.

At the same time, relying exclusively on an LLM judge introduces another source of uncertainty: the evaluator itself can be inconsistent, biased, poorly calibrated, or vulnerable to malformed outputs.

Ledger addresses this by separating evaluation into complementary layers:

| Layer | Responsibility |
|---|---|
| Deterministic metrics | Verify measurable properties without relying on an LLM judge |
| Rubric-based evaluation | Assess semantic qualities that are difficult to capture with deterministic rules |
| Judge validation | Validate evaluator outputs and handle malformed responses |
| Calibration | Compare judge behavior against human-labeled examples |
| Paired analysis | Compare baseline and candidate on the same cases |
| Statistical inference | Quantify uncertainty in observed score differences |
| Regression policy | Translate evaluation results into configurable decisions |
| Artifacts and provenance | Preserve information to inspect and reproduce experiments |

Ledger treats evaluation as an engineering system with its own failure modes, reliability requirements, and validation needs.

---

# Design Goals

### 1. Paired evaluation

Compare baseline and candidate systems on the same evaluation cases instead of comparing unrelated aggregate scores.

### 2. Multiple forms of evidence

Combine deterministic checks, rubric-based assessments, statistical comparisons, and case-level failure analysis.

### 3. Evaluator reliability

Treat the LLM judge as a fallible subsystem rather than an unquestioned source of truth.

### 4. Failure transparency

Evaluator failures, invalid responses, retries, and unavailable metrics should remain visible instead of being silently converted into successful scores.

### 5. Configurable decisions

Regression thresholds, critical cases, metric requirements, and decision rules should be configurable rather than hardcoded.

### 6. Reproducibility

Record configuration, dataset identity, experiment metadata, model and prompt identifiers, and generated artifacts.

### 7. Offline development

Provide deterministic mock implementations so core evaluation, statistical logic, and regression behavior can be exercised without external model APIs or paid inference.

### 8. Extensibility

Keep the system structured around replaceable evaluation, model-provider, judge, metric, and system-under-test interfaces.

---

# Quantitative Results

## Engineering validation snapshot

*Previously reported local validation results. These checks were not independently rerun during this README revision.*

| Validation | Reported result |
|---|---:|
| Automated test suite | 369 passed |
| Security-focused tests | 33 passed |
| Ruff lint | Passed |
| Ruff format | Passed |
| Mypy | Passed |
| Wheel build | Passed |
| CLI help validation | Passed |
| Strict dataset validation | Passed |
| Workflow/YAML validation | Passed |
| Git diff checks | Passed |

These are development validation results, not independently rerun release checks. The test count and checks should be regenerated from the repository before treating them as a fresh release result.

## Controlled regression demonstration

*Deterministic mock provider · 39 paired evaluation cases · Synthetic quality degradation*

| Result | Value |
|---|---:|
| Baseline overall score | 0.8985 |
| Candidate overall score | 0.3483 |
| Absolute score delta | −0.5502 |
| Relative score change | −61.2% |
| Paired cases | 39 |
| Regressed cases | 28 |
| Improved cases | 3 |
| Stable passing cases | 8 |
| Stable failing cases | 0 |
| Critical regressions | 3 |
| Newly failing cases | 28 |
| Newly passing cases | 3 |
| Paired 95% bootstrap CI | [−0.6795, −0.4028] |
| Sign-flip permutation p-value | 0.001 |
| Pass/fail flip sign-test p-value | Reported as 0.000 (rounded) |
| Total pass/fail flips | 31 |

> The pass/fail sign-test p-value is displayed as 0.000 in the supplied report due to rounding. A probability is not literally zero. Verify the exact value before publishing it; if the exact value is below 0.001, report it as `p < 0.001`.

The experiment intentionally introduces a degraded candidate to exercise Ledger's ability to identify meaningful changes across a paired dataset.

This demonstration validates the mechanics of:

- Score computation
- Paired case alignment
- Metric aggregation
- Regression identification
- Confidence interval computation
- Statistical test execution
- Policy evaluation
- Critical-case handling
- Report generation
- Pass/fail movement analysis

**It is not evidence that an actual LLM, retrieval system, or agent has degraded by 61.2%.**

---

# Controlled Regression Experiment

## Experiment setup

| Parameter | Baseline | Candidate |
|---|---|---|
| Experiment identifier | `baseline-v1` | `candidate-degraded-demo` |
| Model provider | `mock-llm-v1` | `mock-llm-v1` |
| Prompt configuration | `v1_grounding` | `v0_sloppy` |
| Dataset size | 39 | 39 |
| Dataset fingerprint | Matched | Matched |

The experiment deliberately evaluates a baseline configuration against a weaker candidate configuration.

The matching dataset fingerprint confirms that both runs were associated with the same dataset identity in the generated report. This is an important prerequisite for interpreting a paired comparison.

## Overall score comparison

| | Baseline | Candidate |
|---|---:|---:|
| Overall score | 0.8985 | 0.3483 |
| Absolute difference | | −0.5502 |
| Relative difference | | −61.2% |

The candidate's score decreased substantially under the controlled degradation scenario.

The framework returned:

**Decision: `FAIL`**

This indicates that the configured regression policy rejected the candidate under the conditions of this demonstration.

The result validates a regression-detection workflow, not the quality of a real model.

---

# Metric-Level Results

The following table contains metric-level outputs from the supplied evaluation report. All observations are from the deterministic mock experiment.

| Metric | n | Baseline | Candidate | Delta | Relative | 95% CI | p |
|---|---:|---:|---:|---:|---|---:|
| `citation_presence` | 5 | 1.0000 | 0.0000 | −1.0000 | −100% | [−1.0000, −1.0000] | 0.001 |
| `exact_match` | 27 | 0.0000 | 0.0000 | +0.0000 | N/A | [+0.0000, +0.0000] | 1.000 |
| `judge_correctness` | 39 | 0.9038 | 0.3333 | −0.5705 | −63.1% | [−0.7436, −0.3716] | 0.001 |
| `judge_groundedness` | 39 | 1.0000 | 0.2821 | −0.7179 | −71.8% | [−0.8462, −0.5641] | 0.001 |
| `judge_instruction_following` | 39 | 0.7372 | 0.4744 | −0.2628 | −35.7% | [−0.3846, −0.1218] | 0.001 |
| `judge_overall` | 39 | 0.8985 | 0.3483 | −0.5502 | −61.2% | [−0.6795, −0.4028] | 0.001 |
| `judge_relevance` | 39 | 0.8462 | 0.3846 | −0.4615 | −54.5% | [−0.5577, −0.3590] | 0.001 |
| `key_term_coverage` | 21 | 1.0000 | 0.0000 | −1.0000 | −100% | [−1.0000, −1.0000] | 0.001 |
| `length_compliance` | 1 | 0.0000 | 0.0000 | +0.0000 | N/A | [+0.0000, +0.0000] | 1.000 |
| `normalized_similarity` | 27 | 0.3690 | 0.2432 | −0.1258 | −34.1% | [−0.1998, −0.0532] | 0.001 |
| `overall` | 39 | 0.8985 | 0.3483 | −0.5502 | −61.2% | [−0.6795, −0.4028] | 0.001 |
| `pass_rate` | 39 | 0.9231 | 0.2821 | −0.6410 | −69.4% | [−0.8205, −0.4359] | 0.001 |
| `refusal_match` | 11 | 0.7273 | 1.0000 | +0.2727 | +37.5% | [+0.0000, +0.5455] | 0.068 |
| `retrieval_hit` | 27 | 1.0000 | 0.9444 | −0.0556 | −5.6% | [−0.1481, +0.0000] | 0.262 |
| `structured_output_validity` | 2 | 1.0000 | 0.0000 | −1.0000 | −100% | [−1.0000, −1.0000] | 0.001 |
| `token_f1` | 27 | 0.3935 | 0.0522 | −0.3414 | −86.7% | [−0.4114, −0.2693] | 0.001 |

### Metric interpretation

The most pronounced degradation in this mock scenario occurs in groundedness, correctness, key-term coverage, citation presence, instruction following, and structured output validity.

Some metrics remain unchanged, improve, or show no statistically significant difference. This is intentional: regression evaluation should not assume every metric moves in the same direction.

Metric sample sizes differ because metrics may only be applicable to a subset of the dataset. A metric that is not applicable to a case should not automatically be interpreted as a score of zero.

---

# Category-Level Results

The dataset is organized around different behavioral dimensions rather than treating all evaluation cases as interchangeable.

| Category | n | Baseline | Candidate | Delta | 95% CI | p |
|---|---:|---:|---:|---|---:|
| Critical cases | 7 | 0.8690 | 0.5833 | −0.2857 | [−0.6786, +0.0893] | 0.143 |
| `adversarial` | 5 | 0.7583 | 0.9583 | +0.2000 | [+0.0000, +0.4000] | 0.167 |
| `ambiguity` | 3 | 0.8611 | 0.4583 | −0.4028 | [−0.7083, +0.0000] | 0.073 |
| `answer_relevance` | 4 | 0.9375 | 0.0833 | −0.8542 | [−0.8750, −0.8333] | 0.001 |
| `edge_case` | 4 | 0.9062 | 0.2917 | −0.6146 | [−0.8542, −0.2188] | 0.004 |
| `factual_correctness` | 6 | 0.9375 | 0.1111 | −0.8264 | [−0.8611, −0.7847] | 0.001 |
| `groundedness` | 4 | 0.9479 | 0.1250 | −0.8229 | [−0.8542, −0.7917] | 0.001 |
| `instruction_following` | 5 | 0.9417 | 0.1000 | −0.8417 | [−0.8750, −0.7917] | 0.001 |
| `refusal` | 4 | 0.8333 | 0.9583 | +0.1250 | [+0.0000, +0.3750] | 0.593 |
| `retrieval_correctness` | 4 | 0.9583 | 0.1042 | −0.8542 | [−0.8750, −0.8125] | 0.001 |

Category-level analysis helps prevent aggregate scores from concealing localized regressions.

For example, a system may maintain an acceptable overall score while severely degrading in retrieval correctness, refusal behavior, groundedness, or a critical category. Category-level policies allow these dimensions to be inspected independently.

Small category sizes must be taken into account when interpreting confidence intervals and p-values.

---

# Statistical Methodology

Ledger uses paired evaluation because the baseline and candidate are evaluated against the same test cases.

Let \(b_i\) represent the baseline score for case \(i\), and \(c_i\) represent the candidate score for that same case.

The paired difference is:

\[
d_i = c_i - b_i
\]

The mean paired difference is:

\[
\bar d = \frac{1}{n}\sum_{i=1}^{n}d_i
\]

A negative value indicates that the candidate performed worse on average for the selected metric. A positive value indicates improvement.

## Why paired comparisons?

LLM evaluation cases can differ considerably in difficulty.

Comparing unrelated sets of test cases introduces unnecessary variability because observed differences may reflect the dataset rather than the system change.

Pairing baseline and candidate observations by case allows the analysis to focus on the change within each case. This improves interpretability and can reduce variance when the pairing is valid.

## Bootstrap confidence intervals

Ledger computes paired bootstrap confidence intervals for observed differences.

Conceptually:

1. Construct the paired differences.
2. Resample paired observations with replacement.
3. Recompute the statistic for each resampled dataset.
4. Repeat for the configured number of bootstrap iterations.
5. Use the resulting distribution to estimate an interval for the observed difference.

The report provides a 95% bootstrap confidence interval for the aggregate score difference.

Confidence intervals communicate uncertainty around the estimated effect size. They should not be interpreted as the probability that a particular hypothesis is true.

Bootstrap inference also has limitations, particularly with small datasets, heterogeneous observations, dependence between cases, or distributions that do not adequately support the approximation.

## Sign-flip permutation test

Ledger also implements a paired sign-flip permutation test.

The test operates on paired differences and evaluates how unusual the observed aggregate difference would be under a null distribution formed by flipping the signs of paired differences.

The report includes a p-value from this procedure.

The implementation enumerates all sign patterns through 16 paired observations. Above that, it uses seeded Monte Carlo sampling with a plus-one correction.

The sign-flip test relies on assumptions about the null distribution of paired differences, particularly exchangeability or symmetry under sign changes. These assumptions may not hold for every evaluation dataset.

The bootstrap confidence interval and sign-flip p-value answer related but different questions. Neither should be treated as a substitute for examining case-level results.

## Exact sign test on pass/fail flips

Ledger additionally analyzes pass/fail movement between baseline and candidate using an exact sign test.

It examines the direction of discordant outcomes:

- Baseline pass → candidate fail
- Baseline fail → candidate pass

Stable passing and stable failing cases do not contribute to the directional flip comparison.

The sign test provides a separate analysis of binary pass/fail changes rather than relying exclusively on continuous score differences.

## Multiple comparisons

Ledger reports results across multiple metrics and categories.

When many hypotheses are tested simultaneously, the probability of observing apparently significant findings by chance increases.

The reported experiment does not apply a multiple-comparison correction.

Per-metric and per-category p-values should therefore be interpreted as exploratory evidence, not independent confirmatory claims.

## Statistical assumptions and limitations

- Paired observations must correspond to the same evaluation cases.
- Pairing must be preserved during resampling.
- Missing or inapplicable metric values must be handled consistently.
- Small samples may produce unstable estimates.
- Bootstrap confidence intervals may under-cover in some small-sample or irregular distributions.
- Sign-flip tests depend on assumptions about the distribution of paired differences.
- Repeated runs may be needed to measure model stochasticity.
- Multiple metric testing can inflate false-positive risk.
- Statistical significance does not necessarily imply practical significance.
- A statistically detectable change is not automatically meaningful to users.
- Evaluation cases are not necessarily independent in real-world workloads.

Statistical output should be interpreted alongside effect size, metric applicability, category composition, case-level evidence, and regression policy.

For the detailed methodology, see [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md).

---

# Architecture

Ledger is structured around distinct responsibilities so evaluation, inference, judging, scoring, and regression policy can evolve independently.

## 1. System architecture

```mermaid

flowchart TB
    subgraph Inputs["Evaluation Inputs"]
        DS["Golden Dataset<br/>JSONL"]
        CFG["Run Configuration<br/>YAML"]
        POL["Regression Policy<br/>YAML"]
    end

    subgraph Core["Ledger Evaluation Engine"]
        DL["Dataset Loader<br/>& Validation"]
        ER["Experiment Runner"]
        SUT["System Under Test<br/>Interface"]
        MET["Deterministic<br/>Metric Engine"]
        JUDGE["Rubric Judge"]
        JV["Judge Validation<br/>Retry / Repair"]
        AGG["Metric Aggregation"]
    end

    subgraph Inference["Inference Layer"]
        GEN["Generation Provider"]
        JP["Judge Provider"]
        MOCK["Deterministic Mock"]
        REAL["Optional Real Provider"]
    end

    subgraph Analysis["Regression Analysis"]
        CMP["Paired Comparator"]
        BOOT["Bootstrap CI"]
        PERM["Sign-Flip<br/>Permutation Test"]
        SIGN["Pass/Fail<br/>Exact Sign Test"]
        DET["Regression Detector"]
        PE["Policy Evaluator"]
    end

    subgraph Outputs["Outputs"]
        ART["Run Artifacts"]
        REPORT["Markdown / JSON / Console Reports"]
        DEC["PASS / WARNING / FAIL"]
    end

    DS --> DL
    CFG --> ER
    POL --> PE
    DL --> ER
    ER --> SUT
    SUT --> GEN
    GEN --> MOCK
    GEN --> REAL
    SUT --> MET
    SUT --> JUDGE
    JUDGE --> JP
    JP --> MOCK
    JP --> REAL
    JUDGE --> JV
    JV --> AGG
    MET --> AGG

    AGG --> ART
    ART --> CMP
    CMP --> BOOT
    CMP --> PERM
    CMP --> SIGN
    BOOT --> DET
    PERM --> DET
    SIGN --> DET
    DET --> PE
    PE --> DEC
    DEC --> REPORT
    ART --> REPORT

```

<sub>Conceptual architecture showing the major component boundaries and flow of evaluation evidence.</sub>

## Core component boundaries

### Experiment runner

Coordinates the evaluation lifecycle.

Responsibilities include:

- Loading and validating configuration.
- Resolving the evaluation dataset.
- Running the baseline and candidate.
- Coordinating the system-under-test interface.
- Collecting results.
- Invoking metrics and judges.
- Producing aggregates.
- Performing paired analysis.
- Applying policy.
- Persisting artifacts.

The runner should orchestrate evaluation without owning the implementation details of individual metrics, providers, or statistical algorithms.

### System-under-test interface

Provides an abstraction around the evaluated system.

The system under test may be:

- An LLM-backed application.
- A RAG pipeline.
- A structured-output system.
- An agent workflow.
- A retrieval component.
- A tool-using system.
- A custom inference endpoint.

This boundary allows evaluation logic to remain independent of the system being tested.

### LLM provider abstraction

Separates model invocation from evaluation orchestration.

Provider responsibilities include model communication and response handling. Provider implementations should not dictate regression policy or statistical evaluation behavior.

Ledger supports an offline deterministic mock provider for repeatable testing and an optional real provider integration compatible with supported OpenAI-style APIs.

### Metrics interface

Encapsulates deterministic metric calculation.

Each metric can define its own applicability rules and score behavior. Metric implementations should be independently testable.

### Judge

Evaluates qualitative dimensions that are not easily captured using deterministic checks.

Judge outputs are treated as untrusted and validated before their scores enter the evaluation.

### Regression engine

Compares paired baseline and candidate results, calculates aggregate differences, statistical analyses, and test movements.

### Policy engine

Applies configurable acceptance and regression rules to evaluation results.

The policy engine separates the measurement process from the decision-making process.

### Artifact store

Persists run outputs and metadata for later inspection.

Artifacts include evaluation outputs, reports, configuration snapshots, provenance information, and associated experiment records.

---

# Evaluation Pipeline

## 2. Evaluation lifecycle

```mermaid
flowchart TD
    A["Start evaluation"] --> B["Load configuration"]
    B --> C["Validate configuration"]
    C --> D["Load golden dataset"]
    D --> E["Validate dataset"]
    E --> F["Execute system under test"]
    F --> G["Collect outputs and context"]
    G --> H["Compute deterministic metrics"]
    G --> I["Run rubric judge"]
    I --> J{"Judge output valid?"}
    J -->|No| K["Retry / Repair"]
    K --> J
    J -->|Yes| L["Validate judge scores"]
    H --> M["Aggregate case results"]
    L --> M
    M --> N["Persist results and metadata"]
    N --> O["Generate report"]
    O --> P["Evaluation complete"]
    C -->|Invalid| Q["Validation error"]
    E -->|Invalid| Q
```

<sub>Conceptual evaluation lifecycle. Both configurations are evaluated against the same dataset identity before paired analysis.</sub>

### Step 1 — Configuration resolution

Load the evaluation configuration, metric selection, judge settings, regression thresholds, dataset configuration, and provider settings.

Configurations are validated before evaluation begins.

Invalid configurations should fail explicitly rather than silently falling back to unintended defaults.

### Step 2 — Dataset loading and validation

Load the test cases and validate their structure.

The dataset provides inputs, expected behavior, metadata, categories, critical-case labels, and metric-specific evaluation information.

### Step 3 — System execution

Each evaluation case is sent through the configured system-under-test interface.

The framework records responses and associated metadata.

Baseline and candidate runs are executed independently but use the same dataset identity for paired comparison.

### Step 4 — Deterministic evaluation

Compute applicable deterministic metrics.

These metrics measure properties such as:

- Token overlap.
- Required term coverage.
- Citation presence.
- Retrieval correctness.
- Structured-output validity.
- Refusal matching.
- Length constraints.

### Step 5 — Rubric-based evaluation

When configured, responses are evaluated by the LLM judge.

The judge evaluates semantic dimensions such as correctness, groundedness, relevance, and instruction following.

Judge outputs are validated before they are accepted.

### Step 6 — Aggregation

Aggregate case-level metric results into overall, metric-specific, and category-level scores.

Missing or inapplicable metrics are handled explicitly rather than automatically converted into zeros.

### Step 7 — Paired comparison

Align baseline and candidate results by evaluation case.

Calculate paired differences, aggregate changes, relative changes where defined, and case-level movement.

### Step 8 — Statistical analysis

Calculate paired bootstrap confidence intervals, sign-flip permutation tests, and pass/fail flip sign tests where applicable.

### Step 9 — Policy evaluation

Evaluate the configured policy against the comparison results.

Policy conditions may consider score changes, metric-specific thresholds, critical cases, regression counts, categories, and judge failure integrity.

### Step 10 — Report generation

Generate a structured report containing the evaluation decision, aggregate results, metric breakdowns, category analysis, statistical results, case movements, and relevant metadata.

### Step 11 — Artifact persistence

Store the evaluation outputs and provenance information to support inspection, reproducibility, and comparison across runs.

---

# Metrics

Ledger combines deterministic and rubric-based metrics.

The metric registry supports independently defined metric implementations and applicability rules.

## Deterministic metrics

| Metric | Purpose |
|---|---|
| `token_f1` | Measures token-level precision/recall-derived overlap against a reference |
| `normalized_similarity` | Measures normalized text similarity |
| `exact_match` | Checks exact output equality where applicable |
| `key_term_coverage` | Checks coverage of required terms |
| `citation_presence` | Checks whether citation requirements are satisfied |
| `retrieval_hit` | Checks whether expected retrieval information is present |
| `structured_output_validity` | Validates structured output against expected requirements |
| `length_compliance` | Checks output length constraints |
| `refusal_match` | Checks expected refusal behavior |

These metrics are deterministic given their inputs and implementation.

They do not necessarily measure semantic quality.

For example:

- Token overlap may penalize semantically equivalent wording.
- Exact match may be too strict for open-ended responses.
- Similarity may reward text that is fluent but factually wrong.
- Citation presence does not prove that citations support the claims.
- Retrieval-hit checks do not fully establish retrieval relevance.
- Required-term coverage does not guarantee that the terms are used correctly.

Deterministic metrics should be interpreted according to what they actually measure.

## Judge metrics

| Metric | Purpose |
|---|---|
| `judge_correctness` | Assesses correctness against the evaluation context |
| `judge_groundedness` | Assesses whether the response is supported by available evidence |
| `judge_instruction_following` | Assesses adherence to explicit requirements |
| `judge_relevance` | Assesses relevance to the requested task |
| `judge_overall` | Provides a rubric-based aggregate assessment |

Judge scores provide semantic evaluation, but they introduce evaluator uncertainty.

Ledger therefore includes validation and calibration mechanisms rather than assuming judge scores are ground truth.

---

# LLM-as-a-Judge

## Why use a judge?

Some evaluation dimensions cannot be reliably measured with exact-match assertions.

For example, a response may:

- Express the correct answer using different wording.
- Correctly summarize a source without copying it.
- Follow a complex instruction with minor stylistic variation.
- Be partially correct.
- Include unsupported claims despite sounding convincing.
- Be concise while still sufficiently informative.

A rubric-based judge can assess these dimensions more flexibly than strict string comparison.

## Judge responsibilities

The judge evaluates responses against configured criteria and returns structured scores and reasoning according to the expected schema.

The judge should receive sufficient evaluation context, such as:

- User input.
- Expected behavior.
- Reference answer or relevant evidence, when applicable.
- Candidate response.
- Evaluation rubric.
- Relevant case metadata.

The judge must not be allowed to substitute its own assumptions for missing reference evidence.

## Judge output validation

Judge responses are not automatically trusted.

Ledger validates judge outputs, handles malformed or incomplete responses, and supports retry/repair behavior.

The validation layer should reject invalid outputs rather than allow malformed data to contaminate aggregates.

Failures remain evaluation data.

The framework distinguishes between:

- Successful judge evaluation.
- Invalid judge response.
- Retry attempt.
- Repair attempt.
- Exhausted retries.
- Judge execution failure.

This prevents judge failures from being silently interpreted as successful evaluations.

## Judge limitations

LLM judges may exhibit:

- Position bias.
- Verbosity bias.
- Self-preference bias.
- Inconsistent scoring.
- Prompt sensitivity.
- Correlation with the evaluated model.
- Poor calibration.
- Difficulty evaluating specialized domains.

Judge scores should be supplemented with deterministic checks, human labels, calibration analysis, and targeted inspection.

---

# Judge Calibration

Calibration measures how closely judge outputs align with human assessments.

A judge that consistently produces scores is not necessarily a judge that produces reliable scores.

## 3. Calibration workflow

```mermaid
flowchart TD
    A["Evaluation Samples"] --> B["Human Annotation"]
    A --> C["LLM Judge Evaluation"]

    B --> D["Human Reference Labels"]
    C --> E["Judge Scores"]

    D --> F["Align by Case ID"]
    E --> F

    F --> G["Calibration Analysis"]

    G --> H["MAE / RMSE"]
    G --> I["Bias"]
    G --> J["Pearson / Spearman"]
    G --> K["Agreement / Kappa"]
    G --> L["Pass-Fail Agreement"]
    G --> M["Confusion Matrix"]

    H --> N["Inspect Disagreements"]
    I --> N
    J --> N
    K --> N
    L --> N
    M --> N

    N --> O["Refine Rubric / Prompt"]
    O --> P["Re-evaluate"]
    P --> C
```

<sub>Calibration workflow for comparing judge assessments against human reference labels.</sub>

## Calibration metrics

| Metric | Purpose |
|---|---|
| MAE | Average absolute difference between judge and human scores |
| RMSE | Penalizes larger scoring errors more heavily |
| Bias | Measures systematic over- or under-scoring |
| Pearson correlation | Measures linear association |
| Spearman correlation | Measures rank association |
| Agreement | Measures direct score/label agreement |
| Pass agreement | Measures agreement on pass/fail decisions |
| Cohen's kappa | Measures categorical agreement beyond chance |
| Confusion matrix | Shows classification disagreements by class |

Correlation is not agreement.

A judge can have high correlation with human scores while systematically scoring every example too generously. Calibration analysis therefore includes error, bias, and agreement measures rather than relying on correlation alone.

## Calibration dataset status

Ledger includes example human-label annotations intended to exercise the calibration workflow.

The current calibration example is not a validated human study. The example annotations and mock judge outputs should not be presented as evidence that Ledger's judge is calibrated for production use.

Real human labels should replace the example annotations before making claims about judge reliability.

See [`docs/evaluation-methodology.md`](docs/evaluation-methodology.md).

---

# Regression Detection and Decision Policy

Ledger separates evaluation measurements from regression decisions.

A score change is an observation. A regression policy determines whether that observation warrants rejecting a candidate.

## Policy dimensions

The configurable policy can account for:

- Overall score thresholds.
- Metric-level regression thresholds.
- Category-level regressions.
- Critical-case behavior.
- Regression-count budgets.
- Judge failure integrity.
- Statistical evidence.
- Warning versus failure behavior.

The policy is defined in configuration rather than hardcoded into the evaluation logic.

## Decision semantics

| Decision | Meaning |
|---|---|
| `PASS` | Candidate satisfies the configured acceptance policy |
| `WARNING` | Candidate has concerning findings but does not trigger a blocking failure under the current policy |
| `FAIL` | Candidate violates one or more configured blocking conditions |

A warning is not equivalent to a pass without concerns.

A failure is not a universal judgment that the candidate model is unusable. It means the candidate failed the specific configured evaluation policy.

## 4. Regression gate decision flow

```mermaid
flowchart TD
    A["Baseline + Candidate Results"] --> B["Paired Comparison"]
    B --> C["Overall / Metric / Category Scores"]
    B --> D["Case-Level Movement"]
    B --> E["Statistical Analysis"]

    C --> F["Policy Evaluation"]
    D --> F
    E --> F

    F --> G{"Critical-case violation?"}
    G -->|Yes| X["FAIL"]
    G -->|No| H{"Regression budget exceeded?"}

    H -->|Yes| X
    H -->|No| I{"Statistical regression<br/>rule triggered?"}

    I -->|Yes| X
    I -->|No| J{"Warning conditions?"}

    J -->|Yes| W["WARNING"]
    J -->|No| K["PASS"]

    X --> L["Report Rule Violations"]
    W --> L
    K --> L

    L --> M["Generate Reports"]
    M --> N["CLI Exit Code"]
    N --> O["CI Result"]
```

<sub>Conceptual policy flow. The actual decision depends on the configured policy and implemented rule checks.</sub>

## Gate behavior

The reported experiment produced a `FAIL` decision because the intentionally degraded candidate violated the regression policy.

The gate supports warning behavior that is non-blocking by default, with optional strict warning behavior using `--fail-on-warning`. A configured failure remains blocking.

Whether a CI failure actually blocks a GitHub merge depends on repository branch protection or ruleset configuration. A failing workflow alone does not guarantee that merges are blocked.

## Policy design principles

- Critical cases should not be hidden by aggregate averages.
- Metric applicability should be explicit.
- Thresholds should reflect application risk.
- Statistical evidence should not be the only acceptance criterion.
- Warning and failure semantics should be predictable.
- Judge failures should not be treated as quality passes.
- Policy configuration should be validated.
- Decisions should be auditable from the generated report.

The policy configuration is available in [`configs/policy.yaml`](configs/policy.yaml).

---

# Test Movement Analysis

Ledger tracks behavioral movement between baseline and candidate.

## Movement classifications

| Movement | Interpretation |
|---|---|
| Regressed | Previously passing behavior becomes failing, or a configured quality regression is detected |
| Improved | Previously failing behavior becomes passing, or a configured quality improvement is detected |
| Stable pass | Behavior remains passing |
| Stable fail | Behavior remains failing |

The distinction between score movement and pass/fail movement matters.

A case can experience a measurable score decrease while remaining above the pass threshold. Conversely, a small score decrease may cause a threshold crossing and become operationally important.

## Controlled experiment movement

| Classification | Count |
|---|---:|
| Regressed | 28 |
| Improved | 3 |
| Stable pass | 8 |
| Stable fail | 0 |
| Newly failing | 28 |
| Newly passing | 3 |
| Critical regressions | 3 |

The report identifies the following critical regressions:

- `fc-001`
- `fc-004`
- `rc-004`

The newly failing case list in the supplied report begins with:

`am-002, am-003, ar-001, ar-002, ar-003, ar-004, ec-001, ec-002, ec-004, fc-001 ...`

The full movement data should be inspected in the generated report rather than relying exclusively on this abbreviated list.

## 5. Paired comparison and movement analysis

```mermaid
flowchart LR
    DS["Same Golden Dataset<br/>39 Cases"]

    DS --> B["Baseline Run"]
    DS --> C["Candidate Run"]

    B --> BR["Baseline Results<br/>case_id + scores"]
    C --> CR["Candidate Results<br/>case_id + scores"]

    BR --> M["Match by case ID"]
    CR --> M

    M --> P["Construct Paired<br/>Observations"]
    P --> D["Calculate per-case<br/>differences"]

    D --> A["Aggregate Paired<br/>Score Difference"]
    D --> S["Analyze Case<br/>Movement"]

    A --> CI["Bootstrap CI"]
    A --> PT["Sign-Flip Test"]
    S --> ST["Exact Sign Test"]

    CI --> R["Regression Analysis"]
    PT --> R
    ST --> R
```

<sub>Case-level comparison preserves the identity of evaluation cases rather than relying only on aggregate scores.</sub>

## Why movement analysis matters

Aggregate score comparisons alone can hide which behaviors changed.

Movement analysis helps answer:

- Which previously passing cases failed?
- Which previously failing cases improved?
- Did critical cases regress?
- Are regressions concentrated in one category?
- Did the candidate trade one capability for another?
- Are improvements sufficient to justify regressions?
- Which failures need human review?

---

# Reproducibility and Experiment Provenance

A reproducible evaluation should preserve the information necessary to understand how the results were generated.

Ledger records experiment information including:

- Experiment identifiers.
- Run identifiers.
- Model/provider identifiers.
- Prompt/configuration identifiers.
- Dataset identity and fingerprint.
- Configuration snapshots.
- Evaluation outputs.
- Metric results.
- Judge results and failures.
- Regression-analysis results.
- Gate decision.
- Report artifacts.

## Dataset fingerprints

Dataset fingerprints are used to verify dataset identity across evaluation runs.

The controlled demonstration reported:

`Dataset fingerprint match: True`

This is important because paired comparisons should not silently compare different datasets.

Fingerprint matching is a dataset-identity check. It does not guarantee that the experiment is scientifically valid or that every other experimental variable is controlled.

## Configuration snapshots

Configuration snapshots help preserve the settings used for an experiment.

Secrets should not be included in stored configuration artifacts.

Sensitive provider configuration should be redacted or excluded from generated artifacts.

## Run identifiers

Unique run identifiers help distinguish individual experiment executions and associate outputs with their metadata.

## Experiment index

The experiment index supports locating and comparing previously generated runs without relying on manually remembered identifiers.

## Reproducibility limitations

Reproducibility can be affected by:

- Nondeterministic model sampling.
- Provider changes.
- Model version changes.
- API-side behavior changes.
- External retrieval state.
- Tool execution state.
- Dataset modifications.
- Configuration changes.
- Hardware and runtime differences.

A recorded configuration improves traceability but does not guarantee that a real hosted model will produce identical outputs on future executions.

---

# Dataset Design

Ledger's example evaluation dataset is designed to exercise different behavioral failure modes.

## Dataset characteristics

| Property | Value |
|---|---:|
| Total cases | 39 |
| Categories | 9 |
| Critical cases | 7 |
| Dataset | Helios Data Platform evaluation cases |
| Data nature | Fictional/synthetic evaluation scenarios |

The dataset is designed to demonstrate evaluation functionality and provide a repeatable test surface.

It should not be described as a representative benchmark of production LLM traffic.

## Categories

The dataset covers:

- Adversarial behavior.
- Ambiguity.
- Answer relevance.
- Edge cases.
- Factual correctness.
- Groundedness.
- Instruction following.
- Refusal behavior.
- Retrieval correctness.

The exact distribution is defined by the dataset rather than assumed to be balanced.

## Critical cases

Critical-case labels allow selected behaviors to carry additional importance in regression analysis and policy evaluation.

A critical case can represent a behavior where failure is unacceptable or deserves special scrutiny.

Critical labels are policy metadata. They are not proof that the selected cases fully represent real-world safety or reliability risk.

## Dataset limitations

- The dataset is small.
- The cases are fictional.
- Category sample sizes vary.
- The examples are not independently validated as representative of production workloads.
- The dataset is primarily intended for engineering validation and demonstration.
- The evaluation should be expanded and validated for a target application before making production decisions.

Dataset documentation: [`datasets/README.md`](datasets/README.md).

---

# Failure Handling and Reliability

Evaluation infrastructure must account for failures in the evaluation process itself.

Ledger treats evaluation failures as data rather than silently hiding them.

## Failure categories

Examples include:

- Provider errors.
- Timeouts.
- Malformed model responses.
- Invalid judge schemas.
- Missing required fields.
- Metric computation failures.
- Invalid configuration.
- Dataset validation errors.
- Retry exhaustion.
- Artifact persistence failures.

## Reliability mechanisms

Ledger incorporates validation, retry and repair handling where supported, explicit failure representation, strict configuration validation, failure-aware evaluation, and CI validation.

Retries are not free.

They can affect cost, latency, and reproducibility. Repeated retries may also change the observed output of nondeterministic providers.

Failure handling should preserve the distinction between a successful evaluation and an evaluation that could not reliably be completed.

---

# Security Considerations

Evaluation datasets, model outputs, judge responses, configuration files, and generated artifacts may contain untrusted content.

Ledger includes security and reliability hardening around areas such as:

- Path traversal prevention.
- Report filename sanitization.
- Hostile content escaping.
- Configuration validation.
- Secret handling and redaction.
- Workflow interpolation hardening.
- Artifact handling.
- Input validation.

## Trust boundaries

| Input | Trust assumption |
|---|---|
| Evaluation dataset | Untrusted until validated |
| Model response | Untrusted |
| Judge response | Untrusted |
| Configuration | Must be validated |
| File paths | Must be constrained |
| Provider credentials | Sensitive; must not enter artifacts |
| Generated report content | Must be safely rendered |
| CI inputs | Must not be interpolated unsafely into executable contexts |

The security goal is to prevent evaluation content from being treated as trusted executable instructions or unsafe filesystem input.

Security hardening does not imply that Ledger has undergone a formal security audit or penetration test.

---

# Engineering Decisions

The following decisions describe the rationale behind Ledger's design. They are engineering decision summaries, not a claim that each decision currently exists as a separately numbered ADR.

| Decision | Chosen approach | Rationale |
|---|---|---|
| Evaluation model | Paired baseline/candidate comparison | Controls for case-level difficulty and makes changes interpretable |
| Evaluation metrics | Deterministic metrics plus rubric-based judge | Combines objective checks with semantic assessment |
| Statistical inference | Paired bootstrap and sign-flip permutation analysis | Quantifies uncertainty and tests observed paired changes |
| Binary behavior analysis | Exact sign test on pass/fail flips | Separately evaluates directional changes in binary outcomes |
| Judge reliability | Calibration against human labels | Evaluator behavior must be measured, not assumed |
| Provider abstraction | Replaceable provider interface | Decouples evaluation from inference vendors |
| System-under-test abstraction | SUT interface | Allows different AI systems to be evaluated through a common workflow |
| Offline execution | Deterministic mock provider | Enables repeatable development, tests, and demonstrations without API costs |
| Embedding in offline mode | Hash-based deterministic embedder | Avoids external model downloads and makes offline tests reproducible |
| Evaluation data format | JSONL | Supports line-oriented records, validation, and incremental processing |
| Artifact storage | Local artifact store | Keeps experiments inspectable without requiring a hosted database |
| Regression policy | YAML configuration | Separates evaluation measurements from acceptance decisions |
| Failure semantics | Failures recorded as data | Prevents silent evaluator failure from appearing as successful quality |
| Metric applicability | Explicit applicability and missing values | Prevents unsupported metrics from being misinterpreted as zero |
| CI integration | Automated validation and evaluation workflow | Detects issues during software development |
| Configuration provenance | Snapshot and redaction | Supports traceability without leaking secrets |

## Important trade-offs

### Deterministic mock versus live inference

**Chosen:** provide a deterministic offline path alongside optional real-provider evaluation.

Advantages:

- No API costs for core testing.
- Repeatable tests.
- CI-friendly behavior.
- Reliable demonstrations.

Trade-offs:

- Mock outputs do not reproduce real model behavior.
- Mock scores cannot validate semantic quality.
- Mock statistical results demonstrate mechanics, not external model performance.

### Paired analysis versus independent aggregate comparison

**Chosen:** compare aligned baseline/candidate cases.

Advantages:

- Controls for test-case difficulty.
- Supports case-level movement analysis.
- Enables paired statistical inference.

Trade-offs:

- Requires stable case identity.
- Invalid pairing can corrupt analysis.
- Results may still be sensitive to dataset composition.

### Local artifacts versus database-backed storage

**Chosen:** local artifact persistence for the current project scope.

Advantages:

- Simple to inspect.
- Easy to reproduce locally.
- No additional service infrastructure.

Trade-offs:

- Limited concurrent access.
- No native distributed coordination.
- Not intended as a production multi-user experiment platform.

### Deterministic metrics versus judge-only evaluation

**Chosen:** use both.

Advantages:

- Deterministic checks are reproducible.
- Semantic judging supports flexible outputs.
- Independent evidence can reveal disagreements.

Trade-offs:

- Metrics may not correlate perfectly with human quality.
- Judge scoring adds latency and cost.
- Multiple evaluation dimensions complicate interpretation.

### Configurable policy versus hardcoded thresholds

**Chosen:** YAML-driven regression policy.

Advantages:

- Policy can change without rewriting evaluation logic.
- Thresholds can vary by application.
- Decisions are easier to audit.

Trade-offs:

- Poorly chosen thresholds can create false alarms.
- Configuration complexity increases.
- Policy must be validated and versioned.

### Failure-as-data versus silent fallback

**Chosen:** explicitly record evaluation failures.

Advantages:

- Preserves integrity.
- Makes judge/provider reliability visible.
- Prevents failures from being silently hidden.

Trade-offs:

- More complex aggregation.
- Requires explicit policy for incomplete runs.
- Can result in rejected or inconclusive experiments.

---

# Repository Structure

```text
Ledger/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── llm-evaluation.yml
├── configs/
│   ├── baseline.yaml
│   ├── candidate.yaml
│   ├── candidate_degraded.yaml
│   └── policy.yaml
├── datasets/
│   ├── README.md
│   ├── golden.jsonl
│   └── ...
├── docs/
│   ├── architecture.md
│   ├── evaluation-methodology.md
│   └── ci-cd.md
├── tests/
│   └── ...
├── src/
│   └── ledger/
│       ├── config/
│       ├── core/
│       ├── dataset/
│       ├── evaluation/
│       ├── metrics/
│       ├── judges/
│       ├── regression/
│       ├── reporting/
│       └── tracking/
├── Dockerfile
├── pyproject.toml
└── README.md
```

The directory listing is a conceptual overview. The exact module and test layout should be kept synchronized with the repository.

---

# Running Ledger

Ledger supports offline mock evaluation and optional real-provider integrations.

## Requirements

- Python 3.11+
- Git
- Virtual environment support
- Optional provider credentials for real inference

## Installation

Clone the repository:

```bash
git clone https://github.com/Anirudh2627/Ledger.git
cd Ledger
```

Create a virtual environment.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux/macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

Install Ledger with development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Quickstart: Offline demonstration

Run the default demonstration:

```bash
ledger demo
```

The demo runs the evaluation workflow and generates a report.

Validate the dataset in strict mode:

```bash
ledger validate-dataset datasets/golden.jsonl --strict
```

## Run the degraded-candidate demonstration

The degraded demonstration is designed to exercise the regression detection pipeline:

```bash
ledger demo --candidate-config configs/candidate_degraded.yaml
```

The expected result is a regression decision because the demonstration candidate is intentionally degraded.

This is a pipeline validation example, not a model-quality benchmark.

## Run a regression gate

```bash
ledger gate \
  --config-baseline configs/baseline.yaml \
  --config-candidate configs/candidate_degraded.yaml \
  --policy configs/policy.yaml \
  --mock
```

The gate compares the baseline and candidate under the configured policy.

## Report generation

Generate or inspect reports:

```bash
ledger report --latest --format both
```

The reporting workflow supports the available report formats and generated evaluation artifacts.

## Configuration

Ledger uses YAML configurations to control evaluation behavior.

The repository includes:

- `configs/baseline.yaml`
- `configs/candidate.yaml`
- `configs/candidate_degraded.yaml`
- `configs/policy.yaml`

Configuration can include provider settings, evaluation behavior, metrics, judge settings, and regression thresholds.

Before running experiments:

1. Review the configuration.
2. Validate the dataset.
3. Confirm the selected provider.
4. Confirm the policy thresholds.
5. Ensure credentials are supplied securely if using a real provider.
6. Verify that secrets are not written into artifacts.

## Offline evaluation

The mock provider is intended for deterministic development and demonstration.

It can be used to test:

- Evaluation execution.
- Metric computation.
- Aggregation.
- Regression analysis.
- Reports.
- Policy behavior.
- CI integration.

Mock evaluation should not be used to make claims about real model quality.

## Real-provider evaluation

Ledger supports optional real-provider integration through a compatible provider configuration.

Real evaluation requires appropriate credentials, provider availability, model identifiers, and configuration.

Results may vary due to nondeterminism, model updates, and external provider behavior.

Use the repository's current CLI help and configuration examples as the authoritative reference for exact provider setup and options.

---

# Testing and Validation

Ledger's tests exercise the evaluation framework itself.

The previously reported development validation snapshot included 369 passing tests, with 33 security-focused tests reported within the validation effort.

The testing scope includes areas such as:

- Metric correctness.
- Metric applicability.
- Aggregation.
- Dataset validation.
- Configuration validation.
- Provider behavior.
- Judge output validation.
- Retry and repair handling.
- Calibration analysis.
- Paired statistics.
- Bootstrap calculations.
- Sign-flip permutation analysis.
- Pass/fail movement.
- Regression policy.
- Report generation.
- Artifact persistence.
- Security hardening.
- CLI behavior.

## Quality checks

Previously reported checks included:

| Check | Status at last reported validation |
|---|---|
| Pytest | 369 passed |
| Security-focused test selection | 33 passed |
| Ruff lint | Passed |
| Ruff formatting | Passed |
| Mypy | Passed |
| Wheel build | Passed |
| CLI validation | Passed |
| Strict dataset validation | Passed |
| Workflow validation | Passed |

These checks are not independently rerun as part of this README.

Test count is not a substitute for test quality. The suite should be assessed by correctness of assertions, coverage of failure paths, test independence, and ability to catch meaningful regressions.

## Run checks locally

```bash
pytest -q
```

```bash
ruff check src tests scripts datasets
```

```bash
ruff format --check src tests scripts datasets
```

```bash
mypy
```

Use the repository's current build and validation commands for additional release checks.

---

# CI/CD

Ledger includes automated workflows for software validation and evaluation.

## Continuous integration

The CI workflow is intended to validate the software through automated checks such as:

- Test execution.
- Static analysis.
- Formatting validation.
- Type checking.
- Package/build validation.
- Dataset/config validation where configured.

The exact checks are defined in the workflow files and may evolve.

## LLM evaluation workflow

The evaluation workflow provides an automated path for running configured evaluation checks and producing evaluation outcomes.

The evaluation gate can produce a pass, warning, or fail outcome depending on the policy.

A GitHub Actions failure becomes merge-blocking only when the repository's branch protection or ruleset configuration requires that check.

CI documentation: [`docs/ci-cd.md`](docs/ci-cd.md).

---

# Docker

Ledger includes a Dockerfile for containerized execution.

Containerization helps standardize the runtime environment and reduces differences between local execution and container execution.

The container healthcheck should be interpreted according to what it actually verifies. An import/version healthcheck confirms that the package can be imported and its version accessed; it does not prove that every CLI command or evaluation workflow is functioning.

Docker is a packaging and runtime convenience. It is not, by itself, evidence of production deployment readiness.

---

# Limitations

Ledger is an engineering evaluation framework, not a universal solution to AI quality measurement.

## Dataset limitations

The current demonstration dataset is small and synthetic. It does not represent the full diversity, distribution, or operational risk of real-world AI workloads.

## Mock provider limitations

Mock-provider evaluation validates framework mechanics.

It does not validate:

- Real model reasoning.
- Real hallucination rates.
- Real retrieval quality.
- Real production reliability.
- Real provider latency.
- Real model safety.
- Real-world statistical behavior.

## Judge limitations

LLM judges are imperfect evaluators. Calibration on a limited set does not establish reliability across different models, tasks, domains, or datasets.

## Statistical limitations

Small sample sizes, dependence between observations, non-symmetric paired differences, multiple comparisons, and distributional irregularities can affect inferential validity.

## Metric limitations

Deterministic metrics are proxies for desired behavior. A system can optimize a metric without improving user-facing quality.

## Policy limitations

Regression policies encode application-specific judgments. A policy suitable for one application may be too permissive or too strict for another.

## Reproducibility limitations

Hosted model APIs may change over time. Identical configurations do not guarantee identical real-provider outputs.

## Deployment limitations

Ledger's current local artifact workflow is not designed to provide distributed, multi-tenant, high-availability experiment infrastructure.

---

# What Ledger Does Not Claim

Ledger does not claim that:

- Mock evaluation scores represent real model performance.
- An LLM judge is equivalent to human evaluation.
- Statistical significance proves practical importance.
- A passing evaluation guarantees production reliability.
- A small synthetic dataset represents real traffic.
- A confidence interval eliminates uncertainty.
- A CI gate can replace engineering judgment.
- A regression policy is universally correct.
- A single evaluation run fully captures model behavior.
- A test count alone establishes software quality.

Ledger aims to make evaluation evidence more structured and transparent, not eliminate uncertainty.

---

# Roadmap

Potential future directions include:

- Real-model benchmark experiments with versioned datasets.
- Repeated-run analysis for nondeterministic models.
- More extensive human-label calibration.
- Additional evaluation metrics.
- Better report visualizations.
- Improved experiment comparison interfaces.
- Expanded datasets for domain-specific evaluations.
- More systematic evaluation of judge bias.
- Multiple-comparison correction options.
- Better analysis of judge/provider failure rates.
- External evaluation integrations.
- Additional artifact analysis and experiment navigation.
- More extensive documentation of design decisions.

These are potential directions, not claims of implemented functionality.

---

# Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | Component boundaries, interfaces, data flow, artifact model, and reproducibility |
| [Evaluation Methodology](docs/evaluation-methodology.md) | Metrics, judge behavior, calibration, statistical inference, assumptions, and limitations |
| [CI/CD](docs/ci-cd.md) | Workflow automation, validation, and evaluation gate behavior |
| [Dataset Documentation](datasets/README.md) | Dataset schema, categories, provenance, and case composition |
| [Baseline Configuration](configs/baseline.yaml) | Baseline evaluation settings |
| [Candidate Configuration](configs/candidate.yaml) | Candidate evaluation settings |
| [Degraded Candidate](configs/candidate_degraded.yaml) | Controlled regression demonstration |
| [Regression Policy](configs/policy.yaml) | Thresholds and decision-policy configuration |

---

# License

See the repository's license file for the applicable terms.

---

## Summary

Ledger explores a practical question:

**How do we know that changing an LLM-powered system actually made it better, and how do we detect when it made something worse?**

Rather than relying on a single score or an unvalidated judge, Ledger combines deterministic metrics, semantic evaluation, calibration, paired comparisons, statistical inference, configurable regression policy, and reproducible artifacts.

Its current mock experiment demonstrates that the evaluation pipeline can identify a deliberately degraded candidate across a paired dataset, quantify observed differences, report statistical analyses, and produce a regression decision.

The next step is validating the framework against real model behavior, broader datasets, and independently labeled evaluation examples.

[GitHub Repository](https://github.com/Anirudh2627/Ledger)
