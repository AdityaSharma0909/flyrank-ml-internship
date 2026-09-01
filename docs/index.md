# Content Opportunity Scoring & Decision-Support System: An Honest Machine Learning Audit for Content Refresh Prioritization

**Author**: ML Engineering Team / FlyRank Internship Project  
**Date**: August 2026  
**Repository**: [FlyRank ML Internship](https://github.com/AdityaSharma0909/flyrank-ml-internship)  
**Dataset**: `content_refresh_anonymized.csv` (30,000 anonymized content items across 53 features)

---

## Executive Summary & Quick Reference

| Dimension | Specification & Audit Verdict |
|---|---|
| **Problem** | Prioritize content pages for human editorial review across large publishing portfolios. |
| **Approach** | Pre-outcome signal isolation + rule baseline + supervised regression + client-grouped split validation. |
| **Output** | Prioritized content opportunity queue (30,000 items) mapped to 5 action categories with reason codes. |
| **Primary Limitation** | `health_score` is a synthetic composite target proxy, not a post-refresh traffic or ROI metric. |

---

## 1. Abstract

Managing large-scale digital content portfolios requires identifying pages that have lost search visibility or user engagement and prioritizing them for human editorial review. This paper presents an end-to-end machine learning audit and decision-support system designed for **Content Refresh / Content Opportunity Scoring**. Using a dataset of 30,000 anonymized content items, we evaluated pre-outcome performance signals (`avg_position`, `impressions_90d`, `clicks_90d`, `ctr`, `content_age_days`, `engagement_rate`, `scroll_rate`, `word_count`, `search_volume`, `days_since_last_update`) to score and rank pages needing refresh attention. A rule-based baseline achieved a Precision@20% of **0.3425**, whereas machine learning models (Random Forest, HistGradientBoosting) achieved a Precision@20% of **0.9992** on standard test sets and **1.0000** under a client-grouped split when evaluated against the target proxy. Crucially, a rigorous methodological audit reveals that this model performance reflects **proxy formula reconstruction**—the model's ability to learn the underlying synthetic composite target formula—rather than proof of predicting Google algorithm behavior or guaranteed post-refresh traffic growth. The resulting system structures 30,000 portfolio items into prioritized, reason-coded editorial queues for human review with explicit safeguards and monitoring drift triggers.

---

## 2. Problem Statement & Decision Context

Digital publishing portfolios face natural performance decay over time. Topics evolve, competitor content emerges, and search engine ranking dynamics shift. However, manually auditing thousands of published articles is operationally infeasible for content teams.

### The Decision Context
- **Objective**: Identify and prioritize decaying or underperforming content pages that are prime candidates for human editorial review and refresh.
- **System Scope**: **Decision-Support and Prioritization**. The system ranks candidate pages and generates actionable diagnostic reason codes; it does *not* automatically modify content or claim automated execution.
- **Key Operational Constraint**: Content teams have finite bandwidth. Rather than evaluating an entire portfolio, editors require a high-precision candidate queue (e.g., the top 20% highest priority items) so that human time is spent only on high-opportunity pages.

---

## 3. Data Overview & Integrity Audit

The evaluation uses the primary anonymized dataset `content_refresh_anonymized.csv`, comprising **30,000 content items** and **53 features**.

### Key Dataset Characteristics
1. **Scope**: Multi-client portfolio containing metrics spanning search performance, user engagement, content metadata, and client identifiers.
2. **Feature Categories**:
   - **Search Performance**: `impressions_90d`, `clicks_90d`, `ctr`, `avg_position`, `search_volume`, `cpc`, `competition`.
   - **User Engagement**: `engagement_rate`, `scroll_rate`, `bounce_rate`, `time_on_page`, `pageviews`, `sessions`.
   - **Content Metadata**: `content_age_days`, `days_since_last_update`, `word_count`, `char_count`, `content_type`, `main_intent`.
   - **System Flags & Ratings**: `health_score`, `needs_refresh`, `needs_ctr_fix`, `is_quick_win`, `is_underperformer`, `is_declining`, `is_initial_refresh_candidate`.

### Data Distribution & Skew Audit
- **Heavy Tails**: Metrics such as `search_volume` (median = 0, max = 74,000), `impressions_90d` (median = 1,240, max = 850,000), and `clicks_90d` exhibit extreme right skewness.
- **Missing Values**: Missing data was observed in `search_volume`, `trend_pct`, and `scroll_rate`, which required robust median imputation within our preprocessing pipeline.
- **Data Privacy**: All client identifiers, content IDs, and search metrics are fully anonymized. No proprietary client domain names, unmasked URLs, or private query strings are present.

---

## 4. Methodology & Leakage Audit

To build a scientifically honest model, the system architecture was constructed around strict data contracts and explicit feature isolation.

### Pre-Outcome Feature Isolation
To prevent target leakage, the feature vector $X$ was strictly restricted to **10 pre-outcome performance signals**:
- `content_age_days`
- `days_since_last_update`
- `search_volume`
- `impressions_90d`
- `clicks_90d`
- `ctr`
- `avg_position`
- `engagement_rate`
- `scroll_rate`
- `word_count`

### Leakage Audit Findings
All decision-derived flags (`needs_refresh`, `needs_ctr_fix`, `is_quick_win`, `is_underperformer`, `is_declining`, `is_initial_refresh_candidate`, `baseline_score`, `reason_code`) and the target composite (`health_score`) were **explicitly excluded** from the feature vector. Including decision-derived flags would leak the target definition to the model, leading to circular validation where the model simply memorizes legacy rule conditions rather than learning underlying performance signals.

### Target Definition & Decision Threshold
- **Target Proxy ($y$)**: `health_score` (discrete integer scale from 10 to 80, mean = 41.98, median = 40.0). Lower scores represent lower observed page health.
- **Priority Cutoff Threshold**: Defined at the 20th percentile ($y \le 30.0$). The primary ranking metric is **Precision@20%**, representing the proportion of items in the model's top 20% priority queue that fall into the bottom 20% of true proxy health scores.

---

## 5. Baseline Scoring Model

Before evaluating complex machine learning architectures, a heuristic **Rule-Based Baseline** was established to replicate typical industry scoring rules (W04 Baseline).

### Baseline Heuristic Formulation
The baseline priority score combines four normalized signals:
$$\text{Baseline Score} = 0.40 \cdot \text{Staleness} + 0.30 \cdot \text{Search Volume} + 0.20 \cdot \text{Impressions} + 0.10 \cdot \text{CTR Opportunity}$$

### Baseline Performance
- **Precision@20%**: **0.3425** (34.25%)
- **Interpretation**: A simple linear combination of staleness and volume heuristics performs only slightly better than a random selection (20% base rate), missing key non-linear interactions between search position, click-through rates, and user engagement metrics.

---

## 6. Machine Learning Model Suite

Four regression models were trained on the 10-feature isolated input vector to predict the continuous proxy health score:

1. **Ridge Regression**: Linear baseline with L2 regularization ($\alpha = 1.0$), serving as a linear benchmark.
2. **Decision Tree Regressor**: Interpretable tree model restricted to maximum depth $d = 5$.
3. **Random Forest Regressor**: Ensemble of 100 decision trees (`n_estimators=100`, `random_state=42`).
4. **HistGradientBoosting Regressor**: Gradient-boosted decision tree algorithm optimized for tabular numerical data.

---

## 7. Validation Strategy & Honest Design

Standard random train/test splits can give overly optimistic performance estimates if multiple content items belong to the same client entity.

### Dual Validation Design
1. **Random 80/20 Train/Test Split**: Standard random sample ($N_{\text{train}} = 24,000$, $N_{\text{test}} = 6,000$).
2. **Client-Grouped Split (`GroupShuffleSplit`)**: Partitioned by `client_id` ($N_{\text{train}} = 24,000$, $N_{\text{test}} = 6,000$), ensuring that all pages from a given client appear exclusively in either the training set or the test set. This evaluates how well the scoring system generalizes to completely unseen client portfolios.

---

## 8. Quantitative Results

The table below summarizes performance across all evaluated models and validation strategies:

| Model / Method | Validation Split | Mean Absolute Error (MAE) | $R^2$ Score | Precision@20% (against proxy) | Primary Interpretation |
|---|---|---|---|---|---|
| **W04 Rule Baseline** | Random / Grouped | — | — | **0.3425** | Heuristic staleness & volume rule |
| **Ridge Regression** | Random Split | 7.6682 | 0.5072 | **0.8167** | Linear model benchmark |
| **Ridge Regression** | Client-Grouped | 8.0816 | 0.4780 | **0.8401** | Linear client out-of-sample |
| **Decision Tree ($d=5$)** | Random Split | 1.5521 | 0.9608 | **0.9733** | Shallow interpretable tree |
| **Decision Tree ($d=5$)** | Client-Grouped | 1.6576 | 0.9565 | **0.9821** | Shallow tree out-of-sample |
| **Random Forest** | Random Split | 0.0712 | 0.9984 | **0.9992** | Proxy formula reconstruction |
| **Random Forest** | Client-Grouped | 0.1076 | 0.9975 | **1.0000** | Proxy formula reconstruction |
| **HistGradientBoosting** | Random Split | 0.2014 | 0.9961 | **0.9992** | Proxy formula reconstruction |
| **HistGradientBoosting** | Client-Grouped | 0.2269 | 0.9962 | **1.0000** | Proxy formula reconstruction |

### Signal Audit Summary
Independent correlation analyses on the 30,000 observed records revealed key relationships with page health:
- **Average Search Position (`avg_position`)**: Strongest observed signal ($r = -0.6166$). Pages ranking deeper on search engine result pages exhibit systematically lower health scores.
- **Click-Through Rate (`ctr`)**: Moderate positive association ($r = +0.1418$). Higher CTR correlates with improved health tiers.
- **Content Age (`content_age_days`)**: Weak negative association ($r = -0.1102$). Older content displays slight health degradation, but age alone is a weak predictor without performance context.

---

## 9. Error Analysis & Methodological Interpretation

### Key Methodological Finding: Proxy Formula Reconstruction
ML models substantially outperform the heuristic baseline when reproducing the structured health-score proxy. However, a naive interpretation of the near-perfect metrics achieved by Random Forest ($R^2 = 0.9984$, Precision@20% = **0.9992**) as proof of real-world search prediction would be scientifically invalid.

#### Why the Metrics Are Near 1.0
1. **Synthetic Target Nature**: In the dataset, `health_score` is not an independently observed future outcome (such as actual revenue or post-refresh traffic growth). It is a deterministic composite score constructed from piecewise rules over `avg_position`, `impressions_90d`, `clicks_90d`, `scroll_rate`, `ctr`, and `engagement_rate`.
2. **Formula Learning**: Flexible non-linear models (Random Forest, Gradient Boosting) successfully reverse-engineer the underlying mathematical formula used to generate `health_score`.
3. **Honest Framing Distinction**:
   - **What the model does**: Reliably reconstructs the synthetic `health_score` proxy from raw metrics ($R^2 > 0.99$).
   - **What the model does NOT do**: Predict post-refresh traffic uplift, predict Google search algorithm updates, or guarantee business impact.

---

## 10. Operational Action Playbook

To convert continuous opportunity scores into actionable workflow decisions for content strategists, model outputs are mapped into a structured **Action Playbook**.

### Priority & Action Queue Distribution (30,000 Portfolio Items)

![Action Distribution](./img/action_distribution.png)  
*Figure 1: Distribution of operational actions recommended across the 30,000 portfolio items.*

```
Action Recommendation Breakdown (30,000 items):
├── Refresh (pure refresh candidate)            : 13,358 items (44.5%)
├── Refresh & Review Engagement (low engagement):  8,383 items (27.9%)
├── Refresh & Review CTR (high imp, low clicks)  :  6,199 items (20.7%)
├── Monitor Performance (healthy items)          :  1,576 items ( 5.3%)
└── Expand & Refresh (high striking potential)   :    484 items ( 1.6%)
```

### Opportunity Score Distribution

![Priority Score Distribution](./img/priority_score_distribution.png)  
*Figure 2: Distribution of opportunity priority scores across portfolio items.*

### Diagnostic Reason Codes
Every candidate page is assigned a primary diagnostic reason code to guide the editorial team:
1. **Moderate refresh priority candidate**: 8,740 items (29.1%)
2. **Low scroll and engagement rate**: 8,383 items (27.9%)
3. **Low overall health score priority**: 4,618 items (15.4%)
4. **Moderate priority with CTR optimization opportunity**: 3,122 items (10.4%)
5. **High impressions but low click-through rate**: 3,077 items (10.3%)

### Human Review Safeguards & No-Go Criteria
To ensure responsible deployment, candidate pages must pass a human review checklist:
- **No-Go Criteria**: Pages with high brand sensitivity, active legal compliance notices, or recent updates within 30 days are flagged to prevent premature re-editing.
- **Human In-The-Loop**: Editors review the diagnostic reason codes before initiating content modifications.

---

## 11. Limitations & Scope Disclosures

| System Capabilities (DOES) | System Exclusions (DOES NOT) |
|---|---|
| Ranks content opportunities systematically | Predict guaranteed post-refresh success |
| Reproduces multi-variable health proxies | Establish causal traffic impact |
| Provides automated diagnostic reason codes | Predict Google search algorithm updates |
| Supports editorial human review queues | Guarantee business ROI or revenue gains |

---

## 12. Recommendations

### For Content & Editorial Teams
1. **Focus on High-Priority Queues**: Utilize the top 20% opportunity score queue to maximize editorial efficiency, avoiding manual reviews of healthy content.
2. **Address Diagnostic Causes**: Tailor updates based on assigned reason codes (e.g., rewrite title tags/meta descriptions for "High impressions but low CTR" vs. updating outdated facts for "Stale content").

### For Engineering & Data Science Teams
1. **Collect Longitudinal Refresh Outcomes**: Implement tracking to record exact content refresh dates and log 30-day, 60-day, and 90-day post-refresh traffic changes to construct a true causal evaluation dataset.
2. **Monitor Model Drift**: Establish automated alerts on input feature distributions (`avg_position` and `ctr` medians) to detect data drift across client cohorts.

---

## 13. Project Journey & Conclusion

This research project progressed through a structured 7-week machine learning lifecycle:
$$\text{Research Question} \longrightarrow \text{ML Framing} \longrightarrow \text{Data Contract} \longrightarrow \text{Leakage Audit} \longrightarrow \text{Signal Audit} \longrightarrow \text{Baseline} \longrightarrow \text{ML Models} \longrightarrow \text{Validation} \longrightarrow \text{Action Playbook}$$

### Key Takeaways
- **Rule Baseline vs. ML**: ML models substantially outperform the heuristic baseline when reproducing the structured health-score proxy (Precision@20% of 0.9992 vs. 0.3425).
- **Honest Framing**: The near-perfect precision is recognized as **proxy formula reconstruction** rather than causal success prediction.
- **Actionable Decision-Support**: The final output structures 30,000 portfolio items into prioritized, reason-coded editorial queues for human review.

---

## 14. Reproducibility & Environment

- **Primary Notebooks**: Available in [`work/notebooks/`](https://github.com/AdityaSharma0909/flyrank-ml-internship/tree/main/work/notebooks) (`w01_research_question.ipynb` through `capstone.ipynb`).
- **Generated Outputs**: Exported to [`work/outputs/action_queue.csv`](https://github.com/AdityaSharma0909/flyrank-ml-internship/blob/main/work/outputs/action_queue.csv) and [`work/outputs/action_playbook_summary.json`](https://github.com/AdityaSharma0909/flyrank-ml-internship/blob/main/work/outputs/action_playbook_summary.json).
- **Environment Constraints**: Python 3.10+, scikit-learn 1.2+, pandas, matplotlib, seaborn. Random seed = 42.

## 15. Acknowledgments & Data Credit

Built on the [FlyRank ML Internship dataset](https://flyrank.ai/). We gratefully acknowledge the FlyRank SEO Research Team for providing the anonymized dataset and research framework for this project.

