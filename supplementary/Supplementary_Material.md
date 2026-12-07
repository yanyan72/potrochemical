# Supplementary Material

Regime-Aware Sensor Trust Scores for Predicting a Temperature-Exposure Proxy in Petrochemical Storage and Transportation

## Table S1. Detection performance of marginal and conditional residuals under mixed contamination

| Reference and residual | Precision (%) | Recall (%) | F1 | AP | Collateral FPR (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled reference, marginal residual | 43.301 | 32.597 | 0.370 | 0.340 | 1.429 |
| Regime-conditioned reference, marginal residual | 61.010 | 64.156 | 0.625 | 0.683 | 1.039 |
| Regime-conditioned reference, conditional residual | 41.252 | 69.870 | 0.518 | 0.580 | 29.221 |

**Note.** Entries are means over five development seeds (42–46). Metrics use channel–time points on rows with complete data for all methods. The denominator for the collateral false-positive rate (FPR) is the number of uncontaminated channel–time points on contaminated rows. AP is average precision. Source [1].

## Table S2. Temporal accumulation and memory resetting in the scoring experiments

### A. Temporal accumulation

| Residual | Condition | Metric | Pointwise | 9-step SMA | EWMA |
| --- | --- | --- | ---: | ---: | ---: |
| Marginal | 1× bias, two 12-step events | Recall (%) | 8.060 | — | 16.940 |
| Marginal | 1× bias, two 12-step events | F1 | 0.124 | — | 0.215 |
| Conditional | 1× bias, two 12-step events | Recall (%) | 10.760 | — | 39.030 |
| Conditional | 1× bias, two 12-step events | F1 | 0.156 | — | 0.418 |
| Marginal | 4-step events | F1 | 0.082 | — | 0.053 |
| Marginal | 4× bias | F1 | 0.871 | — | 0.665 |
| Conditional | 2× bias | F1 | — | 0.450 | 0.552 |
| Conditional | 2× bias | Post-event FPR (%) | — | 34.680 | 21.830 |

### B. EWMA memory at regime transitions (conditional residuals)

| Condition | Metric (%) | Reset | Retain |
| --- | --- | ---: | ---: |
| 12-step event starting 6 steps before transition | Recall | 15.900 | 34.170 |
| 12-step event starting 6 steps before transition | Post-event FPR | 5.350 | 8.470 |
| Clean copy, 12-step record delay | FPR in 12 steps after record update | 0.720 | 41.180 |

**Note.** SMA denotes simple moving average and EWMA denotes exponentially weighted moving average. Dashes indicate methods outside the comparison shown. Panel A uses the held-out scoring test for pointwise versus EWMA and common evaluable rows from the development validation runs for SMA versus EWMA. Panel B uses the controlled development events. In both panels, bias is scaled by the within-regime training standard deviation and entries are five-seed means. In Tables S2 and S3, percentages retain the archived two-decimal precision with a trailing zero for consistency with the main text. F1 statistics use the archived four-decimal summaries before rounding for display. Source [1].

<!-- pagebreak -->

## Table S3. Detection and recovery by controlled bias duration

| Event duration (steps) | Statistic | F1, mean ± SD | Recall (%) | Post-event FPR (%) |
| ---: | --- | ---: | ---: | ---: |
| 12 | Pointwise | 0.143 ± 0.027 | 9.720 | 1.180 |
| 12 | EWMA | 0.396 ± 0.071 | 35.140 | 10.690 |
| 12 | CUSUM | 0.246 ± 0.048 | 31.180 | 44.720 |
| 24 | Pointwise | 0.156 ± 0.021 | 9.580 | 1.040 |
| 24 | EWMA | 0.575 ± 0.075 | 50.210 | 11.320 |
| 24 | CUSUM | 0.398 ± 0.053 | 55.280 | 77.150 |

**Note.** CUSUM denotes cumulative sum. Each sequence has two events with conditional residual scoring and bias equal to 1× the within-regime training standard deviation. The post-event FPR counts alarms at evaluable points on previously contaminated channels during the first 12 steps after each event. Overlapping points count once and points exposed to further contamination are excluded. SD denotes sample standard deviation across the five development seeds. Recall and FPR are five-seed means. Source [1].

![Heatmap of mean absolute error across six scenarios for N, NG, SG, SR, and SA](Fig_S1.png)

**Fig. S1.** Mean absolute error (MAE) for the future temperature-exposure proxy across six prespecified scenarios. Rows cross timely or 12-step-delayed regime records with clean observations, 1× drift, or 4× bias. Columns show raw readings (N), continuous correction (NG), selective correction with current scores (SG), selective correction with randomized score trajectories and SG centers (SR), and selective correction after removing variance inflation, recalibrating thresholds, and recomputing scores and centers (SA). The two optimization runs are averaged within each seed, then the five seed-level means are averaged. All 30 cells share one MAE scale in proxy units. Darker blue indicates lower error. Source [2].

## Data sources

[1] yanyan72. Petrochemical storage and transportation scoring archives. Research data and code, 2026. [Scoring experiment archive](https://github.com/yanyan72/potrochemical/tree/434b50260fb06e470e47a1a6721a5368f299e13a).

[2] yanyan72. Independent confirmation for RQ1–RQ3 and fault-combination ablation. Research data and code, 2026. [Independent confirmation archive](https://github.com/yanyan72/potrochemical/tree/26193f224db2c58a271aa8f75a26f8191d6163e3).
