# Supplementary Material

[Submission PDF](Supplementary_Material.pdf) · [Editable Markdown](Supplementary_Material.md) · [Verification report](VERIFICATION.md)

The supplement accompanies *Regime-Aware Sensor Trust Scores for Predicting a Temperature-Exposure Proxy in Petrochemical Storage and Transportation*. Its numbering follows the 16-page English revised manuscript dated 7 December 2026, file `石化储运可信度论文_英文版_删改版 (2).pdf`. All inputs are archived simulation outputs.

## Manuscript references and archive inputs

| Item | Manuscript | Archived inputs and selection |
| --- | --- | --- |
| Table S1 | §4.4, p. 11 | [E1b](../results/logistics_e1b/logistics_e1b_20260918_v1). Select the `observed` view, all regimes, shared complete rows, and `pooled_marginal`, `regime_marginal`, or `regime_conditional`. |
| Table S2A | §4.5, p. 12 | [Held-out scoring test](../results/scoring_release/scoring_v01_20260927_final) for pointwise versus EWMA (`steady_d12_n2_m1`, `duration4`, `magnitude4`). [E1e](../results/logistics_e1e/logistics_e1e_20260920_v1) for 9-step SMA versus EWMA (`steady_m2_r10_k1`, common support). |
| Table S2B | §4.5, p. 12 | [E1g](../results/logistics_e1g/logistics_e1g_20260922_v1). Compare conditional EWMA reset (`ewma`) and retain (`carry`) for the cross-transition event (`switch_before6`, contaminated copy, full timeline) and clean-copy FPR after delayed record update (`switch_delay12`, `record_transition`). |
| Table S3 | §4.5, p. 12 | [E1f](../results/logistics_e1f/logistics_e1f_20260921_v1). Select conditional residuals under 1× bias with two events per sequence (`steady_d12_n2_m1`, `duration24`). Use the contaminated copy and all regimes and time points. Post-event FPR uses the 12-step recovery window. |
| Fig. S1 | §4.6, p. 13 | [RQ3 independent confirmation](../results/rq3_prediction/rq3_selective_confirmation_20261030_v1). Select `arrival_proxy`, the six prespecified views, all batches, and arms N, NG, SG, SR, and SA. Average runs 0 and 1 within each seed, then average seeds 42–46 for each cell. Use paired differences from the unrounded means. |

For Tables S1–S3, each source directory contains `config.yaml`, `metadata.json` with the original implementation commit, the seed-level `metrics_by_seed.csv`, the archived `summary.csv`, and seed-level experiment artifacts. Fig. S1 uses `metrics_by_repeat.csv` and `paired_summary.csv`. Its configuration, original commits, and the archived predictions and targets remain in the RQ3 source directory. See the [archive restoration and verification guide](../docs/RQ3_CONFIRMATION_REPRODUCE_20261030.md).

The manuscript's [scoring snapshot, reference 17](https://github.com/yanyan72/potrochemical/tree/434b50260fb06e470e47a1a6721a5368f299e13a) and [confirmation snapshot, reference 18](https://github.com/yanyan72/potrochemical/tree/26193f224db2c58a271aa8f75a26f8191d6163e3) contain byte-identical copies of the twelve CSV inputs used here.

## Data files

| File | Contents |
| --- | --- |
| [table_seed_metrics.csv](data/table_seed_metrics.csv) | Archived seed-level metrics used in Tables S1–S3. Rate columns retain the original fractional units. Labels `release` and `E1b`–`E1g` refer to the scoring archives above. The manuscript identifies them as synthetic experiments. |
| [figure_s1_by_run.csv](data/figure_s1_by_run.csv) | Archived MAEs, one row per seed, optimization run, scenario, stratum, and arm used in the figure or its checks. The `suite` and `channel_0`–`channel_2` records validate the overall and channel-specific statements. Heatmap cells use only the six explicit scenarios in the `all` stratum. |
| [figure_s1_mae.csv](data/figure_s1_mae.csv) | All 30 heatmap cell values before display rounding, in temperature-exposure proxy units. |
| [rounding_audit.csv](data/rounding_audit.csv) | Fields for which historical rounding differs from direct three-decimal rounding. Rate differences appear in percentage points. |

## Rebuild from the archived results

Run from the repository root in a Python environment with Matplotlib (heatmap), Markdown-it-py (Markdown tables), and ReportLab (PDF). To produce a separate copy, use the same empty or new output directory for both scripts.

```sh
python -m pip install matplotlib markdown-it-py reportlab
python supplementary/scripts/reproduce.py --output-dir /tmp/petrochemical-supplement
python supplementary/scripts/build_pdf.py --output-dir /tmp/petrochemical-supplement
```

The first script checks each table's five-seed means and sample SDs against the archived summaries, checks the editable Markdown tables, and rebuilds the four CSVs and [Fig. S1](Fig_S1.png). The second reads the Markdown source and generated figure to produce the standalone PDF. Both scripts read frozen outputs and perform only aggregation, checks, plotting, and typesetting.
