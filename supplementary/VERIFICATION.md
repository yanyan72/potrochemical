# Supplementary Material Verification

This report records the earlier verification of Tables S1–S3 and Fig. S1. See the [submission supplement index](README.md) for the current section numbers and the source archive for Fig. 2 in the main manuscript.

**Manuscript checked:** English revised manuscript, 16 pages, file `石化储运可信度论文_英文版_删改版 (2).pdf`, dated 7 December 2026. The full-text scan identified five numbered citation locations covering Table S1, Table S2, Table S3, and Fig. S1.

| Citation | Verification |
| --- | --- |
| Table S1, §4.4 | Five-seed E1b aggregates give recall 64.156% and 69.870%, collateral FPR 1.039% and 29.221%, and precision 61.010% and 41.252% for marginal and conditional residuals, respectively. The two methods use regime-conditioned references, and the pooled marginal row is the historical coverage comparator. |
| Table S2, §4.5 | E1e common-support results reproduce the higher post-event FPR of the 9-step SMA under 2× bias (34.680% versus 21.830% for EWMA). E1g reproduces reset versus retain recall (15.900% versus 34.170%) and clean-copy FPR during the 12 steps after delayed record update (0.720% versus 41.180%). The other accumulation rows come from the archived held-out scoring test. |
| Table S3, §4.5 | E1f reproduces EWMA recall at 12 and 24 steps (35.140% and 50.210%) and the post-event FPRs for pointwise (1.180%, 1.040%), EWMA (10.690%, 11.320%), and 24-step CUSUM (77.150%). The archived mask confirms that the 12-step denominator includes clean points on previously contaminated channels, with overlaps counted once. |
| Fig. S1, §4.6 | All 30 MAEs match the archived six-scenario inputs. For strong bias, SG−N equals −0.0495647 with timely records and −0.0627459 with delayed records, shown as −0.050 and −0.063 in the manuscript. The timely strong-bias channel strata also reproduce the manuscript's −0.136 (temperature), −0.012 (relative humidity), and approximately zero (vibration). |

## Precision findings

The main text and the earlier supplementary draft use two-decimal historical percentages padded with a trailing zero in S2 and S3. Their numerical claims are reproduced at that display precision. Direct rounding of full-precision rates to three decimals changes 24 displayed values, including 35.140% to 35.139%, 41.180% to 41.181%, and 77.150% to 77.153%.

Four F1 statistics also differ at the last displayed digit when rounded directly. For example, in S3 the displayed 12-step pointwise F1 is 0.143 ± 0.027, compared with 0.142 ± 0.026 under direct rounding. The displayed 24-step CUSUM mean F1 is 0.398, compared with 0.397 under direct rounding. The submitted layout retains the existing display convention and documents it in a table note. [Full 28-field comparison](data/rounding_audit.csv).

The underlying experiment conditions, numerical comparisons, and conclusions agree. A change to direct three-decimal reporting would require author confirmation before updating the manuscript and supplement together.

## Files and checks

- The [earlier two-page PDF](https://github.com/yanyan72/potrochemical/blob/b1e5460fb4d9dbe9e5b35f427de2003384d59e59/supplementary/Supplementary_Material.pdf), [Markdown source](Supplementary_Material.md), and [heatmap](Fig_S1.png) reuse the table selection, numbering, and heatmap layout of the 6 December supplementary draft.
- The [README](README.md) maps each citation to its frozen data and provides reproduction commands. The two scripts verify and rebuild the CSVs, heatmap, and PDF from the repository checkout.
- The table check used 275 seed-level input values. The figure check used 410 run-level MAEs, including the six scenarios, suite consistency checks, and channel strata. The 410 MAEs also recomputed directly from stored predictions and proxy targets in the five SHA-256-verified evaluation archives.
- All twelve input CSVs matched the snapshots cited as references 17 and 18 byte for byte. PDF text, page layout, and the two linked source references were checked. The result uses the frozen experiment artifacts.
