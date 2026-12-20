::: table {#tab:primary caption="Held-out reconstruction of the six primary geometry targets: images with a reference (n; the areas, 3,115 patients, include inventory zeros; the centroids cover 216 boxed positives of 210 patients), patient-weighted MAE × 100 in fractions of the image frame for the mean, median (Med.), least squares in the ridge's PCA space (OLS), MLP and ridge, and ρ of ridge over the mean with its 95 % patient-bootstrap interval. The raw-space pseudoinverse is reported in the text." widths="3.2,1.2,1.3,1.3,1.5,1.3,1.3,3.9"}
| Target | n | Mean | Med. | OLS | MLP | Ridge | ρ [95 % CI] |
|:---|---:|---:|---:|---:|---:|---:|---:|
| box union area | 3177 | 1.06 | 0.56 | 1.22 | 0.74 | 1.09 | −0.025 [−0.059, 0.009] |
| centroid x | 216 | 16.93 | 16.95 | 114.04 | 17.02 | 17.08 | −0.009 [−0.075, 0.060] |
| centroid y | 216 | 8.82 | 8.76 | 50.96 | 8.67 | 8.92 | −0.011 [−0.101, 0.071] |
| upper-band area | 3177 | 0.11 | 0.05 | 0.19 | 0.10 | 0.13 | −0.185 [−0.254, −0.133] |
| middle-band area | 3177 | 0.67 | 0.36 | 0.75 | 0.48 | 0.69 | −0.016 [−0.050, 0.017] |
| lower-band area | 3177 | 0.29 | 0.15 | 0.38 | 0.22 | 0.31 | −0.076 [−0.115, −0.042] |
| ρ, all six (pre-run) | | | | | | | −0.043 [−0.074, −0.015] |
| ρ, eligible (post hoc) | | | | | | | −0.021 [−0.055, 0.013] |
:::

::: table {#tab:rules caption="Pooled held-out audit of the rulebooks over five folds (3,185 images; 2,947 negative and 238 positive model decisions): eligible rules summed over the five fold-specific books, accepted coverage overall (Cov) and among negative (Cov−) and positive (Cov+) model decisions, covered fidelity to the model decision (Fid), faithful coverage of all images (F-cov), covered accuracy against the core label (Acc) and audit tax. Every accepted consequent was negative, so no positive decision was faithfully covered; a constant-negative rule reaches a fidelity of 0.925 on all images and equals each book on its accepted subset. The last two rows use the replayed reconstruction gate." widths="4.3,1.2,1.3,1.3,1.3,1.3,1.4,1.3,1.4"}
| Rulebook | Rules | Cov | Cov− | Cov+ | Fid | F-cov | Acc | Tax |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| primary, WEDD (Gaussian) | 14 | 0.911 | 0.959 | 0.324 | 0.973 | 0.887 | 0.947 | +0.013 |
| primary, WEDD (uniform) | 13 | 0.911 | 0.958 | 0.324 | 0.973 | 0.887 | 0.947 | +0.013 |
| primary, entropy-only | 8 | 0.853 | 0.896 | 0.324 | 0.972 | 0.829 | 0.945 | +0.014 |
| primary, 3-quantile | 31 | 0.937 | 0.986 | 0.324 | 0.974 | 0.912 | 0.948 | +0.012 |
| internal rich | 11 | 0.440 | 0.464 | 0.134 | 0.977 | 0.430 | 0.959 | +0.006 |
| label companion, geometry | 7 | 0.838 | 0.878 | 0.340 | 0.970 | 0.812 | 0.944 | +0.014 |
| label companion, rich | 10 | 0.428 | 0.451 | 0.134 | 0.977 | 0.418 | 0.960 | +0.006 |
| measured-B oracle | 27 | 0.948 | 0.969 | 0.676 | 0.947 | 0.897 | 0.981 | +0.048 |
| gate replay: primary | 0 | 0.000 | 0.000 | 0.000 | NE | 0.000 | NE | NE |
| gate replay: internal rich | 10 | 0.440 | 0.464 | 0.134 | 0.977 | 0.430 | 0.959 | +0.006 |
:::
