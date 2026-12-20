Table supp_isic_grid_deletion. Exploratory, post hoc. Grid-size ablation, deletion and insertion AUC of the 2x2 and 8x8 grid cells per removal order (exact grid, Grad-CAM, and the random order as a descriptive comparator with no paired test), and the paired exact-grid minus Grad-CAM difference, on all images and on melanoma-positive images. Out of fold on the official training split (cross-fitted); point estimates with 95% percentile cluster-bootstrap intervals over near-duplicate groups in square brackets. Seed 1 is the primary fit; the seeds 1--3 range is a sensitivity analysis (no mean, no pooling, no selection). The main study's 4x4 cells have no deletion AUC in these fits. Paired bootstrap intervals; no adjustment for multiple comparisons, and none is claimed.

| Cell | Order and curve | All images: Seed 1 (95% CI) | All images: Seeds 1--3 (range) | Melanoma positives: Seed 1 (95% CI) | Melanoma positives: Seeds 1--3 (range) |
|---|---|---|---|---|---|
| cnxt_grid2 | Exact grid, deletion | -1.956 [-2.006, -1.906] | -1.956 to -1.589 | -0.868 [-1.019, -0.721] | -0.868 to -0.507 |
| cnxt_grid2 | Exact grid, insertion | -1.668 [-1.727, -1.610] | -1.668 to -1.316 | -0.390 [-0.537, -0.238] | -0.396 to 0.064 |
| cnxt_grid2 | Grad-CAM, deletion | -1.994 [-2.044, -1.943] | -1.994 to -1.589 | -0.899 [-1.050, -0.752] | -0.899 to -0.498 |
| cnxt_grid2 | Grad-CAM, insertion | -1.644 [-1.703, -1.585] | -1.644 to -1.271 | -0.371 [-0.519, -0.219] | -0.396 to 0.071 |
| cnxt_grid2 | Random order, deletion | -1.811 [-1.866, -1.754] | -1.811 to -1.415 | -0.639 [-0.786, -0.484] | -0.639 to -0.195 |
| cnxt_grid2 | Random order, insertion | -1.817 [-1.872, -1.763] | -1.817 to -1.440 | -0.606 [-0.751, -0.455] | -0.606 to -0.204 |
| cnxt_grid2 | Exact grid minus Grad-CAM, deletion | 0.038 [0.027, 0.049] | 0.000 to 0.038 | 0.031 [0.002, 0.061] | -0.009 to 0.031 |
| cnxt_grid2 | Exact grid minus Grad-CAM, insertion | -0.023 [-0.035, -0.012] | -0.044 to 0.000 | -0.018 [-0.051, 0.016] | -0.018 to -0.001 |
| cnxt_grid8 | Exact grid, deletion | -2.662 [-2.743, -2.576] | -3.154 to -2.662 | -0.942 [-1.100, -0.786] | -1.480 to -0.942 |
| cnxt_grid8 | Exact grid, insertion | -0.196 [-0.249, -0.142] | -0.813 to -0.196 | 1.026 [0.873, 1.181] | 0.279 to 1.026 |
| cnxt_grid8 | Grad-CAM, deletion | -2.445 [-2.513, -2.372] | -2.978 to -2.445 | -1.017 [-1.158, -0.874] | -1.512 to -1.017 |
| cnxt_grid8 | Grad-CAM, insertion | -0.408 [-0.468, -0.345] | -0.885 to -0.408 | 1.011 [0.857, 1.169] | 0.423 to 1.011 |
| cnxt_grid8 | Random order, deletion | -1.356 [-1.420, -1.290] | -1.784 to -1.356 | 0.045 [-0.105, 0.189] | -0.619 to 0.045 |
| cnxt_grid8 | Random order, insertion | -1.371 [-1.434, -1.304] | -1.795 to -1.371 | 0.077 [-0.065, 0.218] | -0.624 to 0.077 |
| cnxt_grid8 | Exact grid minus Grad-CAM, deletion | -0.216 [-0.235, -0.197] | -0.216 to 0.007 | 0.074 [0.035, 0.114] | -0.039 to 0.074 |
| cnxt_grid8 | Exact grid minus Grad-CAM, insertion | 0.212 [0.194, 0.229] | 0.073 to 0.385 | 0.015 [-0.019, 0.047] | -0.145 to 0.038 |
| rn50_grid2 | Exact grid, deletion | -1.019 [-1.045, -0.992] | -1.310 to -1.019 | -0.465 [-0.524, -0.405] | -0.838 to -0.465 |
| rn50_grid2 | Exact grid, insertion | -0.736 [-0.764, -0.708] | -1.064 to -0.736 | -0.158 [-0.220, -0.092] | -0.408 to -0.158 |
| rn50_grid2 | Grad-CAM, deletion | -0.943 [-0.968, -0.916] | -1.299 to -0.943 | -0.422 [-0.478, -0.362] | -0.833 to -0.422 |
| rn50_grid2 | Grad-CAM, insertion | -0.827 [-0.855, -0.797] | -1.088 to -0.827 | -0.204 [-0.269, -0.134] | -0.434 to -0.204 |
| rn50_grid2 | Random order, deletion | -0.872 [-0.899, -0.845] | -1.206 to -0.872 | -0.298 [-0.359, -0.235] | -0.643 to -0.298 |
| rn50_grid2 | Random order, insertion | -0.869 [-0.896, -0.841] | -1.206 to -0.869 | -0.314 [-0.376, -0.250] | -0.636 to -0.314 |
| rn50_grid2 | Exact grid minus Grad-CAM, deletion | -0.077 [-0.084, -0.069] | -0.098 to -0.012 | -0.044 [-0.057, -0.030] | -0.044 to -0.006 |
| rn50_grid2 | Exact grid minus Grad-CAM, insertion | 0.091 [0.084, 0.098] | 0.024 to 0.091 | 0.046 [0.033, 0.060] | 0.026 to 0.046 |
| rn50_grid8 | Exact grid, deletion | -2.166 [-2.212, -2.117] | -2.929 to -2.166 | -1.441 [-1.514, -1.371] | -1.707 to -1.441 |
| rn50_grid8 | Exact grid, insertion | -0.651 [-0.674, -0.628] | -0.713 to -0.458 | -0.232 [-0.301, -0.161] | -0.232 to 0.414 |
| rn50_grid8 | Grad-CAM, deletion | -1.830 [-1.872, -1.785] | -2.427 to -1.830 | -1.126 [-1.194, -1.058] | -1.372 to -1.126 |
| rn50_grid8 | Grad-CAM, insertion | -0.979 [-1.012, -0.947] | -1.215 to -0.979 | -0.363 [-0.453, -0.269] | -0.363 to 0.194 |
| rn50_grid8 | Random order, deletion | -1.410 [-1.441, -1.379] | -1.694 to -1.410 | -0.860 [-0.922, -0.799] | -0.860 to -0.618 |
| rn50_grid8 | Random order, insertion | -1.408 [-1.440, -1.376] | -1.688 to -1.408 | -0.829 [-0.890, -0.770] | -0.835 to -0.597 |
| rn50_grid8 | Exact grid minus Grad-CAM, deletion | -0.336 [-0.353, -0.321] | -0.503 to -0.336 | -0.315 [-0.346, -0.284] | -0.335 to -0.269 |
| rn50_grid8 | Exact grid minus Grad-CAM, insertion | 0.328 [0.312, 0.345] | 0.328 to 0.610 | 0.131 [0.097, 0.167] | 0.131 to 0.220 |
