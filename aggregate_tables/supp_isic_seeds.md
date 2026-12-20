Table supp_isic_seeds. Exploratory, not pre-registered. Sensitivity to the training seed (sensitivity class, not primary): per-seed estimates of seeds 1-3 and their range over the seeds with a value; seed 1 is the declared primary run; no pooling, selection or test across seeds. Out of fold: cross-fitted on the training split; validation: the single validation opening (descriptive); test: the single test opening, full split, classification variant full.

| Quantity | Cell | Seed 1 | Seed 2 | Seed 3 | Range |
|---|---|---|---|---|---|
| $rho_{mathrm{ISIC$, out of fold | cnxt_grid | 0.053 [0.038, 0.068] | 0.044 [0.030, 0.056] | 0.067 [0.055, 0.080] | 0.044 to 0.067 |
| $rho_{mathrm{ISIC$, out of fold | cnxt_gap | 0.047 [0.033, 0.060] | 0.059 [0.046, 0.071] | 0.054 [0.042, 0.067] | 0.047 to 0.059 |
| $rho_{mathrm{ISIC$, out of fold | rn50_grid | 0.049 [0.038, 0.060] | 0.035 [0.022, 0.047] | 0.039 [0.026, 0.051] | 0.035 to 0.049 |
| $rho_{mathrm{ISIC$, out of fold | rn50_gap | 0.035 [0.020, 0.050] | 0.022 [0.005, 0.038] | 0.026 [0.009, 0.041] | 0.022 to 0.035 |
| Lesion mass share, Grad-CAM, out of fold | cnxt_grid | 0.115 [0.107, 0.123] | 0.098 [0.090, 0.105] | 0.148 [0.140, 0.157] | 0.098 to 0.148 |
| Lesion mass share, Grad-CAM, out of fold | cnxt_gap | 0.428 [0.415, 0.441] | 0.474 [0.462, 0.488] | 0.462 [0.450, 0.476] | 0.428 to 0.474 |
| Lesion mass share, Grad-CAM, out of fold | rn50_grid | 0.189 [0.176, 0.202] | 0.206 [0.193, 0.220] | 0.216 [0.203, 0.230] | 0.189 to 0.216 |
| Lesion mass share, Grad-CAM, out of fold | rn50_gap | 0.438 [0.421, 0.455] | 0.394 [0.377, 0.412] | 0.402 [0.385, 0.420] | 0.394 to 0.438 |
| Grid minus GAP, $rho_{mathrm{ISIC$, out of fold | convnext_tiny | 0.007 [-0.008, 0.021] | -0.015 [-0.029, -0.001] | 0.013 [0.000, 0.025] | -0.015 to 0.013 |
| Grid minus GAP, $rho_{mathrm{ISIC$, out of fold | resnet50 | 0.014 [0.001, 0.026] | 0.013 [-0.001, 0.028] | 0.013 [0.000, 0.029] | 0.013 to 0.014 |
| Rules in the full-train rulebook | cnxt_grid | 17 | 14 | 11 | 11 to 17 |
| Rules in the full-train rulebook | cnxt_gap | 32 | 21 | 50 | 21 to 50 |
| Rules in the full-train rulebook | rn50_grid | 50 | 42 | 8 | 8 to 50 |
| Rules in the full-train rulebook | rn50_gap | 11 | 10 | 10 | 10 to 11 |
| Qualified rules on validation, default rule included | cnxt_grid | 1 | 1 | 1 | 1 |
| Qualified rules on validation, default rule included | cnxt_gap | 1 | 0 | 1 | 0 to 1 |
| Qualified rules on validation, default rule included | rn50_grid | 1 | 1 | 1 | 1 |
| Qualified rules on validation, default rule included | rn50_gap | 1 | 1 | 1 | 1 |
| AUROC, melanoma, test | cnxt_grid | 0.907 [0.876, 0.933] | 0.872 [0.831, 0.908] | 0.876 [0.839, 0.911] | 0.872 to 0.907 |
| AUROC, melanoma, test | cnxt_gap | 0.864 [0.822, 0.901] | 0.866 [0.830, 0.900] | 0.892 [0.856, 0.923] | 0.864 to 0.892 |
| AUROC, melanoma, test | rn50_grid | 0.843 [0.807, 0.879] | 0.847 [0.808, 0.887] | 0.858 [0.819, 0.893] | 0.843 to 0.858 |
| AUROC, melanoma, test | rn50_gap | 0.867 [0.826, 0.905] | 0.874 [0.838, 0.904] | 0.856 [0.820, 0.890] | 0.856 to 0.874 |
| AUROC, SK, test | cnxt_grid | 0.954 [0.929, 0.974] | 0.951 [0.928, 0.971] | 0.951 [0.928, 0.971] | 0.951 to 0.954 |
| AUROC, SK, test | cnxt_gap | 0.956 [0.927, 0.979] | 0.932 [0.902, 0.956] | 0.942 [0.912, 0.965] | 0.932 to 0.956 |
| AUROC, SK, test | rn50_grid | 0.954 [0.932, 0.974] | 0.935 [0.901, 0.963] | 0.941 [0.913, 0.966] | 0.935 to 0.954 |
| AUROC, SK, test | rn50_gap | 0.942 [0.919, 0.962] | 0.924 [0.890, 0.955] | 0.954 [0.931, 0.974] | 0.924 to 0.954 |
| Brier, melanoma, test | cnxt_grid | 0.096 [0.081, 0.113] | 0.111 [0.094, 0.129] | 0.103 [0.086, 0.121] | 0.096 to 0.111 |
| Brier, melanoma, test | cnxt_gap | 0.104 [0.089, 0.121] | 0.109 [0.093, 0.126] | 0.093 [0.077, 0.110] | 0.093 to 0.109 |
| Brier, melanoma, test | rn50_grid | 0.115 [0.099, 0.131] | 0.125 [0.108, 0.143] | 0.112 [0.096, 0.130] | 0.112 to 0.125 |
| Brier, melanoma, test | rn50_gap | 0.106 [0.090, 0.123] | 0.107 [0.093, 0.123] | 0.122 [0.107, 0.137] | 0.106 to 0.122 |
| ECE, melanoma, test | cnxt_grid | 0.067 [0.052, 0.095] | 0.075 [0.061, 0.105] | 0.049 [0.036, 0.078] | 0.049 to 0.075 |
| ECE, melanoma, test | cnxt_gap | 0.052 [0.037, 0.079] | 0.046 [0.035, 0.077] | 0.028 [0.025, 0.061] | 0.028 to 0.052 |
| ECE, melanoma, test | rn50_grid | 0.052 [0.038, 0.084] | 0.090 [0.074, 0.124] | 0.050 [0.037, 0.083] | 0.050 to 0.090 |
| ECE, melanoma, test | rn50_gap | 0.058 [0.042, 0.087] | 0.045 [0.033, 0.077] | 0.091 [0.070, 0.121] | 0.045 to 0.091 |
| Lesion mass share, Grad-CAM, test | cnxt_grid | 0.132 [0.116, 0.149] | 0.116 [0.100, 0.132] | 0.132 [0.115, 0.150] | 0.116 to 0.132 |
| Lesion mass share, Grad-CAM, test | cnxt_gap | 0.405 [0.380, 0.430] | 0.437 [0.413, 0.461] | 0.398 [0.374, 0.422] | 0.398 to 0.437 |
| Lesion mass share, Grad-CAM, test | rn50_grid | 0.225 [0.201, 0.250] | 0.257 [0.231, 0.284] | 0.251 [0.225, 0.277] | 0.225 to 0.257 |
| Lesion mass share, Grad-CAM, test | rn50_gap | 0.438 [0.405, 0.470] | 0.443 [0.412, 0.475] | 0.493 [0.462, 0.525] | 0.438 to 0.493 |
| Lesion mass share, exact grid, test | cnxt_grid | 0.311 [0.279, 0.342] | 0.197 [0.170, 0.223] | 0.304 [0.273, 0.337] | 0.197 to 0.311 |
| Lesion mass share, exact grid, test | rn50_grid | 0.494 [0.453, 0.533] | 0.259 [0.231, 0.286] | 0.303 [0.273, 0.333] | 0.259 to 0.494 |
| Rule fidelity, full-train rulebook, test | cnxt_grid | 0.822 [0.790, 0.850] | 0.875 [0.848, 0.899] | 0.848 [0.820, 0.877] | 0.822 to 0.875 |
| Rule fidelity, full-train rulebook, test | cnxt_gap | 0.795 [0.762, 0.827] | 0.700 [0.664, 0.738] | 0.767 [0.732, 0.801] | 0.700 to 0.795 |
| Rule fidelity, full-train rulebook, test | rn50_grid | 0.753 [0.719, 0.787] | 0.833 [0.804, 0.862] | 0.870 [0.843, 0.896] | 0.753 to 0.870 |
| Rule fidelity, full-train rulebook, test | rn50_gap | 0.835 [0.805, 0.865] | 0.792 [0.760, 0.824] | 0.777 [0.743, 0.810] | 0.777 to 0.835 |
| Qualified coverage, full-train rulebook, test | cnxt_grid | 0.768 [0.735, 0.802] | 0.783 [0.749, 0.815] | 0.515 [0.475, 0.555] | 0.515 to 0.783 |
| Qualified coverage, full-train rulebook, test | cnxt_gap | 0.833 [0.803, 0.862] | 0.000 [0.000, 0.000] | 0.703 [0.667, 0.741] | 0.000 to 0.833 |
| Qualified coverage, full-train rulebook, test | rn50_grid | 0.683 [0.647, 0.720] | 0.525 [0.487, 0.567] | 0.487 [0.446, 0.526] | 0.487 to 0.683 |
| Qualified coverage, full-train rulebook, test | rn50_gap | 0.477 [0.438, 0.518] | 0.540 [0.503, 0.580] | 0.573 [0.533, 0.612] | 0.477 to 0.573 |
