Table supp_isic_attr_paired. Exploratory, post hoc. Attribution benchmark, paired differences, method minus exact, per cell. ISIC 2017, out of fold on the training split, melanoma head, seed 1: lesion mass share, lesion pointing, and deletion and insertion AUC at 4x4 blocks; means weighting each near-duplicate group equally, with 95% group bootstrap intervals in square brackets. Exact: the exact grid decomposition in the grid cells, exact CAM in the GAP cells. Paired bootstrap intervals; no adjustment for multiple comparisons, and none is claimed.

| Cell | Method minus exact | Mass share | Pointing | Deletion AUC | Insertion AUC |
|---|---|---|---|---|---|
| cnxt_grid | Grad-CAM | -0.088 [-0.096, -0.079] | -0.091 [-0.114, -0.068] | 0.010 [0.003, 0.018] | -0.044 [-0.052, -0.036] |
| cnxt_grid | Grad-CAM++ | -0.095 [-0.105, -0.087] | -0.073 [-0.096, -0.050] | 0.033 [0.026, 0.040] | -0.055 [-0.063, -0.046] |
| cnxt_grid | Integrated gradients | 0.053 [0.042, 0.064] | 0.187 [0.160, 0.215] | 0.280 [0.264, 0.298] | -0.136 [-0.150, -0.122] |
| cnxt_grid | Occlusion | 0.033 [0.024, 0.043] | 0.005 [-0.018, 0.028] | -0.156 [-0.164, -0.148] | 0.082 [0.075, 0.090] |
| cnxt_gap | Grad-CAM | 0.007 [-0.001, 0.014] | 0.133 [0.113, 0.153] | 0.645 [0.614, 0.679] | -0.780 [-0.821, -0.739] |
| cnxt_gap | Grad-CAM++ | 0.009 [0.001, 0.016] | 0.155 [0.133, 0.175] | 0.704 [0.669, 0.739] | -0.831 [-0.872, -0.789] |
| cnxt_gap | Integrated gradients | -0.018 [-0.029, -0.009] | 0.185 [0.159, 0.208] | 0.423 [0.392, 0.456] | -0.568 [-0.606, -0.529] |
| cnxt_gap | Occlusion | -0.018 [-0.027, -0.009] | 0.091 [0.070, 0.112] | -0.008 [-0.030, 0.013] | -0.157 [-0.190, -0.123] |
| rn50_grid | Grad-CAM | -0.076 [-0.085, -0.067] | -0.061 [-0.085, -0.037] | 0.182 [0.172, 0.192] | -0.226 [-0.239, -0.214] |
| rn50_grid | Grad-CAM++ | -0.013 [-0.027, 0.001] | 0.264 [0.237, 0.291] | 0.961 [0.928, 0.994] | -1.018 [-1.053, -0.984] |
| rn50_grid | Integrated gradients | -0.033 [-0.046, -0.021] | 0.101 [0.074, 0.128] | 0.486 [0.466, 0.506] | -0.295 [-0.312, -0.279] |
| rn50_grid | Occlusion | -0.111 [-0.121, -0.102] | -0.203 [-0.228, -0.179] | -0.193 [-0.201, -0.184] | 0.037 [0.029, 0.044] |
| rn50_gap | Grad-CAM | -0.001 [-0.007, 0.005] | 0.079 [0.062, 0.095] | 0.582 [0.552, 0.614] | -0.481 [-0.510, -0.453] |
| rn50_gap | Grad-CAM++ | -0.073 [-0.083, -0.062] | 0.155 [0.132, 0.177] | 1.432 [1.373, 1.494] | -1.365 [-1.427, -1.307] |
| rn50_gap | Integrated gradients | -0.118 [-0.130, -0.106] | 0.056 [0.032, 0.081] | 0.730 [0.695, 0.765] | -0.706 [-0.733, -0.679] |
| rn50_gap | Occlusion | -0.098 [-0.107, -0.088] | 0.018 [0.001, 0.035] | -0.189 [-0.204, -0.175] | 0.007 [-0.006, 0.019] |
