Table supp_cxr_attr_paired. Exploratory, post hoc. Preliminary, single seed, development-stage. Attribution benchmark, paired differences, method minus exact, per cell. Chest radiographs, out of fold on the development set, core head: box mass share, 4x4 cell pointing, and deletion and insertion AUC at 4x4 blocks; patient-weighted means with 95% patient-cluster bootstrap intervals in square brackets. Exact: the exact grid decomposition in the grid cells, exact CAM in the GAP cells. Paired bootstrap intervals; no adjustment for multiple comparisons, and none is claimed.

| Cell | Method minus exact | Mass share | Pointing | Deletion AUC | Insertion AUC |
|---|---|---|---|---|---|
| cnxt_grid | Grad-CAM | -0.053 [-0.075, -0.033] | 0.014 [-0.062, 0.090] | 0.066 [0.010, 0.125] | -0.178 [-0.234, -0.123] |
| cnxt_grid | Grad-CAM++ | -0.066 [-0.086, -0.047] | -0.066 [-0.142, 0.009] | 0.283 [0.216, 0.353] | -0.305 [-0.369, -0.241] |
| cnxt_grid | Integrated gradients | -0.010 [-0.032, 0.012] | 0.045 [-0.038, 0.124] | 0.064 [-0.003, 0.140] | 0.037 [-0.025, 0.102] |
| cnxt_grid | Occlusion | -0.010 [-0.031, 0.010] | 0.032 [-0.037, 0.098] | -0.322 [-0.386, -0.259] | 0.216 [0.159, 0.278] |
| cnxt_gap | Grad-CAM | -0.002 [-0.014, 0.008] | 0.148 [0.102, 0.195] | 0.208 [0.130, 0.285] | -0.294 [-0.384, -0.209] |
| cnxt_gap | Grad-CAM++ | -0.006 [-0.018, 0.005] | 0.150 [0.098, 0.202] | 0.198 [0.122, 0.273] | -0.317 [-0.416, -0.230] |
| cnxt_gap | Integrated gradients | 0.034 [0.014, 0.055] | 0.121 [0.052, 0.190] | 0.412 [0.283, 0.543] | -0.203 [-0.336, -0.078] |
| cnxt_gap | Occlusion | 0.038 [0.018, 0.059] | 0.179 [0.110, 0.245] | -0.292 [-0.367, -0.218] | 0.603 [0.500, 0.711] |
| rn50_grid | Grad-CAM | -0.132 [-0.168, -0.097] | -0.079 [-0.152, -0.007] | 0.108 [0.085, 0.132] | -0.158 [-0.180, -0.137] |
| rn50_grid | Grad-CAM++ | -0.126 [-0.161, -0.091] | -0.057 [-0.133, 0.014] | 0.459 [0.420, 0.496] | -0.487 [-0.528, -0.446] |
| rn50_grid | Integrated gradients | -0.077 [-0.114, -0.039] | 0.074 [0.000, 0.148] | 0.164 [0.139, 0.191] | -0.214 [-0.240, -0.188] |
| rn50_grid | Occlusion | -0.103 [-0.141, -0.065] | -0.012 [-0.081, 0.060] | -0.065 [-0.081, -0.050] | 0.001 [-0.015, 0.017] |
| rn50_gap | Grad-CAM | -0.015 [-0.026, -0.004] | 0.036 [-0.007, 0.079] | 0.301 [0.255, 0.350] | -0.212 [-0.261, -0.164] |
| rn50_gap | Grad-CAM++ | -0.056 [-0.075, -0.036] | 0.042 [-0.019, 0.103] | 0.783 [0.695, 0.867] | -0.819 [-0.900, -0.733] |
| rn50_gap | Integrated gradients | -0.055 [-0.076, -0.034] | 0.026 [-0.048, 0.100] | 0.426 [0.363, 0.492] | -0.482 [-0.560, -0.407] |
| rn50_gap | Occlusion | -0.047 [-0.062, -0.032] | 0.014 [-0.043, 0.071] | -0.137 [-0.177, -0.101] | 0.094 [0.065, 0.125] |
