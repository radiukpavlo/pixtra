Table supp_cxr_attr_benchmark. Exploratory, post hoc. Preliminary, single seed, development-stage. Attribution benchmark, per cell and method. Chest radiographs, out of fold on the development set, core head: box mass share, 4x4 cell pointing, and deletion and insertion AUC at 4x4 blocks; patient-weighted means with 95% patient-cluster bootstrap intervals in square brackets. Exact: the exact grid decomposition in the grid cells, exact CAM in the GAP cells. Integrated gradients exceeded the completeness tolerance on: cnxt_grid, 184 of 216; cnxt_gap, 177 of 216; rn50_grid, 80 of 216; rn50_gap, 64 of 216 images.

| Cell | Method | Mass share | Pointing | Deletion AUC | Insertion AUC |
|---|---|---|---|---|---|
| cnxt_grid | Exact grid | 0.166 [0.141, 0.195] | 0.475 [0.410, 0.544] | -1.842 [-1.931, -1.746] | -0.984 [-1.132, -0.826] |
| cnxt_grid | Grad-CAM | 0.104 [0.090, 0.119] | 0.489 [0.419, 0.555] | -1.775 [-1.882, -1.659] | -1.162 [-1.292, -1.022] |
| cnxt_grid | Grad-CAM++ | 0.093 [0.081, 0.107] | 0.409 [0.344, 0.475] | -1.559 [-1.677, -1.441] | -1.289 [-1.418, -1.151] |
| cnxt_grid | Integrated gradients | 0.144 [0.125, 0.165] | 0.520 [0.453, 0.586] | -1.777 [-1.892, -1.654] | -0.947 [-1.078, -0.804] |
| cnxt_grid | Occlusion | 0.148 [0.125, 0.170] | 0.506 [0.438, 0.576] | -2.163 [-2.267, -2.044] | -0.768 [-0.912, -0.616] |
| cnxt_gap | Exact CAM | 0.178 [0.155, 0.202] | 0.520 [0.457, 0.589] | -2.937 [-3.201, -2.679] | -0.619 [-0.915, -0.311] |
| cnxt_gap | Grad-CAM | 0.153 [0.138, 0.170] | 0.667 [0.607, 0.729] | -2.729 [-2.970, -2.489] | -0.912 [-1.225, -0.589] |
| cnxt_gap | Grad-CAM++ | 0.150 [0.135, 0.167] | 0.670 [0.608, 0.733] | -2.739 [-2.980, -2.506] | -0.936 [-1.252, -0.611] |
| cnxt_gap | Integrated gradients | 0.182 [0.160, 0.206] | 0.641 [0.577, 0.702] | -2.525 [-2.776, -2.292] | -0.821 [-1.102, -0.520] |
| cnxt_gap | Occlusion | 0.184 [0.161, 0.208] | 0.698 [0.633, 0.760] | -3.229 [-3.517, -2.948] | -0.015 [-0.320, 0.307] |
| rn50_grid | Exact grid | 0.265 [0.217, 0.315] | 0.353 [0.289, 0.419] | -1.320 [-1.381, -1.256] | -0.686 [-0.736, -0.633] |
| rn50_grid | Grad-CAM | 0.082 [0.067, 0.100] | 0.275 [0.214, 0.333] | -1.211 [-1.276, -1.146] | -0.844 [-0.893, -0.792] |
| rn50_grid | Grad-CAM++ | 0.100 [0.086, 0.114] | 0.296 [0.235, 0.357] | -0.861 [-0.896, -0.825] | -1.173 [-1.251, -1.093] |
| rn50_grid | Integrated gradients | 0.127 [0.107, 0.149] | 0.427 [0.362, 0.495] | -1.155 [-1.212, -1.094] | -0.900 [-0.953, -0.845] |
| rn50_grid | Occlusion | 0.117 [0.093, 0.142] | 0.341 [0.281, 0.408] | -1.384 [-1.452, -1.316] | -0.685 [-0.740, -0.624] |
| rn50_gap | Exact CAM | 0.219 [0.188, 0.250] | 0.491 [0.425, 0.558] | -1.473 [-1.609, -1.326] | 0.286 [0.114, 0.475] |
| rn50_gap | Grad-CAM | 0.170 [0.147, 0.195] | 0.527 [0.461, 0.594] | -1.172 [-1.293, -1.042] | 0.074 [-0.114, 0.281] |
| rn50_gap | Grad-CAM++ | 0.143 [0.124, 0.163] | 0.533 [0.467, 0.602] | -0.690 [-0.758, -0.616] | -0.533 [-0.753, -0.293] |
| rn50_gap | Integrated gradients | 0.142 [0.122, 0.163] | 0.517 [0.451, 0.582] | -1.047 [-1.199, -0.892] | -0.195 [-0.341, -0.032] |
| rn50_gap | Occlusion | 0.147 [0.125, 0.169] | 0.506 [0.439, 0.574] | -1.610 [-1.762, -1.448] | 0.381 [0.202, 0.576] |
