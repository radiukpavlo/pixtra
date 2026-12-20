Table supp_cxr_chexlocalize. Preliminary, single seed, development-stage. Exploratory, post hoc. CheXlocalize test split, primary cell cnxt_grid, all five attribution methods; the protocol of Saporta et al. Primary: the bootstrap mean IoU of setting A over every image of the view rule all (an IoU that is undefined because the segmentation and the ground truth are both empty is left out of the mean); setting B (secondary: tuned heatmap threshold, images with a ground truth; an IoU is undefined, and left out, when the segmentation or the ground truth is empty) and the frontal-only view are shown beside it and never replace it. Hit rate: the maximum of the map lies in the ground truth (bootstrap mean). Mass share and 4x4 pointing: patient-weighted, with patient-cluster bootstrap intervals, per pathology only (-- in the overall rows). Overall: the producer's mean over the two pathologies. 95% bootstrap intervals in square brackets. The human benchmark is cited, not computed.

| Method | Pathology | mIoU, setting A (primary) | Hit rate | Mass share | Pointing, 4x4 | mIoU, setting B (secondary) | mIoU, setting A, frontal only (sensitivity) |
|---|---|---|---|---|---|---|---|
| Exact grid | Airspace Opacity | 0.056 [0.048, 0.064] | 0.074 [0.047, 0.105] | 0.118 [0.106, 0.131] | 0.520 [0.464, 0.574] | 0.105 [0.096, 0.115] | 0.072 [0.063, 0.081] |
| Exact grid | Consolidation | 0.026 [0.013, 0.039] | 0.086 [0.000, 0.184] | 0.144 [0.115, 0.178] | 0.621 [0.444, 0.796] | 0.132 [0.106, 0.157] | 0.026 [0.012, 0.042] |
| Exact grid | Overall | 0.041 [0.033, 0.049] | 0.080 [0.029, 0.139] | -- | -- | 0.119 [0.104, 0.133] | 0.049 [0.040, 0.058] |
| Grad-CAM | Airspace Opacity | 0.057 [0.050, 0.064] | 0.169 [0.131, 0.211] | 0.100 [0.092, 0.108] | 0.397 [0.340, 0.457] | 0.093 [0.084, 0.103] | 0.072 [0.063, 0.080] |
| Grad-CAM | Consolidation | 0.023 [0.012, 0.035] | 0.342 [0.189, 0.511] | 0.122 [0.097, 0.150] | 0.621 [0.450, 0.788] | 0.124 [0.093, 0.159] | 0.026 [0.013, 0.040] |
| Grad-CAM | Overall | 0.040 [0.033, 0.047] | 0.256 [0.172, 0.345] | -- | -- | 0.109 [0.091, 0.127] | 0.049 [0.040, 0.058] |
| Grad-CAM++ | Airspace Opacity | 0.081 [0.072, 0.090] | 0.353 [0.298, 0.407] | 0.113 [0.104, 0.121] | 0.528 [0.472, 0.585] | 0.139 [0.128, 0.151] | 0.105 [0.094, 0.116] |
| Grad-CAM++ | Consolidation | 0.032 [0.018, 0.047] | 0.457 [0.300, 0.622] | 0.135 [0.112, 0.160] | 0.655 [0.484, 0.800] | 0.185 [0.147, 0.225] | 0.039 [0.021, 0.058] |
| Grad-CAM++ | Overall | 0.056 [0.047, 0.066] | 0.405 [0.314, 0.494] | -- | -- | 0.162 [0.141, 0.185] | 0.072 [0.061, 0.084] |
| Integrated gradients | Airspace Opacity | 0.089 [0.080, 0.098] | 0.393 [0.337, 0.445] | 0.172 [0.159, 0.185] | 0.682 [0.628, 0.737] | 0.135 [0.126, 0.144] | 0.117 [0.106, 0.128] |
| Integrated gradients | Consolidation | 0.034 [0.018, 0.053] | 0.367 [0.205, 0.536] | 0.190 [0.149, 0.235] | 0.707 [0.540, 0.857] | 0.155 [0.132, 0.179] | 0.039 [0.020, 0.061] |
| Integrated gradients | Overall | 0.062 [0.052, 0.071] | 0.380 [0.292, 0.471] | -- | -- | 0.145 [0.132, 0.159] | 0.078 [0.067, 0.091] |
| Occlusion | Airspace Opacity | 0.095 [0.084, 0.106] | 0.282 [0.234, 0.334] | 0.173 [0.158, 0.188] | 0.693 [0.640, 0.744] | 0.160 [0.145, 0.176] | 0.123 [0.110, 0.136] |
| Occlusion | Consolidation | 0.029 [0.016, 0.043] | 0.254 [0.115, 0.410] | 0.186 [0.153, 0.220] | 0.776 [0.625, 0.911] | 0.198 [0.163, 0.236] | 0.031 [0.017, 0.048] |
| Occlusion | Overall | 0.062 [0.053, 0.071] | 0.268 [0.189, 0.357] | -- | -- | 0.179 [0.158, 0.201] | 0.077 [0.067, 0.087] |
