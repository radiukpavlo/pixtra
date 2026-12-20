Written 20261213T220418Z from the clock.

# K2 post hoc analysis amendment including E0, before first launch

PI FINAL 2334 f8f7c7a82a5837cb4a442b456328cfb32be647067682192462000aeaa4438369; design PASS b020f55336304f116890536ef2c8c80df2fbe15e5594cf1647a5d17504e6421f; branch PASS 6c6afcb8cc446c99ef3533aa04d83792cdf0b17041f7f5c7e9cb3cf4efd1bf81; branch file 1dc66149020bbede41e9e8616142a12bcad15c33a6e446e8ad3421f64e2b28fc.

E0 first: training metadata, concept annotations and lesion masks only; no image pixels, diagnosis column, checkpoint or logit. PASS per pattern requires at least twenty eligible near-duplicate groups. Any FAIL is STOP to Claude main.

After E0 PASS, the K2 design 28501d8f108f36fd35a0623f838eaafb9780ed630ff8523b70f0ca20a9a3492d controls the image-mask sensitivity endpoint, all fixed cells and patterns, shared lesion-color fill, ten equal-area shape-preserving translations, paired absolute-logit contrast, grouped bootstrap and all outcome branches. Unmasked heldout identities must all pass before any masked outcome, with atol=rtol=5e-5. No diagnosis column, test or validation input, fit, new seed or frozen-result replacement. One bound GPU task, jobs serial; no retry or tolerance change on STOP. No launch is recorded yet. Executable pre-check remains required.
