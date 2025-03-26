# Original confusion matrices

Each file is an unchanged PNG from a training cell of the original notebook. Each matrix corresponds to the official test-set predictions at the end of 150 epochs. As test loss was used for model selection, interpret these as descriptive historical results, not unbiased holdout evaluation.

Rows are predicted? **No:** as in the original plotting code, rows are actual class labels and columns are predicted class labels (IDs 0–9).

| File | Source training cell (zero-based) |
|---|---:|
| wide_250.png | 10 |
| wide_400.png | 11 |
| wide_550.png | 12 |
| wide_700.png | 13 |
| deep_350_250_150_70.png | 16 |
| deep_300_300_300_200.png | 17 |
| deep_220_x6.png | 18 |
| deep_270_220_240_190_210_160.png | 19 |
| init_random.png | 25 |
| init_xavier.png | 27 |
| init_he.png | 29 |
| lr_1.png | 34 |
| lr_0p1.png | 36 |
| lr_0p01.png | 38 |
| lr_0p001.png | 40 |
| batch_32.png | 44 |
| batch_64.png | 46 |
| batch_128.png | 48 |
| batch_256.png | 50 |
| optimizer_adam.png | 54 |
| optimizer_sgd.png | 56 |
