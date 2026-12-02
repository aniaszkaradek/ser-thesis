| Trenowane na | Model | Walidacja F1 | Test RAVDESS F1 [95% CI] | Test CREMA-D F1 [95% CI] | EMO-DB F1 | nEMO F1 |
|---|---|---|---|---|---|---|
| RAVDESS | SVM | 0.472 | 0.560 [0.459; 0.609] | – | 0.359 | 0.118 |
| RAVDESS | Random Forest | 0.466 | 0.512 [0.409; 0.585] | – | 0.384 | 0.149 |
| RAVDESS | CNN bez augmentacji | 0.593 ± 0.003 | 0.607 [0.583; 0.614] | – | 0.363 ± 0.031 | 0.185 ± 0.009 |
| RAVDESS | CNN ze SpecAugment | 0.579 ± 0.046 | 0.625 [0.578; 0.648] | – | 0.388 ± 0.007 | 0.200 ± 0.024 |
| RAVDESS + CREMA-D | SVM | 0.536 | 0.402 [0.326; 0.473] | 0.547 [0.493; 0.595] | 0.321 | 0.282 |
| RAVDESS + CREMA-D | Random Forest | 0.484 | 0.357 [0.284; 0.405] | 0.521 [0.479; 0.562] | 0.225 | 0.186 |
| RAVDESS + CREMA-D | CNN bez augmentacji | 0.576 ± 0.002 | 0.566 [0.507; 0.625] | 0.577 [0.536; 0.615] | 0.359 ± 0.034 | 0.337 ± 0.029 |
| RAVDESS + CREMA-D | CNN ze SpecAugment | 0.595 ± 0.003 | 0.651 [0.593; 0.705] | 0.607 [0.562; 0.646] | 0.421 ± 0.067 | 0.318 ± 0.010 |
