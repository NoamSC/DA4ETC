## Week-16 viral-spike AUROC / FAR@95 (forward weeks 17-52, 5 seeds [1, 2, 3, 4, 42])

Reference: WEEK-2022-16 (vanilla frozen source). f1_threshold=0.6 -> 9 degraded(+) / 27 healthy(-). 10%-sample protocol.


### CLEAN regime

| Detector | AUROC (mean±std) | FAR@90 (mean±std) | FAR@95 (mean±std) |
|---|---|---|---|
| Uncorrected entropy gap | 0.999 ± 0.000 | 0.000 ± 0.000 | 0.002 ± 0.003 |
| MFWDD-style global drift | 0.913 ± 0.013 | 0.202 ± 0.013 | 0.210 ± 0.007 |
| BBSE-corrected residual | 0.996 ± 0.002 | 0.011 ± 0.009 | 0.027 ± 0.018 |
| BBSE-soft-corrected residual | 0.997 ± 0.001 | 0.006 ± 0.010 | 0.019 ± 0.010 |
| RLLS-corrected residual | 0.998 ± 0.001 | 0.002 ± 0.003 | 0.019 ± 0.025 |
| SLD-EM-corrected residual | 0.251 ± 0.009 | 0.995 ± 0.005 | 0.998 ± 0.005 |
| MLLS+BCTS-corrected residual | 0.783 ± 0.021 | 0.444 ± 0.031 | 0.510 ± 0.030 |

### VIRAL regime

| Detector | AUROC (mean±std) | FAR@90 (mean±std) | FAR@95 (mean±std) |
|---|---|---|---|
| Uncorrected entropy gap | 0.626 ± 0.022 | 0.785 ± 0.038 | 0.867 ± 0.053 |
| MFWDD-style global drift | 0.586 ± 0.016 | 0.775 ± 0.025 | 0.814 ± 0.019 |
| BBSE-corrected residual | 0.695 ± 0.029 | 0.641 ± 0.087 | 0.807 ± 0.108 |
| BBSE-soft-corrected residual | 0.692 ± 0.031 | 0.680 ± 0.096 | 0.841 ± 0.112 |
| RLLS-corrected residual | 0.695 ± 0.028 | 0.673 ± 0.086 | 0.799 ± 0.102 |
| SLD-EM-corrected residual | 0.603 ± 0.039 | 0.880 ± 0.045 | 0.946 ± 0.030 |
| MLLS+BCTS-corrected residual | 0.652 ± 0.033 | 0.798 ± 0.066 | 0.888 ± 0.072 |
