# Full-smokescreen PS estimator fidelity

Predictions are recorded at decision time for the decisions accepted by `ps-anneal-alerts` and compared with `ifogsim.finish`.  Lower MAE and a positive Spearman correlation indicate better latency-estimate fidelity; positive mean error means the estimator was optimistic.

| Config | Seeds | Floor | Paired tasks | Spearman | MAE, ms | Mean error, ms | Deadline agreement | Broken promises |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ids-place-smokescreen-x3 | 2, 3, 4, 5, 6 | 3 | 4600 | 0.637 +/- 0.026 | 131.2 +/- 4.7 | 102.9 +/- 2.6 | 0.932 +/- 0.007 | 0.068 +/- 0.007 |
