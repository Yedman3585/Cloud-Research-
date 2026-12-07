# Full-smokescreen PS estimator fidelity

Predictions are recorded at decision time for the decisions accepted by `ps-anneal-alerts` and compared with `Engine.finish`.  Lower MAE and a positive Spearman correlation indicate better latency-estimate fidelity; positive mean error means the estimator was optimistic.

| Config | Seeds | Floor | Paired tasks | Spearman | MAE, ms | Mean error, ms | Deadline agreement | Broken promises |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ids-place-smokescreen-x3 | 2, 3, 4, 5, 6 | 3 | 4519 | 0.667 +/- 0.033 | 121.7 +/- 6.7 | 103.2 +/- 5.3 | 0.951 +/- 0.008 | 0.049 +/- 0.008 |
