## Variants (one parameter changed from x3)

| Variant | greedy-v2 | value-greedy-alerts | ps-anneal-alerts | ps-anneal-alerts − value-greedy-alerts (paired) |
|---|---|---|---|---|
| f1-detectors | 0.399 ± 0.003 | — | 0.349 ± 0.040 | — |
| f2-botnet | 0.442 ± 0.032 | — | 0.356 ± 0.029 | — |
| f3-evasive | 0.465 ± 0.055 | — | 0.318 ± 0.017 | — |
| f4-surges | 0.512 ± 0.021 | — | 0.379 ± 0.018 | — |
| f5-infra | 0.269 ± 0.179 | — | 0.160 ± 0.170 | — |

## Ablations of ps-anneal-alerts (x3)

| Change | Objective | Missed low-rate | Missed flood | Decision, ms |
|---|---|---|---|---|
| none | — | — | — | — |
| ps-anneal (no alerts) | — | — | — | — |
| no pruning | — | — | — | — |
| no repair | — | — | — | — |
| budget 10 ms | — | — | — | — |
| budget 25 ms | — | — | — | — |
| budget 100 ms | — | — | — | — |
| alert window 10 s | — | — | — | — |
| alert window 20 s | — | — | — | — |
| oracle values | — | — | — | — |
