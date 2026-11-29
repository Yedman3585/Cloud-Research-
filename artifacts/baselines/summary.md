## Variants (one parameter changed from x3)

| Variant | greedy-v2 | value-greedy-alerts | ps-anneal-alerts | ps-anneal-alerts − value-greedy-alerts (paired) |
|---|---|---|---|---|
| base | — | — | — | — |
| load-x2 | — | — | — | — |
| extract-1us | — | — | — | — |
| drift | 0.463 ± 0.019 | 0.398 ± 0.013 | 0.340 ± 0.005 | -0.057 ± 0.015 |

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
