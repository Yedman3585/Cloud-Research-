# IDS-PLACE — paper source of truth

**Status:** 7 December 2026  
**Purpose:** the conservative, centralized hand-off for the article. It contains verified facts, artifact paths, interpretation limits, and exclusions. If documents conflict, use the named raw artifact first, matching code/config second, and this file third.

**Archival requirement:** all new artifacts listed here are currently local. Add the JSONL/JSON, manifests, matching configs, and run scripts to Git before submission.

## 0. Document governance (read first)

This file is the **single source of truth for the article**. Anything that reaches the paper must be here, with its raw artifact path. Other documents in `docs/` are historical working notes unless this file explicitly names them as method background. Their stale numbers (for example fog-qiea 0.440 or “identical to the third decimal” TON results) must not be quoted; the DFL results are now backed by the raw iFogSim artifacts named in section 5.7.

- Sections 1–3 (paper sentence, contributions, research question) and section 7 (claim guardrails) are **locked by the author**. DFL is an approved secondary contribution; specialists, cold-start, mixture-DFL and unsupported family claims are not promoted into the main narrative without the author's explicit approval. Edits to the locked claims must be proposed before they are changed.
- `scripts/make_paper_figures.py` recomputes Figures 2–7 from raw JSONL. The DFL and Appendix-A tables are separately recomputed from their named raw JSONL in the checks listed in section 15. A change in a raw artifact requires refreshing the corresponding result text and figures.
- Last verification: 7 December 2026. The main, drift, alert-ablation, TON, DFL, family and Appendix-A tables were checked against their raw JSONL to printed precision; the configuration SHA-256 is `aded615c…` where applicable.

## 0A. Pending author decisions (proposed, not applied)

Found while reconciling the newly added artifacts (sections 5.9–5.10). Sections 1–3 and 7 are locked, so these are proposals only.

1. **Add to section 7 “Not justified”:** “the online policy is close to or better than SA-TOCA *when decision latency is charged*” (charged results are in 5.10: the online policy trails SA-TOCA by 1.1–4.8 points at x3); “DFL or learned values beat simple tuned controls on unseen families” (5.9: a tuned false-alert weight wins F4, the online false-positive estimator wins F1).
2. **Qualify the C3 sentence** “DFL improves on two-stage learning by 0.2–0.3 points”: give the paired intervals (x3 −0.18 ± 0.10, drift −0.32 ± 0.20 points; the x3 interval barely excludes zero) and the larger, more important comparison against the alert formula (x3 −0.87 ± 0.12, drift −2.85 ± 0.16 points, 20/20 seeds). Say that the formula and DFL arms of one table come from the same batch; the formula arm differs from the main table by about 0.1 point because annealing is wall-clock limited.
3. **Decide how the online false-positive estimator (`ps-anneal-adaptive`) is treated.** It is the best feasible policy on F1 and beats the formula on F4 but loses 9.3 points on F3 (5.9). It is currently in no contribution. Either state it as a documented extension with these mixed results, or leave it out and say so.
4. **Decide whether to run SA-TOCA in the families and under charged time.** Neither exists, so family results cannot be compared with the static baseline and the charged-time comparison uses SA-TOCA's uncharged figure (its decision time is about 0.1 ms).

## 1. Paper in one sentence

IDS-PLACE is an online edge–fog–cloud scheduler for sampled IDS inference: it uses recent gateway-level alert evidence to value residual traffic and a processor-sharing (PS)-aware simulated annealer to place work, without runtime ground-truth labels or per-condition offline tuning.

The paper is **not** about quantum advantage or global optimality. Its solver is classical, Numba-accelerated simulated annealing over a QUBO-like epoch objective. DFL is a valid secondary methodological contribution, but must be framed with its measured transfer limits rather than as a universally superior learner.

## 2. Locked contribution narrative

### C1 — main contribution: online alert-evidence values

Each gateway maintains a 40-second window of observed IDS alerts. For residual traffic, it estimates valuable attack flows as:

a_hat(t) = max(floor, alert_share(gateway, 40 s) × n_flows(t)).

The estimate values candidate inference tasks at decision time. It needs no runtime attack labels; calibration does use labels and must never be described simply as label-free. In primary iFogSim smokescreen experiments, removing alert evidence from the otherwise comparable PS annealer worsens the objective by **8.95 +/- 0.28 percentage points** at base and **8.44 +/- 0.26 points** under drift (20 paired seeds in each condition; lower is better). This is the central causal evidence.

### C2 — enabling systems contribution: PS-aware epoch scheduling

Every 100 ms the scheduler chooses either drop or a destination/model/sampling/feature-extraction option for each task. Its energy contains the within-epoch sum-of-completion-times form for a processor-sharing CPU,

sum_i a_i y_i + 2 sum_(i<j) min(a_i, a_j) y_i y_j,

along with FIFO-link and soft-deadline terms. Dominance pruning, repair, and Numba simulated annealing make the heuristic usable. This is enabling systems work, not a new queueing theorem and not a proof of deadline-exact scheduling across a complete simulation.

### C3 — secondary contribution: decision-focused QUBO coefficients

The learned estimator uses scheduler-visible features. DFL then learns task-dependent value and false-alert weights for the QUBO from decision regret rather than optimising prediction accuracy alone. Its implementation uses standardised task features, zeroth-order antithetic optimisation of annealer regret, cross-fitted attack-flow estimates, and held-out validation epochs; see `src/fogids/dfl.py`, `scripts/train_dfl.py`, and `docs/learned-values.md`.

On the 20-seed iFogSim x3/drift study, DFL improves on two-stage learning by 0.2–0.3 points: x3 **0.245 +/- 0.002** versus **0.247 +/- 0.002**, and drift **0.312 +/- 0.002** versus **0.315 +/- 0.002**. Its contribution is not “DFL wins everywhere”: on the unseen detector-shift family F1 it transfers worse than two-stage learning (0.345 versus 0.287). This is a meaningful decision-quality contribution and boundary result. The evaluation JSONL, weights, GBM models, training reports and logs are tracked; the large regenerable epoch/value cache is described in section 16.

## 3. Research question and supported answer

**Question.** Can alert-derived online values improve an otherwise identical PS-aware scheduler, remain close to a static schedule tuned offline with labels at its tuning condition, and transfer better when that static schedule is exposed to drift?

**Supported answer.** Under stated simulation/calibration assumptions, yes: alerts improve PS scheduling strongly; at base the online policy is close to SA-TOCA, which was label-tuned on base; during drift it improves on the *base-tuned* SA-TOCA but trails a static schedule retuned with drift labels. Do not call this formal equivalence, universal superiority, or optimal adaptation.

## 4. System and experimental protocol

### 4.1 Decision setting

- Topology: 32 edge gateways, 4 fog nodes, 1 cloud node.
- Scheduling epoch: 100 ms.
- Task option: DROP, or destination + light/full detector + sampling fraction + feature-extraction location. Fractions are {1, .5, .2, .05, .01}.
- Objective (lower is better): macro-averaged missed detection across attack classes + 0.05 × benign false-alert rate.
- Primary workload: **smokescreen**—DDoS/DoS flood traffic masks low-rate recon, web, and bruteforce attacks.
- iFogSim2 is the paper simulator. The Python Engine is diagnostics/appendix material only unless explicitly labelled.

The principal x3 config is `configs/ids-place-smokescreen-x3.json`, SHA-256 `aded615c0e7bc9dd30d8aad0b5267627962576f343ffe9aba986012d3e89af83` for the main 20-seed run. Its manifest reports Git revision `6edb9d37…`; archive the full manifest in the release.

### 4.2 Construction details that captions must carry

Paper iFogSim `ps-anneal-alerts` is built with `floor=3`, a 40-s alert horizon, and normally a 50-ms annealing budget. `ps-anneal` is the matched no-alert control. Every final caption needs policy constructor, floor, false-alert weight, alert horizon, annealing budget, seeds, simulator, and whether decision time is charged.

`AlertPSAnneal` itself defaults to `floor=1`; some old screening/hand-tuning work may use it. Never mix that work with paper tables.

The paper runs use `decision_time=none`: measured decision wall time is a computational diagnostic, **not charged into simulation time**. It is not a deployed real-time latency claim.

### 4.3 Datasets and calibration scope

**CICIoT2023 is the primary calibration.** The calibration uses 559,800 rows from 309 CSV files, maps 34 labels to seven attack classes plus benign, and derives a light MLP and full GRU detector profile. The x3 values are 2,566 MIPS at gateway, 37,793 MIPS at fog, and 64,000 MIPS in cloud. These are calibrated simulation values, not a physical deployment benchmark.

**TON-IoT is alternative-calibration sensitivity evidence.** It uses the authors’ preprocessed `Train_Test_Network.csv` Zeek-flow file (211,043 rows in the project copy), project-specific class mapping/detectors, and packet-level DDoS/DoS statistics. The full detector is an MLP rather than CICIoT's GRU. TON therefore changes more than dataset identity or detector quality; it is not clean cross-dataset generalisation evidence. Cite it as alternative detector-and-traffic calibration.

Current TON iFogSim results use the current config/manifest. Old TON Python tables were created before config commit `3a125f9`, and must not be merged into current iFogSim tables.

### 4.4 Baselines

| Policy | Correct role |
|---|---|
| `greedy-v2` | rule-based scheduler, no epoch-wide optimisation |
| `value-greedy-alerts` | greedy control using alert values |
| `ps-anneal` | primary no-alert ablation |
| `ps-anneal-alerts` | proposed online policy |
| SA-TOCA | static split tuned offline with labels; favoured at its tuning point |
| `fog-qiea`, `qiea-ps` | project quantum-inspired/evolutionary comparators; no quantum-advantage claim |
| `ps-anneal-oracle-value` | same annealer with exact task values; diagnostic, not global optimum |


## 4A. Problem and method details (for the Method section)

### 4A.1 Scenario and task model (`src/fogids/smokescreen.py`)

- Horizon 60 s; every gateway window (1 s) is split by a cheap header pass into a **flood stream** (heavy-hitter flows) and a **residual stream**. The split is imperfect (`separation_error` 0.02). Each stream is cut into tasks of at most 1,000 flows. The scheduler sees a pre-filter score (noise 0.15) per task, never attack labels.
- Deadlines: 0.3 s for high-risk tasks (pre-filter score ≥ 0.5), 2.0 s otherwise. 25 % of gateways are critical (weight 3.0).
- A decision is `DROP` or `(node, model ∈ {light, full}, sampling fraction f ∈ {1, .5, .2, .05, .01}, extraction site ∈ {gateway, node})`. At the gateway, features are extracted and shipped; at the node, sampled raw packets are shipped and the node extracts. Feature extraction costs 7.5 µs/packet (header hash 0.05 µs/packet) at a reference 8,000 MIPS, measured with dpkt on an M2 (`docs/calibration.md`).
- Detection of attack class c in a task analysed at fraction f by a model with per-flow recall r_c over a_c flows of c: probability `1 − (1 − f·r_c)^{a_c}`, and zero if the task misses its deadline. Analysed benign flows raise false alerts at the model's FPR. Per-flow quality does not depend on f (measured, `scripts/sampling_eval.py`).
- **Objective** (lower is better): macro-average over attack classes of the missed-detection fraction, plus **0.05 × false alerts per benign flow**. The 0.05 is the *objective* weight. It is different from the scheduler's internal option-value weight `fa_weight = 1e-4` (section 4A.3); captions must not confuse the two.
- Missed low-rate (`missed_quiet`) = macro miss over the non-flood classes present in the scenario (recon, web, bruteforce); missed flood (`missed_flood`) = macro miss over DDoS and DoS. Both are stored beside the objective in each JSONL row.

Attack schedule of the x3 CICIoT scenario (`configs/ids-place-smokescreen-x3.json`):

| Class | Start–duration (s) | Gateways | Flows/s |
|---|---|---|---:|
| DDoS | 15, 25 | 12 (0–7, 16–19) | 14,254.5 |
| DoS | 42, 12 | 8 (8–15) | 11,055.6 |
| recon | 10, 46 | 6 | 40 |
| web | 10, 46 | 6 | 15 |
| bruteforce | 10, 46 | 6 | 15 |

Topology: 4 fog nodes × 8 gateways + 1 cloud. Gateway 2,566 MIPS, 1 GB, uplink 1.25 MB/s, 5 ms; fog 37,793 MIPS, 8 GB, uplink 12.5 MB/s, 30 ms; cloud 64,000 MIPS. The light model is resident on gateways; fog and cloud host both. The x3 label is the load multiplier of the flood traffic; the load curve in Appendix A uses x1…x5.

### 4A.2 Detector profiles (calibration inputs)

| Profile | Light FPR | Full FPR | Low-rate recall (recon/web/brute), light | same, full | Packets/flow DDoS/DoS |
|---|---:|---:|---|---|---|
| CICIoT2023 (primary) | 0.2559 | 0.1268 | 0.855 / 0.871 / 0.857 | 0.844 / 0.917 / 0.909 | 100 / 100 |
| TON-IoT (current config) | 0.2848 | 0.1296 | 0.995 / 0.998 / 0.999 | 0.999 / 0.998 / 0.999 | 3 / 2 |

Inference cost per flow also differs (light 0.001194 vs 0.000283 MI; full 0.09873 vs 0.002323 MI). TON-IoT therefore gives near-perfect detectors, very light flood packets and cheap inference, so the scenario is *much easier* (objective about 0.01 instead of 0.25). That is the reason for the different scale in section 5.4, not a replication failure. Calibration uses labels offline; nothing in the table is available at runtime beyond the detectors' outputs.

### 4A.3 Scheduler (`ps-anneal-alerts`; `src/fogids/smokescreen_qubo.py`, `fast_anneal.py`)

1. **Per-epoch candidate set.** For every released task, enumerate options (node, model, f, site). Each option induces a load `a_{o,r}` (seconds of exclusive use) on every resource r it uses: gateway CPU, uplinks, fog/cloud CPU.
2. **Processor-sharing contention term.** For jobs starting together on one CPU, the sum of PS finish times is `Σ_i a_i + 2 Σ_{i<j} min(a_i, a_j)`, an exact quadratic (QUBO) term in binary placement variables (`docs/ps-model.md`). The model of one job's latency is `F_o = Σ_{stages} Σ_p min(a_{o,r}, a_{p,r})` over all jobs on r. Uplinks use the same form as an approximate shortest-first FIFO queue plus transfer and propagation time plus the link's current backlog. Work already committed (running or in-flight jobs with deadlines still ahead) enters as fixed jobs.
3. **Energy** (`EpochPS`): `E = − Σ_o V_o · 1[F_o ≤ B_o] + κ Σ_o max(0, F_o − B_o)/D_o`, with budget `B_o = release + 0.9·deadline − now − decision delay` (slack 0.1), horizon `D_o` the task deadline, κ = 2. This is deadline-exact **within the epoch** (jobs of the current epoch plus committed work); future epochs are unknown, so it is not an exactness claim for the full simulation. Section 5.5 quantifies the estimator's fidelity.
4. **Dominance pruning** removes options that are dominated in (value, loads) per task. **Simulated annealing** (Numba kernel with incremental energy updates, about 120k moves in 50 ms on the development machine) starts from the most valuable option that fits each task alone, with geometric temperature `T0 = 0.5 → T1 = 0.005` over a move count calibrated to the 50-ms wall budget. **Repair**: after annealing, each task's annealed option is re-checked against the estimator with the slack; failing that, the remaining options in decreasing value; failing all, the task is dropped.
5. **Option value (the alert-evidence part, contribution C1).** For option o of task t: `V = share · criticality · p − fa_weight · fa`, with `p = 1 − (1 − f·r_model)^{a}` and `fa = f · n_flows · (1 − prefilter_score) · FPR_model`; `share = 1/chunks` for flood tasks cut into several chunks. The attack-flow estimate `a` is:
   - residual task: `a = max(floor, share_g · n_flows)` where, over the gateway's residual-stream alerts of the last 40 s, `A` = low-rate alerts, `E` = analysed flows × FPR (alerts expected from benign flows alone), `N` = analysed flows × mean recall, and `share_g = max(0, A − E)/N`;
   - flood task: `a = max(5, n_flows · prefilter_score)` (pre-filter estimate; alerts are not used).
   Paper constants: floor 3, horizon 40 s, `fa_weight = 1e-4`, `min_attack` 5, κ 2, slack 0.1, budget 50 ms. `ps-anneal` (no alerts) uses the same machinery with a fixed prior in place of `share_g`.
6. **Labels.** The scheduler never reads ground-truth labels during a run. Detector calibration and SA-TOCA tuning use labels offline. The alert window is a *delayed, noisy observation* (alerts include false positives, which `E` subtracts on average).

### 4A.4 Comparators (as implemented)

- `greedy-v2`: rule-based, no epoch-wide optimisation.
- `value-greedy-alerts`: one task at a time with the same alert values (isolates the value of epoch-wide optimisation).
- `ps-anneal`: same annealer, no alert evidence (isolates C1).
- `sa-toca` (Sudyana et al., IEEE TSC 2025, adapted): a static policy. For each of four traffic classes (flood/residual × high/low deadline) it fixes, offline, route shares over local, fog, fog-raw (sampled raw packets to fog), cloud and drop, plus one model and one sampling fraction; tasks are routed by deterministic weighted round robin with no feedback from system state. Parameters are annealed on training seeds with **our objective** and ground-truth labels at x3, which favours the baseline (the original optimises a cost model). `sa-toca-own` (drift): retuned with drift-condition labels.
- `fog-qiea` / `qiea-ps`: quantum-inspired evolutionary search (population 12, rotation rate 0.2) over the *same* alert-based option values, deadline rule and repair; `fog-qiea` scores candidates with an additive contention model, `qiea-ps` with the PS energy (optimizer-only swap). **Both run in pure Python with full re-evaluation of every candidate inside the same 50-ms budget, whereas the annealer uses a compiled incremental kernel.** The 0.45 vs 0.255 gap therefore mixes the search algorithm and evaluation throughput; it must be described as “under an equal wall-time budget”, not as an algorithmic-quality proof. A QIEA run with a much larger budget (decision time not charged) would separate the two (section 13, open item 1). All paper iFogSim runs use floor 3 for both QIEA and `ps-anneal-alerts`; the class default `floor=1` of `AlertPSAnneal` is not used in paper runs.
- `ps-anneal-oracle-value`: same annealer with task values computed from ground truth. Diagnostic only.

### 4A.5 iFogSim closed loop (`scripts/smokescreen_ifogsim.py`, `src/fogids/smokescreen_ifogsim.py`, `java/org/fogids/IdsStaged.java`)

The simulator is iFogSim2 (CloudSim CPUs with processor sharing, FIFO uplinks). The Python scheduler runs as a controller in a lock-step loop: iFogSim sends, every 100 ms, the tasks released and the completions so far (JSON lines over a pipe); Python decides, computes the work of each stage in MI, and replies with assignments `[task, gateway_mi, node, bytes, node_mi]` (node `null` = drop). iFogSim executes the stages and finally returns every task's actual finish time. Metrics use iFogSim's finish times; alerts fed back to the scheduler come from tasks iFogSim actually completed on time. A Python “shadow” model of the same decisions is also recorded (`shadow_objective`) to measure the scheduler's own prediction error. Work is executed at 1,000× resolution because tuple lengths are integers (times unchanged). The paper runs charge no decision time (`decision_time = none`).

## 5. Verified paper evidence

All reported intervals are 95% Student-t half-widths unless called paired. Lower objective is better. Twenty seeds means `2–6, 27–41`, not 20 consecutive seeds and not five seeds.

### 5.1 Primary causal test: alert-evidence ablation in iFogSim

Raw artifacts:

- `artifacts/ifogsim-alert-ablation-20/base/runs.jsonl`
- `artifacts/ifogsim-alert-ablation-20/drift/runs.jsonl`

| Condition | PS anneal, no alerts | PS anneal, alerts | Paired alert improvement |
|---|---:|---:|---:|
| x3/base | 0.3442 | 0.2547 | **0.0895 +/- 0.0028**; 20/20 seeds |
| drift | 0.4239 | 0.3396 | **0.0844 +/- 0.0026**; 20/20 seeds |

This is the first main result. Plot paired seed-level slopes or paired differences, not only bars.

### 5.2 Main iFogSim comparison: CICIoT-calibrated smokescreen x3

Raw artifact: `artifacts/ifogsim-main-20/runs.jsonl` (140 valid rows: 7 policies × 20 seeds). Manifest: `artifacts/ifogsim-main-20/manifest.txt`.

| Policy | Objective | Missed low-rate | Missed flood | Mean decision time |
|---|---:|---:|---:|---:|
| oracle task values | **0.2287 +/- 0.0026** | 0.020 | 0.537 | 108.6 ms |
| SA-TOCA | **0.2508 +/- 0.0024** | 0.026 | 0.580 | 0.1 ms |
| ps-anneal-alerts | 0.2547 +/- 0.0023 | **0.018** | 0.595 | 76.6 ms |
| value-greedy-alerts | 0.3237 +/- 0.0059 | 0.137 | 0.591 | 103.6 ms |
| greedy-v2 | 0.3877 +/- 0.0051 | 0.160 | 0.716 | 61.5 ms |
| fog-qiea | 0.4498 +/- 0.0048 | 0.315 | 0.640 | 68.1 ms |
| qiea-ps | 0.4511 +/- 0.0067 | 0.293 | 0.676 | 72.2 ms |

Paired `ps-anneal-alerts − SA-TOCA` is **+0.0040 +/- 0.0021**; online is better on 3/20 seeds. Write “close to the offline label-tuned schedule at its tuning condition,” not superiority or formal equivalence. Oracle measures value-information headroom; it is not an optimum.

Reading the columns: `ps-anneal-alerts` has the lowest low-rate miss of every feasible policy (0.018, below SA-TOCA's 0.026) and a slightly higher flood miss (0.595 vs 0.580). Most of the gap to value-greedy (0.137 low-rate miss) comes from epoch-wide optimisation, most of the gap to greedy-v2 from both factors, and the no-alert ablation (5.1) isolates the contribution of alert evidence. Mean decision times (61–109 ms) include model construction and are **not charged** to simulated time; the oracle's mean (108.6 ms) exceeds the 100-ms epoch, so none of these timings may be presented as deployable latency (section 7).

### 5.3 Drift: the valid adaptation comparison

Raw artifact: `artifacts/ifogsim-drift-20/runs.jsonl` (120 valid rows: 6 policies × 20 seeds).

| Drift policy | Objective | Missed low-rate | Missed flood | Mean decision time |
|---|---:|---:|---:|---:|
| oracle task values | **0.2912 +/- 0.0024** | 0.053 | 0.645 | 71.8 ms |
| SA-TOCA retuned with drift labels | **0.3290 +/- 0.0016** | 0.054 | 0.734 | — |
| ps-anneal-alerts | 0.3396 +/- 0.0025 | 0.063 | 0.741 | 79.2 ms |
| SA-TOCA fixed from x3 | 0.3527 +/- 0.0041 | 0.062 | 0.782 | — |
| value-greedy-alerts | 0.4092 +/- 0.0057 | — | — | — |
| greedy-v2 | 0.4607 +/- 0.0054 | — | — | — |

`ps-anneal-alerts − fixed SA-TOCA = −0.0132 +/- 0.0029`: online alerts improve transferred static SA-TOCA by 1.32 points. They remain about 1.06 points behind SA-TOCA retuned using labels from the drift condition. The retuned row is the required honesty control.

### 5.4 TON-IoT alternative calibration: current 20-seed iFogSim

Raw artifact: `artifacts/tonot-ifogsim-current-20/runs.jsonl` (140 valid rows: 7 policies × 20 seeds; include matching current config and manifest in the caption).

| Policy | Objective |
|---|---:|
| oracle task values | **0.0032 +/- 0.0003** |
| ps-anneal-alerts | **0.0105 +/- 0.0005** |
| value-greedy-alerts | 0.0337 +/- 0.0008 |
| qiea-ps | 0.1385 +/- 0.0042 |
| fog-qiea | 0.1577 +/- 0.0051 |
| SA-TOCA | 0.2253 +/- 0.0005 |
| greedy-v2 | 0.3286 +/- 0.0054 |

The scale is radically different from CICIoT. This is sensitivity under a different combined detector/traffic calibration—not an “identical to third decimal” result or clean dataset-only replication.

### 5.5 PS estimator fidelity against iFogSim

Raw artifacts: `artifacts/ps-fidelity-ifogsim/runs.jsonl` and summary. For x3, five seeds (`2–6`), `floor=3`, and `ps-anneal-alerts`:

| Measure | Value |
|---|---:|
| Spearman rank correlation | 0.637 +/- 0.026 |
| MAE | 131.2 +/- 4.7 ms |
| mean signed error | +102.9 +/- 2.6 ms |
| deadline agreement | 0.932 +/- 0.007 |
| broken-promise rate | 0.068 +/- 0.007 |

Positive signed error is optimistic prediction in the artifact convention. This is **moderate rank fidelity with high deadline agreement**, not high-fidelity simulator equivalence. It supports a PS heuristic with a clear limitation.

**Addendum: Python Engine (“shadow”) vs iFogSim objective**, recomputed from `ifogsim-main-20/runs.jsonl` (`objective − shadow_objective`, mean over 20 seeds): `ps-anneal-alerts` −0.0002, oracle −0.0001, SA-TOCA +0.0003, greedy-v2 +0.0053, qiea-ps +0.0046, fog-qiea +0.0054, value-greedy-alerts +0.0099 (maximum single-run gap 0.018). The Engine therefore reproduces iFogSim's objective for the proposed policy to within about 0.0004, and underestimates it by up to one point for myopic or throughput-limited policies. This supports using the Engine for diagnostics; it does not replace iFogSim for any reported table. Per-seed accepted predictions are about 4,600–4,700 (seed 2: 4,700); the summary table reports the pooled count.

### 5.6 Bound diagnostics

Raw artifact: `artifacts/bounds-smokescreen/ids-place-smokescreen-x3-seed-2.json`.

- **Gateway-scope fluid LP lower bound:** 0.04683046; 227,731 options, 247,531 constraints, 3,645.2 s.
- **PS-window lower bound:** 0.007659952; 1,888 windows, 1,814 solved optimal and 74 stopped at the 10-s limit using valid dual bounds; 3,550.2 s.
- Exact fog-scope fluid LP failed with `MemoryError: std::bad_alloc`; this is not a numerical result.

These are optimistic relaxations with different scopes and omitted interactions. The smaller PS-window value is not necessarily tighter. Neither proves closeness to a global optimum or represents a feasible policy.

### 5.7 DFL: decision quality and transfer boundary

The DFL protocol is in `docs/learned-values.md`; executable code is `src/fogids/dfl.py` and `scripts/train_dfl.py`. The primary 20-seed result artifact is `artifacts/learning-ifogsim/runs.jsonl` (230 rows): x3 and drift, formula, learned-LOO, DFL-LOO, oracle, false-alert-weight controls and 10-ms controls. The family transfer artifact is `artifacts/families-ifogsim/runs.jsonl` (360 rows): F1/F3/F4, formula, adaptive, learned2-LOO, DFL2-LOO and oracle, each with 20 seeds. The trained DFL/DFL2 weights and GBM models are in `artifacts/models/`; their training logs are `artifacts/train-dfl*.log` and `artifacts/learned-eval.log`.

The 500-MB epoch/task cache at `artifacts/value-data/` is deliberately not committed. It is deterministically regenerated from the public source datasets by `scripts/collect_values.py`, then consumed by `scripts/train_values.py` and `scripts/train_dfl.py`; see the data-availability statement in section 16. This is a storage/data-licensing limitation, not an absence of the fitted model or evaluation evidence.

| Policy / condition | x3 iFogSim | drift iFogSim | F1 unseen family | F4 unseen family | F3 unseen family |
|---|---:|---:|---:|---:|---:|
| alert formula | 0.254 +/- 0.002 | 0.341 +/- 0.003 | 0.356 +/- 0.017 | 0.386 +/- 0.012 | **0.316 +/- 0.004** |
| two-stage learned | 0.247 +/- 0.002 | 0.315 +/- 0.002 | **0.287 +/- 0.005** | **0.386 +/- 0.013** | 0.334 +/- 0.006 |
| DFL | **0.245 +/- 0.002** | **0.312 +/- 0.002** | 0.345 +/- 0.019 | 0.388 +/- 0.012 | 0.335 +/- 0.007 |

DFL yields a small but consistent 0.2–0.3-point improvement on primary x3/drift cases versus two-stage learning. The unseen-family panel is equally important: it shows DFL is not uniformly transferable, especially under the F1 detector-profile shift. Present both parts together; the contribution is decision-focused coefficient learning and its measured boundary, not a leaderboard sweep.


### 5.8 Python Engine robustness (appendix only; 5 seeds `2–6`, not iFogSim)

Source: `artifacts/robustness/runs.jsonl`; `ps-anneal-alerts` built with floor 3. Mean ± 95 % t half-width, lower is better. Oracle is shown where recorded. The Python Engine tracks iFogSim closely for the proposed policy (section 5.5 addendum) but not exactly for the others, so use this table for trends, not for headline numbers. **Do not mix with the 20-seed iFogSim tables.**

| Condition | greedy-v2 | value-greedy-alerts | ps-anneal-alerts | oracle values |
|---|---:|---:|---:|---:|
| load x1 | 0.167 ± 0.012 | 0.200 ± 0.019 | **0.087 ± 0.008** | 0.106 ± 0.005 |
| load x1.5 | 0.245 ± 0.015 | 0.231 ± 0.015 | **0.094 ± 0.008** | — |
| load x2 | 0.309 ± 0.013 | 0.252 ± 0.007 | **0.149 ± 0.010** | 0.144 ± 0.010 |
| load x2.5 | 0.349 ± 0.018 | 0.275 ± 0.008 | **0.199 ± 0.010** | — |
| load x4 | 0.424 ± 0.016 | 0.368 ± 0.015 | **0.340 ± 0.007** | — |
| load x5 | 0.456 ± 0.015 | 0.412 ± 0.010 | **0.379 ± 0.008** | 0.327 ± 0.006 |
| extraction 1 µs/packet | 0.408 ± 0.016 | 0.323 ± 0.019 | **0.088 ± 0.010** | 0.077 ± 0.007 |
| extraction 3 µs/packet | 0.411 ± 0.013 | 0.347 ± 0.010 | **0.154 ± 0.009** | — |
| separation error 0 | 0.353 ± 0.005 | 0.285 ± 0.014 | **0.251 ± 0.008** | — |
| separation error 5 % | 0.497 ± 0.015 | 0.421 ± 0.016 | **0.350 ± 0.010** | 0.306 ± 0.009 |
| large (8 × 16 gateways) | 0.378 ± 0.006 | 0.316 ± 0.005 | **0.260 ± 0.003** | 0.237 ± 0.003 |

Notes: at x1 the “oracle” (0.106) is *worse* than alerts (0.087), confirming the oracle is a value-information reference scaled for the heavy regime, not an optimum. SA-TOCA rows for load x2 (0.226 tuned at x3, 0.159 retuned) and extraction 1 µs (0.243, 0.140) now have raw rows in `artifacts/baselines/runs.jsonl` (Python Engine, seeds 2–6); the head-to-head with paired differences is in `docs/literature.md` section 8.1. They have no iFogSim confirmation yet.

### 5.9 Controls omitted from 5.7, and DFL against static schedules

All rows below are iFogSim, decision time not charged, 20 seeds (`2–6, 27–41`), recomputed from `artifacts/learning-ifogsim/runs.jsonl` and `artifacts/families-ifogsim/runs.jsonl`. Learned/DFL arms are leave-one-out: trained without the evaluated condition or family. Conditions use feature set v1 (21 features, `dfl-without-*.json`, GBM `value-gbm-without-*.pkl`); families use v2 (30 features, `dfl2-without-*.json`). `ps-anneal-alerts@fa_weight=0.01` is the formula with the option-value false-alert weight raised from 1e-4 to 1e-2; `adaptive` is the formula with online false-positive estimation and change detection (`src/fogids/adaptive.py`).

Paired differences against the plain formula (negative is better):

| Arm | x3 | drift | F1 | F3 | F4 |
|---|---:|---:|---:|---:|---:|
| formula (objective, for scale) | 0.2539 | 0.3406 | 0.3556 | 0.3162 | 0.3862 |
| oracle values | −0.0260 ± 0.0011 | −0.0502 ± 0.0014 | −0.1195 ± 0.0161 | −0.0564 ± 0.0024 | −0.0457 ± 0.0062 |
| DFL (LOO) | −0.0087 ± 0.0012 | −0.0285 ± 0.0016 | −0.0101 ± 0.0103 | +0.0184 ± 0.0056 | +0.0021 ± 0.0066 |
| two-stage learned (LOO) | −0.0069 ± 0.0011 | −0.0253 ± 0.0016 | −0.0685 ± 0.0130 | +0.0176 ± 0.0044 | +0.0002 ± 0.0071 |
| formula, false-alert weight 0.01 | +0.0004 ± 0.0018 | −0.0156 ± 0.0020 | +0.0481 ± 0.0047 | +0.2146 ± 0.0044 | −0.0571 ± 0.0083 |
| adaptive (online FPR) | — | — | −0.0761 ± 0.0125 | +0.0926 ± 0.0073 | −0.0256 ± 0.0046 |

Reading: on x3 and drift DFL and learned values beat the formula on 20/20 seeds, and DFL beats two-stage learning by 0.18 ± 0.10 (x3) and 0.32 ± 0.20 (drift) points. On unseen families no learned arm is uniformly good: DFL is close to the formula on F1 and F4 and worse on F3; the simple controls win where the learned arms do not (adaptive on F1, the larger false-alert weight on F4, the plain formula on F3). Section 5.7's family table omits `adaptive` and the false-alert-weight control; any family table in the paper must include them, because they beat DFL on F1 (0.280 vs 0.346) and F4 (0.329 vs 0.388) and are within the raw JSONL a reviewer can open.

Against the static baseline (SA-TOCA runs from `ifogsim-main-20` and `ifogsim-drift-20`, same seeds, different batch):

| Comparison | Paired difference (objective points; negative favours DFL) |
|---|---:|
| DFL − SA-TOCA tuned at x3, base x3 | −0.55 ± 0.22 |
| DFL − SA-TOCA tuned at x3, drift | −4.07 ± 0.30 |
| DFL − SA-TOCA retuned with drift labels, drift | −1.70 ± 0.21 |

These are uncharged-time numbers. DFL's offline training uses ground-truth-labelled simulation epochs from other conditions of the same generator (the leave-one-out models for x3 are trained on load-x1, load-x5, separation-5 and drift; for drift on base and the load/separation variants), so “unseen condition” here means a neighbouring variant, not a new scenario type. Training uses the first six seeds of each condition; the value cache is not tracked (section 16).

### 5.10 Decision time charged to the simulated clock

Raw: `artifacts/decision-time/runs.jsonl` (65 rows, x3, five seeds `2–6`, `ps-anneal-alerts` family) and the measured-time rows of `artifacts/learning-ifogsim/runs.jsonl` (ten seeds `2–6, 27–31`, 10-ms annealing budget). “measured” charges each epoch's wall-clock decision time to the iFogSim clock; 0.016 and 0.05 charge a fixed 16 ms or 50 ms. No manifest records the hardware.

| Policy (x3, seeds 2–6) | uncharged | charged: measured | 16 ms | 50 ms |
|---|---:|---:|---:|---:|
| `ps-anneal-alerts` (50-ms budget, mean decision 58 ms) | 0.2564 | 0.3002 ± 0.0059 | 0.2671 ± 0.0078 | 0.2916 ± 0.0080 |
| `ps-anneal-alerts` with 10-ms budget (16 ms) | — | 0.2696 ± 0.0074 | — | — |
| `ps-anneal` (no alerts) | — | 0.3926 ± 0.0111 | 0.3525 ± 0.0105 | 0.3749 ± 0.0094 |
| `value-greedy-alerts` | 0.3301 | 0.4109 ± 0.0121 | 0.3359 ± 0.0042 | 0.3580 ± 0.0175 |
| `greedy-v2` | 0.3926 | 0.4131 ± 0.0069 | 0.3832 ± 0.0104 | 0.3911 ± 0.0097 |
| SA-TOCA (uncharged; its decision time is about 0.1 ms) | 0.2518 | not run | not run | not run |

Ten seeds, measured time, 10-ms budget: `ps-anneal-alerts` 0.2690 ± 0.0028, learned 0.2647 ± 0.0044, DFL 0.2623 ± 0.0042; SA-TOCA on the same seeds 0.2511. Paired differences to SA-TOCA: formula +1.80 ± 0.41, learned +1.36 ± 0.42, DFL +1.12 ± 0.39 points. With the 50-ms budget on seeds 2–6 the formula trails SA-TOCA by +4.84 ± 0.43 points.

Consequences: (i) the advantage over greedy, value-greedy and the no-alert annealer survives charging, by at least 6.6 points at the same charge; (ii) the “close to SA-TOCA at x3” statement holds only for uncharged decisions. When latency is charged, a static schedule that decides in 0.1 ms wins at x3 by 1.1–4.8 points depending on the annealing budget; (iii) a shorter annealing budget is better when time is charged, which supports a budget-aware framing and the 10-ms variants; (iv) SA-TOCA was never run with charging, which is fine for a 0.1-ms policy but should be stated.

## 6. Scope constraints and excluded material

| Material | Rule |
|---|---|
| Old Python robustness JSONL | Appendix/diagnostic only; explicitly label Python Engine and 5 seeds. |
| Old TON Python robustness JSONL | Historical config before `3a125f9`; do not merge with current TON run. |
| Specialist/cold-start | Raw runs now exist: `artifacts/specialist-eval/runs.jsonl` (114 rows) and `artifacts/coldstart/runs.jsonl` (30 rows), both on five seeds. Treat them as supplementary/diagnostic only: coverage is partial and they do not alter the main C1–C3 story. |
| Mixture-DFL | Reduced-budget preliminary exploration. Exclude. |
| F1–F5 scenario families | Use to assess transfer, not to claim a universal winner. F1 is the DFL transfer counterexample; F3 has a fixed, non-reactive schedule. |
| Decision-time charging studies | `artifacts/decision-time/runs.jsonl` now preserves a legacy five-seed, 65-row base study. Main paper runs still use `decision_time=none`; keep the legacy study supplementary and do not make an end-to-end deployment-latency claim. Its results change the SA-TOCA comparison and must be reported (section 5.10). |

## 7. Claim guardrails

**Justified:**

- “Online alert evidence substantially improved an otherwise comparable PS-aware scheduler in the smokescreen simulation.”
- “At base, the online policy was close to an offline label-tuned static schedule.”
- “After drift, online alert values improved transfer over the base-fixed schedule; a static schedule retuned with drift labels remained better.”
- “The PS estimator had moderate rank fidelity and high deadline agreement against iFogSim on five seeds.”
- “The method is an effective online heuristic under the stated simulation assumptions.”

**Not justified:**

- “optimal,” “near-optimal,” or a numerical optimality gap;
- “quantum advantage,” or universal SA superiority over quantum-inspired methods;
- “dataset-independent,” “cross-dataset proof,” or detector-quality-only validation;
- “label-free” without the **runtime** qualifier;
- “DFL generalises uniformly” or “DFL is best on every family”;
- reactive-adversary conclusions from the fixed F3 schedule;
- deployed edge real-time conclusions from desktop decision timings.

## 8. Mandatory writing and reproducibility checks

1. State simulation scope and calibration dependence in abstract and conclusion.
2. Every table/figure caption must name simulator, seeds, mean/95% interval, lower-is-better, policy construction, and supplementary artifact path.
3. Use paired intervals/tests for alert vs no-alert, alert vs fixed SA-TOCA under drift, and alert vs SA-TOCA at base.
4. State that base SA-TOCA is offline tuned with labels and drift-retuned SA-TOCA uses future-condition labels unavailable online.
5. Keep oracle rows diagnostic, never a feasible baseline.
6. For DFL, archive raw epoch/value data, model weights, train/validation/test condition split, feature version, and exact training command in addition to evaluation JSONL.
7. Archive raw JSONL, manifests, configs, dependency versions, iFogSim source/version, and batch scripts. Resolve the `.venv`/Numba mismatch: paper runs use the Python environment where Numba exists, not the current `.venv` without Numba.
8. Do not call a bound fog-scope unless a fog-scope artifact succeeds.

## 9. Recommended paper figures

1. **System architecture (main, vector).** Traffic flows enter a flood/header prefilter; residual observations and 40-s alerts feed the value estimator; PS/QUBO construction and classical SA choose placement; edge/fog/cloud execute inference; observed alerts feed back. Visually distinguish estimated scheduler quantities from actual iFogSim outcomes and mark runtime labels unavailable.
2. **Main comparison (main).** Forest/dot plot with 95% intervals for all seven x3 policies. Separate diagnostic oracle from feasible policies.
3. **Alert-evidence ablation (main, most important).** Two paired-seed slope panels—base and drift—contrasting `ps-anneal` and `ps-anneal-alerts`; annotate 8.95 and 8.44 points plus 20/20 direction.
4. **Drift transfer (main).** Condition-by-policy plot retaining PS alerts, base-fixed SA-TOCA, and drift-retuned SA-TOCA. It makes the honest adaptation claim immediately visible.
5. **Estimator fidelity (main or appendix).** Compact metric figure/table for Spearman, MAE, signed error, deadline agreement, and broken-promise rate. No scatter plot unless raw task-pair data are archived.
6. **Learning and transfer (main secondary result).** A two-panel forest/paired-difference figure: x3 and drift show formula → two-stage learned → DFL, while a family panel contrasts DFL and two-stage learning on seen versus unseen F1/F3/F4. Its message is decision-quality gain and its transfer boundary, not a leaderboard sweep. The raw evaluation artifacts and fitted models are tracked; add this figure to `make_paper_figures.py` before publication.
7. **TON sensitivity (appendix; optional main).** Its own forest plot titled “alternative detector-and-traffic calibration”; do not put it on a direct numerical scale comparison with CICIoT.
8. **Bounds (appendix table).** List scope and relaxation separately; bars would falsely imply comparability.

Avoid quantum-marketing figures and unlabeled five-seed Python plots in the main paper. Do not show DFL solely on x3/drift: its transfer counterexample belongs in the same figure or adjacent result paragraph.

## 10. Architecture figure specification

Create a clean vector schematic in TikZ, SVG, or diagrams.net, not a decorative AI image:

network flows → flood/header prefilter → residual tasks + alert window → value estimator → PS-aware QUBO builder → 50-ms classical simulated annealer → edge/fog/cloud placement → IDS completions and alerts → alert-window feedback.

Include:

- a dashed “no runtime ground-truth labels” boundary around the online loop;
- “estimated completion/deadline” on the scheduling side and “actual simulated completion” on execution;
- detector calibration/training as an offline dashed input, not runtime input;
- labels: 32 gateways / 4 fog / 1 cloud and 100-ms epochs;
- a key: alerts are delayed observations, not attack labels.

Do not draw a quantum processor, a neural controller, or any link implying the annealer sees attack ground truth.

## 11. Anchor references

- CICIoT2023: Neto et al., *Sensors* (2023), DOI `10.3390/s23135941`.
- iFogSim2: Mahmud et al., *Journal of Systems and Software* (2022), DOI `10.1016/j.jss.2021.111139`.
- SA-TOCA: Sudyana, Lai, Lin and Chołda, *IEEE Transactions on Services Computing* 18(3), 2025, pp. 1557–, DOI `10.1109/TSC.2025.3563680`.
- FOG-QIEA: Hammouda, Shalaby, Alfilh and Sawaran Singh, *Scientific Reports* 16, 6874 (2026), DOI `10.1038/s41598-025-33627-x` (the DOI carries 2025; cite 2026 and the article number). Baselines, background works and positioning are detailed in `docs/literature.md`.
- TON-IoT: Moustafa et al., *TON_IoT: The Internet of Things and Non-Internet of Things Datasets*, UNSW Canberra / IEEE Dataport. Cite the exact landing page; cite Kaggle only as a download mirror if that is how the file was acquired.

These are anchors, not a complete related-work review.

## 12. Artifact map

| Purpose | Canonical local path |
|---|---|
| Main iFogSim 20-seed table | `artifacts/ifogsim-main-20/runs.jsonl` |
| Main manifest | `artifacts/ifogsim-main-20/manifest.txt` |
| Alert/no-alert ablation | `artifacts/ifogsim-alert-ablation-20/{base,drift}/runs.jsonl` |
| Drift comparison | `artifacts/ifogsim-drift-20/runs.jsonl` |
| Current TON iFogSim sensitivity | `artifacts/tonot-ifogsim-current-20/runs.jsonl` |
| iFogSim PS fidelity | `artifacts/ps-fidelity-ifogsim/runs.jsonl` |
| Bound output | `artifacts/bounds-smokescreen/ids-place-smokescreen-x3-seed-2.json` |
| Drift scenario manifest and drift-retuned SA-TOCA | `artifacts/ifogsim-drift-20/manifest.txt`; `configs/sa-toca-x3-drift.json` (SHA-256 `fea6e74ab714767936519f6331efd1ac0fe9ec87ecef50b51ed2c0d47b4467f6`) |
| TON current config and manifest | `configs/ids-place-smokescreen-tonot-x3.json`; `artifacts/tonot-ifogsim-current-20/manifest.txt` |
| Alert/no-alert pairing | no-alert arm: `artifacts/ifogsim-alert-ablation-20/{base,drift}/runs.jsonl`; alert arm: the `ps-anneal-alerts` rows of `ifogsim-main-20` (base) and `ifogsim-drift-20` (drift), same seeds. The ablation directories have no manifest of their own. |
| Python Engine robustness (appendix only) | `artifacts/robustness/runs.jsonl` (5 seeds, `2–6`) |
| Figure generator | `scripts/make_paper_figures.py` → `docs/paper-figures/*.pdf, *.png` |
| DFL iFogSim x3/drift | `artifacts/learning-ifogsim/runs.jsonl` (20 seeds; 230 rows) |
| DFL family iFogSim transfer | `artifacts/families-ifogsim/runs.jsonl` (F1/F3/F4, 20 seeds; 360 rows) |
| DFL Python seed-level runs | `artifacts/robustness/runs.jsonl`, `artifacts/families/runs.jsonl` (5 seeds) |
| DFL implementation/training | `src/fogids/dfl.py`, `scripts/collect_values.py`, `scripts/train_values.py`, `scripts/train_dfl.py` |
| DFL weights, GBM models, training metadata | `artifacts/models/`, `artifacts/train-dfl*.log`, `artifacts/learned-eval.log` |
| DFL protocol | `docs/learned-values.md` |
| DFL raw epoch/value cache | intentionally not in Git: `artifacts/value-data/`; regenerate as documented in section 16 |
| Supplementary specialist/cold-start | `artifacts/specialist-eval/runs.jsonl`, `artifacts/coldstart/runs.jsonl` (5 seeds) |
| Supplementary decision-time study | `artifacts/decision-time/runs.jsonl` (5 seeds) |
| Scenario/fluid/PS implementation | `src/fogids/smokescreen.py`, `src/fogids/smokescreen_bound.py` |
| iFogSim wrapper | `src/fogids/smokescreen_ifogsim.py` |
| iFogSim runner | `scripts/smokescreen_ifogsim.py` |
| PS-fidelity runner | `scripts/smokescreen_ps_fidelity.py` |
| Bound runner | `scripts/run_smokescreen_bounds.py` |


## 13. Open items and reviewer-risk register

Open experimental items, in priority order (each one answers a likely reviewer objection):

1. **QIEA budget control.** Run `fog-qiea` and `qiea-ps` with much larger per-epoch budgets (for example 0.5 s and 2 s, `decision_time = none`) on x3 to show whether the gap to `ps-anneal-alerts` is search quality or evaluation throughput. Until then, state the comparison as “equal wall-time budget”.
2. **Decision time charged.** A five-seed study and a ten-seed 10-ms study exist (section 5.10) and show the online policy trailing SA-TOCA at x3 by 1.1–4.8 points. Still open: a 20-seed charged run of `ps-anneal-alerts`, its 10-ms variant, DFL and `sa-toca` on one machine with the CPU/OS recorded, and a decision on how the paper frames the result (budget-aware online scheduling versus a static schedule).
3. **Detector-sensitivity test** (replaces the discarded “dataset-independent” claim): degrade the light/full FPR and recall of the CICIoT profile in steps and plot the objective of `ps-anneal-alerts`, `ps-anneal`, `sa-toca`.
4. **Hardware timing** on an ARM single-board computer for one epoch's decision, or an explicit statement that timings come from a development machine (record CPU/OS in the manifest).
5. **PS fidelity beyond five seeds**, with the paired-task scatter archived if the paper wants one.
6. Add a machine-readable Numba-enabled environment listing and a data-download/checksum manifest for CICIoT2023 and TON-IoT. The result JSONL, manifests, configs, scripts, detector checkpoints and learned/DFL model weights are now tracked; the large value-data cache remains reproducible but intentionally untracked.

Reviewer-risk register (current honest assessment):

| Risk | Where it bites | Status / mitigation |
|---|---|---|
| Ties offline label-tuned SA-TOCA at its tuning point; trails drift-retuned SA-TOCA | Main claim | Framed as “close without labels at runtime”; drift row kept as honesty control |
| Single scenario family, synthetic generator calibrated from datasets, simulation only | Generality | State scope in abstract and conclusion; TON is sensitivity, not replication |
| QIEA comparison mixes algorithm and throughput | Optimizer claim | Section 13 open item 1; wording in 4A.4 |
| Oracle and bounds are weak references | “How close to optimal” | No optimality claim; bounds reported as optimistic relaxations (5.6) |
| PS fidelity moderate (ρ ≈ 0.64) | Method validity | Report with deadline agreement 0.93; present as heuristic |
| Hyper-parameters (floor 3, slack 0.1, κ 2, 40 s) chosen on development runs | Overfitting | State the selection protocol and seeds in Method; report floor/horizon sensitivity if run |
| Decision time not charged in headline tables; charging reverses the x3 tie with SA-TOCA; no edge hardware | Deployment claim and main claim | Section 5.10; section 13 open items 2 and 4; proposal 1 in section 0A |
| Learned/DFL arms omit tuned controls on unseen families; “unseen” conditions are neighbouring variants; value cache not tracked; formula arm differs from the main table by about 0.1 point between batches | DFL claim | Section 5.9; proposals 2–3 in section 0A; state training seeds and feature sets in captions |
| Fixed-schedule evasive attacker only | Security claim | No reactive-adversary claim |
| Few comparators (no bandit/RL/learning-based placement) | Baseline strength | Acknowledge; related work must discuss them |
| Related work not yet written | Novelty framing | Needs a literature pass; only the anchor references of section 11 are verified |

## 13A. Hand-drawn diagrams to prepare

1. Architecture and feedback loop (specification in section 10).
2. Topology: 32 gateways, 4 fog nodes, cloud, uplinks, resident models and MIPS.
3. Smokescreen timeline: flood intervals above, low-rate attacks below, gateway CPU saturated during the flood.
4. One 100-ms epoch: release, QUBO build, 50-ms annealing, repair, assignment, iFogSim execution, completions and alerts.
5. Option space of one task (node, model, fraction, extraction site) with the DROP branch.
6. iFogSim–Python closed loop (message sequence per epoch).
7. Alert window: 40-s sliding window, `A`, `E`, `N`, `share_g`, floor, on an attacked and a clean gateway.

## 13B. Generated figures (`docs/paper-figures/`, from `scripts/make_paper_figures.py`)

| File | Content | Section |
|---|---|---|
| `fig2_main_x3` | Forest plot of seven policies, x3, 20 seeds | 5.2 |
| `fig3_alert_ablation` | Paired seed slopes, no-alert vs alerts, base and drift | 5.1 |
| `fig4_drift_transfer` | PS alerts vs base-tuned and drift-retuned SA-TOCA | 5.3 |
| `fig5_ps_fidelity` | Five fidelity metrics, five seeds | 5.5 |
| `fig6_ton_sensitivity` | TON forest plot on its own scale | 5.4 |
| `fig7_missed_tradeoff` | Missed flood vs missed low-rate by policy | 5.2 |
| `fig8_dfl_x3_drift` | Alert formula, two-stage learned, DFL (leave-one-out, feature set v1), SA-TOCA tuned at x3 and retuned, oracle; x3 and drift, 20 seeds, decision time not charged. Formula/learned/DFL/oracle arms come from `learning-ifogsim`, SA-TOCA arms from `ifogsim-main-20` and `ifogsim-drift-20` | 5.7, 5.9 |
| `fig9_families` | F1, F3, F4 forest plots with the tuned controls (false-alert weight 0.01, adaptive), learned and DFL (leave-one-out, feature set v2), oracle; 20 seeds, decision time not charged; F3 is a fixed schedule | 5.7, 5.9 |

Not yet generated: a charged-time figure for section 5.10, to be built after `sa-toca` is run with decision time charged.

Captions must follow section 8, item 2.

## 14. Minimal paper structure

1. Introduction: congestion, IDS placement, unavailable runtime labels.
2. Background/problem: choices, objective, topology, execution assumptions.
3. Method: alert-value estimator and PS-aware QUBO/SA heuristic.
4. Experimental protocol: calibration, iFogSim, seeds/statistics, comparators.
5. Results: causal ablation, main comparison, drift transfer.
6. Analysis: estimator fidelity, TON sensitivity, diagnostic bounds.
7. Discussion/limitations: simulation/calibration dependence, estimator bias, no global optimum, static fixed-schedule adversary, and DFL's seen-versus-unseen transfer boundary.
8. Reproducibility/data availability: artifacts, manifests, environment.

## 15. How this file was verified (7 December 2026)

- All currently tracked paths in the artifact map exist. The only intentionally absent path is the large regenerable `artifacts/value-data/` cache, documented in section 16.
- Section 5.1–5.4 recomputed from raw JSONL: means, 95 % t half-widths (t₁₉ = 2.093, t₄ = 2.776), missed-low-rate/flood, mean decision time, paired differences (0.0895 ± 0.0028, 20/20; 0.0844 ± 0.0026, 20/20; online − SA-TOCA +0.0040 ± 0.0021 with 3/20 wins; drift online − fixed SA-TOCA −0.0132 ± 0.0029; online − drift-retuned SA-TOCA +0.0106 ± 0.0025), seeds `2–6, 27–41`, 20 per policy.
- Config SHA-256 of `ids-place-smokescreen-x3.json` equals the value in the main and drift manifests and in the bounds JSON.
- Bounds JSON: gateway-scope fluid LP 0.04683 (3,645 s) and PS-window 0.00766 (3,550 s).
- Appendix A means recomputed from `artifacts/robustness/runs.jsonl`.
- Reconciliation of 5.7–5.10: the table of section 5.7 matches the raw JSONL; the omitted controls, paired differences, DFL-versus-SA-TOCA comparison and the charged-time table were recomputed from `learning-ifogsim`, `families-ifogsim`, `decision-time`, `ifogsim-main-20`, `ifogsim-drift-20`. The new artifacts have no manifests; their config hashes are not recorded in the rows.
- DFL x3/drift means and 95 % intervals recomputed from `artifacts/learning-ifogsim/runs.jsonl` (230 rows, 20 seeds); F1/F3/F4 transfer means and intervals recomputed from `artifacts/families-ifogsim/runs.jsonl` (360 rows, 20 seeds). The values match section 5.7 at printed precision.

## 16. Additional artifacts added to the repository (7 December 2026)

These directories existed in the working copy but were previously excluded by `.gitignore`. They are now tracked.

| Path | Content | Seeds |
|---|---|---|
| `artifacts/learning-ifogsim/runs.jsonl` | iFogSim, base and drift: `ps-anneal-dfl-loo`, `ps-anneal-learned-loo`, `ps-anneal-oracle-value`, `ps-anneal-alerts` (+ fa-weight and 10 ms budget variants) | 20 (`2–6, 27–41`) |
| `artifacts/families-ifogsim/runs.jsonl` | iFogSim, F1/F3/F4: `ps-anneal-dfl2-loo`, `ps-anneal-learned2-loo`, `ps-anneal-adaptive`, oracle, alerts | 20 |
| `artifacts/robustness-ifogsim/runs.jsonl` | iFogSim: drift has 20 seeds for greedy-v2, value-greedy-alerts, ps-anneal-alerts, SA-TOCA and oracle; extract-1us, large and separation-5 are five-seed supporting runs | drift 20; other variants 5 |
| `artifacts/models/` | DFL/DFL2 weights (`*.json`), GBM value models (`*.pkl`), training reports | train seeds 7–16 |
| `artifacts/calibration/`, `artifacts/tonot-detectors/` | CICIoT light-MLP/full-GRU and TON-IoT detector checkpoints, metrics, timing, traffic and extraction-cost data | n/a |
| `artifacts/specialist-eval/`, `coldstart/`, `hand-tuning/`, `oracle-20/`, `decision-time/`, `ps-eval-*`, `smokescreen*/`, `runs/` | Supporting and earlier experiments | see each `summary.md`/`runs.jsonl` |
| `artifacts/*.log` | Run and training logs (night-runs 1–7, train-*, tune-satoca-*) | n/a |
| `docs/train_test_network.csv` | Raw TON-IoT network flow table used for calibration | n/a |

Seed counts by evidence source (do not mix in the paper):

- iFogSim main, drift, alert ablation, TON current, `learning-ifogsim`, `families-ifogsim`, `robustness-ifogsim`: 20 seeds.
- Python-engine `artifacts/robustness`, `robustness-tonot`, `baselines`, `families`: 5 seeds (`2–6`).
- CICIoT external baselines in `artifacts/baselines`: `fog-qiea` and `qiea-ps` on base only; `sa-toca` on base, load-x2, extract-1us, drift.

### Known inconsistencies to resolve

- The models row above says “train seeds 7–16”, while the data-availability paragraph says value-data seeds 7–26 with 7–16 per family, and `scripts/train_dfl.py` keeps `--seeds-per-condition 6` (the first six per condition). State once, in the Method, which seeds trained which model.
- `artifacts/hand-tuning/summary.md` is an empty template (every cell “—”); the 400 rows of `runs.jsonl` are valid. Regenerate or delete the summary.
- `artifacts/coldstart/runs.jsonl` rows contain only the `mid` and `late` phases (no early phase), although the script describes three phases; treat as incomplete.
- No manifest accompanies `learning-ifogsim`, `families-ifogsim`, `decision-time`, `specialist-eval`, `coldstart`, `hand-tuning` or `oracle-20`: record config SHA-256, git revision, CPU/OS and Python/Numba versions for them.
- The Python (`artifacts/families`) and iFogSim (`families-ifogsim`) family tables use different seed counts (5 versus 20) and cover different families (F1–F5 versus F1, F3, F4); F2 and F5 have no iFogSim run.

### Data availability

`artifacts/value-data/` (about 500 MB of gzipped epoch/task training data, seeds 7–26 and per-family seeds 7–16) is intentionally not in Git. It is regenerated deterministically by `scripts/collect_values.py` and consumed by `scripts/train_values.py` and `scripts/train_dfl.py`. The fitted GBM/DFL files and all evaluation JSONL are tracked. The public CICIoT2023 and TON-IoT sources are not redistributed (`data/`); before external release, add their download URLs, version/date, selected-file list and SHA-256 checksums to the reproducibility manifest.
