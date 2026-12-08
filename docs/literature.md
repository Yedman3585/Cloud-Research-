# IDS-PLACE — literature, baselines and positioning

**Status:** 7 December 2026. Companion to `paper-source-of-truth.md` (which wins on any conflict about our own results).
**Purpose:** record exactly which works we use as baselines, which as background or tooling, what each one does and does not address (the “gaps”), and what a real related-work pass still has to cover.

Reading status is marked for every entry: **[READ]** full text or the relevant sections were read, **[ABSTRACT]** only abstract/metadata, **[NOT READ]** known from a search hit or a citation only. Anything marked [NOT READ] must be verified before it appears in the paper.

## 1. How the gaps may be used (wording rules)

The two compared methods were designed for other problems. We adapted them to our scenario and objective, so we compare against *adaptations*, not reproductions. The paper may say what a method **does not model** (verifiable from its text). It must not say a method “fails”, is “weak”, or “cannot compete” beyond what our own experiments show under our own scenario and objective. Our results: at the SA-TOCA tuning point we are close, not better (0.2547 vs 0.2508, online better on 3/20 seeds); under drift we beat the base-tuned static schedule but not the drift-retuned one; against FOG-QIEA we win under an equal 50-ms wall-time budget, but the QIEA implementation is pure Python (section 3.2).

## 2. Baselines used in experiments

### 2.1 SA-TOCA — static traffic-split offloading **[READ, partially]**

- Sudyana D., Lai Y.-C., Lin Y.-D., Chołda P., “ML-Based Intrusion Detection as a Service: Traffic Split Offloading and Cost Allocation in a Multi-Tier Architecture,” *IEEE Transactions on Services Computing*, vol. 18, no. 3, pp. 1557–, May/June 2025. DOI 10.1109/TSC.2025.3563680.
- **What it does.** Places a three-stage ML IDS pipeline (pre-processing, binary detection, multi-class classification) across fog, edge and cloud. Simulated annealing chooses offloading ratios over 10 traffic paths, then allocates per-tier capacity from the cost split. Objective: minimum computation cost under a delay threshold (management plane) or minimum average delay (control plane). Average delay comes from a queueing-model sum.
- **Evaluation in the original.** Simulation: one cloud, 400 edge nodes, 20 fog nodes per edge; tier costs 10/15/20; delay threshold 3 ms; SA with t_ini 1000, α 0.085; ten runs per experiment; workloads measured with PERF on a Xeon; models trained on CIC-IDS-2017 only to obtain workload figures; models around 99 % F1. Compared against an earlier single-step task-assignment method of the same group (their reference [19]) and two- vs three-tier architectures.
- **Not modelled there (verified from the text read):** flood/DDoS traffic that saturates the monitor while low-rate attacks pass (malicious traffic enters only as a probability); processor-sharing contention (delay is a queueing formula); per-flow deadlines (one average-delay threshold); runtime adaptation (a one-shot offline optimisation, although the introduction speaks of adaptability). The conclusion/future-work part was **not** read; do not attribute stated limitations to the authors.
- **Our adaptation (`src/fogids/baselines.py`, `SplitPolicy`).** Four traffic classes (flood/residual × high/low deadline); per class, route shares over local, fog, fog-raw, cloud, drop plus one model and one sampling fraction; deterministic weighted round robin; no state feedback. Parameters are annealed offline on training seeds with **our** objective using ground-truth labels at x3. This favours the baseline (the original minimises cost and needs no labels at run time) and must be stated in the paper. It is a different optimisation target from the original, so results must be described as “SA-TOCA-style static split”.
- **Variants in our tables.** `sa-toca` (tuned at x3); `sa-toca-own` (retuned with drift labels, an unrealistic reference).
- **Gap we position against.** Static offline split with no runtime feedback: valid only near its tuning condition. Our evidence: close at x3, better than the x3-tuned split after drift (−0.0132 ± 0.0029), but 1.06 points behind the split retuned with future-condition labels.

### 2.2 FOG-QIEA — quantum-inspired evolutionary fog scheduler **[READ, partially]**

- Hammouda N. G., Shalaby M., Alfilh R. H. C., Sawaran Singh N. S., “A quantum-driven multi-objective scheduler for scalable task orchestration in fog-based cyber-physical-social systems,” *Scientific Reports* 16, 6874 (2026). DOI 10.1038/s41598-025-33627-x. (The DOI carries 2025; the article is volume 16, 2026. Use 2026 and the article number.)
- **What it does.** FOG-QIEA is a quantum-inspired evolutionary algorithm for tri-objective fog scheduling (execution time, cost including SLA violations, energy), with superposition-based initialisation, rotation-gate updates and measurement-guided selection. Evaluated in iFogSim against NSGA-II, MMPA-based approaches and adaptive fog schedulers (reported 20–35 % faster convergence, 15–25 % lower energy, better Pareto diversity).
- **What it does not address.** It is a generic multi-objective task scheduler: no intrusion-detection workload, no detection quality, no flood/low-rate interplay, no alert feedback. The authors themselves state that the assessment is iFogSim-only, and that security and fault tolerance are future work (Discussion). Their code is not used; our implementation follows the described operators in spirit.
- **Our adaptation (`QIEAPolicy`).** Population 12, rotation rate 0.2, per-task probability vectors over options; scores candidates with the **same alert-based option values**, deadline rule and repair as `ps-anneal-alerts`. `fog-qiea` uses an additive contention model; `qiea-ps` uses our PS energy (optimizer-only swap). Both run in pure Python with full re-evaluation per candidate inside the 50-ms budget, while the annealer uses a compiled incremental kernel. Results (x3, 20 seeds): 0.4498 and 0.4511 vs 0.2547.
- **Honest reading.** The comparison shows that, under equal wall-time, a throughput-limited evolutionary search over our formulation is far worse than the annealer. It does not show an inherent weakness of quantum-inspired evolutionary search. The larger-budget QIEA control in `paper-source-of-truth.md` section 13 is needed before claiming more. No quantum-advantage claim in either direction.
- **Gap we position against.** Generic fog schedulers optimise latency/cost/energy; they have no notion of detection value, sampling, or flood-versus-low-rate prioritisation. Our contribution C1 (alert-derived values) fills that gap, C2 supplies a contention-aware epoch model and a fast solver.

## 3. Background works we build on or position against (no experimental comparison)

### 3.1 Learned QUBO coefficients — QuAnt **[ABSTRACT + intro]**

- Seelbach Benkner M., Krahn M., Tretschk E., Lähner Z., Möller M., Golyanik V., “QuAnt: Quantum Annealing with Learnt Couplings,” *ICLR 2023*; arXiv:2210.08114 (`docs/2210.08114v1.pdf`, also `docs/paper_two.pdf`).
- **Idea.** Learn QUBO forms from data with a neural network and backpropagation instead of deriving them analytically; the network captures the family of QUBOs of a problem type and produces an instance's QUBO in one forward pass.
- **Role for us.** Motivation for learning scheduler coefficients (the learned/DFL line). That line is currently an exploratory appendix item (see `paper-source-of-truth.md` section 6). Our learning acts on task-value coefficients of a classical annealer, not on a quantum annealer, and is much narrower than QuAnt's end-to-end learning. Do not present DFL as a QuAnt-style contribution.

### 3.2 Learned QUBO from constraints — Richoux et al. **[ABSTRACT only]**

- Richoux F., Baffier J.-F., Codognet P., “Learning QUBO Models for Quantum Annealing: A Constraint-based Approach,” *International Conference on Computational Science (ICCS)*, Prague, July 2023; HAL hal-04064111 (`docs/paper_one.pdf`).
- **Role for us.** Related work on learning QUBO models. Read the body before citing for any specific claim.

### 3.3 Q-GARS — quantum-inspired robust microservice scheduling **[ABSTRACT + full text via summary]**

- Zhang H., Emu M., “Q-GARS: Quantum-inspired Robust Microservice Chaining Scheduling,” arXiv:2603.23127, March 2026 (preprint, not peer reviewed as far as known).
- **What it does.** Node-level scheduler for microservice workflows in a cloud-edge continuum: a QUBO ranking solved with simulated quantum annealing acts as a soft prior; an exponential-weights (Hedge) update adjusts a trust weight between that prior and a robust proportional-fairness allocator; regret bound O(√T); simulation with 10–50-node DAGs; reported 2.1 % mean weighted-completion-time gain over baselines.
- **Relation to us.** Another QUBO-scheduling-under-uncertainty work, but about microservice workflows with no intrusion-detection content and no contention-exact epoch model. Cite as related QUBO/quantum-inspired scheduling, not as a baseline. It is a preprint: cite cautiously.

## 4. Datasets and simulators

| Entry | Use | Reference | Status |
|---|---|---|---|
| CICIoT2023 | Primary detector calibration, 559,800 rows, 309 CSV files, 34 labels → 7 classes | Neto E. C. P. et al., *Sensors* 23(13):5941, 2023, DOI 10.3390/s23135941 | cited in project docs [NOT READ for this file] |
| TON-IoT (Network, `Train_Test_Network.csv`, Zeek flows) | Alternative detector/traffic calibration | Moustafa N., TON_IoT datasets, UNSW Canberra / IEEE Dataport. Project docs also cite the telemetry dataset paper (Alsaedi et al., *IEEE Access* 2020, DOI 10.1109/ACCESS.2020.3022862), which is a different component of the TON_IoT collection. | **Verify the exact network-dataset citation and DOI before use** (the DOI `10.21227/fesz-dm97` quoted earlier is unchecked) |
| iFogSim2 | Reference simulator | Mahmud R. et al., *Journal of Systems and Software* 2022, DOI 10.1016/j.jss.2021.111139 | cited in project docs |

## 5. Gap matrix (what each work models)

“Yes/No” only where verified from text we read; “n/s” = not stated in the part read.

| Property | Our scheduler | SA-TOCA | FOG-QIEA | Q-GARS |
|---|---|---|---|---|
| Target problem is IDS inference placement | yes | yes | no (generic fog scheduling) | no |
| Flood saturating the monitor / low-rate attacks slipping through | yes (smokescreen) | no | no | no |
| Detection quality enters the objective | yes (macro miss + false alerts) | no (cost/delay) | no | no |
| Sampling fraction and extraction site are decisions | yes | n/s | no | no |
| Processor-sharing contention in the model | yes (exact quadratic term, epoch-level) | no (queueing formula) | n/s | n/s |
| Per-task deadlines | yes | no (one average-delay threshold) | SLA violations in cost | yes (QoS/SLA) |
| Runtime adaptation | alert-driven values | no (offline one-shot) | n/s (offline optimiser per instance) | yes (Hedge trust weight) |
| Needs ground-truth labels at run time | no | no (original); our adaptation uses labels offline | no | no |
| Solver | classical SA, Numba kernel | SA | quantum-inspired evolutionary | simulated quantum annealing + fairness |
| Evaluation | iFogSim2 | own simulation | iFogSim | own discrete-event simulation |

## 6. What the related-work section still needs (not yet researched)

The paper's novelty claim sits in several literatures that this project has not yet surveyed. Targets, each needing a real search and reading before any citation:

1. IDS placement and offloading in edge-fog-cloud (including the same group's earlier work on IDS-as-a-service, ref. [19] of SA-TOCA, and a reinforcement-learning variant that surfaced in a search: “AI for AI-based intrusion detection as a service: reinforcement learning to configure models, tasks, and capacities” — **[NOT READ]**, find the venue and year).
2. Traffic sampling and load shedding for IDS under flooding.
3. Low-rate/stealthy attack detection and alert correlation.
4. QUBO/annealing formulations for scheduling and offloading, quantum and classical.
5. Online, label-free adaptation for edge placement (bandits, online learning, reinforcement learning).
6. Processor-sharing models in scheduling and edge computing.
7. Because TNSM is the target venue: recent TNSM papers on edge/fog IDS or offloading.

Verified anchors today are only those of sections 2–4. A Q1 journal will expect on the order of 20–25 references; no more than the verified ones may be cited until the survey is done.

## 7. Source files in the repository

`docs/paper_three.pdf` (FOG-QIEA), `docs/paper_two.pdf` and `docs/2210.08114v1.pdf` (QuAnt, same paper), `docs/paper_one.pdf` (Richoux et al.). The SA-TOCA paper is not in the repository; it was read from the authors' institutional copy (https://speed.cs.nycu.edu.tw/~ydlin/papers/ML-Based_Intrusion_Detection_as_a_Service_Traffic_Split_Offloading_and_Cost_Allocation_in_a_Multi-Tier_Architecture.pdf) and should be archived locally for citation checks.

## 8. Head-to-head under the same setting: where we are stronger, equal, weaker

**Rule.** The comparison is like-for-like inside our harness (same scenario, same objective, same seeds, adapted baselines of sections 2.1–2.2). We do **not** compare against the numbers printed in the original papers: SA-TOCA reports cost under a 3-ms delay threshold on a 400-edge/20-fog queueing model (for example edge-cloud 15 % cheaper than fog-edge); FOG-QIEA reports convergence speed (20–35 %), energy (15–25 %) and Pareto diversity against NSGA-II and other fog schedulers. Those are other metrics on other systems; no claim of beating their reported results is made or possible.

All differences are paired by seed; “−” means ours is better; ± is the 95 % t half-width in objective points (1 point = 0.01).

### 8.1 Against SA-TOCA (static split, adapted)

| Setting | Engine, seeds | Ours | SA-TOCA tuned at x3 | SA-TOCA retuned on this setting (labels) | Ours − tuned-at-x3 | Ours − retuned |
|---|---|---:|---:|---:|---:|---:|
| x3 (its tuning point) | iFogSim, 20 | 0.2547 | 0.2508 | — | +0.40 ± 0.21 (ours wins 3/20) | — |
| load x2 | Python, 5 | 0.1489 | 0.226 | 0.159 | −7.70 ± 0.94 (5/5) | −1.01 ± 0.62 (5/5) |
| extraction 1 µs/packet | Python, 5 | 0.0883 | 0.2428 | 0.1399 | −15.45 ± 0.81 (5/5) | −5.16 ± 1.67 (5/5) |
| drift | iFogSim, 20 | 0.3396 | 0.3527 | 0.3290 | −1.32 ± 0.29 | +1.06 ± 0.25 |
| drift | Python, 5 | 0.3402 | 0.3557 | 0.3290 | — | — |
| drift, ours with DFL (leave-one-out) | iFogSim, 20 | 0.3120 | 0.3527 | 0.3290 | −4.07 ± 0.30 | −1.70 ± 0.21 |
| x3, ours with DFL | iFogSim, 20 | 0.2453 | 0.2508 | — | −0.55 ± 0.22 | — |
| TON-IoT calibration (SA-TOCA tuned on CICIoT x3 and *not* retuned) | iFogSim, 20 | 0.0105 | 0.2253 | not run | −21.49 ± 0.05 (20/20) | — |

Sources: `artifacts/ifogsim-main-20`, `ifogsim-drift-20`, `learning-ifogsim` (DFL, cross-batch pairing on identical seeds), `baselines/runs.jsonl` and `robustness/runs.jsonl` (Python rows, seeds 2–6), `tonot-ifogsim-current-20`.

**Where we are stronger (same setting).**
- When conditions move away from the tuning point, the online policy beats the x3-tuned static split by 7.7 points (load x2) and 15.5 points (cheaper extraction) in the Python engine, and by 1.3 points under drift in iFogSim.
- It also beats a static split *retuned with that condition's labels* at load x2 (1.0 point) and at 1 µs extraction (5.2 points), in the Python engine on five seeds. Read this inside the baseline family: SA-TOCA's parameters are route shares in steps of 1/10 over four traffic classes, so “retuned” is the best of a coarse family, not a global optimum. These two rows have no iFogSim confirmation yet (open item below).
- Low-rate attacks at x3: miss 0.018 against 0.026 (−0.78 ± 0.13 points).
- No runtime labels needed (section 5 of this file); the adapted SA-TOCA needs labels offline for every setting it is tuned for.

**Equal.** At its own tuning point (x3, uncharged decision time): +0.40 ± 0.21 points, online better on 3 of 20 seeds. State it as “close”, not as superiority.

**Weaker or unproven.**
- Flood detection at x3: miss 0.595 against 0.580 (+1.45 ± 0.57 points).
- Under drift without DFL, a split retuned with the drift schedule's labels is 1.06 points better.
- With decision latency charged to the simulated clock, a static split that decides in about 0.1 ms is better at x3 by 1.1–4.8 points (`paper-source-of-truth.md` section 5.10).
- The original SA-TOCA objective (cost under a delay threshold) is not evaluated; ours is detection quality.
- The TON-IoT row compares against a CICIoT-tuned split that was never retuned; it shows transfer of a static split, not a fair TON baseline.

### 8.2 Against FOG-QIEA / QIEA with the PS model

| Setting | Engine, seeds | Ours | FOG-QIEA | QIEA-PS | Ours − FOG-QIEA | Ours − QIEA-PS |
|---|---|---:|---:|---:|---:|---:|
| x3 | iFogSim, 20 | 0.2547 | 0.4498 | 0.4511 | −19.50 ± 0.49 (20/20) | −19.64 ± 0.70 (20/20) |
| x3 missed low-rate | iFogSim, 20 | 0.018 | 0.315 | 0.293 | −29.68 ± 0.83 | −27.51 ± 1.03 |
| x3 missed flood | iFogSim, 20 | 0.595 | 0.640 | 0.676 | −4.56 ± 1.17 | −8.15 ± 0.67 |
| TON-IoT calibration | iFogSim, 20 | 0.0105 | 0.1577 | 0.1385 | −14.72 ± 0.51 | −12.81 ± 0.42 |
| x3 | Python, 5 | 0.2568 | 0.4374 | 0.4193 | — | — |

**Stronger (same setting).** Under the same option values, deadline rule, repair and per-epoch wall-time budget, ours is better on every seed in both calibrations, and the gap is concentrated in low-rate attacks.

**Required wording.** The gap measures “search over our formulation within 50 ms per epoch”. QIEA is pure Python and re-evaluates every candidate from scratch, our annealer is compiled and incremental, so the result is not evidence of a weakness of quantum-inspired search in general. The larger-budget control (`paper-source-of-truth.md` section 13, open item 1) is needed to separate algorithm and throughput. FOG-QIEA is a multi-objective scheduler built for time, cost and energy; the adaptation scores only our objective.

### 8.3 Against simple policies, for scale

| Policy (x3, iFogSim, 20 seeds) | Ours − policy (objective) | Ours − policy (missed low-rate) |
|---|---:|---:|
| value-greedy with the same alerts | −6.90 ± 0.65 | −11.89 ± 0.39 |
| greedy-v2 | −13.30 ± 0.63 | −14.17 ± 0.60 |

The first row isolates epoch-wide optimisation (same information, myopic decisions); the no-alert annealer in `paper-source-of-truth.md` section 5.1 isolates the alert evidence.

### 8.4 The one-paragraph claim these tables support

“In the same simulated smokescreen scenario and on the same objective, an online scheduler that values residual traffic from recent alerts and optimises each epoch under an exact processor-sharing contention term (i) matches a static traffic split tuned offline with labels at that split's tuning point, (ii) beats the same split when the load, extraction cost or traffic mix changes, and beats it even when it is retuned with the new condition's labels in two of three tested shifts, (iii) detects low-rate attacks better in every comparison, and (iv) loses ground on flood detection, and loses its advantage over the static split when the time spent deciding is charged to the system.”

### 8.5 Missing runs that would harden this section

1. SA-TOCA rows for load x2 and extraction 1 µs in iFogSim (20 seeds), to confirm the Python result.
2. SA-TOCA retuned on the TON-IoT configuration; today's TON row is a transferred split.
3. SA-TOCA with decision time charged (for completeness; its decision time is about 0.1 ms).
4. QIEA with a much larger per-epoch budget, decision time not charged.
