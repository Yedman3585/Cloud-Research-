"""Validate full-smokescreen PS latency estimates against ``Engine.finish``.

This is deliberately separate from ``ps_eval.py``.  The latter evaluates the
generic iFogSim bridge; this script instruments the full smokescreen scenario
used by the placement experiments.  It replays the decisions accepted by
``AlertPSAnneal`` through an ``Estimator`` at the same epoch and compares those
decision-time predictions with the finish times produced by ``Engine``.

Example:
    python scripts/smokescreen_ps_fidelity.py \
        --config configs/ids-place-smokescreen-x3.json --seeds 2 3 4 5 6

The output contains one JSON object per seed plus a Markdown table with 95 %
Student-t half-widths.  ``floor=3.0`` is explicit because it is the setting
used for the main smokescreen policy tables.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fogids.generator import load_config  # noqa: E402
from fogids.oracle import spearman  # noqa: E402
from fogids.smokescreen import Engine, Estimator, generate  # noqa: E402
from fogids.smokescreen_qubo import AlertPSAnneal  # noqa: E402


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
       7: 2.365, 8: 2.306, 9: 2.262}


class RecordingAlertPSAnneal(AlertPSAnneal):
    """Main policy with non-invasive recording of decision-time estimates."""

    def reset(self, scenario):
        super().reset(scenario)
        self.finish_predictions = {}

    def decide(self, engine, now, tasks):
        # Let the unmodified policy choose exactly as it normally would.
        chosen = super().decide(engine, now, tasks)

        # Reconstruct the estimator state and commit the already accepted choices in
        # the same order as PSAnneal.  This observes decisions only; it cannot alter
        # the scheduler's choices or the Engine state.
        estimator = Estimator(engine, now)
        for task in sorted(tasks, key=lambda item: (-item.weight, item.id)):
            option = chosen[task.id]
            predicted_finish, _ = estimator.estimate(task, option)
            if predicted_finish is not None:
                self.finish_predictions[task.id] = predicted_finish
            if option.node is not None:
                estimator.commit(task, option)
        return chosen


def fidelity(scenario, predictions, finish):
    """Decision-time prediction versus Engine finish, for accepted tasks only."""
    pairs = []
    for task in scenario.tasks:
        actual = finish.get(task.id)
        predicted = predictions.get(task.id)
        if actual is None or predicted is None:
            continue
        pairs.append((predicted - task.release_s, actual - task.release_s, task.deadline_s))
    if not pairs:
        raise RuntimeError("No completed tasks had a recorded prediction.")

    predicted, actual, deadline = zip(*pairs)
    predicted_meet = [value <= limit + 1e-5 for value, limit in zip(predicted, deadline)]
    actual_meet = [value <= limit + 1e-5 for value, limit in zip(actual, deadline)]
    promised = sum(predicted_meet)
    return {
        "paired_tasks": len(pairs),
        "spearman": spearman(list(predicted), list(actual)),
        "mae_s": statistics.fmean(abs(p - a) for p, a in zip(predicted, actual)),
        "mean_error_s": statistics.fmean(a - p for p, a in zip(predicted, actual)),
        "deadline_agreement": sum(p == a for p, a in zip(predicted_meet, actual_meet)) / len(pairs),
        "broken_promises": (sum(p and not a for p, a in zip(predicted_meet, actual_meet)) / promised)
        if promised else 0.0,
    }


def run_one(config_path, seed, floor, budget_s, reference):
    config = load_config(config_path)
    config["seed"] = seed
    scenario = generate(config)
    policy = RecordingAlertPSAnneal(floor=floor, budget_s=budget_s)
    if reference == "engine":
        engine = Engine(scenario)
        result = engine.run(policy)
        finish = engine.finish
    else:
        from fogids.smokescreen_ifogsim import simulate_ifogsim
        result = simulate_ifogsim(scenario, policy, return_trace=True)
        finish = result.pop("ifogsim_finish")
    row = {
        "config": config["name"],
        "config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        "seed": seed,
        "policy": "ps-anneal-alerts",
        "floor": floor,
        "budget_s": budget_s,
        "reference": reference,
        "recording": f"Estimator.estimate on accepted decisions; {reference}.finish actual",
        "accepted_predictions": len(policy.finish_predictions),
        **fidelity(scenario, policy.finish_predictions, finish),
    }
    # Keep run quality alongside fidelity so the exact policy execution is evident.
    row.update({key: result[key] for key in ("objective", "missed_quiet", "missed_flood",
                                              "false_alert_rate", "dropped", "late")})
    return row


def half_width(values):
    values = [value for value in values if value is not None]
    if len(values) < 2:
        return 0.0
    return T95.get(len(values) - 1, 1.96) * statistics.stdev(values) / math.sqrt(len(values))


def fmt(values, digits):
    values = [value for value in values if value is not None]
    if not values:
        return "—"
    return f"{statistics.fmean(values):.{digits}f} +/- {half_width(values):.{digits}f}"


def write_summary(rows, output):
    rows = sorted(rows, key=lambda row: row["seed"])
    reference = rows[0]["reference"] if rows else "unknown"
    lines = [
        "# Full-smokescreen PS estimator fidelity",
        "",
        "Predictions are recorded at decision time for the decisions accepted by "
        f"`ps-anneal-alerts` and compared with `{reference}.finish`.  Lower MAE and a "
        "positive Spearman correlation indicate better latency-estimate fidelity; "
        "positive mean error means the estimator was optimistic.",
        "",
        "| Config | Seeds | Floor | Paired tasks | Spearman | MAE, ms | Mean error, ms | Deadline agreement | Broken promises |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_config = {}
    for row in rows:
        by_config.setdefault((row["config"], row["floor"]), []).append(row)
    for (config, floor), group in sorted(by_config.items()):
        lines.append(
            f"| {config} | {', '.join(str(row['seed']) for row in group)} | {floor:g} | "
            f"{statistics.fmean(row['paired_tasks'] for row in group):.0f} | "
            f"{fmt([row['spearman'] for row in group], 3)} | "
            f"{fmt([1000 * row['mae_s'] for row in group], 1)} | "
            f"{fmt([1000 * row['mean_error_s'] for row in group], 1)} | "
            f"{fmt([row['deadline_agreement'] for row in group], 3)} | "
            f"{fmt([row['broken_promises'] for row in group], 3)} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--floor", type=float, default=3.0)
    parser.add_argument("--budget-s", type=float, default=0.05)
    parser.add_argument("--reference", choices=("engine", "ifogsim"), default="engine")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.output is None:
        args.output = ROOT / "artifacts" / f"ps-fidelity-{args.reference}"
    args.output.mkdir(parents=True, exist_ok=True)
    output_path = args.output / "runs.jsonl"
    rows = []
    if args.resume and output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (row.get("config") == load_config(args.config)["name"]
                    and row.get("reference") == args.reference):
                rows.append(row)
    done = {row["seed"] for row in rows}
    # On a resume, append every completed seed rather than rewriting the complete
    # file.  A long simulation can be interrupted externally; append + fsync means
    # all earlier completed seeds remain valid JSONL in that situation.
    mode = "a" if args.resume else "w"
    with output_path.open(mode, encoding="utf-8") as handle:
        for seed in args.seeds:
            if seed in done:
                print(f"seed {seed}: kept", flush=True)
                continue
            row = run_one(args.config, seed, args.floor, args.budget_s, args.reference)
            rows.append(row)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            print(
                f"seed {seed}: pairs={row['paired_tasks']} Spearman={row['spearman']:.3f} "
                f"MAE={1000 * row['mae_s']:.1f} ms agreement={row['deadline_agreement']:.3f}",
                flush=True,
            )
    write_summary(rows, args.output)
    print((args.output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
