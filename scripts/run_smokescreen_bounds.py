"""Save reproducible lower bounds for one full smokescreen configuration.

The two bounds answer different questions and are therefore kept as separate
records in one provenance-bearing JSON file.  A completed fluid result is written
before the PS-window MILPs begin, so it survives interruption of the latter.

Example:
    python scripts/run_smokescreen_bounds.py \
        --config configs/ids-place-smokescreen-x3.json --seed 2 \
        --ps-time-limit-s 10
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fogids.generator import load_config  # noqa: E402
from fogids.smokescreen import fluid_bound, generate  # noqa: E402
from fogids.smokescreen_bound import ps_window_bound  # noqa: E402


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def calculate(label, function):
    started = time.perf_counter()
    result = function()
    return {
        "label": label,
        "wall_seconds": time.perf_counter() - started,
        "result": {key: float(value) if isinstance(value, float) else value for key, value in result.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--scope", choices=("fog", "gateway"), default="fog")
    parser.add_argument("--ps-time-limit-s", type=float, default=10.0)
    parser.add_argument("--only", choices=("both", "fluid", "ps-window"), default="both")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "bounds-smokescreen")
    parser.add_argument("--resume", action="store_true", help="Keep a matching saved bound instead of recomputing it")
    args = parser.parse_args()

    import scipy

    config_bytes = args.config.read_bytes()
    config = load_config(args.config)
    config["seed"] = args.seed
    scenario = generate(config)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{config['name']}-seed-{args.seed}.json"
    payload = {
        "schema": "smokescreen-bound-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": git_revision(),
        "config_path": str(args.config).replace("\\", "/"),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "config_name": config["name"],
        "seed": args.seed,
        "python": sys.version,
        "scipy_version": scipy.__version__,
        "fluid_scope": args.scope,
        "ps_window_time_limit_s": args.ps_time_limit_s,
        "bounds": {},
    }
    # ``fluid`` and ``ps-window`` are normally run separately because the latter
    # can take much longer.  Preserve a matching earlier result instead of making
    # the second invocation overwrite the first one.
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
        same_instance = (
            previous.get("config_sha256") == payload["config_sha256"]
            and previous.get("seed") == payload["seed"]
            and previous.get("config_name") == payload["config_name"]
        )
        if same_instance:
            payload["created_utc"] = previous.get("created_utc", payload["created_utc"])
            payload["bounds"] = previous.get("bounds", {})
            # ``--only ps-window`` does not recompute the fluid relaxation.  Retain
            # the scope of the already saved fluid result instead of replacing it
            # with the parser default of the later invocation.
            if "fluid" in payload["bounds"]:
                payload["fluid_scope"] = previous.get("fluid_scope", payload["fluid_scope"])

    have_fluid = "fluid" in payload["bounds"]
    have_ps_window = "ps_window" in payload["bounds"]
    if args.only in ("both", "fluid") and not (args.resume and have_fluid):
        payload["bounds"]["fluid"] = calculate(
            "fluid_bound", lambda: fluid_bound(scenario, scope=args.scope)
        )
        write_json(path, payload)
        print(json.dumps(payload["bounds"]["fluid"], indent=2), flush=True)
    elif args.only in ("both", "fluid"):
        print("Keeping saved fluid bound (--resume)", flush=True)
    if args.only in ("both", "ps-window") and not (args.resume and have_ps_window):
        payload["bounds"]["ps_window"] = calculate(
            "ps_window_bound", lambda: ps_window_bound(
                scenario, time_limit_s=args.ps_time_limit_s, verbose=True
            )
        )
        write_json(path, payload)
        print(json.dumps(payload["bounds"]["ps_window"], indent=2), flush=True)
    elif args.only in ("both", "ps-window"):
        print("Keeping saved PS-window bound (--resume)", flush=True)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
