"""Run many training runs, at most N at a time, skipping any that already finished.

Usage:
    python scripts/run_experiments.py --parallel 10                 # all 80 main-study runs
    python scripts/run_experiments.py --parallel 10 --only hold25   # a subset (name filter)
    python scripts/run_experiments.py --dry-run                     # list what would run

Safe to stop and restart: a run counts as finished only once its final_eval.json exists, and an
unfinished run folder is moved to results/raw/_incomplete/ before that run is retried.
Logs: results/raw/run_logs/<run>.log. Start it with `caffeinate -i` on a Mac so it cannot sleep.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"


def planned_runs(only=None):
    runs = []
    for cfg in sorted((ROOT / "configs").glob("*.yaml")):
        c = yaml.safe_load(cfg.read_text())
        if only and only not in c["name"]:
            continue
        runs += [(cfg, c["name"], s) for s in c["seeds"]]
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--only", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    todo = [(cfg, n, s) for cfg, n, s in planned_runs(args.only)
            if not (RAW / f"{n}_s{s}" / "final_eval.json").exists()]
    print(f"{len(todo)} runs to do ({len(planned_runs(args.only)) - len(todo)} already finished)")
    if args.dry_run:
        for cfg, n, s in todo:
            print(f"  {n}_s{s}")
        return
    (RAW / "run_logs").mkdir(parents=True, exist_ok=True)
    running, failed, t0 = [], [], time.time()
    while todo or running:
        while todo and len(running) < args.parallel:
            cfg, n, s = todo.pop(0)
            d = RAW / f"{n}_s{s}"
            if d.exists():  # leftover from an interrupted attempt
                (RAW / "_incomplete").mkdir(exist_ok=True)
                shutil.move(str(d), str(RAW / "_incomplete" / f"{d.name}_{int(time.time())}"))
            log = open(RAW / "run_logs" / f"{n}_s{s}.log", "w")
            p = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(cfg),
                                  "--seed", str(s)], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            running.append((p, f"{n}_s{s}", log))
            print(f"[{(time.time() - t0) / 60:6.1f} min] started {n}_s{s}", flush=True)
        time.sleep(10)
        for item in running[:]:
            p, name, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                ok = p.returncode == 0 and (RAW / name / "final_eval.json").exists()
                if not ok:
                    failed.append(name)
                print(f"[{(time.time() - t0) / 60:6.1f} min] {'finished' if ok else 'FAILED'} {name} "
                      f"({len(todo)} queued, {len(running)} running)", flush=True)
    print(f"All done in {(time.time() - t0) / 3600:.1f} h. Failed: {failed or 'none'}")
    if failed:
        print("Rerun the same command to retry only the failed runs; see results/raw/run_logs/ for errors.")


if __name__ == "__main__":
    main()
