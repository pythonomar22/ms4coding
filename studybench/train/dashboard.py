"""A live dashboard of the training runs: Trackio, local only (a SQLite file under ~/.cache; nothing leaves the machine).

Follows runs/train/<run>/<codebase>/{metrics,watch,alarms}.jsonl and mirrors new rows into the Trackio project
`studybench-opsd`: one Trackio run per training run and codebase, step metrics under `train/`, the watch tasks under
`watch/student/` and `watch/teacher/`, alarms as Trackio alerts. The training loop does not depend on it; a restarted
follower resumes where it stopped (dashboard-mirrored.json in each run directory).
usage: ./run.sh train-dashboard [--once] [--port 7860]
"""
import argparse
import json
import math
import threading
import time

import trackio

from ..config import ROOT

PROJECT = "studybench-opsd"
BASE = ROOT / "runs" / "train"
STATE = "dashboard-mirrored.json"


def numbers(row: dict, prefix: str) -> dict:
    return {f"{prefix}/{k}": float(v) for k, v in row.items()
            if k != "step" and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


class Follower:
    def __init__(self):
        self.runs = {}

    def sync(self):
        for d in sorted({p.parent for p in BASE.glob("*/*/*.jsonl")}):
            if d not in self.runs:
                cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
                run = trackio.init(project=PROJECT, name=f"{d.parent.name}/{d.name}", group=d.parent.name, config=cfg,
                                   resume="allow", embed=False)
                state = json.loads((d / STATE).read_text()) if (d / STATE).exists() else {}
                self.runs[d] = (run, state)
            run, state = self.runs[d]
            for file in ("metrics.jsonl", "watch.jsonl", "alarms.jsonl"):
                lines = (d / file).read_text().splitlines() if (d / file).exists() else []
                for line in lines[state.get(file, 0):]:
                    row = json.loads(line)
                    if file == "metrics.jsonl":
                        run.log(numbers(row, "train"), step=row["step"])
                    elif file == "watch.jsonl":
                        run.log(numbers(row, f"watch/{row.get('who', 'student')}"), step=row["step"])
                    else:
                        run.alert(title=f"alarm at step {row['step']}", text="; ".join(row["reasons"]),
                                  level=trackio.AlertLevel.ERROR)
                state[file] = len(lines)
            (d / STATE).write_text(json.dumps(state))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--once", action="store_true", help="mirror what exists and exit, without serving the dashboard")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--every", type=float, default=10.0, help="seconds between scans")
    a = p.parse_args()
    follower = Follower()
    follower.sync()
    if not a.once:
        def loop():
            while True:
                time.sleep(a.every)
                follower.sync()
        threading.Thread(target=loop, daemon=True).start()
        trackio.show(project=PROJECT, open_browser=True, block_thread=True, server_port=a.port, host="127.0.0.1")
