"""Read-only readiness checks. Never print account or session identifiers."""
import argparse
import asyncio
import json
from datetime import datetime, timezone, timedelta
from ...config import ROOT, RUNS_DIR
from ...judges import codex, JudgeError

TRAIN = {"commerce": "study-recite2-long", "openbot": "study-recite-ob-long"}
JUDGE = "codex:gpt-6.1-terra"
START = datetime(2026, 12, 11, 21, tzinfo=timezone.utc)


def checkpoints(cb):
    path = RUNS_DIR / "train" / TRAIN[cb] / cb / "checkpoints.jsonl"
    return json.loads(path.read_text().splitlines()[-1])


def check_service(required=None):
    import logging
    import tinker
    from dotenv import load_dotenv

    logging.disable(logging.WARNING)
    load_dotenv(ROOT / ".env")
    rest = tinker.RestClient()
    rows = rest.list_user_checkpoints(limit=100).result(timeout=60).checkpoints
    index = {row.tinker_path: row for row in rows}
    total = sum(c.size_bytes or 0 for c in rows)
    print(f"{len(rows)} checkpoints, {total/2**30:.2f} GiB ({total/1e9:.3f} GB)", flush=True)
    if required is None:
        required = {name: checkpoints(name) for name in TRAIN}
    for name, record in required.items():
        for k in ("sampler", "state"):
            info = index.get(record[k])
            print(name, k, "missing" if not info else
                  f"available, {(info.size_bytes or 0)/1e9:.3f} GB, expires {info.expires_at}", flush=True)
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    usage = tinker.AdminClient().get_billing_usage(START, end).result(timeout=60)
    print("Hourly estimate from 21:00 UTC, includes pre-run activity, excludes unpriced events",
          round(sum(d.estimated_cost_usd or 0 for d in usage.data), 4),
          "unpriced", sum(d.estimated_cost_usd is None for d in usage.data))


async def check_judge():
    try:
        answer, stats = await codex("Score a toy answer. The question is two plus three. The answer is five. "
                                    "Return 1 if correct or 0 if wrong. Use no commands or files.",
                                    {"type": "object", "properties": {"score": {"type": "integer"}},
                                     "required": ["score"], "additionalProperties": False},
                                    JUDGE.split(":")[1], timeout=90)
        assert json.loads(answer)["score"] == 1 and not stats.get("commands")
        print("Terra ready", stats)
    except JudgeError as exc:
        msg = str(exc)
        print("judge unavailable", [s for s in ("limit", "not supported", "sandbox", "denied", "login",
              "auth", "stream", "connect", "model", "no answer", "error", "retry") if s in msg.lower()])
        raise SystemExit(1) from None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("service", choices=("tinker", "judge"))
    args = p.parse_args()
    try:
        if args.service == "tinker":
            check_service()
        else:
            asyncio.run(check_judge())
    except Exception as ex:
        print(type(ex).__name__, getattr(ex, "status_code", None),
              str(ex)[:120] if isinstance(ex, (TypeError, AttributeError, ImportError)) else "")
        raise SystemExit(1) from None
