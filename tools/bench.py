"""Benchmark the current limiter plan at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bucketflow import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.9
SIZE_MAX = 160


def reference(caps, queries):
    state = {}
    decisions = []
    for row in queries:
        name = row["route"]
        moment = row["t"]
        cap = caps[name]
        tokens, last = state.get(name, (1000, moment))
        tokens = min(1000, tokens + cap * (moment - last))
        allowed = tokens >= 1000
        if allowed:
            tokens -= 1000
        state[name] = (tokens, moment)
        decisions.append(allowed)
    return decisions


def make_workload(scale):
    routes = 6 if scale == "small" else 16
    rng = random.Random(20261119)
    samples = []
    caps = {}
    for index in range(routes):
        name = "r-%02d" % (index + 1)
        cap = 6 if scale == "small" else 2 + (index * 3) % 11
        caps[name] = cap
        stamps = sorted(rng.randrange(0, 2500) for _ in range(40))
        samples.append({"route": name, "cap": cap, "arrivals": stamps})
    queries = []
    for index in range(routes):
        name = "r-%02d" % (index + 1)
        for stamp in sorted(rng.randrange(0, 2500) for _ in range(24)):
            queries.append({"route": name, "t": stamp})
    queries.sort(key=lambda row: (row["t"], row["route"]))
    return {"samples": samples, "queries": queries, "truth": reference(caps, queries)}


def quality_of(preds, truth):
    hits = sum(1 for pred, real in zip(preds, truth) if bool(pred) == bool(real))
    return hits / float(len(truth))


def main(argv=None):
    parser = argparse.ArgumentParser(description="limiter plan benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s routes=%d queries=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len(workload["samples"]),
            len(workload["queries"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())