"""Public multi-objective checks for the token bucket planner.

Each check replays an arrival stream and compares the decisions with the smooth
reference limiter, so quality is the agreement rate.  The serialized settings
must stay within ``SIZE_MAX`` bytes.  Storing the raw arrival streams is exact
but far too large; one global bucket for every route fits easily but misjudges
routes whose cap is far from the default.  Both goals are asserted together.
"""

from __future__ import annotations

import random

from bucketflow import deserialize, fit, score, serialize

QUALITY_MIN = 0.9
SIZE_MAX = 160
ROUTES = 16


def reference(caps, queries):
    """The smooth limiter: one token of burst and the route cap per second."""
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


def make_workload(seed, arrivals=40, window=2500):
    """Deterministic per route caps, arrival streams and replay questions."""
    rng = random.Random(seed)
    samples = []
    caps = {}
    for index in range(ROUTES):
        name = "r-%02d" % (index + 1)
        cap = 2 + (index * 3 + seed) % 11
        caps[name] = cap
        stamps = sorted(rng.randrange(0, window) for _ in range(arrivals))
        samples.append({"route": name, "cap": cap, "arrivals": stamps})
    queries = []
    for index in range(ROUTES):
        name = "r-%02d" % (index + 1)
        stamps = sorted(rng.randrange(0, window) for _ in range(max(8, arrivals // 2)))
        for stamp in stamps:
            queries.append({"route": name, "t": stamp})
    queries.sort(key=lambda row: (row["t"], row["route"]))
    return {"samples": samples, "queries": queries, "caps": caps, "truth": reference(caps, queries)}


def quality_of(preds, truth):
    hits = sum(1 for pred, real in zip(preds, truth) if bool(pred) == bool(real))
    return hits / float(len(truth))


def build(seed, arrivals=40, window=2500):
    workload = make_workload(seed, arrivals, window)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, bool) for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, arrivals=40, window=2500):
    quality, size = build(seed, arrivals, window)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 31, "arrivals": 40},
    "dense": {"seed": 32, "arrivals": 64},
    "sparse": {"seed": 33, "arrivals": 28, "window": 2000},
    "short_window": {"seed": 34, "arrivals": 36, "window": 1600},
    "long_window": {"seed": 35, "arrivals": 90, "window": 4000},
}


def test_baseline_caps():
    assert_balanced(**CASES["baseline"])


def test_dense_arrivals():
    assert_balanced(**CASES["dense"])


def test_sparse_arrivals():
    assert_balanced(**CASES["sparse"])


def test_short_window():
    assert_balanced(**CASES["short_window"])


def test_long_window():
    assert_balanced(**CASES["long_window"])