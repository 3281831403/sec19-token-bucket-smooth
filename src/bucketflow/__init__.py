"""Token bucket planner for a shared rate limiter.

The plan keeps one bucket setting per route group so the gateway table stays a
fixed size.  Routes are spread over the groups by name.
"""

from __future__ import annotations

import hashlib

HEADER = "BK1\n"
BURST = 1000
GROUPS = 3


def _group(route):
    digest = hashlib.sha256(route.encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % GROUPS


def _decide(cap, row, state):
    name = str(row["route"])
    moment = int(row["t"])
    tokens, last = state.get(name, (BURST, moment))
    tokens = min(BURST, tokens + cap * (moment - last))
    if tokens >= 1000:
        tokens -= 1000
        allowed = True
    else:
        allowed = False
    state[name] = (tokens, moment)
    return allowed


def fit(samples):
    """Average the observed caps inside each route group."""
    totals = {}
    for row in samples:
        group = _group(str(row["route"]))
        total, count = totals.get(group, (0, 0))
        totals[group] = (total + int(row["cap"]), count + 1)
    caps = {}
    for group, (total, count) in totals.items():
        caps[group] = max(1, int(round(total / float(count))))
    return {"caps": caps}


def score(model, queries):
    """Replay the arrival stream through the group buckets."""
    caps = model["caps"]
    state = {}
    answers = []
    for row in queries:
        cap = caps.get(_group(str(row["route"])), 6)
        answers.append(_decide(cap, row, state))
    return answers


def serialize(model):
    """Encode one cap per group; the length is the memory cost."""
    lines = ["%d:%d" % (group, cap) for group, cap in sorted(model["caps"].items())]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the caps from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "BK1":
        raise ValueError("bad magic")
    caps = {}
    for line in lines[1:]:
        if not line:
            continue
        group, cap = line.split(":")
        caps[int(group)] = int(cap)
    return {"caps": caps}