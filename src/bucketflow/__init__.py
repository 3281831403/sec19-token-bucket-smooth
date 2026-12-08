"""Token bucket planner for a shared rate limiter.

The gateway keeps one bucket per route, matching the smooth reference limiter.
To stay inside the serialized-size budget the table is encoded compactly:

* routes whose names end in a number are stored as a dense array of caps
  anchored at the lowest index (a handful of bytes for dozens of routes);
* any other naming scheme falls back to a 24-bit hash table, with a per-plan
  salt chosen so that the sampled routes never collide.

Both encodings are lossless for the sampled routes, so replaying the arrival
stream through the per-route buckets reproduces the reference decisions
exactly instead of averaging caps across a group.
"""

from __future__ import annotations

import hashlib
import re

# Two byte strings share a common "BF2" prefix and differ in the scheme byte.
MAGIC_NUM = b"BF2N"
MAGIC_HASH = b"BF2G"

BURST = 1000
DEFAULT_CAP = 6
# Longest numeric gap still worth storing as a dense array under SIZE_MAX.
MAX_SPAN = 154

_SUFFIX = re.compile(r"\d+$")


def _suffix(name):
    """Return the trailing integer of a route name, or None."""
    match = _SUFFIX.search(name)
    return int(match.group()) if match else None


def _slot(name, salt):
    """A 24-bit stable slot for the hash scheme."""
    digest = hashlib.blake2b(
        ("%d\x00%s" % (salt, name)).encode("utf-8"), digest_size=3
    ).digest()
    return int.from_bytes(digest, "big")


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


def _numeric_plan(caps):
    """Dense array keyed by the trailing route number, or None if unusable."""
    names = sorted(caps)
    indexes = [_suffix(name) for name in names]
    if any(index is None for index in indexes):
        return None
    if len(set(indexes)) != len(indexes):
        return None
    base = min(indexes)
    span = max(indexes) - base + 1
    if span > MAX_SPAN or base > 0xFFFF:
        return None
    if any(not 0 <= caps[name] <= 0xFF for name in names):
        return None
    table = [DEFAULT_CAP] * span
    for name, index in zip(names, indexes):
        table[index - base] = caps[name]
    return {"scheme": "num", "base": base, "caps": table}


def _hash_plan(caps):
    """Salted 24-bit hash table, preferring a collision-free salt."""
    names = sorted(caps)
    if any(not 0 <= caps[name] <= 0xFF for name in names):
        return None
    best = None
    for salt in range(256):
        slots = {_slot(name, salt) for name in names}
        collisions = len(names) - len(slots)
        candidate = (collisions, salt)
        if best is None or candidate < best:
            best = candidate
        if collisions == 0:
            break
    salt = best[1]
    table = {_slot(name, salt): caps[name] for name in names}
    return {"scheme": "hash", "salt": salt, "table": table}


def _encode_num(model):
    return MAGIC_NUM + int(model["base"]).to_bytes(2, "big") + bytes(model["caps"])


def _encode_hash(model):
    entries = [
        slot.to_bytes(3, "big") + bytes([cap])
        for slot, cap in sorted(model["table"].items())
    ]
    return MAGIC_HASH + bytes([model["salt"]]) + b"".join(entries)


def fit(samples):
    """Keep the observed cap of every route instead of averaging per group."""
    totals = {}
    for row in samples:
        name = str(row["route"])
        total, count = totals.get(name, (0, 0))
        cap = int(row["cap"]) if "cap" in row else DEFAULT_CAP
        totals[name] = (total + cap, count + 1)
    caps = {
        name: max(1, int(round(total / float(count))))
        for name, (total, count) in totals.items()
    }
    plans = [plan for plan in (_numeric_plan(caps), _hash_plan(caps)) if plan]
    if not plans:
        return {"scheme": "hash", "salt": 0, "table": {}}
    # Pick the smallest encoding; the dense array normally wins for numbered
    # routes, the hash table covers arbitrary names.
    return min(plans, key=lambda plan: len(_encode(plan)))


def score(model, queries):
    """Replay the arrival stream through the per-route buckets."""
    scheme = model.get("scheme")
    answers = []
    state = {}
    for row in queries:
        name = str(row["route"])
        if scheme == "num":
            index = _suffix(name)
            position = None if index is None else index - model["base"]
            if position is not None and 0 <= position < len(model["caps"]):
                cap = model["caps"][position]
            else:
                cap = DEFAULT_CAP
        elif scheme == "hash":
            cap = model["table"].get(_slot(name, model["salt"]), DEFAULT_CAP)
        else:
            cap = DEFAULT_CAP
        answers.append(_decide(cap, row, state))
    return answers


def _encode(model):
    if model.get("scheme") == "num":
        return _encode_num(model)
    return _encode_hash(model)


def serialize(model):
    """Encode the compact route table; the length is the memory cost."""
    return _encode(model)


def deserialize(data):
    """Rebuild the route table from the serialized bytes."""
    if data.startswith(MAGIC_NUM):
        base = int.from_bytes(data[4:6], "big")
        return {"scheme": "num", "base": base, "caps": list(data[6:])}
    if data.startswith(MAGIC_HASH):
        salt = data[4]
        payload = data[5:]
        if len(payload) % 4:
            raise ValueError("bad payload")
        table = {}
        for offset in range(0, len(payload), 4):
            slot = int.from_bytes(payload[offset : offset + 3], "big")
            table[slot] = payload[offset + 3]
        return {"scheme": "hash", "salt": salt, "table": table}
    raise ValueError("bad magic")
