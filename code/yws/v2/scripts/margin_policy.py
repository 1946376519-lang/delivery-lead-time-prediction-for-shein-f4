"""Choose carrier margins using only complete, predeclared batches at the decision time."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pandas as pd


DEFAULT = (0.02, 0.01)  # target 92% on time, at most 2% severely late
SCHEMA = "v2-forward-carrier-margins/1"


def _time(value):
    t = pd.Timestamp(value)
    if pd.isna(t):
        raise ValueError("missing cutoff/start")
    return t


@dataclass(frozen=True)
class BatchVisibility:
    end: pd.Timestamp
    total: int
    signed: int
    last_sign: pd.Timestamp

    def ready(self, cutoff):
        # The project uses sign_time < cutoff throughout. A timestamp equal
        # to the model freeze time is not counted as previously available.
        return self.end <= cutoff and 0 < self.total == self.signed and self.last_sign < cutoff


def batch_visibility(df, start, days):
    """Pass ALL train rows, including unsigned parcels. Payment interval is [start,end)."""
    if days <= 0:
        raise ValueError("payment interval must be positive")
    start = _time(start)
    end = start + pd.Timedelta(days=days)
    signs = df.loc[(df.pay_time >= start) & (df.pay_time < end), "sign_time"]
    return BatchVisibility(end, len(signs), int(signs.count()), signs.max())


def _part(pair):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError("invalid margin pair")
    a, b = map(float, pair)
    if not (0 <= a <= 0.1000000001 and 0 <= b <= 0.03):
        raise ValueError("margin would give an invalid probability target")
    return a, b


def _choose(names, carriers, grid, get_costs):
    if len(set(names)) != len(names):
        raise ValueError("duplicate predeclared window")
    grid = [_part(pair) for pair in grid]
    if not grid:
        raise ValueError("empty margin grid")
    costs = [get_costs(name) for name in names]
    picks = {}
    for k in carriers:
        rows = [table[k] for table in costs if k in table]
        if not rows:
            picks[str(k)] = DEFAULT
            continue
        if any(p not in row or not isfinite(row[p]) for row in rows for p in grid):
            raise ValueError(f"incomplete/non-finite margin costs for {k}")
        # Ties follow predeclared grid order (same rule as the original code).
        picks[str(k)] = min(grid, key=lambda p: sum(row[p] for row in rows))
    return picks


class _ForwardPicks(dict):
    def __init__(self, picks, cutoff, used):
        super().__init__(picks)
        self.cutoff = _time(cutoff).isoformat()
        self.used = tuple(used)


def choose_forward(cutoff, allowed_names, visibility, carriers, grid, get_costs):
    """Return (per-carrier pairs, used names). No cost/label reads for unready batches."""
    cutoff = _time(cutoff)
    used = [n for n in allowed_names if visibility[n].ready(cutoff)]
    return _ForwardPicks(_choose(used, carriers, grid, get_costs), cutoff, used), used


def choose_offline(allowed_names, carriers, grid, get_costs):
    """Retrospective reference ONLY; deliberately returns no persistable forward record."""
    used = list(allowed_names)
    return _choose(used, carriers, grid, get_costs), used


def _identity(cutoff, fingerprint):
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
        raise ValueError("expected SHA-256 of model configuration, code and input data")
    return dict(schema=SCHEMA, mode="forward", cutoff=_time(cutoff).isoformat(),
                fingerprint=fingerprint, policy_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def save_forward(path, pick, used, cutoff, fingerprint):
    """Write only selections produced for this cutoff by choose_forward."""
    meta = _identity(cutoff, fingerprint)
    if (not isinstance(pick, _ForwardPicks) or pick.cutoff != meta["cutoff"]
            or pick.used != tuple(used)):
        raise ValueError("cannot store offline margins, or forward margins from another decision")
    obj = dict(**meta, used=list(used), margins={k: _part(p) for k, p in pick.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf8", delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, sort_keys=True)
    os.replace(f.name, path)


def load_forward(path, cutoff, fingerprint):
    """Reject legacy, offline, different-cutoff or different-model artifacts; no automatic fallback."""
    obj = json.loads(Path(path).read_text(encoding="utf8"))
    if not isinstance(obj, dict) or any(obj.get(k) != v for k, v in _identity(cutoff, fingerprint).items()):
        raise ValueError("incompatible margin cache; regenerate the forward selection")
    used = obj.get("used")
    if (not isinstance(used, list) or not all(isinstance(k, str) for k in used)
            or len(set(used)) != len(used) or not isinstance(obj.get("margins"), dict)):
        raise ValueError("invalid forward margin record")
    return _ForwardPicks({k: _part(p) for k, p in obj["margins"].items()}, cutoff, used), used
