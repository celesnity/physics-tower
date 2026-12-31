"""Which other recordings of a folder may stand beside a window, and which piece of them.

A recording of the same machine is experience; one that shares rows with the window is the
answer. ``shared_rows`` finds recordings with common rows, whatever the folder says about them.
"""

import numpy as np

RUN = 8  # equal changes in a row that make two recordings share rows


def row_marks(states: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Return one number per row ``(T,)`` that is equal for equal rows (missing equals missing)."""
    x = np.concatenate([states[: len(controls)], controls], -1).astype(np.float32) + 0.0  # -0 = 0
    bits = np.where(np.isnan(x), np.float32(np.nan), x).astype(np.float32).view(np.uint32)
    odd = np.random.default_rng(0).integers(1, 2**63, x.shape[1], dtype=np.uint64) | np.uint64(1)
    with np.errstate(over="ignore"):
        h = (bits.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) * odd
        return ((h ^ (h >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)).sum(1, dtype=np.uint64)


def runs(marks: np.ndarray, run: int = RUN) -> np.ndarray:
    """Return one number per ``run`` changes in a row: the values and how long each one stood.

    Counted in changes, not rows: a machine at rest gives equal rows without a common past.
    """
    at = np.flatnonzero(marks[1:] != marks[:-1]) + 1
    if len(at) < run:
        return np.empty(0, np.uint64)
    stood = np.diff(at, prepend=at[0]).astype(np.uint64)
    out = np.zeros(len(at) - run + 1, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(run):
            part = marks[at] * np.uint64(0x94D049BB133111EB) + (stood * np.uint64(0xD6E8FEB86659FD93) if k else np.uint64(0))  # fmt: skip
            part = part[k : len(part) - run + 1 + k]
            out = (out ^ (out >> np.uint64(31))) * np.uint64(0x9E3779B97F4A7C15) + part
    return out


def shared_rows(states: np.ndarray, controls: np.ndarray, run: int = RUN) -> np.ndarray:
    """Return ``(E, E)`` bool: the two recordings have ``run`` changes in a row in common."""
    n = len(states)
    parts = [np.unique(runs(row_marks(states[e], controls[e]), run)) for e in range(n)]
    own = np.repeat(np.arange(n), [len(p) for p in parts])
    marks = np.concatenate(parts) if parts else np.empty(0, np.uint64)
    order = np.argsort(marks, kind="stable")
    marks, own = marks[order], own[order]
    out = np.eye(n, dtype=bool)
    edge = np.flatnonzero(np.diff(marks, prepend=marks[:1] + np.uint64(1))) if len(marks) else []
    size = np.diff(np.append(edge, len(marks)))
    for i in np.flatnonzero(size > 1):
        who = own[edge[i] : edge[i] + size[i]]
        out[np.ix_(who, who)] = True
    return out


class Kin:
    """Which recordings of a folder may be experience for a recording.

    ``machine``: number of the machine per recording, -1: not known, never experience. ``line``
    and ``at``: the log a recording was cut from and its first row there, in rows of the folder;
    recordings of one log do not overlap and only earlier ones count. ``clash``: pairs that share
    rows. ``pair``: the twin of every recording. ``find``: called once, on first use, for
    ``(machine, clash, pair)`` of a folder that is only read then.
    """

    def __init__(self, machine, steps, line=None, at=None, clash=(), pair=None, find=None) -> None:  # noqa: ANN001, PLR0913
        """Take the facts of one split of a folder."""
        self.machine, self.steps, self.find = np.asarray(machine), steps, find
        self.line = None if line is None else np.asarray(line)
        self.at = None if at is None else np.asarray(at, np.float64)
        self.set(clash, pair)

    def set(self, clash, pair) -> None:  # noqa: ANN001
        """Keep pairs with common rows, in both directions, and the twins."""
        self.clash: dict[int, list[int]] = {}
        for a, b in clash:
            self.clash.setdefault(int(a), []).append(int(b))
            self.clash.setdefault(int(b), []).append(int(a))
        self.pair = None if pair is None else np.asarray(pair)

    def others(self, e: int) -> np.ndarray:
        """Return ``(E,)`` bool: the recordings that may stand beside recording ``e``."""
        if self.find is not None:
            machine, *rest = self.find()
            self.machine = np.asarray(machine)
            self.set(*rest)
            self.find = None
        ok = (self.machine == self.machine[e]) & (self.machine >= 0)
        if self.line is not None:
            ok &= (self.line != self.line[e]) | (self.at + self.steps <= self.at[e])
        if self.pair is not None:
            ok &= self.pair != e
            if self.pair[e] >= 0:
                ok[self.pair[e]] = False
        ok[self.clash.get(e, [])] = False
        ok[e] = False
        return ok

    def any(self) -> bool:
        """Tell whether some recording has experience."""
        return any(self.others(e).any() for e in range(len(self.machine)))
