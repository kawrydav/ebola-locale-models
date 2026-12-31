"""Chances for health zones without recent cases: a first case in untouched zones, and a return in zones that have been quiet for 10 weeks.

Ebola travels with people, so the weekly rate depends on the cases in other zones and how strongly they are connected. Everything is learned
from what was known at the release. After a first or returning case, a zone follows the first weeks of an earlier one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import WEEK, Places, closed

USUAL = np.array([.32, .79, .93, .97, .98, .99, .99, 1, 1, 1])   # share of cases known by age of the week
WEEKS = 9          # 5 closed weeks and 4 from the reference week on
HALF_LIFE = 3      # weeks; how often new zones appear is learned mostly from recent weeks, where they appear from the whole outbreak
REST, QUIET = 4, 10


def known_share(cube: dict, release: pd.Timestamp) -> np.ndarray:
    """USUAL, corrected by how the hub's last three releases grew."""
    old, now, got = [r for r in sorted(cube) if r < release][-3:], cube[release]["CD"], []
    if len(old) < 2:
        return USUAL
    for r in old:
        k = round((closed(release) - closed(r)).days / 7)
        if k:
            at = [closed(r) - a * WEEK for a in range(10)]
            got.append(cube[r]["CD"].reindex(at).to_numpy() / now.reindex(at).to_numpy() * USUAL[np.minimum(np.arange(10) + k, 9)])
    return np.clip(np.nanmean(got + [USUAL], 0), .05, 1)


def _start(cube, release, places):
    """Cases by week and zone, the share known, and the completed level (mean of up to 3 weeks)."""
    a = cube[release].reindex(columns=places.zones).fillna(0.0).loc[:closed(release)].to_numpy()
    s = known_share(cube, release)
    c = np.ones(len(a))
    c[-10:] = s[::-1]
    full = a / c[:, None]
    return a, s, c, np.stack([full[max(i - 2, 0):i + 1].mean(0) for i in range(len(a))])


def _fit(A, y, o, b0):
    """Poisson regression with offset o, pulled to b0 as if by one case."""
    b = b0.copy()
    for _ in range(25):
        m = np.exp((o + A @ b).clip(-20, 3))
        b = b + np.linalg.solve((A * m[:, None]).T @ A + np.eye(len(b)), A.T @ (y - m) - (b - b0)).clip(-1, 1)
    return b


def _simulate(rate, s, donors, rng, many):
    """(many, zones, 9) paths: a start in some week with the chance 1 - exp(-rate), then the weeks of a random earlier case."""
    hidden = np.r_[1 - s[[4, 3, 2, 1, 0]], np.ones(4)]   # in closed weeks, only cases not yet reported are possible
    start = rng.random((many, len(rate), WEEKS)) < 1 - np.exp(-rate[None, :, None] * hidden)
    x = np.zeros((many, len(rate), WEEKS), np.int32)
    first = start.argmax(2)
    m, z = np.nonzero(start.any(2))
    d = donors[rng.integers(len(donors), size=len(m))]
    for h in range(WEEKS):
        k = h - first[m, z]
        v = np.where(k >= 0, d[np.arange(len(d)), np.maximum(k, 0)], 0)
        x[m, z, h] = np.where(k == 0, np.maximum(v, 1), v)
    return x


def _after(a, i, j):
    return np.r_[a[i:i + WEEKS, j], np.zeros(WEEKS)][:WEEKS]


def untouched(cube: dict, release: pd.Timestamp, places: Places, rng, many: int = 4000) -> dict[str, np.ndarray]:
    a, s, c, L = _start(cube, release, places)
    n, seen, prov = len(a), np.cumsum(a, 0) > 0, places.province
    F = [np.log(L @ places.road.T + 1e-2), np.log(L @ places.moves.T + 1e-5), np.repeat(np.log(places.people)[None], n, 0)]
    I, J = np.array([(i, j) for i in range(6, n) for j in np.flatnonzero(~seen[i - 1])]).T
    y, o = (a[I, J] > 0).astype(float), np.log(c[I])
    X = np.column_stack([f[I - 1, J] for f in F])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = np.column_stack([np.ones(len(I)), (X - mu) / sd])
    b = _fit(A, y, o, np.r_[np.log(y.sum() / len(y) + 1e-6), 0, 0, 0])
    m = np.exp((o + A @ b).clip(-20, 3))
    # Places differ in ways travel does not show: each province's first cases so far against what travel suggested, both + 2
    got, thought = (pd.Series(v).groupby(prov[J]).sum() for v in (y, m))
    own = pd.Series(prov).map((got + 2) / (thought + 2)).fillna(1).to_numpy()
    w = .5 ** ((n - 1 - I) / HALF_LIFE)
    often = ((w * y).sum() + 1) / ((w * m * own[J]).sum() + 1)
    j = np.flatnonzero(~seen[-1])
    X = np.column_stack([f[-1, j] for f in F])
    rate = (np.exp(np.column_stack([np.ones(len(j)), (X - mu) / sd]) @ b) * often * own[j]).clip(max=.5)
    z = np.flatnonzero(seen[-1])
    first = np.array([np.argmax(a[:, k] > 0) for k in z])
    donors = np.array([_after(a, i, k) for i, k in zip(first, z) if n - 26 <= i <= n - 5] or [np.eye(1, WEEKS)[0]])
    x = _simulate(rate, s, donors, rng, many)
    return {places.zones[k]: x[:, i] for i, k in enumerate(j)}


def returning(cube: dict, release: pd.Timestamp, places: Places, rng, many: int = 4000) -> dict[str, np.ndarray]:
    a, s, c, L = _start(cube, release, places)
    n, cum, rest, g = len(a), np.cumsum(a, 0), np.zeros(a.shape), np.zeros(a.shape[1])
    for i in range(n):
        g = np.where(a[i] > 0, 0, g + 1)
        rest[i] = g
    pairs = [(i, j) for i in range(6, n) for j in np.flatnonzero((cum[i - 1] > 0) & (rest[i - 1] >= REST))]
    J = np.flatnonzero((cum[-1] > 0) & (rest[-1] >= QUIET))
    if len(pairs) < 20 or not len(J):
        return {}
    F = [np.log(rest + 1), np.log(L @ places.road.T + 1e-2)]
    I, Q = np.array(pairs).T
    y, o = (a[I, Q] > 0).astype(float), np.log(c[I])
    X = np.column_stack([f[I - 1, Q] for f in F])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    b = _fit(np.column_stack([np.ones(len(I)), (X - mu) / sd]), y, o, np.r_[np.log((y.sum() + .5) / (c[I].sum() + 5)), 0, 0])
    X = np.column_stack([f[-1, J] for f in F])
    rate = np.exp(np.column_stack([np.ones(len(J)), (X - mu) / sd]) @ b).clip(max=.5)
    donors = [_after(a, i, j) for i, j in zip(I, Q) if a[i, j] > 0 and i <= n - 5]
    x = _simulate(rate, s, np.array(donors) if len(donors) >= 3 else np.eye(1, WEEKS), rng, many)
    return {places.zones[k]: x[:, i] for i, k in enumerate(J)}
