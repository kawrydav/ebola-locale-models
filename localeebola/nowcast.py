"""How many cases will the recent weeks have in the end? Cases are counted by week of symptom onset and reported days or weeks later."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PROVINCES, WEEK, closed

NEWEST = 10   # weeks that are completed
AGES = 10     # ages, in weeks since the week closed, with their own share of known cases
LAG = 2       # days between a report and the hub's data
SPAN = 8      # pairs of weekly updates that show how numbers grow
IGNORED = 1   # newest closed weeks whose count does not move the level: the hub knows only 14 to 32% of them, and that share jumps around
PULL = 40     # a province's growth is pulled to the country's as if by this many cases


def triangles(d: pd.DataFrame, day: pd.Timestamp, back: int = 26) -> dict[str, np.ndarray]:
    """{place: K}, where K[i, j] is the number of cases of onset week j known i weeks before `day`, rebuilt from the delay of every case.
    The last column is the last closed week. Onset days are spread evenly over their week."""
    out = {}
    for p in ("CD", *PROVINCES.values()):
        x = d if p == "CD" else d[d["place"] == p]
        j = back - 1 - ((closed(day) - x["week_ending"]).dt.days // 7).to_numpy()
        ok = (j >= 0) & (j < back)
        week, delay, j = x["week_ending"].to_numpy()[ok], x["days_sym_to_report"].to_numpy()[ok], j[ok]
        K = np.zeros((back, back))
        for i in range(back):
            days = ((day - i * WEEK).to_datetime64() - week).astype("timedelta64[D]").astype(int) - LAG + 6 - delay
            np.add.at(K[i], j, np.clip(days + 1, 0, 7) / 7)
        out[p] = K
    return out


def known_share(K: np.ndarray, country: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Share of the final number known at each age, and how much that varies (log scale). From the growth between weekly updates;
    each older update counts half as much as the next. Provinces are pulled to the country."""
    n = len(K)
    growth, spread = np.ones(AGES + 1), np.zeros(AGES + 1)
    base = _growth(country) if country is not None else None
    for a in range(1, AGES + 1):
        old, new, u = _pairs(K, a)
        growth[a] = _one_growth(old, new, u, None if base is None else base[a])
        z = np.log((new + 1) / (old + 1)) - np.log((new.sum() + 1) / (old.sum() + 1))
        spread[a] = max(np.average(z ** 2, weights=old + 1) - np.average(1 / (old + 1), weights=old + 1) * .5, 0)
    share = np.array([1 / np.prod(growth[a + 1:]) for a in range(AGES)])
    return share, np.sqrt([spread[a + 1:].sum() for a in range(AGES)])


def _pairs(K, a):
    n = len(K)
    i = np.array([i for i in range(SPAN) if n - 1 - i - a >= 0])
    return K[i + 1, n - 1 - i - a], K[i, n - 1 - i - a], .5 ** np.arange(len(i))


def _one_growth(old, new, u, towards):
    extra = (1, 1) if towards is None else (PULL * towards, PULL)
    return max(((u * new).sum() + extra[0]) / ((u * old).sum() + extra[1]), 1)


def _growth(K):
    return np.array([1.0] + [_one_growth(*_pairs(K, a), None) for a in range(1, AGES + 1)])


def weekly_change(K: np.ndarray) -> float:
    """The usual change of the true level from week to week (log scale), from weeks that are nearly complete."""
    y = K[0][:-5]
    y = y[y > 0][-16:]
    if len(y) < 5:
        return .3
    return float(np.clip(np.sqrt(max(np.mean(np.diff(np.log(y)) ** 2) - np.mean(2 / y), 0)), .05, .4))


def hub_delay(cube: dict, d: pd.DataFrame, release: pd.Timestamp, own: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """The hub's releases know a little less about the newest weeks than the delays suggest: log ratio by age, learned from earlier
    releases. The country's is pulled to 0. Places in `own` have theirs, pulled to the country's: the hub gets some provinces' cases sooner."""
    past = [r for r in sorted(cube) if pd.Timestamp("2026-10-09") <= r < release]
    rebuilt = {r: triangles(d, r) for r in past}

    def gaps(place, extra):
        out = np.zeros(3)
        for r in past:
            known = cube[r][place].reindex([closed(r) - a * WEEK for a in range(9)]).to_numpy()
            thought = rebuilt[r][place][0][::-1][:9]
            out += np.log((known[:3] + extra) / (thought[:3] + extra) / (known[4:] / np.maximum(thought[4:], .5)).mean())
        return out

    late = {"CD": gaps("CD", 0) / (len(past) + 1)}
    for p in own:
        late[p] = (gaps(p, .5) + late["CD"]) / (len(past) + 1)
    return {p: np.r_[x, np.zeros(AGES - 3)] for p, x in late.items()}


def paths(n: np.ndarray, share: np.ndarray, spread: np.ndarray, step: float, ahead: int, rng, many: int = 1000) -> np.ndarray:
    """Possible final numbers of the newest weeks `n` and of the weeks to come. The level is a random walk on the log scale without a trend:
    each week's own estimate and its neighbours are weighed by how reliable they are. The newest week takes its level from the weeks
    before; the cases known so far are only its minimum."""
    k, age = NEWEST + ahead, np.arange(NEWEST)[::-1]
    c, s = share[np.minimum(age, AGES - 1)], np.maximum(spread[np.minimum(age, AGES - 1)], .02)
    full = (n + .5) / c
    v = np.where(age < IGNORED, 1e4, s ** 2 + 1 / (n + 1) + .05 ** 2)
    L = np.tril(np.ones((k, k))) * step
    L[:, 0] = 2.0
    S = L @ L.T
    middle = np.log(np.average(full, weights=1 / v))
    G = np.linalg.solve(S[:NEWEST, :NEWEST] + np.diag(v), S[:NEWEST]).T
    x = np.exp(rng.multivariate_normal(middle + G @ (np.log(full) - middle), S - G @ S[:NEWEST] + 1e-9 * np.eye(k), many, method="cholesky").clip(max=9))
    chance = lambda m: rng.poisson(m * rng.gamma(30, 1 / 30, m.shape))
    past = n + chance(x[:, :NEWEST] * (1 - c) * np.exp(.3 * rng.normal(size=(many, 1))))
    past = np.where(age < IGNORED, np.maximum(chance(x[:, :NEWEST]), n), past)
    return np.c_[past, chance(x[:, NEWEST:])]
