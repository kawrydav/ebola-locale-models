"""Joint paths for all places with recent cases: newest 10 closed weeks and 4 weeks from the reference week on."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import nowcast, reports
from .data import WEEK, closed
from .nowcast import AGES, NEWEST

AHEAD = 4
TRUST = .5             # how far the level moves to the one of the daily reports (log scale): half way
BOUNDS = (.7, 1.4)     # never more than this; in past rounds it was .93 to 1.11 for the country, .83 to 1.16 for provinces
OWN = ("CD-IT", "CD-NK")   # Ituri and Nord-Kivu have their own totals in the reports; the others follow the country


def weeks(release: pd.Timestamp) -> list[pd.Timestamp]:
    return [closed(release) + i * WEEK for i in range(1 - NEWEST, AHEAD + 1)]


def recent(cube: dict, d: pd.DataFrame, release: pd.Timestamp, rng) -> dict[str, np.ndarray]:
    """{place: 1000 paths}. Country and provinces have their own model; a province's missing and future cases are shared among its zones."""
    T, every = nowcast.triangles(d, release), weeks(release)
    n = cube[release].reindex(every[:NEWEST]).fillna(0.0)
    late = nowcast.hub_delay(cube, d, release, tuple(p for p in OWN if p in n and p in T))
    out = {}
    for p in [p for p in n if p.count("-") <= 1 and n[p].sum() > 0]:
        own = T.get(p, T["CD"])
        share, spread = nowcast.known_share(own, None if own is T["CD"] else T["CD"])
        spread = np.sqrt(spread ** 2 + np.array([.1, .05, .03] + [.01] * (AGES - 3)) ** 2)
        x = out[p] = nowcast.paths(n[p].to_numpy(), np.minimum(share * np.exp(late.get(p, late["CD"])), 1), spread, nowcast.weekly_change(own), AHEAD, rng)
        zones = [z for z in n if z.startswith(p + "-") and n[z].sum() > 0]
        if p == "CD" or not zones:
            continue
        m = n[zones].to_numpy()
        q = rng.dirichlet((m[-6:].sum(0) + .02) * .5 + 1e-3, len(x))
        missing = np.maximum(x[:, :NEWEST] - n[p].to_numpy(), 0)
        for j, z in enumerate(zones):
            out[z] = np.c_[m[:, j] + rng.poisson(missing * q[:, [j]]), rng.poisson(x[:, NEWEST:] * q[:, [j]])]
    return out


def match_reports(out: dict[str, np.ndarray], cube: dict, release: pd.Timestamp, total: pd.Series, rng, place: str = "CD") -> tuple[dict[str, np.ndarray], float]:
    """Move the newest 3 weeks and the future half way to the level the daily reports suggest for `place`, by the same factor for all places in `out`."""
    every = weeks(release)
    middle = pd.Series(np.median(out[place], 0), every)
    final = cube[release][place].astype(float)
    final.loc[every[:NEWEST]] = middle[every[:NEWEST]]
    n = cube[release].reindex(every[:NEWEST]).fillna(0.0)
    new = slice(NEWEST - reports.BACK, NEWEST)
    known, ours = n[place].to_numpy()[new].sum(), middle.iloc[new].sum()
    g = float(np.clip((reports.level(release, total, final) / (ours / reports.BACK)) ** TRUST, *BOUNDS))
    k = max(1 + (g - 1) * ours / max(ours - known, 1), 0)   # what is known stays; only the part still to come changes
    moved = {}
    for p, x in out.items():
        x, b = x.astype(float), n[p].to_numpy()[new]
        x[:, new] = np.rint(b + (x[:, new] - b) * k)
        x[:, NEWEST:] = np.floor(x[:, NEWEST:] * g + rng.random(x[:, NEWEST:].shape))
        moved[p] = x
    return moved, g


def match_all(raw: dict[str, np.ndarray], cube: dict, release: pd.Timestamp, totals: dict[str, pd.Series], rng) -> tuple[dict[str, np.ndarray], dict[str, float], list[str]]:
    """The country's step for every place, then for Ituri and Nord-Kivu and their zones their own one instead."""
    out, factors, notes = raw, {}, []
    for place in ("CD", *OWN):
        if place not in totals or place not in raw:
            continue
        part = raw if place == "CD" else {p: x for p, x in raw.items() if p == place or p.startswith(place + "-")}
        try:
            moved, factors[place] = match_reports(part, cube, release, totals[place], rng, place)
            out = out | moved
        except RuntimeError as e:
            notes.append(f"the daily reports were not used for {place}: {e}")
    return out, factors, notes
