"""Health zones that the daily reports already name although the hub's data shows no case there yet.

Such a zone is real most of the time, but not always: its odds are 4 to 1 when it is first named and fall the longer the hub does not show it.
If it is real, it follows the weekly cases of a zone named earlier, lined up by the week of naming.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

import numpy as np
import pandas as pd

from .data import WEEK, Places, closed

ODDS = 4
LEARN_FROM = pd.Timestamp("2026-07-01")   # before, the reports' tables of zones had gaps
AGE = 6                                   # weeks since naming before a zone serves as an example
WEEKS, PAST = 9, 5                        # 5 closed weeks and 4 from the reference week on
NEW = re.compile(r"(?i)(?:nouvelles? zones? de sant[ée]s?|nouvellement (?:touch|affect)[ée]+s?|une nouvelle zs)")
NOT_NEW = re.compile(r"(?i)(aucune|pas de|absence de|sans)[^.]{0,25}$")
PARTS = {"nord", "sud", "est", "ouest", "haut", "bas"}   # of the provinces' names
ROW = re.compile(r"\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ' -]{2,28}?)\s+(\d{1,4})\s+(\d{1,4})?\s*(\d+(?:,\d+)?) ?%")   # name, cases, deaths, percentage


def plain(name: str) -> str:
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", name.lower()).encode("ascii", "ignore").decode())


class Names:
    """Finds a zone by its name. Small spelling differences and shortened names are allowed only in affected provinces; a name used twice counts there or not at all."""

    def __init__(self, places: Places, affected: set[str]):
        self.near, self.far = {}, {}
        for z, n, p in zip(places.zones, places.names, places.province):
            (self.near if p in affected else self.far).setdefault(plain(n), []).append(z)

    def find(self, name: str) -> str | None:
        k = plain(name)
        if len(k) < 3 or k in PARTS:
            return None
        short = [n for n in self.near if n.startswith(k)]   # "Boma" is Boma Mangbetu in an affected province, not the city of Boma
        for known, key in ((self.near, k), (self.near, short[0] if len(short) == 1 and len(k) >= 4 else ""), (self.far, k)):
            if key in known:
                return known[key][0] if len(known[key]) == 1 else None
        close = difflib.get_close_matches(k, self.near, 1, .87) if len(k) >= 5 else []
        return self.near[close[0]][0] if close and len(self.near[close[0]]) == 1 else None


def in_report(text: str, names: Names) -> set[str]:
    """Zones in the table of cases, or announced as newly affected."""
    out = {names.find(m[1]) for line in text.splitlines() if (m := ROW.match(line))}
    flat = re.sub(r"\s+", " ", text)
    for m in NEW.finditer(flat):
        if not NOT_NEW.search(flat[max(0, m.start() - 40):m.start()]):
            near = flat[max(0, m.start() - 60):m.end() + 190]
            out |= {names.find(w) for w in re.findall(r"\b[A-ZÀ-Ý][a-zà-ÿ]+(?:[- ][A-ZÀ-Ý][a-zà-ÿ]+)?", near)}
    return out - {None}


def first_named(found: list[tuple], names: Names) -> dict[str, pd.Timestamp]:
    """{zone: day of the first report naming it}, from (day, time of upload, text)."""
    out = {}
    for day, _, text in found:
        for z in in_report(text, names):
            out[z] = min(day, out.get(z, day))
    return out


def _week(day: pd.Timestamp) -> pd.Timestamp:
    c = closed(day)
    return c if c == day.normalize() else c + WEEK


def mix(paths: dict[str, np.ndarray], now: pd.DataFrame, release: pd.Timestamp, named: dict[str, pd.Timestamp], rng) -> dict[str, np.ndarray]:
    """New paths for the untouched zones in `paths` that the reports name."""
    weeks = [closed(release) + (i - PAST + 1) * WEEK for i in range(WEEKS)]
    examples = [(now[z], _week(d)) for z, d in sorted(named.items()) if LEARN_FROM <= d <= release - AGE * WEEK and z in now and now[z].sum() > 0]
    out = {}
    if len(examples) < 5:
        return out

    def like(cases, there, here):
        row = []
        for w in weeks:
            q = there + (w - here)
            while q > closed(release) - WEEK:   # not known yet: the same zone four weeks before
                q -= 4 * WEEK
            row.append(cases.get(q, 0.0))
        return row

    for z in sorted(set(named) & set(paths)):
        odds = ODDS / (1 + max((release - named[z]).days / 7, 0))
        rows = np.array([like(c, w, _week(named[z])) for c, w in examples])
        x = paths[z]
        real = rng.random(len(x)) < odds / (1 + odds)
        out[z] = np.where(real[:, None], rows[rng.integers(len(rows), size=len(x))], x).astype(int)
    return out
