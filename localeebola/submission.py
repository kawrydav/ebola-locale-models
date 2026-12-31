"""Rounds, and the file for the hub: 100 joint paths for each place."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import announced, data, model, newzones, reports
from .data import DATA, ROOT, TARGET, WEEK, Places, closed

KINSHASA = ZoneInfo("Africa/Kinshasa")
COLUMNS = ["reference_date", "forecast_date", "target", "target_end_date", "location", "output_type", "output_type_id", "value"]
KEEP = 9   # weeks sent: 5 closed ones, and 4 from the reference week on


@dataclass
class News:
    """What the daily reports say: running totals by place, and the day each health zone was first named."""
    totals: dict[str, pd.Series] = field(default_factory=dict)
    named: dict[str, pd.Timestamp] = field(default_factory=dict)


def load_config() -> dict:
    return tomllib.loads((ROOT / "settings.toml").read_text(encoding="utf-8"))


def model_id(config: dict) -> str:
    return f"{config['submission']['team']}-{config['submission']['model']}"


def current_round(now: datetime) -> date:
    """The Saturday that ends the present week (Sunday to Saturday) in Kinshasa."""
    day = now.astimezone(KINSHASA).date()
    return day + timedelta(days=(5 - day.weekday()) % 7)


def due(reference: date) -> datetime:
    """Rounds are open from Sunday to the end of Tuesday."""
    return datetime.combine(pd.Timestamp(reference).date() - timedelta(days=3), time(), KINSHASA)


def file_name(config: dict, reference: date) -> str:
    return f"{reference}-{model_id(config)}.csv"


def hundred(x: np.ndarray, rng) -> np.ndarray:
    """100 of many paths, spread evenly from the smallest to the largest total, in random order."""
    step = len(x) // 100
    ranked = x[np.argsort(x.sum(1), kind="stable")]
    return ranked[np.arange(100) * step + rng.integers(step)][rng.permutation(100)]


def all_paths(cube: dict, delays: pd.DataFrame, places: Places, release: pd.Timestamp, news: News | None) -> tuple[dict[str, np.ndarray], list[str]]:
    """{place: 100 paths over the 9 weeks} and what is worth a look."""
    news, rng = news or News(), np.random.default_rng(1)
    out, factors, notes = model.match_all(model.recent(cube, delays, release, rng), cube, release, news.totals, rng)
    if factors:
        print("Daily reports used: level times", ", ".join(f"{g:.3f} ({p})" for p, g in factors.items()))
    out = {p: x[:, -KEEP:] for p, x in out.items()}
    known = cube[release].sum()
    affected = {p for p in known.index[known > 0] if p.count("-") == 1}
    fresh = newzones.untouched(cube, release, places, np.random.default_rng(1))
    named = announced.mix(fresh, cube[release], release, news.named, np.random.default_rng(8))
    affected |= {z.rsplit("-", 1)[0] for z in named}
    fresh = {z: x for z, x in (fresh | named).items() if z.rsplit("-", 1)[0] in affected and z not in out}
    quiet = {z: x for z, x in newzones.returning(cube, release, places, np.random.default_rng(2)).items() if z not in out}
    rest = fresh | quiet
    for p in sorted(affected - set(out)):   # provinces without recent cases: their zones added up
        zones = [x for z, x in rest.items() if z.rsplit("-", 1)[0] == p]
        if zones:
            rest[p] = sum(zones)
    print(f"{len(out)} places with recent cases, {len(fresh)} untouched zones ({len(named)} of them named in the reports), {len(quiet)} quiet zones, {len(rest) - len(fresh) - len(quiet)} quiet provinces")
    top = sorted(((float((x[:, 5:] > 0).any(1).mean()), z) for z, x in fresh.items()), reverse=True)[:10]
    print("Highest chances of a first case by the last week forecast:", ", ".join(f"{places.names[places.zones.index(z)]} {c:.0%}" for c, z in top))
    pick = np.random.default_rng(5)
    return {p: hundred(x, pick) for p, x in (out | rest).items()}, notes


def build(release: pd.Timestamp, made: date, cube: dict, delays: pd.DataFrame, places: Places, news: News | None) -> tuple[pd.DataFrame, list[str]]:
    paths, notes = all_paths(cube, delays, places, release, news)
    reference = closed(release) + WEEK
    weeks = [str(w.date()) for w in model.weeks(release)[-KEEP:]]
    parts = [pd.DataFrame({"target_end_date": np.repeat(weeks, 100), "location": p, "output_type_id": np.tile(np.arange(1, 101), KEEP),
                           "value": np.asarray(x).T.ravel().astype(int)}) for p, x in sorted(paths.items())]
    t = pd.concat(parts, ignore_index=True)
    t = t.assign(reference_date=str(reference.date()), forecast_date=str(made), target=TARGET, output_type="sample")[COLUMNS]
    check(t, cube[release])
    return t, notes


def check(t: pd.DataFrame, known: pd.DataFrame) -> None:
    """Stops a file the hub would refuse or that contradicts the data."""
    assert list(t.columns) == COLUMNS and t.notna().all().all(), "columns or gaps"
    assert (t["value"] >= 0).all(), "negative numbers"
    assert (t.groupby(["location", "target_end_date"])["output_type_id"].agg(["size", "nunique"]) == 100).all().all(), "not 100 paths everywhere"
    low = t.groupby(["location", "target_end_date"])["value"].min()
    for (p, w), v in low.items():
        w = pd.Timestamp(w)
        assert p not in known or w not in known.index or v >= known.at[w, p], f"{p} {w.date()}: below the cases already known"


def newest(cube: dict) -> pd.Timestamp:
    return max(cube)


def daily_reports(release: pd.Timestamp, cube: dict, places: Places, by: pd.Timestamp | None = None) -> tuple[News, list[str]]:
    news, notes, known = News(), [], cube[release].sum()
    try:
        found = reports.read(by)
    except Exception as e:   # the forecast goes on without them
        return news, [f"the daily reports could not be used: {type(e).__name__}: {e}"]
    for place in ("CD", *model.OWN):
        try:
            news.totals[place] = reports.totals(found, release, known[place], place != "CD")
        except Exception as e:
            notes.append(f"the daily reports could not be used for {place}: {type(e).__name__}: {e}")
    try:
        affected = {p for p in known.index[known > 0] if p.count("-") == 1}
        news.named = announced.first_named(found, announced.Names(places, affected))
    except Exception as e:
        notes.append(f"the zones named in the reports could not be used: {type(e).__name__}: {e}")
    return news, notes


def load(folder=DATA):
    return data.releases(folder), data.delays(folder), Places(folder)
