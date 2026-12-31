"""The unattended weekly job: wait for the round's data, check it, and save one forecast before the deadline. Safe to run many times."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import data, submission
from .data import DATA, ROOT, WEEK, closed
from .submission import KINSHASA, build, current_round, due, file_name

ALARM_HOUR = 12   # from noon in Kinshasa on Tuesday, still having no data counts as a failure (GitHub then sends an email)


def not_ready(reference, cube: dict, folder: Path = DATA) -> str | None:
    release = submission.newest(cube)
    if closed(release) + WEEK != pd.Timestamp(reference):
        return f"this week's data is not out yet (newest release: {release.date()})"
    if str(reference) not in data.open_dates(folder):
        return f"the hub does not list the round of {reference} yet"
    return None


def problems(t: pd.DataFrame, known: pd.DataFrame) -> list[str]:
    """Things worth a look, which do not stop the forecast."""
    out = []
    cd = t[t["location"] == "CD"].groupby("target_end_date")["value"].median()
    usual = known["CD"].iloc[-10:-3].mean()
    if not usual / 2 <= cd.iloc[-4:].mean() <= usual * 2:
        out.append(f"the country's forecast of {cd.iloc[-4:].mean():.0f} a week is far from the recent {usual:.0f}")
    if t["location"].nunique() < 60:
        out.append(f"only {t['location'].nunique()} places")
    return out


def run(config: dict, now: datetime | None = None, folder: Path = ROOT / "forecasts", practice: bool = False, source: Path = DATA) -> int:
    """Returns 0 if all is well (including 'nothing to do yet') and 1 if someone should look. Practice: the newest release, even if its round is over."""
    now = (now or datetime.now(KINSHASA)).astimezone(KINSHASA)
    reference = current_round(now)
    path = folder / file_name(config, reference)
    if not practice:
        if path.exists():
            print(f"{path.name} is already saved")
            return 0
        if now >= due(reference):
            print(f"The round of {reference} is closed; the next one opens on Sunday")
            return 0
    cube, delays, places = submission.load(source)
    release = submission.newest(cube)
    if practice:
        reference = (closed(release) + WEEK).date()
        path = folder / file_name(config, reference)
    else:
        reason = not_ready(reference, cube, source)
        if reason:
            late = now.date() == (due(reference) - timedelta(days=1)).date() and now.hour >= ALARM_HOUR
            print(f"{'STILL WAITING' if late else 'Waiting'}: {reason}")
            return int(late)
    print(f"Release of {release.date()}, round of {reference}")
    news, notes = submission.daily_reports(release, cube, places)
    table, more = build(release, now.date(), cube, delays, places, news)
    if not practice and datetime.now(KINSHASA) >= due(reference) > now:
        print(f"MISSED: the deadline for {reference} passed while the forecast was being made")
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(f"Saved {path.name}: {table['location'].nunique()} places, {len(table)} rows")
    cd = table[table["location"] == "CD"].groupby("target_end_date")["value"].quantile([.1, .5, .9]).unstack()
    print(*(f"DR Congo, week ending {w}: {m:.0f} ({a:.0f} to {b:.0f})" for w, (a, m, b) in zip(cd.index, cd.to_numpy())), sep="\n")
    notes += more + problems(table, cube[release])
    for p in notes:
        print("CHECK", p)
    return int(bool(notes))
