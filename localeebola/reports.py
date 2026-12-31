"""Totals of confirmed cases by day of report, for the country and its two main provinces, from the daily situation reports of the INSP (insp.cd, French PDFs).

The reports are "all rights reserved": they are read at each run to check the level of our forecast and are never stored or published here.
Needs `pdftotext` (poppler). If the site or the tool is not available, the forecast is made without them.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA, WEEK, closed

SITE = "https://insp.cd/wp-json/wp/v2/media"
AGENT = {"User-Agent": "Mozilla/5.0 (research client)"}
NUMBER = re.compile(r"(?<![\d,])\d{1,2}[ \u00a0\u202f.]\d{3}(?![\d,])|(?<![\d,])\d{3,5}(?![\d,])")
PAIR = re.compile(r"(?<![\d,])(\d{1,2}[ \u00a0\u202f]\d{3}|\d{2,5})(?![\d,])\s+(?=(\d{1,2}[ \u00a0\u202f]\d{3}|\d{2,5})(?![\d,/]))")
START = pd.Timestamp("2026-05-15")   # the first reports
PER_DAY = 160      # more new cases a day than this are taken as a misread number
BACK, BASE = 3, 8  # weeks compared: the newest 3 against the 8 before


def day_of(name: str) -> pd.Timestamp | None:
    """The day a report is about, from its file name, such as SitRep_N228_28-12-2026_VF.pdf"""
    m = re.search(r"(?<!\d)(\d{1,2})[-_. ](\d{1,2})[-_. ](20\d\d)(?!\d)", name)
    try:
        return pd.Timestamp(int(m[3]), int(m[2]), int(m[1])) if m else None
    except ValueError:
        return None


def candidates(text: str) -> list[int]:
    """All numbers on lines about totals or confirmed cases."""
    lines = [line for line in text.splitlines() if re.search(r"total|cumul|cas confirm", line, re.I)]
    return sorted({int(re.sub(r"\D", "", x)) for line in lines for x in NUMBER.findall(line)})


def pairs(text: str) -> list[int]:
    """Numbers of cases that are followed by deaths and whose percentage is printed somewhere, whichever row they slipped to."""
    printed = {round(float(x.replace(",", ".")), 1) for x in re.findall(r"(\d{2}(?:,\d+)?) ?%", text)}
    out = set()
    for line in text.splitlines():
        for m in PAIR.finditer(line):
            a, b = (int(re.sub(r"\D", "", x)) for x in m.groups())
            if a >= 100 and .15 * a < b < .85 * a and any(abs(100 * b / a - q) <= .06 for q in printed):
                out.add(a)
    return sorted(out)


def chain(reports: list[tuple[pd.Timestamp, list[int]]], about: float, province: bool = False) -> pd.Series:
    """The running total: the longest series with one number per day that keeps rising at a believable pace and ends near `about`, the hub's total."""
    # Over these weeks a province can grow much faster than the country, so its total may start lower, and it can have days without cases
    low, per_day, least = (.1, 100, 0) if province else (.4, PER_DAY, 1)
    best: list[dict[int, tuple[int, tuple | None]]] = []
    for i, (day, numbers) in enumerate(reports):
        here = {}
        for x in numbers:
            if not low * about <= x <= 1.15 * about:
                continue
            here[x] = (0, None)
            for k in range(max(0, i - 12), i):
                gap = (day - reports[k][0]).days
                for y, (length, _) in best[k].items():
                    if least <= x - y <= per_day * gap + 60 and length + 1 > here[x][0]:
                        here[x] = (length + 1, (k, y))
        best.append(here)
    ends = [(length, i, x) for i, here in enumerate(best) for x, (length, _) in here.items() if x >= .85 * about]
    if not ends:
        return pd.Series(dtype=float)
    _, i, x = max(ends)
    out = {}
    while True:
        out[reports[i][0]] = float(x)
        before = best[i][x][1]
        if before is None:
            return pd.Series(out).sort_index()
        i, x = before


def download(since: pd.Timestamp, folder: Path) -> list[tuple[pd.Timestamp, pd.Timestamp, Path]]:
    """(day, time of upload, text file) of every report put online since then."""
    listed = {}
    for page in range(1, 20):
        q = urllib.parse.urlencode({"search": "SitRep", "per_page": 100, "page": page, "after": since.strftime("%Y-%m-%dT00:00:00"),
                                    "_fields": "id,date,source_url,mime_type"})
        with urllib.request.urlopen(urllib.request.Request(f"{SITE}?{q}", headers=AGENT), timeout=60) as r:
            batch, pages = json.load(r), int(r.headers.get("X-WP-TotalPages") or 1)
        listed.update({x["id"]: x for x in batch if x["mime_type"] == "application/pdf"})
        if page >= pages:   # a page can hold fewer than 100 before the last one
            break
    folder.mkdir(parents=True, exist_ok=True)

    def get(x):
        name = re.sub(r"[^\w.-]", "_", x["source_url"].rsplit("/", 1)[1])
        day, pdf, txt = day_of(name), folder / name, folder / (name + ".txt")
        if day is None:
            return None
        try:
            if not txt.exists():
                with urllib.request.urlopen(urllib.request.Request(urllib.parse.quote(x["source_url"], safe=":/%"), headers=AGENT), timeout=90) as r:
                    pdf.write_bytes(r.read())
                subprocess.run(["pdftotext", "-enc", "UTF-8", "-layout", str(pdf), str(txt)], check=True, capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return day, pd.Timestamp(x["date"]), txt

    with ThreadPoolExecutor(3) as pool:
        return [x for x in pool.map(get, listed.values()) if x]


def read(by: pd.Timestamp | None = None, folder: Path = DATA / "reports") -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """(day, time of upload, text) of every report that was online by `by`."""
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext is not installed")
    return [(day, up, txt.read_text(encoding="utf-8", errors="replace")) for day, up, txt in sorted(download(START, folder)) if by is None or up <= by]


def totals(found: list[tuple[pd.Timestamp, pd.Timestamp, str]], release: pd.Timestamp, hub_total: float, province: bool = False) -> pd.Series:
    """Total of confirmed cases per day of report, for the country or a province. Days without a readable report are filled in between."""
    newest: dict[pd.Timestamp, tuple[pd.Timestamp, str]] = {}
    for day, up, text in found:   # a corrected version replaces the first one
        if up >= release - (BACK + BASE + (4 if province else 3)) * WEEK and (day not in newest or up > newest[day][0]):
            newest[day] = up, text
    numbers = pairs if province else candidates
    s = chain([(d, numbers(newest[d][1])) for d in sorted(newest)], hub_total, province)
    if len(s) < 30:
        raise RuntimeError(f"only {len(s)} of {len(newest)} reports could be read")
    return s.reindex(pd.date_range(s.index[0], s.index[-1])).interpolate()


def level(release: pd.Timestamp, total: pd.Series, final: pd.Series) -> float:
    """Weekly cases over the newest 3 closed weeks as the reports suggest: cases reported in the last 3 weeks, times how our
    completed numbers (`final`, by week) compared with the reported ones over the 8 weeks before."""
    end = total.index[-1]
    if total.index[0] > end - (BACK + BASE) * WEEK or end < release - pd.Timedelta(days=4):
        raise RuntimeError(f"the reports cover {total.index[0].date()} to {end.date()}, which is not enough")
    at = lambda weeks: total[end - weeks * WEEK]
    now, before = (at(0) - at(BACK)) / BACK, (at(BACK) - at(BACK + BASE)) / BASE
    weeks = [closed(release) - a * WEEK for a in range(BACK + 1, BACK + BASE + 1)]
    out = now * final.reindex(weeks).mean() / before
    if not (np.isfinite(out) and out > 0):
        raise RuntimeError("the reports' numbers do not make sense")
    return float(out)
