"""Everything the forecast reads from the hub and about places. Downloaded at each run into data/, which is not stored in this repo."""
from __future__ import annotations

import json
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HUB = "https://raw.githubusercontent.com/InsightNet-US/BDBV-Modeling-Hub/main/"
HUB_FILES = ("target-data/time-series.csv", "auxiliary-data/health-zone-code-mapping.csv", "hub-config/tasks.json")
# Travel and population, from the public outbreak repository of the INRB and partners, always the same version
PLACES = "https://raw.githubusercontent.com/INRB-UMIE/Ebola_DRC_2026/dd209e07eb59e4ec4b8691006e4d36a9cf77baf9/build/"
PLACE_FILES = ("drc_health_zones.geojson", "matrix/osrm__travel_time__static.matrix.csv", "matrix/flowminder__outflow_202604__static.matrix.csv")
TARGET = "wk inc confirmed cases"
SPELLINGS = {"citenge": "tshitenge", "kiambi": "kiyambi"}   # zones spelled differently on the map and in the hub's list
WEEK = pd.Timedelta(weeks=1)


def closed(day) -> pd.Timestamp:
    """The last Saturday on or before `day`: the end of the last closed week."""
    day = pd.Timestamp(day).normalize()
    return day - pd.Timedelta(days=(day.weekday() - 5) % 7)


def fetch(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "ebola-locale-models"})
    with urllib.request.urlopen(request, timeout=180) as r:
        content = r.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def update(folder: Path = DATA) -> None:
    for f in HUB_FILES:
        fetch(HUB + f, folder / "hub" / f)
    for f in PLACE_FILES:
        path = folder / "places" / Path(f).name
        if not path.exists():
            fetch(PLACES + f, path)


def releases(folder: Path = DATA) -> dict[pd.Timestamp, pd.DataFrame]:
    """Every release of the hub's data: cases per week of symptom onset (rows) and place (columns), as known then."""
    t = pd.read_csv(folder / "hub/target-data/time-series.csv", parse_dates=["as_of", "target_end_date"],
                    usecols=["as_of", "target_end_date", "location", "target", "observation"])
    t = t[t["target"] == TARGET]
    return {r: g.pivot(index="target_end_date", columns="location", values="observation").fillna(0.0) for r, g in t.groupby("as_of")}


def open_dates(folder: Path = DATA) -> set[str]:
    """Reference dates the hub accepts for weekly cases."""
    tasks = json.loads((folder / "hub/hub-config/tasks.json").read_text(encoding="utf-8"))
    return {d for r in tasks["rounds"] for m in r["model_tasks"] if "sample" in m["output_type"]
            for k in ("required", "optional") for d in m["task_ids"]["reference_date"][k] or []}


def plain(name: str) -> str:
    """A name without accents, capitals and hyphens, for comparing."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().replace("-", " ").strip()
    return SPELLINGS.get(name, name)


def hub_codes(zones: list[dict], listed: pd.DataFrame) -> list[str | None]:
    """The hub's code of each health zone on the map: by its DHIS2 code, or by province and name if the hub's list has another or no code for it."""
    by_code = listed.dropna(subset="Code_DHIS2").drop_duplicates("Code_DHIS2", keep="last").set_index("Code_DHIS2")["location"]
    found = [by_code.get(z["zscode"]) for z in zones]
    left = listed[~listed["location"].isin(found)]
    by_name = {(plain(p), plain(n)): c for p, n, c in zip(left["parent"], left["location_name"], left["location"])}
    return [c or by_name.get((plain(z["province"]), plain(z["nom"]))) for c, z in zip(found, zones)]


class Places:
    """All health zones with their population, and how strongly they are connected by road and by people moving."""

    def __init__(self, folder: Path = DATA):
        listed = pd.read_csv(folder / "hub/auxiliary-data/health-zone-code-mapping.csv")
        zones = [f["properties"] for f in json.loads((folder / "places/drc_health_zones.geojson").read_text(encoding="utf-8"))["features"]]
        rows = []
        for p, code in zip(zones, hub_codes(zones, listed)):
            people = ((p.get("worldpop") or {}).get("pop_count") or {}).get("pop_count")
            if code and people:
                rows.append((code, p["nom"], float(people)))
        self.zones, self.names, people = map(list, zip(*rows))
        self.people = np.array(people)
        self.province = np.array([z.rsplit("-", 1)[0] for z in self.zones])
        read = lambda f: pd.read_csv(folder / "places" / f, index_col=0).reindex(index=self.names, columns=self.names).to_numpy(float)
        hours = read("osrm__travel_time__static.matrix.csv") / 60
        self.road = np.nan_to_num(np.exp(-np.fmin(hours, hours.T) / 3))   # 1 next door, a third after 3 hours of driving
        moves = read("flowminder__outflow_202604__static.matrix.csv").T   # row: to, column: from; numbers under 15 are hidden, taken as 5
        self.moves = np.nan_to_num(moves, nan=5.0) / self.people[None]
        np.fill_diagonal(self.road, 0)
        np.fill_diagonal(self.moves, 0)
