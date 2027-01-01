import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from localeebola import announced, data, hub_pr, model, newzones, nowcast, reports, submission, weekly
from localeebola.data import WEEK, closed
from localeebola.submission import KINSHASA

RELEASE = pd.Timestamp("2026-12-27")
CONFIG = {"submission": {"team": "kawrydav", "model": "blend", "fork": "kawrydav/hub"}}


def cases(rate=200, weeks=30, seed=0):
    """Made-up cases: week of onset, province and days until the report."""
    rng, rows = np.random.default_rng(seed), []
    for i in range(weeks):
        for name, place, share in (("Ituri", "CD-IT", .6), ("Nord Kivu", "CD-NK", .4)):
            n = rng.poisson(rate * share)
            rows.append(pd.DataFrame({"week_ending": closed(RELEASE) - i * WEEK, "location_name": name, "place": place,
                                      "days_sym_to_report": rng.gamma(2, 4, n).astype(int), "zone": rng.integers(1, 4, n)}))
    return pd.concat(rows, ignore_index=True)


def cube_of(d, days):
    out = {}
    for r in days:
        x = d[d["week_ending"] + pd.to_timedelta(d["days_sym_to_report"] - 3 + 2, unit="D") <= r]
        x = x[x["week_ending"] <= closed(r)]
        x = x.assign(z=x["place"] + "-0" + x["zone"].astype(str))
        t = pd.concat([x.groupby(["week_ending", "place"]).size().unstack(), x.groupby(["week_ending", "z"]).size().unstack()], axis=1)
        t["CD"] = x.groupby("week_ending").size()
        out[r] = t.reindex([closed(r) - i * WEEK for i in range(29, -1, -1)]).fillna(0.0)
    return out


class Fake:
    """A small country: 6 zones in 2 provinces with cases, 4 more without."""
    zones = [f"CD-{p}-0{i}" for p in ("IT", "NK") for i in range(1, 6)]
    names = [f"Zone {i}" for i in range(10)]
    people = np.full(10, 1e5)
    province = np.array([z[:5] for z in zones])
    road = moves = np.ones((10, 10)) - np.eye(10)


@pytest.fixture(scope="module")
def world():
    d = cases()
    return d, cube_of(d, [RELEASE - i * WEEK for i in range(9)])


def test_rounds():
    at = lambda s: datetime.fromisoformat(s).replace(tzinfo=KINSHASA)
    assert submission.current_round(at("2027-01-03T10:00")) == date(2027, 1, 9)
    assert submission.current_round(at("2027-01-09T23:00")) == date(2027, 1, 9)
    assert submission.due(date(2027, 1, 9)) == at("2027-01-06T00:00")
    assert closed("2026-12-27") == closed("2026-12-26") == pd.Timestamp("2026-12-26")


def test_known_share_rises_with_age(world):
    K = nowcast.updates(world[1], RELEASE)
    share, spread = nowcast.known_share(K["CD"])
    assert 0 < share[0] < .7 and (np.diff(share) >= 0).all() and share[-1] <= 1 and (spread >= 0).all()


def test_nowcast_finds_the_level(world):
    d, cube = world
    out = model.recent(cube, RELEASE, np.random.default_rng(1))
    known = cube[RELEASE]["CD"].iloc[-1]
    assert known < 130 and 160 < np.median(out["CD"][:, 9]) < 250 and 160 < np.median(out["CD"][:, 12]) < 250
    n = cube[RELEASE].iloc[-10:]
    assert all((x[:, :10] >= n[p].to_numpy()).all() for p, x in out.items())


def test_newest_week_only_sets_a_minimum():
    n = np.r_[np.full(8, 200.0), 150, 60]
    share, spread = np.r_[.3, .75, np.ones(8)], np.r_[.3, .1, np.full(8, .02)]
    run = lambda newest: nowcast.paths(np.r_[n[:9], newest], share, spread, .05, 4, np.random.default_rng(1))
    few, many, most = run(5.0), run(100.0), run(400.0)
    # with the newest count used, 5 cases (about 17 in the end) against 100 (about 333) would move the level a lot
    assert abs(np.median(few[:, 10:]) / np.median(many[:, 10:]) - 1) < .03 and 170 < np.median(few[:, 9]) < 230
    assert (most[:, 9] >= 400).all()


def test_each_province_has_its_own_delay(world):
    late = {r: t.astype(float) for r, t in world[1].items()}
    for r, t in late.items():
        t.loc[closed(r), "CD-NK"] *= .5
    a, b = (nowcast.updates(c, RELEASE) for c in (world[1], late))
    share = lambda K, p: nowcast.known_share(K[p], K["CD"])[0]
    assert share(b, "CD-NK")[0] < share(a, "CD-NK")[0] * .9 and np.allclose(share(a, "CD-IT"), share(b, "CD-IT"))


def test_a_missing_release_is_skipped_and_too_few_stop(world):
    cube = world[1]
    gap = {r: t for r, t in cube.items() if r != RELEASE - 3 * WEEK}
    K = nowcast.updates(gap, RELEASE)["CD"]
    assert np.isnan(K[3]).all() and len(nowcast._pairs(K, 1)[0]) == 6
    assert abs(nowcast.known_share(K)[0][0] - nowcast.known_share(nowcast.updates(cube, RELEASE)["CD"])[0][0]) < .1
    with pytest.raises(RuntimeError):
        nowcast.updates({r: t for r, t in cube.items() if r > RELEASE - 4 * WEEK}, RELEASE)


def test_reports_move_the_level_but_not_what_is_known(world):
    d, cube = world
    out = model.recent(cube, RELEASE, np.random.default_rng(1))
    days = pd.date_range(RELEASE - 14 * WEEK, RELEASE)
    pace = np.where(days > RELEASE - 3 * WEEK, 300, 200) / 7   # half as many again in the last 3 weeks
    moved, g = model.match_reports(out, cube, RELEASE, pd.Series(np.cumsum(pace) + 5000, days), np.random.default_rng(1))
    assert 1.1 < g < 1.35 and np.median(moved["CD"][:, 11]) > np.median(out["CD"][:, 11]) * 1.1
    assert (moved["CD"][:, :10] >= cube[RELEASE]["CD"].iloc[-10:].to_numpy()).all()


def test_reports_too_short(world):
    days = pd.date_range(RELEASE - 4 * WEEK, RELEASE)
    with pytest.raises(RuntimeError):
        reports.level(RELEASE, pd.Series(np.arange(len(days)) * 30.0, days), world[1][RELEASE]["CD"])


def test_running_total_ignores_other_numbers():
    days = pd.date_range("2026-10-01", periods=40)
    truth = 9000 + 60 * np.arange(40)
    found = [(day, sorted({int(x), 13202, 2026, 7000 + 37 * i % 900})) for i, (day, x) in enumerate(zip(days, truth))]
    found[10] = (days[10], [13202, 55])
    s = reports.chain(found, 11500)
    assert len(s) == 39 and s.iloc[-1] == truth[-1] and (s.diff().dropna() > 0).all()
    assert reports.chain([], 11500).empty


def test_numbers_and_dates_in_reports():
    assert reports.candidates("Total   55   12 345  6 789\nen date du 04 octobre, 4 321 cas confirmés\nrien 9999") == [4321, 6789, 12345]
    assert reports.day_of("SitRep_N228_28-12-2026_VF.pdf") == pd.Timestamp("2026-12-28")
    assert reports.day_of("SITREP_MVEBDB_160_21_10_2026.pdf") == pd.Timestamp("2026-10-21")
    assert reports.day_of("other.pdf") is None


def test_all_pages_of_reports_are_read(monkeypatch, tmp_path):
    class Page:
        def __init__(self, n):
            self.headers, self.n = {"X-WP-TotalPages": "2"}, n
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return json.dumps([{"id": self.n, "date": "2026-10-02T00:00:00", "mime_type": "application/pdf",
                                            "source_url": f"https://x/SitRep_N{self.n}_0{self.n}-10-2026.pdf"}]).encode()
    for n in (1, 2):
        (tmp_path / f"SitRep_N{n}_0{n}-10-2026.pdf.txt").write_text("x")
    monkeypatch.setattr(reports.urllib.request, "urlopen", lambda q, timeout: Page(int(q.full_url.split("&page=")[1][0])))
    assert len(reports.download(reports.START, tmp_path)) == 2


def test_province_totals_from_slipped_rows():
    text = "Ituri                                 45,8%\nNord-Kivu    46     5 875    2 688   60,7%\nHaut-Uélé    18     1388      843   41,7%\nReste  4000  3999"
    assert reports.pairs(text) == [1388, 5875]
    days = pd.date_range("2026-10-01", periods=40)
    s = reports.chain([(d, [300 + 20 * i, 6000 + 5 * i]) for i, d in enumerate(days)], 1100, province=True)
    assert len(s) == 40 and s.iloc[0] == 300


def test_provinces_get_their_own_level(world):
    d, cube = world
    raw = model.recent(cube, RELEASE, np.random.default_rng(1))
    days = pd.date_range(RELEASE - 14 * WEEK, RELEASE)
    steady, rising = (pd.Series(np.cumsum(np.where(days > RELEASE - 3 * WEEK, a, 100) / 7) + 5000, days) for a in (100, 160))
    out, g, notes = model.match_all(raw, cube, RELEASE, {"CD": steady, "CD-NK": rising}, np.random.default_rng(1))
    assert g["CD-NK"] > g["CD"] * 1.1 and not notes and set(out) == set(raw)
    assert (out["CD-NK"][:, :10] >= cube[RELEASE]["CD-NK"].iloc[-10:].to_numpy()).all()


def test_zones_named_in_reports():
    class Places:
        zones = ["CD-NK-11", "CD-NK-01", "CD-KC-01", "CD-SK-02", "CD-HU-02", "CD-BC-02", "CD-NK-05"]
        names = ["Kamango", "Alimbongo", "Tshikula", "Kamango Sud", "Boma Mangbetu", "Boma", "Haut Plateau"]
        province = [z[:5] for z in zones]
    names = announced.Names(Places, {"CD-NK", "CD-HU"})
    assert announced.in_report("Alimbongo   22   12   54,5%   0", names) == {"CD-NK-01"}
    assert announced.in_report("Une nouvelle zone de\nsanté touchée. Il s'agit de Kamango, au Nord-\nKivu.", names) == {"CD-NK-11"}
    assert announced.in_report("Aucune nouvelle zone de santé touchée. Kamango reste calme", names) == set()
    assert names.find("Alimbogo") == "CD-NK-01" and names.find("Tshikulo") is None and names.find("Tshikula") == "CD-KC-01"
    assert names.find("Boma") == "CD-HU-02" and names.find("Haut") is None


def test_named_zones_get_a_high_chance(world):
    now, rng = world[1][RELEASE], np.random.default_rng(1)
    calm = {z: np.zeros((2000, 9), int) for z in ("CD-IT-04", "CD-IT-05")}
    named = {z: RELEASE - 12 * WEEK for z in now if z.count("-") == 2} | {"CD-IT-04": RELEASE, "CD-IT-05": RELEASE - 9 * WEEK}
    x = announced.mix(calm, now, RELEASE, named, rng)
    fresh, old = ((x[z] > 0).any(1).mean() for z in ("CD-IT-04", "CD-IT-05"))
    assert set(x) == set(calm) and .75 < fresh < .85 and .22 < old < .35
    assert announced.mix(calm, now, RELEASE, {"CD-IT-04": RELEASE}, rng) == {}


def test_zones_are_found_by_code_or_else_by_province_and_name():
    zone = lambda name, province, code: {"nom": name, "province": province, "zscode": code}
    zones = [zone("Beni", "Nord-Kivu", "a"), zone("Katoyi", "Nord-Kivu", "Hxf5Q4aK6Ad"), zone("Mweka", "Kasaï", "b"), zone("Kiambi", "Tanganyika", "c"),
             zone("Kintambo", "Kinshasa", "d"), zone("Lubunga", "Tshopo", "e")]
    listed = pd.DataFrame([("CD-NK-02", "Beni", "Nord Kivu", "a"), ("CD-NK-13", "Katoyi", "Nord Kivu", "Hxf5Q4K6Ad"), ("CD-KS-15", "Mweka", "Kasai", "x"),
                           ("CD-TA-05", "Kiyambi", "Tanganyika", "y"), ("CD-KN-16", "Kintambo", "Kinshasa", None), ("CD-KC-09", "Lubunga", "Kasai Central", "z")],
                          columns=["location", "location_name", "parent", "Code_DHIS2"])
    assert data.hub_codes(zones, listed) == ["CD-NK-02", "CD-NK-13", "CD-KS-15", "CD-TA-05", "CD-KN-16", None]   # the same name in another province does not count


def test_untouched_zones(world):
    x = newzones.untouched(world[1], RELEASE, Fake, np.random.default_rng(1), 1000)
    assert set(x) == {"CD-IT-04", "CD-IT-05", "CD-NK-04", "CD-NK-05"}
    assert all(v.shape == (1000, 9) and (v >= 0).all() and (v > 0).any(1).mean() < .6 for v in x.values())


def test_quiet_zones(world):
    cube = {r: t.copy() for r, t in world[1].items()}
    for t in cube.values():
        t.loc[t.index[-14]:, "CD-IT-03"] = 0
        t.loc[t.index[8:14], "CD-NK-02"] = 0   # one that came back
    x = newzones.returning(cube, RELEASE, Fake, np.random.default_rng(1), 1000)
    assert set(x) <= {"CD-IT-03"}


def test_file_is_complete_and_repeatable(world):
    d, cube = world
    a, _ = submission.build(RELEASE, date(2026, 12, 29), cube, Fake, None)
    b, _ = submission.build(RELEASE, date(2026, 12, 29), cube, Fake, None)
    assert a.equals(b) and a["location"].nunique() == 13 and a["target_end_date"].nunique() == 9
    assert set(a["reference_date"]) == {"2027-01-02"} and a["target_end_date"].max() == "2027-01-23"
    with pytest.raises(AssertionError):
        submission.check(a.iloc[1:], cube[RELEASE])


def test_hundred_paths_cover_the_range():
    x = np.random.default_rng(0).poisson(50, (4000, 9))
    y = submission.hundred(x, np.random.default_rng(1))
    assert y.shape == (100, 9) and abs(np.quantile(y.sum(1), .9) - np.quantile(x.sum(1), .9)) < 5


def test_waits_for_this_weeks_data(world, tmp_path):
    folder = tmp_path / "hub/hub-config"
    folder.mkdir(parents=True)
    task = lambda days: {"rounds": [{"model_tasks": [{"output_type": {"sample": {}}, "task_ids": {"reference_date": {"required": None, "optional": days}}}]}]}
    (folder / "tasks.json").write_text(json.dumps(task(["2027-01-02"])), encoding="utf-8")
    assert weekly.not_ready(date(2027, 1, 2), world[1], tmp_path) is None
    assert "not out yet" in weekly.not_ready(date(2027, 1, 9), world[1], tmp_path)
    (folder / "tasks.json").write_text(json.dumps(task([])), encoding="utf-8")
    assert "does not list" in weekly.not_ready(date(2027, 1, 2), world[1], tmp_path)


class FakeGitHub:
    """Remembers files by branch and pull requests."""
    def __init__(self):
        self.files, self.prs, self.branches = {}, [], {"main"}

    def call(self, method, path, body=None):
        if "/contents/" in path:
            repo, rest = path.removeprefix("/repos/").split("/contents/")
            if method == "GET":
                name, ref = rest.split("?ref=")
                got = self.files.get((repo, ref, name))
                return (200, {"sha": got}) if got else (404, None)
            import base64
            self.files[repo, body["branch"], rest] = hub_pr.sha_of(base64.b64decode(body["content"]))
            return 201, {}
        if "/git/ref/heads/" in path:
            return (200, {"object": {"sha": "x"}}) if path.rsplit("/", 1)[1] in self.branches else (404, None)
        if path.endswith("/git/refs"):
            self.branches.add(body["ref"].rsplit("/", 1)[1])
            return 201, {}
        if "/pulls?" in path:
            return 200, self.prs
        if path.endswith("/pulls"):
            self.prs = [{"state": "open", "html_url": "url"}]
            return 201, self.prs[0]
        return 200, {}


def test_sending_once(tmp_path, capsys):
    now, gh = datetime(2027, 1, 5, 9, tzinfo=KINSHASA), FakeGitHub()
    gh.files[hub_pr.UPSTREAM, "main", "model-metadata/kawrydav-blend.yml"] = "an older version"
    assert hub_pr.submit(CONFIG, gh, now, tmp_path) == 0 and not gh.prs
    (tmp_path / "2027-01-09-kawrydav-blend.csv").write_bytes(b"a,b\n1,2\n")
    hub_pr.submit(CONFIG, gh, now, tmp_path)
    assert "opened" in capsys.readouterr().out and len(gh.files) == 3   # the older description, and on our branch the forecast and the new one
    hub_pr.submit(CONFIG, gh, now, tmp_path)
    assert "unchanged" in capsys.readouterr().out
    gh.files[hub_pr.UPSTREAM, "main", "model-output/kawrydav-blend/2027-01-09-kawrydav-blend.csv"] = "anything"
    hub_pr.submit(CONFIG, gh, now, tmp_path)
    assert "already in the hub" in capsys.readouterr().out
    assert hub_pr.sha_of(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_registering_before_the_first_forecast(tmp_path, capsys):
    gh = FakeGitHub()
    for expected in ("opened", "unchanged"):
        assert hub_pr.submit(CONFIG, gh, datetime(2026, 12, 31, 9, tzinfo=KINSHASA), tmp_path) == 0
        assert expected in capsys.readouterr().out
    assert [k[1:] for k in gh.files] == [("kawrydav-blend-metadata", "model-metadata/kawrydav-blend.yml")]


def test_model_description():
    yaml = pytest.importorskip("yaml")
    config = submission.load_config()
    m = yaml.safe_load((submission.ROOT / "hub" / f"{submission.model_id(config)}.yml").read_text(encoding="utf-8"))
    assert f"{m['team_abbr']}-{m['model_abbr']}" == submission.model_id(config)
    assert len(m["model_details"]["methods"]) <= 200 and m["license"] == "CC-BY-4.0"
    assert {"team_name", "model_name", "model_contributors"} <= set(m)
