import json

import numpy as np
import pandas as pd
import pytest

from localeebola import maps


def forecast():
    """Two zones in one province: 10 cases a week in the first, and a case in a quarter of the paths in the second."""
    weeks = pd.date_range("2026-11-28", periods=9, freq="7D").strftime("%Y-%m-%d")
    rows = [(w, place, i, value) for w in weeks for i in range(100)
            for place, value in (("CD", 10), ("CD-NK", 10), ("CD-NK-01", 10), ("CD-NK-02", int(i < 25 and w == weeks[-1])))]
    t = pd.DataFrame(rows, columns=["target_end_date", "location", "output_type_id", "value"])
    return t.assign(reference_date="2027-01-02", forecast_date="2027-01-01")


def square(x, y, extra=()):
    return [[x, y], *extra, [x + 1, y], [x + 1, y + 1], [x, y + 1], [x, y]]


@pytest.fixture
def places(tmp_path):
    """Two zones side by side; on their common border, only the second has an extra point."""
    one, two = square(28, 0), [[29, 0], [30, 0], [30, 1], [29, 1], [29, .4], [29, 0]]
    zone = lambda name, code, ring, kind: {"properties": {"nom": name, "zscode": code, "province": "Nord-Kivu", "worldpop": {"pop_count": {"pop_count": 1000}}},
                                           "geometry": {"type": kind, "coordinates": [ring] if kind == "Polygon" else [[ring]]}}
    (tmp_path / "places").mkdir()
    (tmp_path / "hub/auxiliary-data").mkdir(parents=True)
    zones = [zone("Beni", "a", one, "Polygon"), zone("Oicha", "b", two, "MultiPolygon")]
    (tmp_path / "places/drc_health_zones.geojson").write_text(json.dumps({"features": zones}))
    (tmp_path / "hub/auxiliary-data/health-zone-code-mapping.csv").write_text("location,location_name,parent,Code_DHIS2\nCD-NK-01,Beni,Nord Kivu,a\nCD-NK-02,Oicha,Nord Kivu,b\n")
    for f in ("osrm__travel_time__static.matrix.csv", "flowminder__outflow_202604__static.matrix.csv"):
        pd.DataFrame(1., ["Beni", "Oicha"], ["Beni", "Oicha"]).to_csv(tmp_path / "places" / f)
    return tmp_path


def test_numbers_cover_the_four_weeks_from_the_reference_week():
    s = maps.summary(forecast())
    assert s.loc["CD-NK-01", ["low", "middle", "high", "chance"]].tolist() == [40, 40, 40, 1]
    assert s.at["CD-NK-02", "middle"] == 0 and s.at["CD-NK-02", "chance"] == .25
    with pytest.raises(ValueError):
        maps.summary(forecast().query("target_end_date < '2027-01-20'"))


def test_numbers_are_not_more_precise_than_the_forecast():
    assert [maps._number(v) for v in (0, 1.5, 11.5, 199, 593.5, 2053)] == ["0", "2", "12", "199", "590", "2,050"]
    assert [maps._level(v, (1, 10, 50)) for v in (.4, .5, 9.4, 9.5, 80)] == [0, 1, 1, 2, 3]   # the color fits the written number


def test_the_border_of_a_province_has_no_lines_between_its_zones(places):
    border = maps.outlines(maps.shapes(places))["Nord-Kivu"]
    assert not (np.abs(border.mean(1)[:, 0] - 29) < .01).any()
    assert np.hypot(*(border[:, 1] - border[:, 0]).T).sum() == pytest.approx(6)


def test_leftovers_are_removed_but_gaps_do_not_cut_a_border():
    line = np.array([[[x, 0], [x + .09, 0]] for x in np.arange(0, 1, .1)])   # short pieces with small gaps
    speck = np.array([[[.5, .5], [.51, .5]]])
    assert len(maps._long_lines(np.concatenate([line, speck]))) == len(line)


def test_both_maps_are_drawn(places, tmp_path):
    (tmp_path / "practice").mkdir()
    file = tmp_path / "practice/2027-01-02-kawrydav-blend.csv"
    forecast().to_csv(file, index=False)
    done = maps.make(file, source=places)
    assert [p.name for p in done] == ["2027-01-02-provinces.png", "2027-01-02-health-zones.png"] and all(p.stat().st_size > 20_000 for p in done)


def test_the_newest_real_forecast_goes_first(tmp_path):
    real, practice = tmp_path / "forecasts", tmp_path / "practice"
    for f in (real / "2027-01-09-x.csv", practice / "2027-01-09-x.csv", practice / "2027-01-02-x.csv"):
        f.parent.mkdir(exist_ok=True)
        f.touch()
    assert maps.newest((real, practice)) == real / "2027-01-09-x.csv"


def test_crossing_lines_are_noticed():
    assert maps._cross((0, 0), (1, 1), (0, 1), (1, 0)) and not maps._cross((0, 0), (1, 1), (1, 0), (2, 1))
