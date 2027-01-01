"""Two maps of a saved forecast, with its numbers written on them: one by province, one by health zone.

Both show the cases of the four weeks from the reference week on, added up. Needs matplotlib (pip install -e ".[maps]").
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA, ROOT, WEEK, Places

AHEAD = 4
MAIN = .03            # the map of health zones covers the provinces with at least this share of the country's cases
NEAR = .2             # it includes zones this close, in degrees, where a case is possible
CHANCE = .05          # zones with less than one case expected show their chance of any case from here on
INK, SOFT, LINE, EMPTY = "#191919", "#666666", "#c4c4c4", "#efefef"
BLUES = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e")
STEPS = {"province": (1, 10, 100, 500, 1000, 5000), "zone": (1, 10, 50, 100, 200, 500)}
CREDIT = ("Cases: INSP and IMST, DR Congo, through the BDBV Modeling Hub (CC BY 4.0). Borders: GRID3 (CC BY 4.0). "
          "Independent project, not official public health advice.")


def newest(folders=(ROOT / "forecasts", ROOT / "practice")) -> Path:
    """The saved forecast of the latest round; a real one goes before a practice one."""
    found = [(p.name[:10], -i, p) for i, f in enumerate(folders) for p in Path(f).glob("20*-*.csv")]
    if not found:
        raise SystemExit("no saved forecast yet; make one with: python -m localeebola forecast")
    return max(found)[2]


def summary(forecast: pd.DataFrame) -> pd.DataFrame:
    """Per place: the middle and the 80% range of all cases in the four weeks, and the chance of at least one."""
    first = pd.Timestamp(forecast["reference_date"].iloc[0])
    weeks = [str((first + i * WEEK).date()) for i in range(AHEAD)]
    t = forecast[forecast["target_end_date"].isin(weeks)]
    if t["target_end_date"].nunique() != AHEAD:
        raise ValueError(f"the forecast does not cover the {AHEAD} weeks from {first.date()} on")
    x = t.groupby(["location", "output_type_id"])["value"].sum().unstack()
    q = x.quantile([.1, .5, .9], axis=1).T
    return pd.DataFrame({"low": q[.1], "middle": q[.5], "high": q[.9], "chance": (x > 0).mean(axis=1)})


@dataclass
class Shape:
    """Borders of a health zone as a list of polygons, each a list of rings of points."""
    code: str
    name: str
    province: str
    polygons: list

    def spot(self, n: int = 24) -> tuple[float, float, float]:
        """A point well inside the largest polygon, for the label, and its distance to the border."""
        from matplotlib.path import Path as Ring
        ring = max((p[0] for p in self.polygons), key=_area)
        low, high = ring.min(0), ring.max(0)
        grid = np.stack(np.meshgrid(*(np.linspace(a, b, n) for a, b in zip(low, high))), -1).reshape(-1, 2)
        inside = grid[Ring(ring).contains_points(grid)]
        if not len(inside):
            return (*ring.mean(0), 0.0)
        edge = ring[:: max(len(ring) // 400, 1)]
        away = np.sqrt(((inside[:, None] - edge[None]) ** 2).sum(-1)).min(1)
        return (*inside[away.argmax()], away.max())


def _area(ring: np.ndarray) -> float:
    x, y = ring.T
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def shapes(folder: Path = DATA) -> list[Shape]:
    places = Places(folder)
    code = dict(zip(places.names, places.zones))
    out = []
    for f in json.loads((folder / "places/drc_health_zones.geojson").read_text(encoding="utf-8"))["features"]:
        g, p = f["geometry"], f["properties"]
        parts = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        out.append(Shape(code.get(p["nom"], ""), p["nom"], p["province"], [[np.array(r, float)[:, :2] for r in part] for part in parts]))
    return out


def outlines(zones: list[Shape], gap: float = .004) -> dict[str, np.ndarray]:
    """{province: its border as single lines}: the edges with the province on one side only. Looks a little to both sides of each edge (gap, in
    degrees), because the borders of neighboring zones do not always match exactly."""
    from matplotlib.path import Path as Ring
    out = {}
    for province in {z.province for z in zones}:
        rings = [part[0] for z in zones if z.province == province for part in z.polygons]
        edges = np.concatenate([np.stack([r[:-1], r[1:]], 1) for r in rings])
        same = np.sort(np.round(edges, 6).view("c16").reshape(-1, 2), 1)
        _, first, count = np.unique(same, axis=0, return_index=True, return_counts=True)
        edges = edges[first[count == 1]]
        along = edges[:, 1] - edges[:, 0]
        across = np.stack([-along[:, 1], along[:, 0]], 1) / np.maximum(np.hypot(*along.T), 1e-12)[:, None] * gap
        sides = np.concatenate([edges.mean(1) + across, edges.mean(1) - across])
        inside = np.zeros(len(sides), bool)
        for r in rings:
            near = ((sides >= r.min(0)) & (sides <= r.max(0))).all(1) & ~inside
            inside[near] = Ring(r).contains_points(sides[near])
        left, right = inside.reshape(2, -1)
        out[province] = _long_lines(edges[left != right])
    return out


def _long_lines(edges: np.ndarray, shortest: float = .2, near: float = .02) -> np.ndarray:
    """Without the tiny leftovers inside a province, where the borders of its zones do not match: lines shorter than this that are not near others
    (both in degrees)."""
    ends = np.round(edges, 6).view("c16").reshape(-1, 2)
    points, at = np.unique(ends, return_inverse=True)
    at, group = at.reshape(-1, 2), np.arange(len(points))
    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i
    for i, j in at:
        group[root(i)] = root(j)
    cells = {}
    for i, cell in enumerate(zip(*(np.floor(x / near).astype(int) for x in (points.real, points.imag)))):
        cells.setdefault(cell, i)
        group[root(i)] = root(cells[cell])
    for (x, y), i in cells.items():
        for step in ((0, 1), (1, -1), (1, 0), (1, 1)):
            if (x + step[0], y + step[1]) in cells:
                group[root(i)] = root(cells[x + step[0], y + step[1]])
    line = np.array([root(i) for i in at[:, 0]], int)
    length = np.bincount(line, np.hypot(*(edges[:, 1] - edges[:, 0]).T), minlength=len(points))
    return edges[length[line] >= shortest]


def _number(v: float) -> str:
    """Large numbers are rounded to two or three digits: more would pretend to a precision the forecast does not have."""
    v = float(v)
    return f"{round(v, -1):,.0f}" if v >= 200 else f"{np.floor(v + .5):.0f}"


def _level(v: float, steps) -> int:
    """0 for less than one case, then 1, 2, ... for the color steps."""
    return int(np.searchsorted(steps, np.floor(v + .5), side="right"))


def _day(d: pd.Timestamp, year: bool = True) -> str:
    return f"{d:%B} {d.day}" + (f", {d.year}" if year else "")


def _draw(ax, zones, color, width=None):
    """Fills the zones; without a width, the lines between them are hidden."""
    from matplotlib.collections import PathCollection
    from matplotlib.path import Path as Line
    paths = []
    for z in zones:
        rings = [r for part in z.polygons for r in part]
        codes = np.concatenate([np.r_[Line.MOVETO, np.full(len(r) - 2, Line.LINETO), Line.CLOSEPOLY] for r in rings])
        paths.append(Line(np.concatenate(rings), codes))
    ax.add_collection(PathCollection(paths, facecolors=[color(z) for z in zones], edgecolors=LINE if width else [color(z) for z in zones],
                                     linewidths=width or .6, transform=ax.transData))


def _borders(ax, lines, width, color=SOFT):
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(np.concatenate(list(lines.values())), colors=color, linewidths=width, capstyle="round"))


def _legend(fig, steps, top, where, title):
    from matplotlib.patches import Patch
    used = [s for s in steps if s <= max(np.floor(top + .5), 1)]
    names = [f"{a:,} to {b - 1:,}" for a, b in zip(used, used[1:])] + [f"{used[-1]:,} or more"]
    boxes = [Patch(facecolor=EMPTY, edgecolor=LINE, label="No forecast"), Patch(facecolor="white", edgecolor=LINE, label="Less than 1")]
    boxes += [Patch(facecolor=c, edgecolor=LINE, label=n) for c, n in zip(BLUES, names)]
    fig.legend(handles=boxes, loc="upper left", bbox_to_anchor=where, frameon=False, fontsize=10.5, labelcolor=INK, title=title, title_fontsize=10.5,
               alignment="left", handlelength=1.5, handleheight=1.1, borderpad=0, borderaxespad=0)


def _ink(level: int) -> str:
    return "white" if level >= 5 else INK


def _halo(color):
    from matplotlib.patheffects import withStroke
    return [withStroke(linewidth=2.5, foreground=color)]


def _cross(a, b, c, d) -> bool:
    """Whether the lines from a to b and from c to d cross."""
    side = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def _place(ax, labels, limits):
    """Writes the labels [(x, y, lines, fill, ink, room)], the most important first; lines are [(text, size, weight, style)], room is the distance
    from the spot to the border. First come those that fit into their zone. The others go to the nearest free spot, with a line to their zone."""
    fig = ax.figure
    draw = fig.canvas.get_renderer()
    point = fig.dpi / 72
    taken, drawn, dots = [], [], np.array([ax.transData.transform((x, y)) for x, y, *_ in labels])
    low, high = ax.transData.transform((limits[0][0], limits[1][0])), ax.transData.transform((limits[0][1], limits[1][1]))

    def size(lines):
        boxes = [draw.get_text_width_height_descent(t, ax.text(0, 0, t, fontsize=s, weight=w, style=i, visible=False).get_fontproperties(), False) for t, s, w, i in lines]
        return max(b[0] for b in boxes), [1.22 * s * point for _, s, _, _ in lines]

    def free(box, own):
        a, c, b, d = box
        if a < low[0] or b > high[0] or c < low[1] or d > high[1]:
            return False
        if any(a < q[2] and b > q[0] and c < q[3] and d > q[1] for q in taken):
            return False
        return own or not ((dots[:, 0] > a) & (dots[:, 0] < b) & (dots[:, 1] > c) & (dots[:, 1] < d)).any()

    def clear(dot, at):
        """Whether the line from a zone to its label misses the other labels and lines."""
        if any(_cross(dot, at, *other) for other in drawn):
            return False
        line = dot + np.linspace(0, 1, 40)[:, None] * (at - dot)
        return not any(((line[:, 0] > q[0]) & (line[:, 0] < q[2]) & (line[:, 1] > q[1]) & (line[:, 1] < q[3])).any() for q in taken)

    wide = (high[0] - low[0]) / (limits[0][1] - limits[0][0])
    todo = [(*label, dot, *size(label[2])) for label, dot in zip(labels, dots)]
    fits = [w / 2 <= 1.5 * room * wide and sum(heights) / 2 <= 1.5 * room * wide for *_, room, _, w, heights in todo]
    for own, (x, y, lines, fill, ink, room, dot, w, heights) in sorted(zip(fits, todo), key=lambda t: not t[0]):
        h = sum(heights)
        at = None
        if own and free((dot[0] - w / 2, dot[1] - h / 2, dot[0] + w / 2, dot[1] + h / 2), True):
            at = dot
        else:
            for far in np.arange(1.2, 14, .3):
                spots = [dot + far * h * np.array([np.cos(t) * 1.3, np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 32, endpoint=False)]
                at = next((p for p in spots if free((p[0] - w / 2 - 4, p[1] - h / 2 - 4, p[0] + w / 2 + 4, p[1] + h / 2 + 4), False) and clear(dot, p)), None)
                if at is not None:
                    break
        if at is None:
            continue
        taken.append((at[0] - w / 2 - 3, at[1] - h / 2 - 2, at[0] + w / 2 + 3, at[1] + h / 2 + 2))
        moved = at is not dot
        if moved:
            drawn.append((dot, at))
            to = ax.transData.inverted().transform(at)
            ax.plot([x, to[0]], [y, to[1]], color=INK, lw=.8, zorder=4)
            ax.plot(x, y, "o", ms=3.5, color=INK, zorder=5)
            from matplotlib.patches import FancyBboxPatch
            a, c = ax.transData.inverted().transform(at - (w / 2, h / 2))
            b, d = ax.transData.inverted().transform(at + (w / 2, h / 2))
            pad = 3 * (b - a) / w
            ax.add_patch(FancyBboxPatch((a, c), b - a, d - c, boxstyle=f"round,pad={pad},rounding_size={pad}", facecolor=fill, edgecolor=INK, lw=.8, zorder=6))
        top = at[1] + h / 2
        for (t, s, weight, style), tall in zip(lines, heights):
            px, py = ax.transData.inverted().transform((at[0], top - tall / 2))
            ax.text(px, py, t, ha="center", va="center_baseline", fontsize=s, weight=weight, style=style, color=ink, zorder=7, path_effects=_halo(fill))
            top -= tall


def _figure(size, title, forecast, practice):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["font.family"] = [f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in {e.name for e in font_manager.fontManager.ttflist}]
    first = pd.Timestamp(forecast["reference_date"].iloc[0])
    start, end = first - WEEK + pd.Timedelta(days=1), first + (AHEAD - 1) * WEEK
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.04, 1 - .35 / size[1], title, fontsize=20, weight="bold", color=INK, va="top")
    period = f"{_day(start, start.year != end.year)} to {_day(end)}"
    fig.text(.04, 1 - .78 / size[1], f"Confirmed cases among people falling ill from {period} (four weeks)", fontsize=12.5, color=SOFT, va="top")
    made = pd.Timestamp(forecast["forecast_date"].iloc[0])
    what = "Practice forecast, not submitted" if practice else "Forecast kawrydav-blend"
    fig.text(.04, .12 / size[1] + .012, f"{what}, round of {_day(first)}, made on {_day(made)}.\n{CREDIT}", fontsize=8.5, color=SOFT, va="bottom", linespacing=1.5)
    return fig, plt


def _axes(fig, box, limits):
    ax = fig.add_axes(box)
    (a, b), (c, d) = limits
    ax.set(xlim=(a, b), ylim=(c, d), aspect="equal")
    ax.axis("off")
    return ax


def _limits(zones, pad=.15):
    p = np.concatenate([part[0] for z in zones for part in z.polygons])
    (a, c), (b, d) = p.min(0) - pad, p.max(0) + pad
    return (a, b), (c, d)


def by_province(forecast, s, zones, path, practice=False):
    steps = STEPS["province"]
    code = {z.province: z.code.rsplit("-", 1)[0] for z in zones if z.code}
    top = s.loc[[c for c in code.values() if c in s.index], "middle"].max()

    def level(c):
        return _level(s.at[c, "middle"], steps)

    def color(z):
        c = code.get(z.province)
        return EMPTY if c not in s.index else ("white", *BLUES)[level(c)]

    fig, plt = _figure((11, 11.6), "Ebola forecast by province", forecast, practice)
    ax = _axes(fig, (.02, .07, .96, .83), _limits(zones, .3))
    _draw(ax, zones, color)
    _borders(ax, outlines(zones), .9)
    for province, c in code.items():
        if c not in s.index:
            continue
        v, own = s.loc[c], [z for z in zones if z.province == province]
        x, y = _province_spot(own)
        small = f"{_number(v.low)} to {_number(v.high)}" if v.middle >= 1 else f"{v.chance:.0%} chance"
        for dy, text, size, weight in ((.42, province, 9.5, "normal"), (0, _number(v.middle), 16, "bold"), (-.42, small, 9, "normal")):
            ax.text(x, y + dy, text, ha="center", va="center", fontsize=size, weight=weight, color=_ink(level(c)), path_effects=_halo(color(own[0])))
    cd = s.loc["CD"]
    fig.text(.04, .875, _number(cd.middle), fontsize=30, weight="bold", color=INK, va="top")
    fig.text(.04, .833, f"in the whole country\n80% range: {_number(cd.low)} to {_number(cd.high)}", fontsize=11, color=SOFT, va="top", linespacing=1.5)
    fig.text(.04, .302, "Small numbers: 80% range, or the chance\nof any case where less than 1 is expected", fontsize=10.5, color=INK, va="top", linespacing=1.5)
    _legend(fig, steps, top, (.04, .25), "Cases in four weeks")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _province_spot(zones):
    """Middle of the province, by area."""
    rings = [max((p[0] for p in z.polygons), key=_area) for z in zones]
    w = np.array([_area(r) for r in rings])
    return tuple((np.array([(r.min(0) + r.max(0)) / 2 for r in rings]) * w[:, None]).sum(0) / w.sum())


def by_zone(forecast, s, zones, path, practice=False):
    """The map covers the zones with at least one case expected, in the provinces with most of the cases; the others are listed beside it."""
    steps = STEPS["zone"]
    main = {p for p in s.index if p.count("-") == 1 and s.at[p, "middle"] >= MAIN * s.at["CD", "middle"]}
    known = [z for z in zones if z.code in s.index]
    busy = [z for z in known if _level(s.at[z.code, "middle"], steps)]
    core = [z for z in busy if z.code.rsplit("-", 1)[0] in main] or busy or known
    (a, b), (c, d) = _limits(core, NEAR)
    near = [z for z in known if s.at[z.code, "chance"] >= CHANCE and a < z.spot()[0] < b and c < z.spot()[1] < d]
    (a, b), (c, d) = _limits(core + near, .08)
    spots = np.array([z.spot()[:2] for z in known if s.at[z.code, "chance"] >= CHANCE])
    spots = spots[(spots > (a, c)).all(1) & (spots < (b, d)).all(1)]
    (a, c), (b, d) = np.minimum((a, c), spots.min(0) - NEAR), np.maximum((b, d), spots.max(0) + NEAR)   # room for labels at the edge
    limits = (a, b), (c, d)

    def color(z):
        return EMPTY if z.code not in s.index else ("white", *BLUES)[_level(s.at[z.code, "middle"], steps)]

    wide, side, head, foot = 11.5, 3.3, 1.25, .95   # inches: the map, the column beside it, and the space above and below
    height = wide * (d - c) / (b - a)
    fig, plt = _figure((wide + side, height + head + foot), "Ebola forecast by health zone", forecast, practice)
    full = height + head + foot
    ax = _axes(fig, (side / (wide + side), foot / full, .985 * wide / (wide + side), height / full), limits)
    _draw(ax, zones, color, .5)
    _borders(ax, outlines(zones), 1.5)
    ax.set(xlim=(a, b), ylim=(c, d))
    fig.canvas.draw()
    labels, outside = [], []
    for z in sorted(known, key=lambda z: (-s.at[z.code, "middle"], -s.at[z.code, "chance"])):
        v, (x, y, room) = s.loc[z.code], z.spot()
        k = _level(v.middle, steps)
        if not k and v.chance < CHANCE:
            continue
        if not (a < x < b and c < y < d):
            outside.append((z, v, k))
            continue
        number = (_number(v.middle), 13, "bold", "normal") if k else (f"{v.chance:.0%}", 9, "normal", "italic")
        labels.append((x, y, [number, (z.name, 7.5, "normal", "normal")], color(z), _ink(k) if k else SOFT, room))
    _place(ax, labels, limits)
    top = max((s.at[z.code, "middle"] for z in known), default=0)
    left, y = .04, 1 - (head + .1) / full
    _legend(fig, steps, top, (left, y), "Cases in four weeks")
    note = "Bold: number of cases\nItalic: chance of any case,\nwhere less than 1 is expected\n(shown from 5%)"
    far = [f"{z.name}: {_number(v.middle)}" if k else f"{z.name}: {v.chance:.0%}" for z, v, k in outside]
    if far:
        note += "\n\nOutside this map\n" + "\n".join(far[:14]) + (f"\nand {len(far) - 14} more zones" if len(far) > 14 else "")
    fig.text(left, y - 2.55 / full, note, fontsize=10.5, color=INK, va="top", linespacing=1.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make(file: Path | None = None, out: Path | None = None, source: Path = DATA) -> list[Path]:
    file = Path(file) if file else newest()
    forecast = pd.read_csv(file)
    practice = file.parent.name != "forecasts"
    s, zones = summary(forecast), shapes(source)
    out = Path(out) if out else file.parent / "maps"
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for name, draw in (("provinces", by_province), ("health-zones", by_zone)):
        path = out / f"{file.name[:10]}-{name}.png"
        draw(forecast, s, zones, path, practice)
        done.append(path)
        print(f"Saved {path}")
    return done
