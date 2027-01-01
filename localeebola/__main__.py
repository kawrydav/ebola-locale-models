"""python -m localeebola update | forecast | weekly [--practice FOLDER] | submit [--check] | maps [FILE] [--out FOLDER]"""
import argparse
from datetime import datetime
from pathlib import Path

from . import data, hub_pr, record, weekly
from .submission import KINSHASA, ROOT, load_config


def main():
    p = argparse.ArgumentParser(prog="localeebola")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download the hub's newest data")
    sub.add_parser("forecast", help="forecast from the newest release, saved to practice/")
    w = sub.add_parser("weekly", help="unattended job: update, check, and save this week's forecast if the data is out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the newest release, saving to this folder")
    s = sub.add_parser("submit", help="send this week's saved forecast to the hub as a pull request (needs EBOLA_PR_TOKEN)")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the fork")
    m = sub.add_parser("maps", help="two maps with the forecast's numbers on them, by province and by health zone (needs matplotlib)")
    m.add_argument("file", nargs="?", help="a saved forecast; without it, the one of the latest round")
    m.add_argument("--out", metavar="FOLDER", help="where to save them; without it, in maps/ beside the forecast")
    a = p.parse_args()
    if a.cmd == "maps":
        from . import maps
        maps.make(a.file, a.out)
        return
    config, now = load_config(), datetime.now(KINSHASA)
    if a.cmd == "submit":
        gh = hub_pr.from_env()
        if gh is None and a.check:
            print("EBOLA_PR_TOKEN is not set yet: forecasts can be made but not sent")
            return
        if gh is None:
            raise SystemExit("EBOLA_PR_TOKEN is not set")
        raise SystemExit(hub_pr.check_access(config, gh) if a.check else hub_pr.submit(config, gh, now))
    data.update()
    if a.cmd == "update":
        return
    practice = "practice" if a.cmd == "forecast" else a.practice
    folder = Path(practice) if practice else ROOT / "forecasts"
    with record.keep(folder, folder / "records", data.DATA, config):
        code = weekly.run(config, now, folder, bool(practice))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
