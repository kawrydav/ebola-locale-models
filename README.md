# Ebola nowcasts and forecasts for DR Congo

Weekly estimates of confirmed Ebola cases (Bundibugyo virus) in the Democratic Republic of the Congo, for the
[BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub): the country, its affected provinces and their health zones, by the week people fell
ill. Each forecast covers the last five weeks, whose numbers are still incomplete, and four weeks from the present one on, as 100 possible paths per place.
Model name: `kawrydav-blend`. It is a sister of [flusight-locale-models](https://github.com/kawrydav/flusight-locale-models),
[covid-locale-models](https://github.com/kawrydav/covid-locale-models), [rsv-locale-models](https://github.com/kawrydav/rsv-locale-models),
[canada-locale-models](https://github.com/kawrydav/canada-locale-models) and [respicast-locale-models](https://github.com/kawrydav/respicast-locale-models).

**Status:** new, nothing submitted yet. This is an independent, experimental project, not official public health advice.

## How the forecast works

1. **Late reports** (`nowcast.py`). People are counted by the week they fell ill but reported days or weeks later, so less than a third of the newest week's
   cases are known when a forecast is made. The hub keeps every earlier release of its data. Comparing each release with the next shows how fast the numbers
   for a week fill up. The newest weeks are completed accordingly, with recent releases counting most. Each province has its own speed; those with few cases are
   pulled to the country's.
2. **The level** (`nowcast.py`). The completed numbers are noisy, so they are smoothed: the true level is a random walk on the log scale, and each week
   is weighed against its neighbours by how reliable it is. The newest week does not count here: the hub knew only 14 to 32% of its cases in past
   rounds, and that share jumps around. It takes its level from the weeks before, and the cases already known are its minimum.
3. **A second opinion** (`reports.py`, `model.py`). Sometimes the hub's data arrives later than usual, which looks like a fall in cases. The daily situation
   reports of Congo's public health institute (INSP) count cases by the day they are reported. The level is moved half way to the one they suggest.
   Ituri and Nord-Kivu have their own totals in the reports, so they and their zones follow those; other provinces follow the country.
4. **The coming weeks** stay at about the same level, with a growing range. In West Africa 2014-15 and Kivu 2018-20, only about a tenth of
   a recent rise or fall continued.
5. **Health zones** share their province's missing and future cases, at random, by their recent cases.
6. **Zones without cases** (`newzones.py`). Untouched zones in affected provinces get a small chance of a first case. It depends on cases in other zones and how
   strongly they are connected by road and by people moving, on population, on how often new zones appeared lately, and on a factor for each
   province. Zones that had cases but have been quiet for 10 weeks get a chance of a return.
7. **Zones already in the news** (`announced.py`). The daily reports often name a newly affected zone before the hub's data shows it. Such a zone gets
   a high chance of cases, which falls the longer the hub does not confirm it. If it is real, it follows the first weeks of zones named earlier.

We also tested weather, following trends, a learned effect for every health zone, and travel for zones that already have cases. None of them helped reliably.

## No ready-made forecasting models

We do not use pretrained, general-purpose forecasting models such as Amazon's Chronos. Anyone can run those as they are. These forecasts are meant to
come from our own choice and combination of data, clues, corrections and models.

## How good it is

Backtest on the hub's own releases since November 15, 2026, with what was known at the time. Error (weighted interval score) relative to the hub's baseline on the
same forecasts, lower is better:

| | Weeks already over | This week and later |
|---|---|---|
| Country | **0.41** | **0.70** |
| Provinces | **0.46** | **0.81** |
| Health zones | **0.47** | **0.84** |

Please read this with care. The baseline could be compared in only four rounds for past weeks and two for coming ones, and the
model was chosen on these same rounds, so expect it to do less well in new ones. Until December 31, 2026, the delay of every single case was used instead of the hub's
earlier releases. The releases need some history: with only two or three pairs of them, on November 1 and 8, they did clearly worse. In a second test, on weeks rebuilt
from the reporting delays without the daily reports, leaving out the newest week made provinces about 12% worse. Chances of cases in untouched zones rank the zones well, but the higher ones have been too high:
when we said about 11%, it happened about 6% of the time (measured before the named zones were added). These chances are for a health zone in a given week, and rest on very few events.

## Use

Needs Python 3.11 or newer, and `pdftotext` (from poppler) for the daily reports. Without it the forecast is made without them.

    pip install -e ".[dev]"
    python -m localeebola forecast     # download the newest data and write a forecast to practice/
    pytest                             # run the tests

## Maps

    python -m localeebola maps         # two maps of the latest saved forecast, in a folder maps/ beside it

One map shows the provinces, the other the health zones with most of the cases. The numbers are the confirmed cases expected among people who fall ill in the
four weeks from the round's reference week on: the median, and for provinces also the 80% range. Where less than one case is expected, the map shows the chance
of any case. To map another forecast, add its file: `python -m localeebola maps forecasts/FILE.csv`.

## Weekly forecasts

The hub's data arrives on Sundays, and rounds close at the end of Tuesday, Kinshasa time. On Tuesdays, GitHub runs `python -m localeebola weekly` every hour
(`.github/workflows/weekly.yml`). The first run that finds the new data saves a forecast to `forecasts/` and sends it to the hub as a pull request from the
fork named in `settings.toml`. If the hub does not know the model yet, its description is sent first. This needs a GitHub token with `public_repo` access, saved as the repository secret `EBOLA_PR_TOKEN`.

**How each forecast was made** is kept in `forecasts/records/`, one file per forecast (`record.py`): the version of the code, all settings, the software
versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed. The inputs themselves are not copied there.

## Data and license

All data is downloaded at each run, and none of it is stored here.

- **Cases:** Surveillance data: Institut National de Santé Publique (INSP) and the Incident Management Support Team (IMST), Democratic Republic of the Congo.
  Processed by the Atlantic Coast Center for Infectious Disease Dynamics and Analytics (ACCIDDA) and the Kinshasa School of Public Health, University of
  Kinshasa, and distributed through the [BDBV Modeling Hub](https://github.com/InsightNet-US/BDBV-Modeling-Hub), accessed at each run
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). If you plan a publication, the hub asks you to contact INSP/IMST and the hub first.
- **Daily situation reports:** [INSP](https://insp.cd/), all rights reserved. Only read at each run; neither the reports nor their numbers are published here.
- **Places:** compiled by the INRB and partners in [Ebola_DRC_2026](https://github.com/INRB-UMIE/Ebola_DRC_2026). Road travel times: © OpenStreetMap contributors
  ([ODbL](https://www.openstreetmap.org/copyright)), routed with OSRM. Relocations between health zones: [Flowminder](https://www.flowminder.org), from Vodacom data.
  Population: [WorldPop](https://www.worldpop.org) (CC BY 4.0).
- **Forecasts** in `forecasts/` and those sent to the hub are released under CC-BY-4.0.
- **Code:** Copyright (c) 2026 kawrydav, released under the [MIT License](LICENSE).
