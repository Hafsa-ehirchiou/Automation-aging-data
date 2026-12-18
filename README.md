# Automation-aging-data
Data and replication files for our research project on automation and aging in Korean manufacturing

# Can automation offset aging? — Project data and code

This repository holds all the data and code used in our project on industrial
robots and population aging in Korean manufacturing.

## How the repository is organized

There is one folder per data source. Most folders follow the same layout:

| Subfolder | Content |
|---|---|
| `1_raw` | Files exactly as downloaded or extracted from the source |
| `2_description` | Official documentation from the source (methodology, classifications, questionnaires) |
| `3_derived` | Cleaned tables that we built from the raw files and used in the analysis |
| `README - … .docx / .pdf` | Our notes on the source: where and when it was collected, variables, units, limits, first results |

The folder READMEs are the place to look for details. Most are written in
Korean.

## Robot prices, shipments and trade

| Folder | Source | Content | Period |
|---|---|---|---|
| `JARA data` | Japan Robot Association | Orders, production and shipments of manipulators and robots (units and million yen), annual and quarterly; derived shipment tables and unit values, with and without electronic component mounting machines | 2014–2025 (quarterly to 2026 Q3) |
| `BOJ robot price index (CGPI)` | Bank of Japan, Corporate Goods Price Index (2020 base) | Monthly price indices for the item "robots": export price index in yen and in contract currency, domestic index, plus aggregate indices; annual averages | from 1990 / 2000, to October 2026 |
| `BOK ECOS robot prices and exchange rates` | Bank of Korea, ECOS | Producer and import price indices for "industrial robots", aggregate price indices, and annual average KRW/JPY and KRW/USD exchange rates | 2000–2025 |
| `Customs HS847950 robots (KCS)` | Korea Customs Service trade statistics | Imports and exports of industrial robots (HS 8479.50) in weight and value, by sub-item and by partner country; import shares and value per kg | 2016–2025 |
| `UN Comtrade HS847950 robots` | UN Comtrade | Korean imports and Japanese exports of HS 8479.50 (value, quantity, net weight) | 2012–2025 |
| `Robot industry survey (KOSIS)` | Korea Association of AI & Robot Industry, via KOSIS | Sales and number of firms in the Korean robot industry by segment | 2019–2024 |

## Labor, population and firms

| Folder | Source | Content | Period |
|---|---|---|---|
| `MOEL wages by age (KOSIS)` | Ministry of Employment and Labor, Survey on Labor Conditions by Employment Type | Wages and number of workers by industry, age group, education and sex; share of workers aged 55+ in the manufacturing wage bill; elasticity estimates and their code | 2009–2025 |
| `MOEL labor cost by firm size (KOSIS)` | Ministry of Employment and Labor, Enterprise Labor Cost Survey | Labor cost per regular worker by firm size, all industries and manufacturing | 2019–2024 |
| `Establishment census (KOSIS)` | Statistics Korea, Census on Establishments | Number of establishments and workers, all industries and manufacturing | 2024 |
| `KOSIS data` | Statistics Korea, KOSIS | Population projections by sex and age (DT_1BPA001); employment by industry and age, 2024 H1 (DT_1ES3B27S); use of Fourth Industrial Revolution technologies by firms, 2022 and 2024 (DT_1EP1237, DT_1EP1337) | see file names |
| `MIDS` | Statistics Korea, Survey of Business Activities (기업활동조사) | Firm-level microdata downloaded from MDIS (two zip files: 2017–2019 and 2020–2024), with the user report, survey guidelines and questionnaire | 2017–2024 |

## Code

The folder `code` contains the Python scripts that produce all the results in the final
paper (18 December 2026). `code/README.md` lists which script gives which result, and
`code/run_all.sh` runs them all. Inputs the model needs are in `data`; the output of a
clean check run is in `expected_output`.

| Script | What it does |
|---|---|
| `aging_labor_supply.py` | Population and manufacturing labor supply by age group, projected to 2040 |
| `sba_final.py` | Firm evidence: robot shares, FHK decomposition (real values), growth after adoption |
| `robot_panel.py` | Year-to-year transitions and the raw-answer, nominal decomposition (Appendix A) |
| `aging_robots.py`, `run_ces.py` | Model with CES between younger and older workers: calibration, transition paths, scenarios A-D |
| `run_breakeven_ces.py` | Yearly fall in the robot rent needed to offset a share of the loss (Table 6) |
| `elast_ces.py`, `collect_ces.py` | Response of robots to their price (Section 4.5); table of all model runs |

Updated 18 December 2026: an earlier version of this folder (6 November 2026) was uploaded
by mistake. It is kept in `code/superseded_2026-11-06` and is not used for the paper.

## Terms of use

This repository is private and shared for the evaluation of the project only.
Please do not redistribute its content.

- **JARA** holds the copyright on its statistics files. Please cite JARA and
  use the links in the JARA folder README rather than passing the files on.
- **MDIS microdata** (folder `MIDS`) are public-use files that any registered
  user can download from Statistics Korea's MDIS service
  (https://mdis.mods.go.kr). They are included here for grading only.
- **Korea Customs Service** data are under the Korea Open Government License
  type 1 (free use with attribution).
- All other files come from public websites and APIs of the institutions named
  above and remain their property. Sources and download dates are given in each
  folder README.
