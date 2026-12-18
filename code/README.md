# Code for all results: Can automation offset aging?

Updated 18 December 2026. This folder now holds the code behind the final paper
(18 December 2026). The earlier version of this folder (6 November 2026: Cobb-Douglas
between younger and older workers, placeholder parameters, calibration to a 22.5 percent
gain at adoption) was uploaded by mistake. It is kept in `superseded_2026-11-06/` for the
record and is not used for any result in the paper.

Python 3 with numpy, scipy, pandas, and matplotlib for the figures (`pip install numpy scipy pandas matplotlib`).
`bash run_all.sh` runs everything. It first unpacks the two MDIS zip files in `../MIDS/` into
`../MIDS/raw/` as `2017.csv` ... `2024.csv` (`prepare_mdis.py`). To use another folder that
already holds the eight yearly files, run `bash run_all.sh <folder>`.
Model results are written to `../data/results/`.

## Which script gives which result

| Result in the paper | Script | Command |
|---|---|---|
| Table 1, Section 2.1 (workforce to 2040, employment rates) | `aging_labor_supply.py` | `python aging_labor_supply.py` |
| Tables 4 and A1, Figure 1, Section 5.1 (robot shares, FHK decomposition, growth after adoption, five-year stopping) | `sba_final.py` | `python sba_final.py <MDIS folder> ../data/bok_va_deflators_mfg_2017_2024.csv ../data/results/firm` |
| Table A2 and the raw-answer, nominal decomposition in Appendix A | `robot_panel.py` | `python robot_panel.py <MDIS folder>` |
| Section 2.7, Table C1 (elasticity between younger and older workers) | `../MOEL wages by age (KOSIS)/3_derived/code_eps_2026-11-29/build_panel.py`, then `estimate.py` | `python build_panel.py`, then `python estimate.py` in that folder; writes `eps_estimates.csv` (rows B1-B2 and C1-C8) |
| Model: Table 3, Table 5, Table E1, Section 5.2-5.3, Figure E1 | `aging_robots.py` (model, calibration, transition paths) + `run_ces.py` | `python run_ces.py eps sigma lam target decline`, e.g. `python run_ces.py 10 2 1 ratio 0.048` (reference case) |
| Table E2 | `run_ces.py` | `python run_ces.py 5 2 1 ratio 0.048`; `python run_ces.py 10 2 1 share 0.048`; `python run_ces.py 1 2 1 fixed 0.048` (and `0.03`) |
| Section 4.5 (response of robots to their price) | `elast_ces.py` | `python elast_ces.py 10` (after the `run_ces.py ... 0.03` runs) |
| Table 6, Figure 2 (yearly fall needed to offset 25/50/100 percent) | `run_breakeven_ces.py` | `python run_breakeven_ces.py sigma lam 10 ratio` |
| Collect all model runs in one table | `collect_ces.py` | `python collect_ces.py` |
| Figures 1, 2, B1 and E1 | `make_figures.py` | `python make_figures.py` (after the scripts above; needs `matplotlib`); writes `../figures/fig1.png`, `fig2.png`, `figB1.png`, `figE1.png` |
| Tables 5, 6, E1, E2 exactly as printed (steady-state comparison) | `steady_state_tables/replicate.py` | `python replicate.py tableE1 1`; see `steady_state_tables/README.md` |

Arguments of `run_ces.py`: `eps` = elasticity between younger and older workers; `sigma` =
elasticity between robots and younger workers; `lam` = installation cost multiple (1 or 3);
`target` = how gamma is set (`ratio`: wage of workers 55+ relative to under 55 = 1.007,
reference; `share`: 55+ share of the wage bill = 0.212; `fixed`: gamma = 0.22);
`decline` = yearly fall of the robot rent relative to wages, 2025-2040 (0.03 or 0.048).
Each run solves the constant-rent case and the falling-rent case, the four scenarios A-D
(30 periods), and writes `ces_<tag>.json` and `paths_<tag>.csv`.
In the JSON, `recovered` is the robot contribution and `induced` is (D - C) - (B - A),
both in log points.

Inputs: `../data/model_labor_supply_M_O_2022_2072.csv` (written by `aging_labor_supply.py`),
robot price, labor cost and IFR stock in `run_calibration_inputs.py`, and the Bank of Korea
value-added deflators in `../data/bok_va_deflators_mfg_2017_2024.csv`.

## Check run, 18 December 2026

`../expected_output/` holds the output of a clean run of this code:

| Quantity | Paper | This code |
|---|---|---|
| Loss without robots (eps = 10) | -11.67 | -11.670 |
| Robot contribution, constant rent / 3% / 4.8% (sigma = 2, x1) | -0.03 / +0.46 / +1.13 | -0.033 / +0.455 / +1.127 |
| Robot contribution, sigma = 3, x3, 4.8% | +10.68 | +10.678 |
| Adoption induced by aging, reference, constant / 3% / 4.8% | -0.04 / -0.10 / -0.17 | -0.044 / -0.103 / -0.168 |
| Table 4 (non-users, continuing, new adopters, stopped, entering, leaving) | +29.4, +17.6, -9.5, -6.6, -16.5, +9.1 | +29.40, +17.64, -9.49, -6.55, -16.51, +9.13 |
| Sales gap after adoption, k = 0..3 (log points) | -2.1 to +0.6 | -1.19, -2.11, +0.61, -0.19 |

Small differences from the rounded values in the paper: in Table 3 the code gives
f = 0.927 (paper 0.94), alpha = 0.033 and kappa_a = 10.0 on the 4.8 percent path
(paper 0.034 and 10.2), and kappa_a = 6.6 with a constant rent (paper 6.7). In Table 5 the
code gives 0.467 robots per worker and 14.0 percent adoption in 2040 (paper 0.469 and
13.9 percent). The values from this code are the ones behind the reported
results; the differences do not change any other number in the paper.

## Transition path and steady-state comparison (added 19 December 2026)

The paper reports Tables 5, 6, E1 and E2 as comparisons of the 2025 and 2040 steady states
(Section 3.5 and Appendix E). `run_ces.py` solves the full perfect-foresight path and reports
its value in 2040, together with the adoption induced by aging, which needs the path.
The two agree to two decimals in most cells. A check run on 19 December 2026 gave:

| Case (4.8% path unless noted) | Paper | `run_ces.py` (path) | `steady_state_tables` |
|---|---|---|---|
| sigma = 2, x1: constant / 3% / 4.8% | -0.03 / +0.46 / +1.13 | -0.033 / +0.455 / +1.127 | -0.03 / +0.46 / +1.13 |
| sigma = 1.25, x1 | +0.37 | +0.367 | +0.37 |
| sigma = 1.25, x3: 3% / 4.8% | +0.56 / +1.32 | +0.541 / +1.287 | +0.56 / +1.32 |
| sigma = 1.5, x1 | +0.59 | +0.588 | +0.59 |
| sigma = 1.5, x3 | +2.01 | +1.982 | +2.01 |
| sigma = 2, x3: 3% / 4.8% | +1.49 / +3.78 | +1.484 / +3.758 | +1.49 / +3.78 |
| sigma = 3, x1: 3% / 4.8% | +1.04 / +3.21 | +1.038 / +3.202 | +1.04 / +3.21 |
| sigma = 3, x3: 3% / 4.8% | +3.31 / +10.68 | +3.310 / +10.678 | +3.31 / +10.68 |
| eps = 5 | +1.13 | +1.123 | +1.13 |
| eps = 10, wage-bill share | +1.22 | +1.216 | +1.22 |
| eps = 1 | +1.40 | +1.398 | +1.40 |
| Loss without robots (eps = 10 / 5 / share / 1) | -11.67 / -11.74 / -12.95 / -13.26 | -11.67 / -11.74 / -12.96 / -13.26 | -11.65 / -11.72 / -12.94 / -13.25 |
| Table 6, sigma = 2, x1: 25% / 50% | 7.1% / 8.9% | 7.1% / 8.9% (`run_breakeven_ces.py`) | 7.1% / 8.9% |
| Table 6, sigma = 3, x3: 25% / 50% / 100% | 2.8% / 3.8% / 4.9% | 2.8% / 3.8% / 4.9% (`run_breakeven_ces.py`) | not re-run |

The loss without robots in the paper comes from `run_ces.py`. `steady_state_tables` uses the
rounded workforce numbers of Table 1 and gives a loss 0.01 to 0.02 log points smaller.
