# Code for all results: Can automation offset aging?

Python 3 with numpy, scipy and pandas (`pip install numpy scipy pandas`).

## Which script gives which result

| Result | Script | How to run |
|---|---|---|
| Population 15–54 and 55+; manufacturing employment rates by age; younger (M) and older (O) workers to 2040; −3% / −14% / −20% / +3%; the 12% gap | `aging_labor_supply.py` | `python aging_labor_supply.py` |
| Robot users per year; transition table (new, stop, continuing, non-users); decomposition by robot group (all firms) | `robot_panel.py` | `python robot_panel.py data_raw` |
| Decomposition without the two largest firms | `robot_panel.py` (functions `fhk_by_status`, `summarize`, on the sample without firms that ever exceed 50,000 employees) | see note below |
| Growth after adoption vs non-users (value added per worker, sales, employment) | `adoption_check.py` | `python adoption_check.py data_raw` |
| Model: calibration, four runs, offset share S for σ = 1.5, 2, 3 | `model.py` + `run_steady_states.py` | `python run_steady_states.py` (a few minutes) |

`data_raw` = a folder holding only the eight MDIS yearly CSV files (2017–2024). **Never share or upload these files.**

## Public data included
- `kosis_population_projection_5yr_medium_2022_2072.csv`: KOSIS DT_1BPA001
- `lfs_2024H1_employment_by_age_mfg.csv`: KOSIS DT_1ES3B27S, manufacturing row

## Decomposition without the two largest firms
In Python, from this folder:
```python
from robot_panel import load, manufacturing, fhk_by_status, summarize
m = manufacturing(load("data_raw"))
giants = m.groupby("firm").emp.max().loc[lambda s: s > 50000].index
print(summarize(fhk_by_status(m[~m.firm.isin(giants)], "phi")))
```

## Notes
- Value added is nominal for now; dividing by the producer price index is the next change.
- Model parameters γ = 0.22 and α = 0.5 are placeholders (see `Params` in `model.py`).
