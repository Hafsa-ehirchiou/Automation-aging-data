# Steady-state tables

These three scripts reproduce Tables 5, 6, E1 and E2 exactly as printed in the paper. They
compare the 2025 steady state with the steady state for the 2040 workforce and robot rent,
as described in Section 3.5 and Appendix E. They do not solve the transition path; for the
path and for the adoption induced by aging, use `../run_ces.py`.

| File | What it does |
| --- | --- |
| `model_ss.py` | The model, solved as a steady state for given numbers of younger and older workers |
| `calibrate.py` | Calibration to the 2025 targets of Table 3, and the 2025 to 2040 comparison |
| `replicate.py` | Runs the cases of each table and writes `results_*.csv` |
| `logs/`, `results_*.csv` | Output of a run on 18 December 2026 |
| `results_path_sigma*_x1.csv` | Share of the loss offset for each yearly fall of the rent (written by the `table6` runs); these are the curves of Figure 2 |

Python 3 with `numpy` and `scipy`. From this folder:

```
python replicate.py table5        # reference case, about 1 minute
python replicate.py tableE1 1     # Table E1, installation cost x1, about 4 minutes
python replicate.py tableE1 3     # Table E1, installation cost x3, about 5 minutes
python replicate.py tableE2       # Table E2, about 1 minute
python replicate.py table6 2 1    # Table 6: sigma, then installation cost multiple; about 3 minutes a row
```

In the output, `robot_contribution` is the change in log output per person with robots minus
the change without robots, `contribution_no_aging` is the same with the 2025 workforce and the
2040 rent, and `output_gain_at_adoption` is the last column of Table E1.

Checked against the paper: all 24 robot contributions of Table E1 with robots per worker and
output gains, the three contributions of Table 5, the contributions of Table E2, and the row
sigma = 2, x1 of Table 6. The other rows of Table 6 were checked with `../run_breakeven_ces.py`
(sigma = 3, x3) or not re-run. The loss without robots is 0.01 to 0.02 log points smaller
here than in the paper, because this folder uses the rounded workforce numbers of Table 1.
