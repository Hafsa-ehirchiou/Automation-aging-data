"""Inputs shared by the calibration and experiment scripts.

Changed 2026-11-18 (see "수정 설명본 / Explanation of the 18 November fixes"):
  1. PRICE_YEN_M: 4.41 -> 3.18. JARA's totals include electronic component mounting machines
     (about 15-18 million yen each); the price now excludes the application "electronic
     component mounting" (Appendix B, data/jara_robot_unit_values_excl_mounting_2014_2025.csv).
  2. DENSITY: 0.122 -> 0.0867. IFR stock divided by the same employment count the model uses.
  3. LABOR_YEARS: workforce inputs now run to 2070 (before: 2025-2040, constant afterwards).
  4. rent_to_wage takes the ratio u_2025 / p_2025 from aging_robots.rent_path, so the 2025
     rental rate is consistent with the expected rent path.

Changed 2026-11-21 (proposal for team discussion; see "Proposed changes 2026-11-21"):
  5. The rent discounts future rents net of wage growth (aging_robots.rent_path), so the
     constant-rent u/p is 0.511 instead of 0.626.
  6. DENSITY: the model starts in 2025, so the target is the IFR stock at the end of 2025
     (400,779) divided by our 2025 manufacturing workers (4.509 million): 0.0889 (was 0.0867,
     2024 stock over 2024 workers). IFR's own 2025 density, 1,066 per 10,000, implies about
     3.76 million employees.
"""
import pandas as pd
import aging_robots as ar

PRICE_YEN_M = 3.18       # JARA export unit value 2024 excl. mounting machines, million yen per unit (Appendix B)
PRICE_YEN_M_ALL = 4.41   # same including mounting machines (used in the drafts of 10 and 13 November)
WON_PER_YEN = 9.0        # 2024 average exchange rate, approximate (to be replaced by the Bank of Korea series)
WAGE_WON_M = 92.4        # annual labor cost per regular worker, manufacturing firms with 50+ workers, 2024 (SBA)

IFR_STOCK_2024 = 391_870                  # operational stock of industrial robots, Korea, end of 2024 (IFR)
IFR_STOCK_2025 = 400_779                  # same, end of 2025 (IFR operational stock table, 2026; JARA site)
LABOR_FILE = '../data/model_labor_supply_M_O_2022_2072.csv'
_lab = pd.read_csv(LABOR_FILE).set_index('year')
EMP_2024 = float(_lab.at[2024, 'L_total']) * 1e3          # manufacturing workers in our data, 2024 (4.521 million)
EMP_2025 = float(_lab.at[2025, 'L_total']) * 1e3          # 4.509 million (model's first year)
DENSITY_2024 = IFR_STOCK_2024 / EMP_2024                  # 0.0867, used up to 18 November
DENSITY = IFR_STOCK_2025 / EMP_2025                       # 0.0889 robots per worker (IFR's own 1,066 per 10,000 uses ~3.76 million)

LABOR_YEARS = tuple(range(2025, 2071, 5))                 # 2025, 2030, ..., 2070; constant after 2070
RESULTS_DIR = '../data/results_2026-11-21'


def rent_to_wage(system_multiplier=1.0, u_over_p=None):
    """Rental of one robot per period / wage of one worker per period, in 2025.
    u_over_p: u_2025 / p_2025 from aging_robots.rent_path (default: constant rent, 0.511)."""
    if u_over_p is None:
        u_over_p = ar.user_cost_ratio(0.0)
    return u_over_p * PRICE_YEN_M * WON_PER_YEN * system_multiplier / (ar.YEARS * WAGE_WON_M)


def labor_paths(years=LABOR_YEARS):
    d = _lab
    y = list(years)
    return ((d.loc[y, 'M_15_54'] / 1e3).values, (d.loc[y, 'O_55plus'] / 1e3).values,
            (d.loc[y, 'P_total_thousands'] / 1e3).values)
