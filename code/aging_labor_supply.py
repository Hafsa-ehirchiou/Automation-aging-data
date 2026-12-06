"""
Aging and manufacturing labor supply, Korea 2022-2072.

Inputs (from KOSIS, in the same folder):
  kosis_population_projection_5yr_medium_2022_2072.csv
      population by 5-year age group (rows) and year (columns), medium scenario (table DT_1BPA001)
  lfs_2024H1_employment_by_age_mfg.csv
      manufacturing workers by age band, 2024 first half, thousands (table DT_1ES3B27S)

Outputs:
  population_groups_for_model_2022_2072.csv   population aged 15-54 and 55+
  model_labor_supply_M_O_2022_2072.csv         manufacturing workers M (15-54) and O (55+)

Method:
  rate(band)  = manufacturing workers in the band, 2024 / population of the band, 2024
  M_t         = sum over ages 15-54 of rate x population_t ;  O_t = same for ages 55+
Assumptions: rates fixed at 2024; the 50-59 rate applies to both 50-54 (in M) and 55-59 (in O);
manufacturing workers aged 60+ are taken to be aged 60-74.

Usage: python aging_labor_supply.py
"""
import pandas as pd

pop = pd.read_csv("kosis_population_projection_5yr_medium_2022_2072.csv", index_col=0)
pop.columns = pop.columns.astype(int)
pop = pop / 1000                                    # thousands of people
emp = pd.read_csv("lfs_2024H1_employment_by_age_mfg.csv").set_index("age_band")["mfg_employed_thousands"]


def p(ages, year):
    """Population (thousands) summed over a list of 5-year age groups."""
    return pop.loc[ages, year].sum()


# 1. Population groups
groups = pd.DataFrame({
    "P_total": pop.loc["Total"] * 1000,
    "M_15_54": pop.loc[["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54"]].sum() * 1000,
    "O_55_64": pop.loc[["55-59", "60-64"]].sum() * 1000,
    "O_65plus": pop.loc[["65-69", "70-74", "75-79", "80+"]].sum() * 1000,
})
groups.index.name = "year"
groups.to_csv("population_groups_for_model_2022_2072.csv")

# 2. Manufacturing employment rates by age, 2024
bands = {"15-29": ["15-19", "20-24", "25-29"], "30-39": ["30-34", "35-39"],
         "40-49": ["40-44", "45-49"], "50-59": ["50-54", "55-59"]}
rate = {b: emp[b] / p(a, 2024) for b, a in bands.items()}
rate["60+"] = emp["60+"] / p(["60-64", "65-69", "70-74"], 2024)
print("Manufacturing employment rate by age, 2024 (%):", {b: round(float(100 * r), 1) for b, r in rate.items()})

# 3. Younger (M) and older (O) manufacturing workers, every year
rows = []
for y in pop.columns:
    M = (rate["15-29"] * p(bands["15-29"], y) + rate["30-39"] * p(bands["30-39"], y)
         + rate["40-49"] * p(bands["40-49"], y) + rate["50-59"] * p(["50-54"], y))
    O = rate["50-59"] * p(["55-59"], y) + rate["60+"] * p(["60-64", "65-69", "70-74"], y)
    rows.append(dict(year=y, P_total_thousands=pop.at["Total", y], M_15_54=M, O_55plus=O,
                     L_total=M + O, O_over_M=O / M))
lab = pd.DataFrame(rows).set_index("year")
lab.round(4).to_csv("model_labor_supply_M_O_2022_2072.csv")

# 4. Headline numbers 2025 -> 2040
a, b = lab.loc[2025], lab.loc[2040]
chg = lambda k: 100 * (b[k] / a[k] - 1)
print(f"2025 -> 2040: population {chg('P_total_thousands'):.1f}%, manufacturing workers {chg('L_total'):.1f}%, "
      f"younger {chg('M_15_54'):.1f}%, older {chg('O_55plus'):.1f}%, O/M {a.O_over_M:.2f} -> {b.O_over_M:.2f}")

# 5. Gain in output per worker needed to keep output per person constant: Y/P = (L/P) x (Y/L)
lp_change = (b.L_total / b.P_total_thousands) / (a.L_total / a.P_total_thousands)
print(f"L/P changes by {100 * (lp_change - 1):.1f}%; Y/L must rise by {100 * (1 / lp_change - 1):.1f}%")
