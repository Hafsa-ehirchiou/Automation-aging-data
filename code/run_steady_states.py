"""
Step 3 of the proposal's plan: compare steady states with the 2025 and the 2040
manufacturing workforce, with and without the option to automate.

Labor inputs (millions of manufacturing workers) come from our KOSIS work:
  2025: M = 3.339, O = 1.169, population P = 51.68
  2040: M = 2.681, O = 1.206, population P = 50.06

Calibration at the 2025 workforce (two targets, two parameters):
  * share of manufacturing firms using robots = 5.7%   (Corporate Activity Survey 2024) -> kappa_a
  * output gain of a firm when it adopts = +22.5%       (Koch, Manuylov, Smolka 2021: +20-25%) -> u
Everything else is a placeholder or AHKR's U.S. value (see model.py).
"""
import numpy as np
import pandas as pd
from dataclasses import replace
from scipy.optimize import brentq
from model import Params, solve_steady_state, calibrate_kappa_a

W = {2025: dict(M=3.339, O=1.169, P=51.68), 2040: dict(M=2.681, O=1.206, P=50.06)}
ADOPT_TARGET = 0.057
GAIN_TARGET = 0.225


def calibrate(p):
    M, O = W[2025]["M"], W[2025]["O"]
    th = p.theta
    target_ratio = (1 + GAIN_TARGET) ** (-(1 - th) / th)   # c_a / c_n giving that output gain
    wM0 = solve_steady_state(M, O, replace(p, automation=False))["wM"]

    def gap(log_u_rel):
        q = calibrate_kappa_a(M, O, replace(p, u=np.exp(log_u_rel) * wM0), ADOPT_TARGET)
        return solve_steady_state(M, O, q)["c_a_over_c_n"] - target_ratio

    # scan for a bracket where both ends calibrate cleanly and the gap changes sign
    grid_u = np.log(np.linspace(0.08, 0.6, 27))
    vals = []
    for lu in grid_u:
        try:
            vals.append((lu, gap(lu)))
        except (RuntimeError, ValueError):
            continue
    bracket = next(((a, b) for (a, ga), (b, gb) in zip(vals, vals[1:]) if ga * gb < 0), None)
    if bracket is None:
        raise RuntimeError(f"calibration failed for sigma={p.sigma}: {vals}")
    log_u = brentq(gap, *bracket, xtol=1e-7)
    q = calibrate_kappa_a(M, O, replace(p, u=np.exp(log_u) * wM0), ADOPT_TARGET)
    r = solve_steady_state(M, O, q)
    assert abs(r["adoption_share"] - ADOPT_TARGET) < 1e-3 and abs(r["c_a_over_c_n"] - target_ratio) < 1e-3
    return q


def experiments(p):
    rows = {}
    for year in (2025, 2040):
        for auto in (False, True):
            r = solve_steady_state(W[year]["M"], W[year]["O"], replace(p, automation=auto))
            assert r["converged"] and r["resid"] < 1e-8, (year, auto, r["resid"])
            r["q"] = np.log(r["Y"] / W[year]["P"])           # log manufacturing output per capita
            rows[(year, "automation allowed" if auto else "no automation")] = r
    A = rows[(2025, "no automation")]["q"]; B = rows[(2025, "automation allowed")]["q"]
    C = rows[(2040, "no automation")]["q"]; D = rows[(2040, "automation allowed")]["q"]
    S = 1 - (B - D) / (A - C)
    return rows, dict(aging_loss_no_auto=A - C, aging_loss_with_auto=B - D, offset_share=S)


if __name__ == "__main__":
    out = []
    for sigma in (1.5, 2.0, 3.0):
        p = calibrate(Params(sigma=sigma))
        rows, summ = experiments(p)
        for (year, case), r in rows.items():
            out.append(dict(sigma=sigma, year=year, case=case,
                            kappa_a=p.kappa_a, u=p.u,
                            Y_per_worker=r["Y_per_worker"], q_log_Y_per_capita=r["q"],
                            wM_wO=r["wM_wO"], wM_u=r["wM_u"], wM=r["wM"], wO=r["wO"],
                            adoption_share=r["adoption_share"],
                            adopter_emp_share=r["adopter_emp_share"],
                            adopter_output_share=r["adopter_output_share"],
                            robots_per_worker=r["robots_per_worker"],
                            firms_per_worker=r["firms_per_worker"],
                            zcut_adopt=r["zcut_adopt"], zcut_exit=r["zcut_exit"],
                            LM_check=r["LM_check"], LO_check=r["LO_check"]))
        print(f"sigma={sigma}: kappa_a={p.kappa_a:.4f}, u={p.u:.4f}, "
              f"aging loss (log pts) no-auto={100*summ['aging_loss_no_auto']:.2f}, "
              f"with auto={100*summ['aging_loss_with_auto']:.2f}, offset share S={summ['offset_share']:.3f}")
    df = pd.DataFrame(out)
    df.to_csv("steady_state_results.csv", index=False)
    show = df[df.sigma == 2.0][["year", "case", "Y_per_worker", "wM_wO", "wM_u",
                               "adoption_share", "adopter_emp_share", "adopter_output_share",
                               "robots_per_worker", "firms_per_worker"]]
    print(show.round(4).to_string(index=False))
