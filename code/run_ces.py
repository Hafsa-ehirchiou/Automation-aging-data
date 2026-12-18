"""
[Added 2026-11-26] Experiments with a CES young-old nest, for the feedback on the two elasticities.
  python run_ces.py eps sigma lam target
    eps    : elasticity between h (younger workers, plus robots) and older workers; 1 = Cobb-Douglas
    sigma  : elasticity between robots and younger workers
    lam    : system multiplier on the robot price (1 = measured price, 3 = with installation)
    decline: (optional) yearly fall of the robot rent relative to wages, 2025-2040, in the falling path
             (default 0.03 = JARA unit value in won relative to labor cost; 0.048 = BOJ quality-adjusted
             export price index in won relative to labor cost)
    target : how the older-worker weight gamma is set
             'fixed'  gamma = 0.22 as up to 21 November (replication check with eps = 1)
             'share'  55+ share of the manufacturing wage bill, 2025 (0.212)
             'ratio'  55+ / under-55 monthly wage in manufacturing, 2025 (1.007)
Same steps as run_experiments.py + run_bridge_checks.py (21 November) for one configuration:
calibrate (gamma, f, xi) without robots, then robots for the flat and the falling rent, run the
2 x 2 transitions, and write the bridge (log points of output per person, 2025 -> 2040).
Output: RESULTS_DIR/ces_{tag}.json and paths_{tag}.csv
"""
import sys, os, json, time
import numpy as np, pandas as pd
from dataclasses import asdict, replace
import aging_robots as ar
from run_calibration_inputs import labor_paths, rent_to_wage, DENSITY, LABOR_YEARS

eps, sigma, lam = map(float, sys.argv[1:4])
target = sys.argv[4] if len(sys.argv) > 4 else 'ratio'
ADOPT = 0.057
RENT_DECLINE = float(sys.argv[5]) if len(sys.argv) > 5 else 0.03
RESULTS_DIR = os.environ.get('CES_RESULTS', '../data/results')
os.makedirs(RESULTS_DIR, exist_ok=True)
tag = f"eps{eps:g}_sigma{sigma:g}_lam{lam:g}_{target}" + ("" if RENT_DECLINE == 0.03 else f"_dec{100*RENT_DECLINE:g}")

M, O, P = labor_paths()
i40 = LABOR_YEARS.index(2040)
dLP = np.log((M[i40] + O[i40]) / P[i40]) - np.log((M[0] + O[0]) / P[0])
t0 = time.time()

gamma = 0.22 if target == 'fixed' else ar.gamma_for(M[0], O[0], eps, target)
p0 = ar.Params(sigma=sigma, xi=4.2, f=0.9, gamma=gamma, eps=eps)
p_firm = ar.calibrate_firm_side(M[0], O[0], P[0], p0, 8.2, 0.43)
n25 = ar.steady_state(M[0], O[0], P[0], 1.0, p_firm, 'none')
n40 = ar.steady_state(M[i40], O[i40], P[i40], 1.0, p_firm, 'none')
loss = dLP + np.log(n40['Y_per_worker'] / n25['Y_per_worker'])

res = dict(eps=eps, sigma=sigma, lam=lam, target=target, rent_decline=RENT_DECLINE, gamma=gamma, f=p_firm.f, xi=p_firm.xi,
           no_robots=dict(wO_over_wM_2025=1 / n25['wM_over_wO'], wO_over_wM_2040=1 / n40['wM_over_wO'],
                          older_wage_bill_share_2025=n25['older_wage_bill_share'],
                          older_wage_bill_share_2040=n40['older_wage_bill_share'],
                          dlog_wM_over_wO=100 * np.log(n40['wM_over_wO'] / n25['wM_over_wO']),
                          avg_firm_size=n25['avg_firm_size'], emp_share_50plus=n25['emp_share_50plus']),
           workers_per_person=100 * dLP, older_mix=100 * (loss - dLP), loss_no_robots=100 * loss, rent={})
cells = {(False, 'frozen'): 'A', (False, 'allowed'): 'B', (True, 'frozen'): 'C', (True, 'allowed'): 'D'}
out = []
for rent, dec in (('flat', 0.0), ('falling', RENT_DECLINE)):
    u_over_p, rel = ar.rent_path(dec)
    rtw = rent_to_wage(lam, u_over_p)
    p, u0, s25 = ar.calibrate_robots(M[0], O[0], P[0], p_firm, rtw, density=DENSITY, adopt_50plus=ADOPT)
    ut = u0 * rel
    d = {}
    ok_all = True
    for aging in (False, True):
        Mt, Ot, Pt = (M, O, P) if aging else tuple(np.full(len(M), x[0]) for x in (M, O, P))
        for regime in ('frozen', 'allowed'):
            rows, info = ar.transition(Mt, Ot, Pt, ut, p, regime, T=30)
            ok = info['max_resid'] < 1e-8 and info['min_entry'] > 0
            ok_all &= ok
            for r in rows[:len(LABOR_YEARS)]:
                out.append(dict(rent=rent, scenario=cells[aging, regime], ok=ok,
                                **{k: r[k] for k in ['year', 'q', 'Y_per_worker', 'wM_over_wO', 'wM_over_u', 'u',
                                                     'adoption_share_50plus', 'robots_per_worker',
                                                     'robot_rent_share_of_output', 'adopter_emp_share', 'Me']}))
            q = {r['year']: r['q'] for r in rows}
            d[cells[aging, regime]] = 100 * (q[2040] - q[2025])
            if aging and regime == 'allowed':
                dpath = {r['year']: r for r in rows}
    A, B, C, D = d['A'], d['B'], d['C'], d['D']
    res['rent'][rent] = dict(
        all_paths_ok=bool(ok_all), u_over_p=u_over_p, u_over_wM=rtw, alpha=p.a, kappa_a=p.kappa_a,
        robots_per_worker_2025=s25['robots_per_worker'], adoption_50plus_2025=s25['adoption_share_50plus'],
        robot_rent_share_2025=s25['robot_rent_share_of_output'], adopter_gain=s25['adopter_gain'],
        wO_over_wM_2025_with_robots=1 / s25['wM_over_wO'],
        older_wage_bill_share_2025_with_robots=s25['older_wage_bill_share'],
        robots_per_worker_2040=dpath[2040]['robots_per_worker'],
        adoption_50plus_2040=dpath[2040]['adoption_share_50plus'],
        A=A, B=B, C=C, D=D, robots_2025_users=C - 100 * loss, robots_new_adopters=D - C,
        recovered=D - 100 * loss, induced=(D - C) - (B - A), D_minus_B=D - B,
        recovered_share_of_older_mix=(D - 100 * loss) / (-(100 * (loss - dLP))) if loss != dLP else np.nan)
res['cheaper_robots'] = res['rent']['falling']['D'] - res['rent']['flat']['D']
res['time_s'] = round(time.time() - t0, 1)
json.dump(res, open(f'{RESULTS_DIR}/ces_{tag}.json', 'w'), indent=1, default=float)
pd.DataFrame(out).to_csv(f'{RESULTS_DIR}/paths_{tag}.csv', index=False)
fl, fa = res['rent']['flat'], res['rent']['falling']
print(f"[{tag}] gamma={gamma:.4f} f={p_firm.f:.3f} xi={p_firm.xi:.3f} | wO/wM 2025 {res['no_robots']['wO_over_wM_2025']:.3f} "
      f"share {res['no_robots']['older_wage_bill_share_2025']:.3f} | dln(wM/wO) {res['no_robots']['dlog_wM_over_wO']:.1f} | "
      f"loss {100*loss:.2f} (workers {100*dLP:.2f}, older mix {100*(loss-dLP):.2f}) | "
      f"flat: A {fl['A']:.2f} B {fl['B']:.2f} C {fl['C']:.2f} D {fl['D']:.2f} rec {fl['recovered']:.3f} ind {fl['induced']:.3f} | "
      f"falling: D {fa['D']:.2f} rec {fa['recovered']:.3f} ind {fa['induced']:.3f} | ok {fl['all_paths_ok'] and fa['all_paths_ok']} "
      f"| {res['time_s']} s", flush=True)
