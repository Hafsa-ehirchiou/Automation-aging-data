"""
[CES version, 2026-11-26] Same as code/run_breakeven.py, with the young-old nest CES (eps) and the
older-worker weight gamma set by aging_robots.gamma_for (target 'ratio' by default).
  python run_breakeven_ces.py sigma lam eps [target] [--verify]
Break-even declines in the robot rental rate (steady-state comparison, 2025 vs 2040).
  python run_breakeven.py sigma [system_multiplier] [--verify]
For an annual decline g of the rental rate relative to wages over 2025-2040 (constant afterwards):
  1. recalibrate the 2025 economy (alpha, kappa_a) with the 2025 rent consistent with that path
     (aging_robots.rent_path), so every g matches the same 2025 data;
  2. compute the 2040 steady state with the 2040 workforce and rent u_2025 * (1-g)^15;
  3. offset share = 1 - (change in log output per person with robots) / (change without robots).
Then solve for the g that offsets 25, 50 and 100 percent of the loss.
--verify: for the 50 percent point, also solve the transition (scenario D) and report its 2040 value.
Added 2026-11-18 (replaces the scratch script be2.py of 15 November).
Changed 2026-11-21: growth-adjusted rent and 2025 density (see run_calibration_inputs.py).
PROTOTYPE: provisional inputs.
"""
import sys, os, json, time
import numpy as np
from scipy.optimize import brentq
import aging_robots as ar
from run_calibration_inputs import labor_paths, rent_to_wage, DENSITY, LABOR_YEARS

args = [a for a in sys.argv[1:] if not a.startswith('--')]
sigma = float(args[0]) if len(args) > 0 else 2.0
lam = float(args[1]) if len(args) > 1 else 1.0
eps = float(args[2]) if len(args) > 2 else 10.0
gtarget = args[3] if len(args) > 3 else 'ratio'
verify = '--verify' in sys.argv
RESULTS_DIR = os.environ.get('CES_RESULTS', '../data/results')
os.makedirs(RESULTS_DIR, exist_ok=True)
M, O, P = labor_paths()
i40 = LABOR_YEARS.index(2040)
t0 = time.time()
gamma = 0.22 if gtarget == 'fixed' else ar.gamma_for(M[0], O[0], eps, gtarget)
p_firm = ar.calibrate_firm_side(M[0], O[0], P[0], ar.Params(sigma=sigma, xi=4.2, f=0.9, gamma=gamma, eps=eps), 8.2, 0.43)
dLP = np.log((M[i40] + O[i40]) / P[i40]) - np.log((M[0] + O[0]) / P[0])
n25 = ar.steady_state(M[0], O[0], P[0], 1.0, p_firm, 'none')
n40 = ar.steady_state(M[i40], O[i40], P[i40], 1.0, p_firm, 'none')
loss = dLP + np.log(n40['Y_per_worker'] / n25['Y_per_worker'])          # no robots

cache = {}
def evaluate(g):
    g = round(float(g), 6)
    if g in cache:
        return cache[g]
    u_over_p, rel = ar.rent_path(g)
    p, u0, s25 = ar.calibrate_robots(M[0], O[0], P[0], p_firm, rent_to_wage(lam, u_over_p),
                                     density=DENSITY, adopt_50plus=0.057)
    s40 = ar.steady_state(M[i40], O[i40], P[i40], u0 * rel[-1], p, 'allowed')
    dq = dLP + np.log(s40['Y_per_worker'] / s25['Y_per_worker'])
    cache[g] = dict(g=g, u_over_p=u_over_p, dq=dq, share=1 - dq / loss, robots_per_worker_2040=s40['robots_per_worker'],
                    adoption_50plus_2040=s40['adoption_share_50plus'], converged=bool(s40['converged']), params=p, u0=u0)
    return cache[g]

grid = np.round(np.arange(0.0, 0.2401, 0.02), 4)
rows = []
for g in grid:
    try:
        r = evaluate(g); rows.append(r)
        print(f"  g={100*g:4.1f}%/yr  u2025/p={r['u_over_p']:.3f}  dq={100*r['dq']:6.2f}  offset={100*r['share']:6.1f}%  "
              f"robots/worker 2040={r['robots_per_worker_2040']:.2f}  adopt50+={100*r['adoption_50plus_2040']:.0f}%", flush=True)
        if r['share'] > 1.05:          # past full offset: larger declines are not needed
            break
    except Exception as e:
        print(f"  g={100*g:4.1f}%/yr  failed: {str(e)[:60]}", flush=True); break

result = dict(sigma=sigma, system_multiplier=lam, eps=eps, target=gtarget, gamma=gamma, loss_no_robots=loss, density=DENSITY,
              grid=[{k: v for k, v in r.items() if k not in ('params', 'u0')} for r in rows], breakeven={})
for target in (0.25, 0.5, 1.0):
    gs = [r['g'] for r in rows]; sh = [r['share'] for r in rows]
    j = next((i for i in range(len(sh) - 1) if sh[i] < target <= sh[i + 1]), None)
    if j is None:
        result['breakeven'][f'{int(target*100)}%'] = None
        print(f"{int(target*100)}% of the loss: not reached for g <= {100*gs[-1]:.0f}% a year")
        continue
    g_star = brentq(lambda g: evaluate(g)['share'] - target, gs[j], gs[j + 1], xtol=2e-4)
    r = evaluate(g_star)
    result['breakeven'][f'{int(target*100)}%'] = {k: v for k, v in r.items() if k not in ('params', 'u0')}
    print(f"{int(target*100)}% of the loss: rent falls {100*g_star:.1f}% a year relative to wages "
          f"(x{(1-g_star)**15:.2f} by 2040); robots/worker 2040 {r['robots_per_worker_2040']:.2f}, adopt50+ {100*r['adoption_50plus_2040']:.0f}%")

if verify and result['breakeven'].get('50%'):
    g_star = result['breakeven']['50%']['g']; r = evaluate(g_star)
    _, rel = ar.rent_path(g_star)
    rows_t, info = ar.transition(M, O, P, r['u0'] * rel, r['params'], 'allowed', T=30)
    q = {x['year']: x['q'] for x in rows_t}
    dq_t = q[2040] - q[2025]
    result['verify_50pct_transition'] = dict(dq_transition_2040=dq_t, share_transition=1 - dq_t / loss,
                                             max_resid=info['max_resid'], min_entry=info['min_entry'])
    print(f"verify 50% point on the transition path (scenario D): change by 2040 {100*dq_t:.2f} log points, "
          f"offset {100*(1-dq_t/loss):.1f}% (steady-state comparison: 50.0%); max resid {info['max_resid']:.1e}")

json.dump(result, open(f'{RESULTS_DIR}/breakeven_eps{eps:g}_sigma{sigma:g}_lam{lam:g}_{gtarget}.json', 'w'), indent=1, default=float)
print('time', round(time.time() - t0, 1), 's')
