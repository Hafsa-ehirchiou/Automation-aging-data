"""[Added 2026-11-26; paths and default eps = 10 updated 2026-12-18 for the replication package] Price elasticity of robots per worker in the 2025 steady state (constant rent),
to compare sigma with Adachi, Kawaguchi and Saito (about 1.5)."""
import json, glob, sys, os
import numpy as np, pandas as pd
import aging_robots as ar
from run_calibration_inputs import labor_paths
M, O, P = labor_paths()
R = os.environ.get('CES_RESULTS', '../data/results')
EPS = [float(sys.argv[1])] if len(sys.argv) > 1 else [10.0]
rows = []
for eps in EPS:
    for sigma in (1.5, 2.0, 3.0):
        d = json.load(open(f'{R}/ces_eps{eps:g}_sigma{sigma:g}_lam1_ratio.json'))
        r = d['rent']['flat']
        p = ar.Params(sigma=sigma, xi=d['xi'], f=d['f'], gamma=d['gamma'], eps=eps, a=r['alpha'], kappa_a=r['kappa_a'])
        wM = ar.steady_state(M[0], O[0], P[0], 1.0, p, 'none')['wM']
        for _ in range(6):
            s = ar.steady_state(M[0], O[0], P[0], r['u_over_wM'] * wM, p, 'allowed'); wM = s['wM']
        u = r['u_over_wM'] * wM
        o = {k: ar.steady_state(M[0], O[0], P[0], u * k, p, 'allowed') for k in (0.95, 1.05)}
        e_rob = -np.log(o[0.95]['robots_per_worker'] / o[1.05]['robots_per_worker']) / np.log(0.95 / 1.05)
        e_ad = -np.log(o[0.95]['adoption_share_50plus'] / o[1.05]['adoption_share_50plus']) / np.log(0.95 / 1.05)
        rows.append(dict(eps=eps, sigma=sigma, robots_per_worker=s['robots_per_worker'], adopt50=s['adoption_share_50plus'],
                         elasticity_robots=e_rob, elasticity_adoption=e_ad))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f'{R}/elasticity_robots_ratio.csv', index=False)
