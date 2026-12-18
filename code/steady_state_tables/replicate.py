"""Reproduces the model results of the paper (Tables 5, E1, E2) from the 2025 calibration.

Usage:  python replicate.py table5      (reference case, about 1 minute)
        python replicate.py tableE1 1   (Table E1, installation cost x1; about 4 minutes)
        python replicate.py tableE1 3   (Table E1, installation cost x3; about 4 minutes)
        python replicate.py tableE2     (other assumptions on younger and older workers)
        python replicate.py table6 2 1  (Table 6 row for sigma = 2, installation cost x1; several minutes per row)
Each run prints the rows and writes results_<name>.csv.

For every case the model is calibrated to the same 2025 data, then the 2025 steady state is
compared with the steady state for the 2040 workforce and the 2040 robot rent.
Hard cases are reached by continuation: the calibration for one (sigma, rent path) is the
starting point for the next one."""
import sys, csv, time
from calibrate import *

GS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.048)        # yearly fall of the robot rent relative to wages
REPORT = (0.0, 0.03, 0.048)

def noaging(p, r, g):
    """Robot contribution with the 2025 workforce and the 2040 rent (no aging)."""
    M0, O0, P0 = W[2025]
    b40 = ss(M0, O0, replace(p, u=p.u * (1 - g) ** 15), (r['wM'], r['wO']))
    return 100 * (np.log(b40['Y']) - np.log(r['Y']))

def solve(eps, sigma, mult, g, rule, x):
    best = None
    for s0 in ([x, None] if x is not None else [None]):
        try:
            cand = calibrate(eps, sigma, mult, g, rule, p0=s0)
        except Exception:
            continue
        if best is None or cand[2] < best[2]: best = cand
        if best[2] < 1e-7: break
    return best

def run_case(eps, sigma, mult, rule='ratio', x=None, gs=GS):
    rows = []
    for g in gs:
        p, r, err, x1 = solve(eps, sigma, mult, g, rule, x)
        if err < 1e-6: x = x1
        e = experiment(p, r, g)
        rows.append(dict(eps=eps, sigma=sigma, install=mult, gamma=round(p.gamma, 3), rent_fall=g,
                         calib_error=float(err), change_without_robots=e['loss_norobot'], workers_per_person=e['workers'],
                         older_mix=e['composition'], change_with_robots=e['loss_robots'], robot_contribution=e['contribution'],
                         contribution_no_aging=noaging(p, r, g), robots_per_worker_2040=e['rpw40'],
                         adoption_share_2040=e['adopt40'], output_gain_at_adoption=r['gain'],
                         rent_over_wage=p.u / r['wM'], alpha=p.alpha, kappa_a=p.kappa_a, f=p.f, xi=p.xi, solved=bool(e['ok'])))
    return rows, x

def show(rows, name):
    keep = [r for r in rows if r['rent_fall'] in REPORT]
    for r in keep:
        print(f"eps={r['eps']:g} sigma={r['sigma']:g} x{r['install']} gamma={r['gamma']:.3f} rent -{100*r['rent_fall']:.1f}%/yr: "
              f"without robots {r['change_without_robots']:.2f}, contribution {r['robot_contribution']:+.2f}, "
              f"no aging {r['contribution_no_aging']:+.2f}, robots/worker 2040 {r['robots_per_worker_2040']:.3f}, "
              f"gain at adoption {100*r['output_gain_at_adoption']:.1f}%, solved={r['solved']}", flush=True)
    with open(f'results_{name}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(keep)

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'table5'
    t = time.time(); out = []
    if what == 'table5':
        rows, _ = run_case(10.0, 2.0, 1, gs=REPORT); out += rows; show(out, 'table5')
    elif what == 'tableE1':
        mult = int(sys.argv[2]); x = None
        # start from sigma = 2 with a constant rent, then move to the other elasticities
        _, x2 = run_case(10.0, 2.0, mult, gs=(0.0,))
        for chain in ((2.0, 1.5, 1.25), (2.5, 3.0)):
            x = x2
            for sigma in chain:
                rows, _ = run_case(10.0, sigma, mult, x=x)
                x = solve(10.0, sigma, mult, 0.0, 'ratio', x)[3]
                if sigma != 2.5: out += rows; show(out, f'tableE1_x{mult}')
    elif what == 'tableE2':
        for eps, rule in ((10.0, 'ratio'), (5.0, 'ratio'), (10.0, 0.410), (1.0, 0.22)):
            rows, _ = run_case(eps, 2.0, 1, rule, gs=REPORT); out += rows; show(out, 'tableE2')
    elif what == 'table6':
        # yearly fall of the rent needed to offset 25, 50 and 100 percent of the loss without robots
        sigma, mult = float(sys.argv[2]), int(sys.argv[3])
        _, x = run_case(10.0, 2.0, mult, gs=(0.0,))
        if sigma != 2.0:
            for s_ in ((1.75, 1.5) if sigma < 2 else (2.5, 3.0)):
                x = solve(10.0, s_, mult, 0.0, 'ratio', x)[3]
        path = []; g = 0.0
        while g <= 0.16:
            p, r, err, x1 = solve(10.0, sigma, mult, g, 'ratio', x)
            if err < 1e-6: x = x1
            e = experiment(p, r, g); share = -e['contribution'] / e['loss_norobot']
            path.append((g, share, x.copy())); print(f'  rent -{100*g:.0f}%/yr: share offset {share:.3f}', flush=True)
            if share > 1.02: break
            g = round(g + 0.01, 3)
        with open(f'results_path_sigma{sigma:g}_x{mult}.csv', 'w', newline='') as fh:   # curve of Figure 2
            w = csv.writer(fh); w.writerow(['sigma', 'install', 'rent_fall', 'share_offset'])
            w.writerows([[sigma, mult, g_, s_] for g_, s_, _ in path])
        for target in (0.25, 0.5, 1.0):
            for (g0, s0, x0), (g1, s1, _) in zip(path, path[1:]):
                if s0 < target <= s1:
                    def gap(gg):
                        p, r, err, _ = solve(10.0, sigma, mult, gg, 'ratio', x0); e = experiment(p, r, gg); gap.rpw = e['rpw40']
                        return -e['contribution'] / e['loss_norobot'] - target
                    gs_ = brentq(gap, g0, g1, xtol=2e-5); gap(gs_)
                    print(f'sigma={sigma:g} x{mult}: offset {100*target:.0f}% needs the rent to fall {100*gs_:.1f}% a year; robots per worker in 2040: {gap.rpw:.1f}', flush=True)
                    out.append(dict(sigma=sigma, install=mult, share=target, rent_fall=gs_, robots_per_worker_2040=gap.rpw))
        with open(f'results_table6_sigma{sigma:g}_x{mult}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    print(f'done in {time.time()-t:.0f} s')
