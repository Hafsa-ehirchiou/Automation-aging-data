"""[Added 2026-11-26] Collect run_ces.py outputs into one table and print the elasticity grids."""
import glob, json, os
import pandas as pd

RESULTS_DIR = os.environ.get('CES_RESULTS', '../data/results')
rows = []
for f in sorted(glob.glob(f'{RESULTS_DIR}/ces_*.json')):
    d = json.load(open(f))
    base = {k: d[k] for k in ('eps', 'sigma', 'lam', 'target', 'gamma', 'f', 'xi', 'workers_per_person',
                              'older_mix', 'loss_no_robots', 'cheaper_robots')}
    base['rent_decline'] = d.get('rent_decline', 0.03)
    base.update({f'nr_{k}': v for k, v in d['no_robots'].items()})
    for rent, r in d['rent'].items():
        row = dict(base, rent=rent, **r)
        row['recovered_pct_of_loss'] = 100 * r['recovered'] / -d['loss_no_robots']
        row['recovered_pct_of_older_mix'] = 100 * r['recovered'] / -d['older_mix'] if d['older_mix'] < 0 else float('nan')
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(f'{RESULTS_DIR}/ces_all.csv', index=False)

pd.set_option('display.width', 250)
main = df[(df.lam == 1) & (df.rent_decline == 0.03)]
for target in ('ratio', 'share'):
    t = main[main.target == target]
    if t.empty:
        continue
    print(f'\n===== gamma target: {target} =====')
    print('older-mix loss (log points):')
    print(t[t.rent == 'flat'].pivot_table(index='eps', values=['gamma', 'older_mix', 'loss_no_robots', 'nr_dlog_wM_over_wO']).round(3))
    for rent in ('flat', 'falling'):
        for v in ('recovered', 'induced'):
            print(f'{v}, {rent} rent (rows eps, columns sigma):')
            print(t[t.rent == rent].pivot(index='eps', columns='sigma', values=v).round(3))
dec = df[(df.rent_decline != 0.03) & (df.rent == 'falling')]
if not dec.empty:
    print('\n===== falling rent 4.8%/yr =====')
    print(dec[['eps', 'sigma', 'target', 'older_mix', 'loss_no_robots', 'D', 'recovered', 'induced']].round(3).to_string(index=False))
