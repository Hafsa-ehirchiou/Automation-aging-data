"""Draws the four figures of the paper and saves them as PNG files in ../figures/.

  Figure 1   Share of manufacturing firms that report robots, 2017-2024
  Figure 2   Share of the loss offset by robots, by the yearly fall in the robot rent
  Figure B1  Robot prices in won and labor cost, 2017-2024
  Figure E1  Manufacturing output per person relative to 2025

Usage: python make_figures.py            (from this folder; needs numpy, pandas, matplotlib)

Inputs
  Figure 1   ../data/results/firm/robot_shares_by_year.csv   (written by sba_final.py;
             if it is missing, the copy in ../expected_output/firm/ is used)
  Figure 2   steady_state_tables/results_path_sigma{1.5,2,3}_x1.csv
             (written by `python replicate.py table6 <sigma> 1` in steady_state_tables/)
  Figure B1  the derived price tables in the JARA, BOJ and BOK folders
  Figure E1  ../data/results/paths_eps10_sigma2_lam1_ratio.csv and ..._dec4.8.csv
             (written by `python run_ces.py 10 2 1 ratio 0.03` and `... 0.048`);
             the line without robots is solved here with aging_robots.py
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
OUT = '../figures'
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, GREY, GRID = '#191919', '#666666', '#e3e3e3'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': '#b0b0b0', 'axes.labelcolor': GREY,
                     'xtick.color': GREY, 'ytick.color': GREY, 'axes.titlesize': 12,
                     'axes.titlecolor': INK, 'axes.titlelocation': 'left'})


def new_axes(title, ylabel, xlabel=None):
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if xlabel: ax.set_xlabel(xlabel)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'): ax.spines[side].set_visible(False)
    return fig, ax


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', f'{OUT}/{name}.png')


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p): return p
    sys.exit('Missing input, run the script that writes it first: ' + paths[0])


def figure_1():
    d = pd.read_csv(first_existing('../data/results/firm/robot_shares_by_year.csv',
                                   '../expected_output/firm/robot_shares_by_year.csv'))
    fig, ax = new_axes('Share of manufacturing firms reporting robots (broad definition)', '% of manufacturing firms')
    ax.plot(d.year, d.broad_raw_pct, color=BLUE, linewidth=2.2, marker='o', markersize=6)
    for y in (2017, 2022, 2024):
        v = float(d.loc[d.year == y, 'broad_raw_pct'].iloc[0])
        ax.annotate(f'{v:.1f}%', (y, v), textcoords='offset points', xytext=(0, 9), ha='center', color=INK, fontsize=10)
    ax.set_ylim(0, 7); ax.set_xticks(d.year)
    save(fig, 'fig1')


def figure_2():
    fig, ax = new_axes('How fast robots must get cheaper (installation cost \u00d71)', 'Share of the aging loss offset (%)',
                       'Yearly fall in the robot rent relative to wages, 2025\u20132040 (%)')
    ax.axvspan(3.0, 4.8, color='#eeeeee', zorder=0)
    ax.text(3.9, 96, 'range in\nthe data', ha='center', va='top', color=GREY, fontsize=9)
    ax.axhline(50, color=GREY, linewidth=0.9, linestyle=':')
    ax.text(0.15, 51.5, 'half of the loss', color=GREY, fontsize=9)
    for sigma, color, label in ((1.5, AQUA, '\u03c3 = 1.5'), (2, BLUE, '\u03c3 = 2 (reference)'), (3, ORANGE, '\u03c3 = 3')):
        d = pd.read_csv(first_existing(f'steady_state_tables/results_path_sigma{sigma:g}_x1.csv'))
        ax.plot(100 * d.rent_fall, 100 * d.share_offset, color=color, linewidth=2.2, label=label)
    ax.set_xlim(0, 15); ax.set_ylim(-3, 100)
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.9), fontsize=10)
    save(fig, 'fig2')


def figure_B1():
    jara = pd.read_csv('../JARA data/3_derived/jara_robot_unit_values_excl_mounting_2014_2025.csv').set_index('year')
    boj = pd.read_csv('../BOJ robot price index (CGPI)/3_derived/boj_cgpi_robot_series_annual_avg.csv').set_index('year')
    bok = pd.read_csv('../BOK ECOS robot prices and exchange rates/3_derived/ecos_korea_robot_price_indices_annual.csv').set_index('year')
    fx = pd.read_csv('../BOK ECOS robot prices and exchange rates/3_derived/ecos_krw_jpy_usd_annual_avg_2000_2025.csv').set_index('year')
    years = list(range(2017, 2025))
    won = fx.loc[years, 'KRW_per_100JPY_annual_avg']
    index = lambda s: 100 * s / s.iloc[0]
    series = [('JARA export unit value (not quality-adjusted)', index(jara.loc[years, 'unit_value_export_excl_mounting'] * won), BLUE),
              ('Bank of Japan export price index, robots', index(boj.loc[years, 'EPI_robots_yen'] * won), ORANGE),
              ('Bank of Korea producer price, industrial robots', index(bok.loc[years, 'KR_PPI_industrial_robots']), AQUA),
              ('Bank of Korea import price, industrial robots', index(bok.loc[years, 'KR_IMP_industrial_robots_won']), YELLOW)]
    fig, ax = new_axes('Robot prices in won and labor cost, 2017\u20132024', 'Index in won, 2017 = 100')
    ax.plot(years, [100 * np.exp(0.039 * (y - 2017)) for y in years], color=GREY, linewidth=1.8, linestyle='--',
            label='Labor cost per worker (3.9% a year trend)')
    for label, s, color in series:
        ax.plot(years, s.values, color=color, linewidth=2.2, label=label)
        print(f'  {label}: average yearly log change 2017-2024 = {100 * np.log(s.iloc[-1] / s.iloc[0]) / 7:+.2f}%')
    ax.set_ylim(70, 140); ax.set_xticks(years)
    ax.legend(frameon=False, loc='upper left', fontsize=9)
    save(fig, 'figB1')


def figure_E1():
    import aging_robots as ar
    from run_calibration_inputs import labor_paths, LABOR_YEARS
    M, O, P = labor_paths()
    years = [2025, 2030, 2035, 2040]
    # economy without robots: steady state for each year's workforce (same steps as run_ces.py)
    gamma = ar.gamma_for(M[0], O[0], 10.0, 'ratio')
    p_firm = ar.calibrate_firm_side(M[0], O[0], P[0], ar.Params(sigma=2.0, xi=4.2, f=0.9, gamma=gamma, eps=10.0), 8.2, 0.43)
    q = []
    for y in years:
        i = LABOR_YEARS.index(y)
        s = ar.steady_state(M[i], O[i], P[i], 1.0, p_firm, 'none')
        q.append(np.log((M[i] + O[i]) / P[i]) + np.log(s['Y_per_worker']))
    none = 100 * (np.array(q) - q[0])
    fig, ax = new_axes('Manufacturing output per person', 'Log points, relative to 2025')
    ax.plot(years, none, color=INK, linewidth=2.2, label='Without robots')
    for tag, color, label in (('', ORANGE, 'Robot cost \u22123% a year'), ('_dec4.8', BLUE, 'Robot cost \u22124.8% a year')):
        d = pd.read_csv(first_existing(f'../data/results/paths_eps10_sigma2_lam1_ratio{tag}.csv'))
        d = d[(d.rent == 'falling') & (d.scenario == 'D')].set_index('year').loc[years]
        ax.plot(years, 100 * (d.q - d.q.iloc[0]), color=color, linewidth=2.2, marker='o', markersize=5, label=label)
    print('  without robots:', np.round(none, 2).tolist())
    ax.set_ylim(-13, 0.5); ax.set_xticks(years)
    ax.legend(frameon=False, loc='lower left', fontsize=10)
    save(fig, 'figE1')


if __name__ == '__main__':
    figure_1(); figure_2(); figure_B1(); figure_E1()
