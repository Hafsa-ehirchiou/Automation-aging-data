"""Parse the JARA annual statistics (text extracted from the PDFs with pdftotext -layout).
Usage: python parse_jara.py <dir with .txt files> <output dir>
Outputs: jara_robot_shipments_2014_2025.csv, jara_robot_unit_values_2014_2025.csv,
         jara_robot_unit_values_excl_mounting_2014_2025.csv, jara_structure_type_values_2017_2025.csv
"""
import re, sys, os, csv
src, out = sys.argv[1], sys.argv[2]
num = lambda s: int(s.replace(',', ''))
NUM = r'-?[\d,]+'

def lines(name):
    return open(os.path.join(src, name + '.txt'), encoding='utf-8').read().split('\n')

# ---------- 1. totals from the latest time-series table (IR_yeartable, revised figures)
tot = {}
L = lines('IR_yeartable')
for i, l in enumerate(L):
    m = re.match(r'\s*(20\d\d)\s+（', l)
    if not m: continue
    y = int(m.group(1))
    units = [num(x) for x in re.findall(r'（\s*([\d,]+)\s*）', l)]          # counts in brackets (percent cells have % and are skipped)
    vals = [num(x) for x in re.findall(r'(?<![\d.%-])\s([\d,]{5,})(?=\s)', ' ' + L[i + 1] + ' ')]
    # units: orders, production, [overseas production], domestic, exports, total  -> take the last three
    dom_u, exp_u, tot_u = units[-3:]
    # values: orders, production, domestic, exports, total
    dom_v, exp_v, tot_v = vals[-3:]
    tot[y] = dict(total_units=tot_u, total_value_million_yen=tot_v, domestic_units=dom_u,
                  domestic_value_million_yen=dom_v, export_units=exp_u, export_value_million_yen=exp_v)

# ---------- 2. series printed as six- or seven-year tables in each annual file
FILES = ['H26-1-12', 'H27-1-12', 'H28-1-12', 'IR2017', 'IR2018', 'IR2019_S', 'IR2020_S', 'IR2021_S',
         'IR2022_S', 'IR2023_S', 'IR2024_Sre1', 'IR2025_S']          # oldest first: later files overwrite (revisions)

def series_after(L, start, labels, span=14):
    """Find the year header and the rows whose label starts with one of `labels` within `span` lines after `start`."""
    years, rows = None, {}
    for l in L[start:start + span]:
        ys = re.findall(r'(?<!\d)(20\d\d)(?!\d)', l)
        if years is None and len(ys) >= 5 and not re.search(r'[一-龥]', l):
            years = [int(y) for y in ys]; continue
        s = l.strip()
        for lab in labels:
            if s.startswith(lab) and lab not in rows and years:
                v = re.findall(NUM, s[len(lab):])
                v = [x for x in v if re.search(r'\d', x)]
                if len(v) >= len(years): rows[lab] = [num(x) for x in v[:len(years)]]
    return years, rows

mount = {}      # year -> dict
struct = {}     # year -> dict
for f in FILES:
    L = lines(f)
    for i, l in enumerate(L):
        if '電子部品実装用' in l and '○' in l:
            if '輸出' in l:
                ys, r = series_after(L, i, ['輸出台数', '輸出金額', '輸出額'])
                for k, y in enumerate(ys or []):
                    d = mount.setdefault(y, {})
                    if '輸出台数' in r: d['mount_export_units'] = r['輸出台数'][k]
                    v = r.get('輸出額') or r.get('輸出金額')
                    if v: d['mount_export_value'] = v[k]
            elif '国内出荷' in l:
                ys, r = series_after(L, i, ['国内出荷台数', '国内出荷金額', '国内出荷額'])
                for k, y in enumerate(ys or []):
                    d = mount.setdefault(y, {})
                    if '国内出荷台数' in r: d['mount_domestic_units'] = r['国内出荷台数'][k]
                    v = r.get('国内出荷額') or r.get('国内出荷金額')
                    if v: d['mount_domestic_value'] = v[k]
        if '構造形式別' in l and '国内出荷・輸出額推移' in l and '○' in l:
            years, block = None, None
            for l2 in L[i:i + 24]:
                ys = re.findall(r'(?<!\d)(20\d\d)(?!\d)', l2)
                if years is None and len(ys) >= 5: years = [int(y) for y in ys]; continue
                s = l2.strip()
                if s.startswith('国内出荷額'): block = 'domestic'
                elif s.startswith('輸出額'): block = 'export'
                elif s.startswith('総出荷額'): block = None
                m = re.match(r'－\s*(MR|実装|その他)\s+(.*)', s)
                if m and block and years:
                    key = {'MR': 'MR', '実装': 'mounting', 'その他': 'other'}[m.group(1)]
                    v = [num(x) for x in re.findall(NUM, m.group(2))][:len(years)]
                    for k, y in enumerate(years): struct.setdefault(y, {})[f'{block}_{key}_value'] = v[k]
    # units of the application "電子部品実装" in the main table (domestic, export, total; previous year then this year)
    for l in L[:80]:
        s = l.strip()
        if s.startswith('電子部品実装'):
            v = [num(x) for x in re.findall(r'(?<![\d.(])([\d,]+)(?![\d.%)])', s)[:6]]
            # the year of the file
            yr = {'H26-1-12': 2014, 'H27-1-12': 2015, 'H28-1-12': 2016}.get(f) or int(re.search(r'(20\d\d)', f).group(1))
            mount.setdefault(yr, {})['mount_domestic_units_main'] = v[3]
            mount.setdefault(yr, {})['mount_export_units_main'] = v[4]
            break

os.makedirs(out, exist_ok=True)
years = list(range(2014, 2026))
cols = ['total_units', 'total_value_million_yen', 'domestic_units', 'domestic_value_million_yen', 'export_units', 'export_value_million_yen']
with open(os.path.join(out, 'jara_robot_shipments_2014_2025.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['year'] + cols)
    for y in years: w.writerow([y] + [tot[y][c] for c in cols])
with open(os.path.join(out, 'jara_robot_unit_values_2014_2025.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['year'] + cols + ['unit_value_total', 'unit_value_export', 'unit_value_domestic'])
    for y in years:
        t = tot[y]
        w.writerow([y] + [t[c] for c in cols] + [round(t['total_value_million_yen'] / t['total_units'], 4),
                   round(t['export_value_million_yen'] / t['export_units'], 4), round(t['domestic_value_million_yen'] / t['domestic_units'], 4)])
with open(os.path.join(out, 'jara_robot_unit_values_excl_mounting_2014_2025.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['year', 'export_units', 'export_value_million_yen', 'mounting_export_units', 'mounting_export_value_million_yen',
                'domestic_units', 'domestic_value_million_yen', 'mounting_domestic_units', 'mounting_domestic_value_million_yen',
                'unit_value_export_all', 'unit_value_export_mounting', 'unit_value_export_excl_mounting',
                'unit_value_domestic_all', 'unit_value_domestic_excl_mounting', 'unit_value_total_excl_mounting'])
    for y in years:
        t, m = tot[y], mount[y]
        eu, ev, du, dv = t['export_units'], t['export_value_million_yen'], t['domestic_units'], t['domestic_value_million_yen']
        meu, mev = m['mount_export_units'], m['mount_export_value']
        mdu = m.get('mount_domestic_units', m.get('mount_domestic_units_main')); mdv = m.get('mount_domestic_value')
        r = lambda a, b: round(a / b, 4)
        w.writerow([y, eu, ev, meu, mev, du, dv, mdu, mdv, r(ev, eu), r(mev, meu), r(ev - mev, eu - meu), r(dv, du),
                    r(dv - mdv, du - mdu) if mdv is not None else '', r(ev - mev + dv - mdv, eu - meu + du - mdu) if mdv is not None else ''])
with open(os.path.join(out, 'jara_structure_type_values_2017_2025.csv'), 'w', newline='') as fh:
    keys = [f'{b}_{k}_value' for b in ('domestic', 'export') for k in ('MR', 'mounting', 'other')]
    w = csv.writer(fh); w.writerow(['year'] + [k + '_million_yen' for k in keys])
    for y in sorted(struct): w.writerow([y] + [struct[y].get(k, '') for k in keys])
# consistency report
for y in years:
    m = mount[y]
    a, b = m.get('mount_export_units'), m.get('mount_export_units_main')
    c, d = m.get('mount_domestic_units'), m.get('mount_domestic_units_main')
    s = struct.get(y, {})
    chk = ''
    if s:
        chk = f"struct export sum-total={s['export_MR_value']+s['export_mounting_value']+s['export_other_value']-tot[y]['export_value_million_yen']}, dom={s['domestic_MR_value']+s['domestic_mounting_value']+s['domestic_other_value']-tot[y]['domestic_value_million_yen']}"
    print(y, 'mount exp units series/main', a, b, '| dom', c, d, '|', chk)
