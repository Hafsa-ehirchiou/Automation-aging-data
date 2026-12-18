"""Unpacks the two MDIS zip files and names the yearly files 2017.csv ... 2024.csv.

Usage: python prepare_mdis.py [folder with the two zip files] [output folder]
Defaults: ../MIDS and ../MIDS/raw. The files inside the zips start with the survey year."""
import sys, os, zipfile, shutil

src = sys.argv[1] if len(sys.argv) > 1 else '../MIDS'
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(src, 'raw')
os.makedirs(out, exist_ok=True)
n = 0
for name in sorted(os.listdir(src)):
    if not name.lower().endswith('.zip'):
        continue
    with zipfile.ZipFile(os.path.join(src, name)) as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if base[:4].isdigit() and base.lower().endswith('.csv'):
                with z.open(info) as fin, open(os.path.join(out, base[:4] + '.csv'), 'wb') as fout:
                    shutil.copyfileobj(fin, fout)
                n += 1
years = sorted(f[:4] for f in os.listdir(out) if f.endswith('.csv'))
print(f'{n} files written to {out}: {", ".join(years)}')
if years != [str(y) for y in range(2017, 2025)]:
    sys.exit('Expected the eight years 2017-2024; check the zip files in ' + src)
