#!/usr/bin/env bash
# Reproduces every number in the paper (final version, 18 December 2026).
# Run from this folder:  bash run_all.sh  [path to the eight MDIS CSV files, renamed 2017.csv ... 2024.csv]
# Model runs take about 1.5 minutes each on one core; the break-even runs take longer.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MDIS=${1:-../MIDS/raw}

# 1. Workforce to 2040 (Section 2.1, Table 1)  -> model_labor_supply_M_O_2022_2072.csv (identical to ../data/)
python aging_labor_supply.py

# 2. Firm evidence (Sections 2.3-2.5, 5.1; Tables 4, A1; Figure 1; growth after adoption)
python sba_final.py "$MDIS" ../data/bok_va_deflators_mfg_2017_2024.csv ../data/results/firm
#    Year-to-year transitions and the raw-answer, nominal decomposition (Appendix A, Table A2)
python robot_panel.py "$MDIS"

# 3. Model: Tables 5 and E1 (eps = 10, gamma set by the wage ratio). Each run gives the constant
#    rent and one falling path (5th argument: yearly fall relative to wages; 0.03 or 0.048).
for s in 1.25 1.5 2 3; do for l in 1 3; do for d in 0.03 0.048; do
  python run_ces.py 10 $s $l ratio $d
done; done; done

# 4. Table E2 (sigma = 2, installation x1)
for d in 0.03 0.048; do
  python run_ces.py 5 2 1 ratio $d       # eps = 5
  python run_ces.py 10 2 1 share $d      # eps = 10, gamma from the wage-bill share (pessimistic)
  python run_ces.py 1 2 1 fixed $d       # eps = 1, gamma = 0.22 (earlier drafts)
done
python collect_ces.py                     # all runs -> ../data/results/ces_all.csv

# 5. Section 4.5: response of robots per worker to a 1 percent lower rent (sigma = 1.5, 2, 3)
python elast_ces.py 10

# 6. Table 6 and Figure 2: yearly fall in the rent needed to offset 25/50/100 percent of the loss
for s in 1.5 2 3; do for l in 1 3; do
  python run_breakeven_ces.py $s $l 10 ratio
done; done
