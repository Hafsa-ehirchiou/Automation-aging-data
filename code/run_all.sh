#!/usr/bin/env bash
# Reproduces every number in the paper (final version, 18 December 2026).
# Run from this folder:  bash run_all.sh  [path to the eight MDIS CSV files, renamed 2017.csv ... 2024.csv]
# Model runs take about 1.5 minutes each on one core; the break-even runs take longer.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MDIS=${1:-../MIDS/raw}
PY=${PYTHON:-python3}

# 0. Firm microdata: unpack the two MDIS zip files into ../MIDS/raw as 2017.csv ... 2024.csv
#    (skipped when a folder is given as the first argument)
if [ -z "$1" ]; then $PY prepare_mdis.py ../MIDS ../MIDS/raw; fi

# 1. Workforce to 2040 (Section 2.1, Table 1)  -> model_labor_supply_M_O_2022_2072.csv (identical to ../data/)
$PY aging_labor_supply.py

# 2. Firm evidence (Sections 2.3-2.5, 5.1; Tables 4, A1; Figure 1; growth after adoption)
$PY sba_final.py "$MDIS" ../data/bok_va_deflators_mfg_2017_2024.csv ../data/results/firm
#    Year-to-year transitions and the raw-answer, nominal decomposition (Appendix A, Table A2)
$PY robot_panel.py "$MDIS"

# 3. Model: Tables 5 and E1 (eps = 10, gamma set by the wage ratio). Each run gives the constant
#    rent and one falling path (5th argument: yearly fall relative to wages; 0.03 or 0.048).
for s in 1.25 1.5 2 3; do for l in 1 3; do for d in 0.03 0.048; do
  $PY run_ces.py 10 $s $l ratio $d
done; done; done

# 4. Table E2 (sigma = 2, installation x1)
for d in 0.03 0.048; do
  $PY run_ces.py 5 2 1 ratio $d       # eps = 5
  $PY run_ces.py 10 2 1 share $d      # eps = 10, gamma from the wage-bill share (pessimistic)
  $PY run_ces.py 1 2 1 fixed $d       # eps = 1, gamma = 0.22 (earlier drafts)
done
$PY collect_ces.py                     # all runs -> ../data/results/ces_all.csv

# 5. Section 4.5: response of robots per worker to a 1 percent lower rent (sigma = 1.5, 2, 3)
$PY elast_ces.py 10

# 6. Table 6 and Figure 2: yearly fall in the rent needed to offset 25/50/100 percent of the loss
for s in 1.5 2 3; do for l in 1 3; do
  $PY run_breakeven_ces.py $s $l 10 ratio
done; done

# 6b. Appendix C, Table C1: elasticity between younger and older workers
$PY "../MOEL wages by age (KOSIS)/3_derived/code_eps_2026-11-29/build_panel.py"
$PY "../MOEL wages by age (KOSIS)/3_derived/code_eps_2026-11-29/estimate.py"

# 7. Tables 5, 6, E1 and E2 exactly as printed (comparison of the 2025 and 2040 steady states).
#    Steps 3-6 solve the full transition path; in a few cells of Table E1 with installation
#    cost x3 the path value in 2040 differs from the steady-state value by 0.01 to 0.03 log points.
cd steady_state_tables
$PY replicate.py table5
$PY replicate.py tableE1 1
$PY replicate.py tableE1 3
$PY replicate.py tableE2
for s in 1.5 2 3; do for l in 1 3; do $PY replicate.py table6 $s $l; done; done
cd ..

# 8. Figures 1, 2, B1 and E1 -> ../figures/
$PY make_figures.py
