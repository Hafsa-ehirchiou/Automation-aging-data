"""
Do firms grow faster after they start reporting robots?

Compares firms that start reporting robots in year t (0 -> 1) with firms that report no robots
in both t-1 and t. For k = 0..3 years after, it takes the change in log
value added per worker (and log sales, log employment) from t-1 to t+k, averages it in each group,
and reports the gap (adopters minus non-users), averaged over adoption years weighted by the
number of adopters. A descriptive comparison, not a causal estimate.

Usage: python adoption_check.py <folder with the eight MDIS CSV files>
"""
import sys
import numpy as np
import pandas as pd
from robot_panel import load, manufacturing

m = manufacturing(load(sys.argv[1] if len(sys.argv) > 1 else "."))
w = m.pivot_table(index="firm", columns="year", values="robot")
years = sorted(m["year"].unique())

for var, label in [("phi", "value added per worker"), ("sales", "sales"), ("emp", "employment")]:
    logs = np.log(m.pivot_table(index="firm", columns="year", values=var).where(lambda x: x > 0))
    res = []
    for t in years[1:]:
        new = w.index[(w[t - 1] == 0) & (w[t] == 1)]
        non = w.index[(w[t - 1] == 0) & (w[t] == 0)]
        for k in range(4):
            if t + k > years[-1]:
                continue
            d_new = (logs.reindex(new)[t + k] - logs.reindex(new)[t - 1]).dropna()
            d_non = (logs.reindex(non)[t + k] - logs.reindex(non)[t - 1]).dropna()
            res.append(dict(k=k, gap=d_new.mean() - d_non.mean(), n=len(d_new)))
    r = pd.DataFrame(res)
    out = r.groupby("k").apply(lambda x: pd.Series({"gap_log_points": np.average(x.gap, weights=x.n),
                                                    "adopters": int(x.n.sum())}))
    print(f"\nGap in growth of {label}, adopters minus non-users (log points), k years after adoption:")
    print(out.round(3).to_string())
