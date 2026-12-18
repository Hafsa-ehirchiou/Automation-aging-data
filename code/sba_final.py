"""
Firm evidence for Section 5.1 with the final definitions (22 November 2026).
Survey of Business Activities (MDIS public-use files), manufacturing, 2017-2024.

Definitions (paper Sections 2.3-2.6)
- Sample: KSIC section C, masked identifiers dropped, positive regular employment, non-missing value added,
  linked by the panel key (2017-20 old key, 2023-24 BR key, 2021-22 both -> crosswalk).
- Robot use, broad: develops or uses robotics (2017-20 single flag; 2021-24 use-field code 2-6 or development code 2-4).
- Robot use, narrow: robotics with the production process as field of use (code 3 in 2017-18, 4 in 2019-20, 3 in 2021-24).
- Two-year rule (baseline): a single "no" between two "yes" answers is recoded "yes".
- Value added = sales - operating costs + labor costs + depreciation + rent + taxes and dues; real values use
  Bank of Korea value-added deflators for 13 manufacturing industries (2020 = 100), matched by KSIC two-digit code.
Only aggregate tables are written.
Usage: python sba_final.py <folder with 2017.csv ... 2024.csv> <deflator csv> <output folder>
"""
import sys, glob, os
import numpy as np
import pandas as pd

RAW, DEFL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
ROBOT_FLAG = "4차산업혁명_개발활용_ROBOT_활용여부"            # 2017-2020
ROBOT_USE = "4차산업혁명_기술활용_ROBOT_활용단계구분코드"        # field of use
ROBOT_DEV = "4차산업혁명_자체개발_ROBOT_주된개발방법코드"        # 2019-2024
EMP = "상용근로_남여합계종사자수"; SALES = "경영실적_매출금액영업수익"; OPCOST = "비용내역_영업비_합계비용"
VA_ITEMS = ["비용내역_영업비_인건비", "비용내역_영업비_감가상각비", "비용내역_영업비_임차료", "비용내역_영업비_세금과공과금"]
PROD_CODE = {2017: "3", 2018: "3", 2019: "4", 2020: "4", 2021: "3", 2022: "3", 2023: "3", 2024: "3"}
KSIC2BOK = {**{k: '110301' for k in ('10', '11', '12')}, **{k: '110302' for k in ('13', '14', '15')},
            **{k: '110303' for k in ('16', '17', '18')}, '19': '110304', **{k: '110305' for k in ('20', '21', '22')},
            '23': '110306', '24': '110307', '25': '110308', **{k: '110309' for k in ('26', '27')}, '28': '110310',
            '29': '110311', **{k: '110312' for k in ('30', '31')}, **{k: '110313' for k in ('32', '33', '34')}}


def num(s):
    return pd.to_numeric(s.replace("*", np.nan), errors="coerce")


def load():
    raw = {}
    for f in sorted(glob.glob(f"{RAW}/*.csv")):
        d = pd.read_csv(f, encoding="cp949", dtype=str, low_memory=False)
        raw[int(d["조사기준연도"].iloc[0])] = d
    cw = pd.concat([raw[y][["패널키값", "BR_패널키값"]] for y in (2021, 2022)]).dropna()
    cw = cw[~cw["BR_패널키값"].str.contains(r"\*") & ~cw["패널키값"].str.contains(r"\*")]
    cw = cw.drop_duplicates("패널키값").set_index("패널키값")["BR_패널키값"]
    counts, rows = [], []
    for y, d in sorted(raw.items()):
        fid = d["BR_패널키값"] if "BR_패널키값" in d else d["패널키값"].map(cw).fillna("OLD_" + d["패널키값"].astype(str))
        out = pd.DataFrame({"year": y, "firm": fid.values, "industry": d["주사업_산업대분류코드"].values,
                            "ind2": d["주사업_산업중분류코드"].values})
        use = d[ROBOT_USE].fillna("")
        if y <= 2020:
            flag = d[ROBOT_FLAG].fillna("")
            masked = flag.eq("*")
            out["robot"] = np.where(masked, np.nan, flag.eq("1").astype(float))
        else:
            dev = d[ROBOT_DEV].fillna("")
            masked = use.eq("*") | dev.eq("*")
            out["robot"] = np.where(masked, np.nan, (use.isin(list("23456")) | dev.isin(list("234"))).astype(float))
        out["narrow"] = np.where(use.eq("*"), np.nan, use.eq(PROD_CODE[y]).astype(float))
        out["emp"] = num(d[EMP]).values
        out["sales"] = num(d[SALES]).values
        out["va"] = (num(d[SALES]) - num(d[OPCOST]) + sum(num(d[c]).fillna(0) for c in VA_ITEMS)).values
        out["mach_inv"] = num(d["유형자산_기계장치_연간증가금액"]).values
        out["gate"] = (d["4차산업혁명_활용여부"].fillna("") == "1").astype(float).values if "4차산업혁명_활용여부" in d else np.nan
        rows.append(out)
        mfg = out[out.industry == "C"]
        counts.append(dict(year=y, all_firms=len(d), manufacturing=len(mfg),
                           masked_id=int(mfg.firm.astype(str).str.contains(r"\*").sum())))
    p = pd.concat(rows, ignore_index=True)
    p = p[p.firm.notna() & ~p.firm.astype(str).str.contains(r"\*")].drop_duplicates(["firm", "year"])
    return p, pd.DataFrame(counts)


p, counts = load()
m = p[(p.industry == "C") & (p.emp > 0) & p.va.notna()].copy()
defl = pd.read_csv(DEFL, dtype={'code': str})
dmap = defl.set_index(['code', 'year'])['deflator']
m["bok"] = m.ind2.astype(str).str[:2].map(KSIC2BOK)
m["deflator"] = [dmap.get((c, y), np.nan) for c, y in zip(m.bok, m.year)]
assert m.deflator.notna().all(), m[m.deflator.isna()].ind2.unique()
m["phi_nom"] = m.va / m.emp
m["phi"] = m.va / (m.deflator / 100) / m.emp              # real, KRW million, 2020 prices (survey in KRW million)
m["va_real"] = m.va / (m.deflator / 100)
counts = counts.merge(m.groupby("year").agg(final_sample=("firm", "size"), emp_thousand=("emp", lambda s: s.sum() / 1e3)).reset_index())

# ---- two-year rule (baseline)
def two_year(m, col):
    w = m.pivot_table(index="firm", columns="year", values=col)
    years = list(w.columns)
    v = w.copy()
    for i in range(1, len(years) - 1):
        a, b, c = years[i - 1], years[i], years[i + 1]
        fill = (w[a] == 1) & (w[b] == 0) & (w[c] == 1)
        v.loc[fill, b] = 1.0
    s = v.stack().rename(col + "_2y").reset_index()
    return m.merge(s, on=["firm", "year"], how="left")

m = two_year(m, "robot")
m = two_year(m, "narrow")
m["ever_once"] = m.sort_values("year").groupby("firm")["robot"].cummax()          # once a user, always a user

# ---- A. shares by year
A = m.groupby("year").agg(firms=("firm", "size"), broad_raw=("robot", "sum"), broad_2y=("robot_2y", "sum"),
                          narrow_raw=("narrow", "sum"), narrow_2y=("narrow_2y", "sum")).reset_index()
for c in ("broad_raw", "broad_2y", "narrow_raw", "narrow_2y"):
    A[c + "_pct"] = 100 * A[c] / A.firms
emp_share = m.assign(e=m.emp * (m.robot_2y == 1)).groupby("year").apply(lambda g: 100 * g.e.sum() / g.emp.sum(), include_groups=False)
A["broad_2y_emp_share_pct"] = A.year.map(emp_share)
A["gate_yes_pct"] = A.year.map(100 * m.groupby("year").gate.mean())
med = m.groupby(["year", "robot_2y"]).emp.median().unstack()
A["median_emp_users"] = A.year.map(med[1.0]); A["median_emp_nonusers"] = A.year.map(med[0.0])

# ---- B. transitions
def transitions(m, col):
    out = []
    for y in sorted(m.year.unique())[1:]:
        a = m[m.year == y - 1].set_index("firm")[col]; b = m[m.year == y].set_index("firm")[col]
        both = pd.concat([a, b], axis=1, keys=["prev", "now"], join="inner").dropna()
        N = int(((both.prev == 0) & (both.now == 1)).sum()); Q = int(((both.prev == 1) & (both.now == 0)).sum())
        C = int(((both.prev == 1) & (both.now == 1)).sum()); U = int(((both.prev == 0) & (both.now == 0)).sum())
        out.append(dict(period=f"{y-1}-{y}", new=N, stop=Q, continuing=C, non=U,
                        start_rate_pct=100 * N / (N + U), stop_rate_pct=100 * Q / (Q + C) if Q + C else np.nan))
    return pd.DataFrame(out)

B_raw = transitions(m, "robot").assign(definition="broad, raw")
B_2y = transitions(m, "robot_2y").assign(definition="broad, two-year rule")
B_nar = transitions(m, "narrow_2y").assign(definition="narrow, two-year rule")
B = pd.concat([B_2y, B_raw, B_nar])

# ---- C. FHK by robot status
def status(a, b):
    if pd.isna(a) or pd.isna(b): return "unknown"
    return {(0, 1): "N", (1, 0): "Q", (1, 1): "C", (0, 0): "U"}[(int(a), int(b))]

def fhk(m, phi="phi", col="robot_2y"):
    tot = dict(N=0.0, Q=0.0, C=0.0, U=0.0, unknown=0.0, entry=0.0, exit=0.0, dPhi=0.0)
    years = sorted(m.year.unique())
    for y in years[1:]:
        A_ = m[m.year == y - 1].set_index("firm"); B_ = m[m.year == y].set_index("firm")
        sA = A_.emp / A_.emp.sum(); sB = B_.emp / B_.emp.sum()
        PA = (sA * A_[phi]).sum(); PB = (sB * B_[phi]).sum()
        stay = A_.index.intersection(B_.index); new = B_.index.difference(A_.index); out = A_.index.difference(B_.index)
        dphi = B_.loc[stay, phi] - A_.loc[stay, phi]; ds = sB[stay] - sA[stay]
        g = pd.Series([status(A_.at[i, col], B_.at[i, col]) for i in stay], index=stay)
        contrib = sA[stay] * dphi + (A_.loc[stay, phi] - PA) * ds + dphi * ds
        for k in ("N", "Q", "C", "U", "unknown"):
            tot[k] += contrib[g == k].sum()
        tot["entry"] += (sB[new] * (B_.loc[new, phi] - PA)).sum()
        tot["exit"] += -(sA[out] * (A_.loc[out, phi] - PA)).sum()
        tot["dPhi"] += PB - PA
    tot["check"] = sum(tot[k] for k in ("N", "Q", "C", "U", "unknown", "entry", "exit")) - tot["dPhi"]
    return tot

giants = m[m.year == 2024].set_index("firm").emp.nlargest(2).index          # two largest firms by 2024 employment
lo, hi = m.groupby("year").phi.transform(lambda s: s.quantile(0.01)), m.groupby("year").phi.transform(lambda s: s.quantile(0.99))
mw = m.assign(phi=m.phi.clip(lo, hi))
m_sorted = m.sort_values(["firm", "year"])
jump = m_sorted.groupby("firm").emp.transform(lambda s: (s / s.shift(1)).fillna(1))
flag_firms = m_sorted.loc[(jump > 2) | (jump < 0.5), "firm"].unique()
variants = {
    "baseline: broad, two-year rule, real": (m, "phi", "robot_2y"),
    "raw answers, real": (m, "phi", "robot"),
    "two-year rule, nominal": (m, "phi_nom", "robot_2y"),
    "narrow (production process), two-year rule, real": (m, "phi", "narrow_2y"),
    "once a user, always a user, real": (m, "phi", "ever_once"),
    "without the two largest firms": (m[~m.firm.isin(giants)], "phi", "robot_2y"),
    "winsorized (1st/99th pct), firms with employment jumps dropped": (mw[~mw.firm.isin(flag_firms)], "phi", "robot_2y"),
}
C = pd.DataFrame([dict(variant=k, **fhk(*v)) for k, v in variants.items()])
Phi = m.groupby("year").apply(lambda g: (g.emp * g.phi).sum() / g.emp.sum(), include_groups=False)

# ---- D. growth after adoption (beta_k), adopters-weighted cohort differences, firm bootstrap SE
def betas(m, col="robot_2y", reps=300, seed=1):
    w = m.pivot_table(index="firm", columns="year", values=col)
    years = sorted(m.year.unique())
    logs = {v: np.log(m.pivot_table(index="firm", columns="year", values=v).where(lambda x: x > 0))
            for v in ("phi", "va_real", "sales", "emp")}
    cells = []    # one row per (var, k, cohort t, firm, group)
    for t in years[1:]:
        new = w.index[(w[t - 1] == 0) & (w[t] == 1)]; non = w.index[(w[t - 1] == 0) & (w[t] == 0)]
        for k in range(4):
            if t + k > years[-1]: continue
            for v, L in logs.items():
                for grp, idx in (("new", new), ("non", non)):
                    d = (L.reindex(idx)[t + k] - L.reindex(idx)[t - 1]).dropna()
                    cells.append(pd.DataFrame({"var": v, "k": k, "t": t, "grp": grp, "firm": d.index, "d": d.values}))
    D = pd.concat(cells, ignore_index=True)

    def est(D):
        g = D.groupby(["var", "k", "t", "grp"]).d.agg(["mean", "size"]).unstack("grp")
        g = g.dropna()
        diff = g[("mean", "new")] - g[("mean", "non")]; wts = g[("size", "new")]
        return (diff * wts).groupby(level=["var", "k"]).sum() / wts.groupby(level=["var", "k"]).sum(), wts.groupby(level=["var", "k"]).sum()

    b, n = est(D)
    rng = np.random.default_rng(seed); firms = D.firm.unique(); bs = []
    byfirm = {f: g for f, g in D.groupby("firm")}
    for r in range(reps):
        draw = rng.choice(firms, size=len(firms), replace=True)
        Db = pd.concat([byfirm[f] for f in draw], ignore_index=True)
        bs.append(est(Db)[0])
    se = pd.concat(bs, axis=1).std(axis=1)
    return pd.DataFrame({"beta_logpts": 100 * b, "se_logpts": 100 * se, "adopter_obs": n}).reset_index()

Dk = betas(m)
Dk_raw = betas(m, "robot", reps=150).assign(definition="raw answers")

# ---- machinery check (who adopts): log machinery investment per worker, users vs non-users, with year x industry FE and log size
mm = m[(m.mach_inv > 0)].copy()
mm["lmi"] = np.log(mm.mach_inv / mm.emp); mm["lemp"] = np.log(mm.emp)
mm["cell"] = mm.year.astype(str) + "_" + mm.ind2.astype(str)
X = mm[["lmi", "lemp", "robot_2y", "cell"]].dropna()
for c in ("lmi", "lemp", "robot_2y"):
    X[c + "_dm"] = X[c] - X.groupby("cell")[c].transform("mean")
raw_gap = X.groupby("robot_2y").lmi.mean().diff().iloc[-1]
Z = X[["robot_2y_dm", "lemp_dm"]].values; yv = X.lmi_dm.values
coef = np.linalg.lstsq(Z, yv, rcond=None)[0]
mach = dict(raw_gap_logpts=100 * raw_gap, within_cell_gap_no_size=100 * np.polyfit(X.robot_2y_dm, X.lmi_dm, 1)[0],
            within_cell_gap_with_size=100 * coef[0], obs=len(X))

# ---- write aggregates
counts.to_csv(f"{OUT}/sample_counts.csv", index=False)
A.to_csv(f"{OUT}/robot_shares_by_year.csv", index=False)
B.to_csv(f"{OUT}/transitions.csv", index=False)
C.to_csv(f"{OUT}/fhk_by_status.csv", index=False)
Phi.rename("Phi_real").to_csv(f"{OUT}/aggregate_productivity_real.csv")
pd.concat([Dk.assign(definition="two-year rule"), Dk_raw]).to_csv(f"{OUT}/growth_after_adoption.csv", index=False)
pd.Series(mach).to_csv(f"{OUT}/machinery_check.csv")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(counts.to_string(index=False)); print(A.round(2).to_string(index=False)); print(B.round(2).to_string(index=False))
print(C.round(2).to_string(index=False)); print(Phi.round(1).to_string()); print(Dk.round(2).to_string(index=False))
print(Dk_raw.round(2).to_string(index=False)); print(mach)
