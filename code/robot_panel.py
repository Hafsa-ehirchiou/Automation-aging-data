"""
Firm panel of robot use, Korean manufacturing, 2017-2024
Source: Statistics Korea, Survey of Business Activities (Corporate Activity Survey), panel data, MDIS.
Firms with 50+ regular employees and capital >= KRW 300 million.

Steps
1. Link firms across years. 2017-2020 have only the old panel key; 2023-24 only the new BR key;
   2021-22 have both, so they give a crosswalk old key -> BR key.
2. Robot status = the firm develops or uses robots (same definition as KOSIS's published
   tables; the microdata counts match them). Masked answers ('*') are left missing.
   2021-24 also give 'use only' (use-stage code 2-6), kept as an alternative.
3. Labor productivity = value added per regular employee (KRW million, nominal), with
   value added = operating surplus + labor cost + depreciation + rent + taxes and dues
   (additive method; rent/taxes masked or missing set to 0). Sales per employee as a check.
4. Transitions between consecutive years: new adopters (0->1), quitters (1->0),
   continuing users (1->1), non-users (0->0).
5. FHK decomposition in levels (proposal eq. 5), regrouped by adoption status.
   Entry/exit here = firms entering/leaving the manufacturing sample (crossing the
   50-employee threshold, changing industry, or truly entering/exiting).

Usage: python3 robot_panel.py <folder with the five CSV files>
"""
import sys, glob
import numpy as np
import pandas as pd

ROBOT_USE = "4차산업혁명_기술활용_ROBOT_활용단계구분코드"
ROBOT_DEV = "4차산업혁명_자체개발_ROBOT_주된개발방법코드"
ROBOT_2020 = "4차산업혁명_개발활용_ROBOT_활용여부"
EMP = "상용근로_남여합계종사자수"
SALES = "경영실적_매출금액영업수익"
OPCOST = "비용내역_영업비_합계비용"
VA_ITEMS = ["비용내역_영업비_인건비", "비용내역_영업비_감가상각비",
            "비용내역_영업비_임차료", "비용내역_영업비_세금과공과금"]


def num(s):
    return pd.to_numeric(s.replace("*", np.nan), errors="coerce")


def load(folder):
    raw = {}
    for f in glob.glob(f"{folder}/*.csv"):
        d = pd.read_csv(f, encoding="cp949", dtype=str, low_memory=False)
        raw[int(d["조사기준연도"].iloc[0])] = d
    # crosswalk old key -> BR key from 2021 and 2022
    cw = pd.concat([raw[y][["패널키값", "BR_패널키값"]] for y in (2021, 2022)]).dropna()
    cw = cw[~cw["BR_패널키값"].str.contains(r"\*") & ~cw["패널키값"].str.contains(r"\*")]
    cw = cw.drop_duplicates("패널키값").set_index("패널키값")["BR_패널키값"]

    rows = []
    for y, d in sorted(raw.items()):
        if "BR_패널키값" in d:
            fid = d["BR_패널키값"]
        else:
            # firms not found in 2021-22 cannot be followed; keep them (they are exits)
            fid = d["패널키값"].map(cw).fillna("OLD_" + d["패널키값"].astype(str))
        out = pd.DataFrame({"year": y, "firm": fid})
        out = out.assign(industry=d["주사업_산업대분류코드"].values,
                         industry2=d["주사업_산업중분류코드"].values)
        if y <= 2020:   # 2017-2020 carry a single develop-or-use flag
            flag = d[ROBOT_2020]
            out["robot"] = np.where(flag == "*", np.nan, (flag == "1").astype(float))
            out["robot_use_only"] = np.nan
        else:
            masked = (d[ROBOT_USE] == "*") | (d[ROBOT_DEV] == "*")
            use = d[ROBOT_USE].isin(list("23456"))
            dev = d[ROBOT_DEV].isin(list("234"))
            out["robot"] = np.where(masked, np.nan, (use | dev).astype(float))
            out["robot_use_only"] = np.where(masked, np.nan, use.astype(float))
        out["emp"] = num(d[EMP]).values
        out["sales"] = num(d[SALES]).values
        surplus = num(d[SALES]) - num(d[OPCOST])
        out["va"] = (surplus + sum(num(d[c]).fillna(0) for c in VA_ITEMS)).values
        rows.append(out)
    p = pd.concat(rows, ignore_index=True)
    p = p[p["firm"].notna() & ~p["firm"].astype(str).str.contains(r"\*")]
    p = p.drop_duplicates(["firm", "year"])
    return p


def manufacturing(p):
    m = p[(p["industry"] == "C") & (p["emp"] > 0) & p["va"].notna()].copy()
    m["phi"] = m["va"] / m["emp"]
    m["phi_sales"] = m["sales"] / m["emp"]
    return m


def transitions(m, col="robot"):
    out = []
    for y in sorted(m["year"].unique())[1:]:
        a = m[m.year == y - 1].set_index("firm")[col]
        b = m[m.year == y].set_index("firm")[col]
        both = pd.concat([a, b], axis=1, keys=["prev", "now"], join="inner").dropna()
        out.append(dict(period=f"{y-1}-{y}",
                        continuing_firms=len(both),
                        new_adopters=int(((both.prev == 0) & (both.now == 1)).sum()),
                        quitters=int(((both.prev == 1) & (both.now == 0)).sum()),
                        continuing_users=int(((both.prev == 1) & (both.now == 1)).sum()),
                        non_users=int(((both.prev == 0) & (both.now == 0)).sum())))
    return pd.DataFrame(out)


def status(prev, now):
    if pd.isna(prev) or pd.isna(now):
        return "unknown"
    return {(0, 1): "new_adopters", (1, 0): "quitters",
            (1, 1): "continuing_users", (0, 0): "non_users"}[(int(prev), int(now))]


def fhk_by_status(m, phi="phi", col="robot"):
    """FHK in levels between consecutive years, continuing firms grouped by robot status."""
    res = []
    for y in sorted(m["year"].unique())[1:]:
        A = m[m.year == y - 1].set_index("firm"); B = m[m.year == y].set_index("firm")
        sA = A["emp"] / A["emp"].sum(); sB = B["emp"] / B["emp"].sum()
        PhiA = (sA * A[phi]).sum(); PhiB = (sB * B[phi]).sum()
        stay = A.index.intersection(B.index)
        new = B.index.difference(A.index); out = A.index.difference(B.index)
        dphi = B.loc[stay, phi] - A.loc[stay, phi]; ds = sB[stay] - sA[stay]
        grp = pd.Series([status(A.at[i, col], B.at[i, col]) for i in stay], index=stay)
        row = dict(period=f"{y-1}-{y}", Phi_prev=PhiA, Phi_now=PhiB, dPhi=PhiB - PhiA)
        for g in ["new_adopters", "quitters", "continuing_users", "non_users", "unknown"]:
            idx = grp.index[grp == g]
            row[f"{g}_within"] = (sA[idx] * dphi[idx]).sum()
            row[f"{g}_between"] = ((A.loc[idx, phi] - PhiA) * ds[idx]).sum()
            row[f"{g}_cross"] = (dphi[idx] * ds[idx]).sum()
            row[f"{g}_n"] = len(idx)
        row["entry"] = (sB[new] * (B.loc[new, phi] - PhiA)).sum()
        row["exit"] = -(sA[out] * (A.loc[out, phi] - PhiA)).sum()
        row["entry_n"], row["exit_n"] = len(new), len(out)
        terms = [k for k in row if k.endswith(("_within", "_between", "_cross"))] + ["entry", "exit"]
        row["check_sum_minus_dPhi"] = sum(row[k] for k in terms) - row["dPhi"]
        res.append(row)
    return pd.DataFrame(res)


def summarize(fhk):
    groups = ["new_adopters", "quitters", "continuing_users", "non_users", "unknown"]
    tot = fhk.sum(numeric_only=True)
    out = {g: tot[f"{g}_within"] + tot[f"{g}_between"] + tot[f"{g}_cross"] for g in groups}
    out["entry"] = tot["entry"]; out["exit"] = tot["exit"]
    s = pd.Series(out)
    return pd.DataFrame({"contribution": s, "share_of_total_change": s / tot["dPhi"]})


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    p = load(folder)
    m = manufacturing(p)
    p.to_csv("panel_all_industries_long.csv", index=False)
    print("manufacturing firm-years by year:", m.groupby("year").size().to_dict())
    print("robot users (develop or use):", m.groupby("year")["robot"].sum().astype(int).to_dict())
    tr = transitions(m); print(tr.to_string(index=False)); tr.to_csv("transitions_develop_or_use.csv", index=False)
    tr2 = transitions(m[m.year >= 2021], "robot_use_only"); tr2.to_csv("transitions_use_only.csv", index=False)
    for phi in ["phi", "phi_sales"]:
        f = fhk_by_status(m, phi); f.to_csv(f"fhk_by_status_{phi}.csv", index=False)
        print(phi, "max |sum - dPhi| =", f["check_sum_minus_dPhi"].abs().max())
        print(summarize(f).round(3).to_string())
