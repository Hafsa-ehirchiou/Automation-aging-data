"""
Aging, robots and firm dynamics: steady states AND perfect-foresight transition paths.

This file extends the team's steady-state code (model.py) in three ways:
  1. Transition paths. Given paths for the younger and older workforce (M_t, O_t) and
     the robot rental rate u_t, it solves for wages and entry period by period.
  2. Three adoption regimes: "allowed" (any firm may automate), "none" (no firm may),
     and "frozen" (only the firms that used robots in the initial steady state may;
     entrants and all other incumbents may not, so the pool shrinks as those firms exit).
  3. A price-based calibration: the robot rental rate comes from robot prices and wages,
     the robot weight alpha matches robots per worker, and the adoption cost kappa_a matches
     the share of firms with 50+ workers that use robots.

Model (detrended by the entrant frontier, which grows by g_e per period; period = 5 years)
  Entrants pay kappa and draw relative efficiency z ~ Pareto(1, xi). Incumbents pay f each
  period, die with probability delta, and drift down by g_c / g_e per period.
  Not automated:  y = z X(lM, lO)^theta
  Automated:      y = z X(h, lO)^theta,  h = [lM^rho + a m^rho]^(1/rho) by default
  X(h, lO) = [(1-gamma) h^r + gamma lO^r]^(1/r), r = (eps-1)/eps  [CES added 2026-11-26];
  eps = 1 is the Cobb-Douglas h^(1-gamma) lO^gamma used up to 21 November.
                  (labor_weight_one=True; the proposal's (1-a) weight on lM is an option),
                  sigma = 1/(1-rho); costs kappa_a in every period of use; robots rent at u.
  Unknowns each period: wages wM, wO and the mass of entrants. Conditions: free entry and
  clearing of both labor markets.

Numerics
  Log-efficiency grid with step -log(g_c/g_e)/sub, so a surviving firm moves exactly `sub`
  cells down each period. In the cell that contains a cutoff (exit or adoption) a fraction of
  firms is on each side, so aggregates move smoothly with prices.

Units
  M, O in millions of workers; firm masses in millions of firms; so firm-level labor is in
  workers per firm and "50+ workers" can be read off directly.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import root, brentq

YEARS = 5


@dataclass
class Params:
    theta: float = 0.67                       # returns to scale (AHKR)
    R: float = 1.04 ** YEARS                  # gross interest rate per period
    g_e: float = 1.02 ** YEARS                # frontier growth per period (AHKR)
    g_c: float = 1.0195 * (1.02 ** YEARS) ** 0.64   # incumbents' growth: g_bar * g_e^eps (AHKR Table 4)
    delta: float = 1 - 0.96 ** YEARS          # exogenous death per period (AHKR Table 4)
    xi: float = 6.10                          # Pareto tail of entrant draws (AHKR; recalibrated for Korea)
    f: float = 2.30                           # fixed continuation cost per period (AHKR: 0.46 x 5)
    kappa_ratio: float = 0.82                 # entry cost / ANNUAL continuation cost (AHKR)
    gamma: float = 0.22                       # older-worker weight                    [placeholder]
    eps: float = 1.0                          # [added 2026-11-26] h / older-worker substitution;
                                              # 1 = Cobb-Douglas (all runs up to 21 November)
    a: float = 0.50                           # robot weight inside h
    sigma: float = 2.0                        # robot / younger-worker substitution
    kappa_a: float = 1.0                      # per-period automation fixed cost
    labor_weight_one: bool = True             # True: h = [lM^rho + a m^rho]^(1/rho)  (robots are an extra input)
                                              # False: h = [(1-a) lM^rho + a m^rho]^(1/rho)  (proposal, eq. 2)
    sub: int = 8
    n_grid: int = 8000
    lz_min: float = np.log(0.5)

    @property
    def kappa(self):
        return self.kappa_ratio * self.f / YEARS

    @property
    def beta(self):                           # detrended discount factor including survival
        return (1 - self.delta) * self.g_e / self.R

    @property
    def step(self):
        return -np.log(self.g_c / self.g_e) / self.sub


def grid(p):
    lz = p.lz_min + p.step * np.arange(p.n_grid)
    edges = np.exp(np.append(lz, lz[-1] + p.step))
    cdf = np.where(edges >= 1.0, 1.0 - edges ** (-p.xi), 0.0)
    return np.exp(lz), np.diff(cdf)


def down(x, k):
    """Value next period of a firm now in cell i: it will be in cell i-k."""
    out = np.zeros_like(x); out[k:] = x[:-k]; return out


def up(x, k):
    """Mass arriving in cell i from last period's cell i+k."""
    out = np.zeros_like(x); out[:-k] = x[k:]; return out


def ces_cost(p1, p2, w1, w2, e):
    """Unit cost of X = [w1 x1^r + w2 x2^r]^(1/r), r = (e-1)/e, w1 + w2 = 1, and the cost share
    of input 1. e = 1 is the Cobb-Douglas limit x1^w1 x2^w2 (cost (p1/w1)^w1 (p2/w2)^w2)."""
    if abs(e - 1.0) < 1e-12:
        return (p1 / w1) ** w1 * (p2 / w2) ** w2, w1
    c = (w1 ** e * p1 ** (1 - e) + w2 ** e * p2 ** (1 - e)) ** (1 / (1 - e))
    return c, w1 ** e * (p1 / c) ** (1 - e)


def static_block(wM, wO, u, p, z):
    """Profits, output and input demands by cell for a firm that may / may not automate.
    [Changed 2026-11-26] The nest of h (younger workers, plus robots for adopters) and older
    workers is CES with elasticity p.eps; p.eps = 1 gives the Cobb-Douglas of 21 November."""
    th, g, s = p.theta, p.gamma, p.sigma
    c_n, sM_n = ces_cost(wM, wO, 1 - g, g, p.eps)        # sM_n: younger workers' share of cost
    wl = 1.0 if p.labor_weight_one else 1 - p.a
    c_h = (wl ** s * wM ** (1 - s) + p.a ** s * u ** (1 - s)) ** (1 / (1 - s))
    c_a, sH_a = ces_cost(c_h, wO, 1 - g, g, p.eps)       # sH_a: share of h in an adopter's cost

    def tech(c):
        B = (th * z / c) ** (1 / (1 - th)); y = z * B ** th
        return B, y, y - c * B
    Bn, yn, pin = tech(c_n)
    Ba, ya, pia = tech(c_a)
    K = (1 - th) * th ** (th / (1 - th))
    gain = K * (c_a ** (-th / (1 - th)) - c_n ** (-th / (1 - th)))
    if gain > 0:
        lz_star = (1 - th) * np.log(p.kappa_a / gain)
        w_a = np.clip((np.log(z) + p.step - lz_star) / p.step, 0.0, 1.0)
    else:
        w_a = np.zeros_like(z)
    h = sH_a * c_a * Ba / c_h
    lM_a = wl ** s * (wM / c_h) ** (-s) * h
    m_a = p.a ** s * (u / c_h) ** (-s) * h
    N = dict(pi=pin - p.f, y=yn, lM=sM_n * c_n * Bn / wM, lO=(1 - sM_n) * c_n * Bn / wO,
             m=np.zeros_like(z), use=np.zeros_like(z))
    A = dict(pi=w_a * (pia - p.kappa_a) + (1 - w_a) * pin - p.f,
             y=w_a * ya + (1 - w_a) * yn,
             lM=w_a * lM_a + (1 - w_a) * N["lM"],
             lO=w_a * (1 - sH_a) * c_a * Ba / wO + (1 - w_a) * N["lO"],
             m=w_a * m_a, use=w_a)
    return dict(N=N, A=A, c_a_over_c_n=c_a / c_n,
                adopter_gain=(c_a / c_n) ** (-th / (1 - th)) - 1)


def active_share(v):
    """Share of each cell with positive value; v is the value before the max with zero."""
    vn = np.append(v[1:], v[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(vn > v, vn / (vn - v), 1.0)
    return np.where(v >= 0, 1.0, np.where(vn <= 0, 0.0, np.clip(frac, 0.0, 1.0)))


def stationary_value(pi, p):
    """V_i = max(0, pi_i + beta V_{i-k}), solved block by block from the bottom."""
    k = p.sub; v = np.empty_like(pi); V = np.empty_like(pi)
    for b in range(0, len(pi), k):
        cont = V[b - k:b] if b >= k else 0.0
        v[b:b + k] = pi[b:b + k] + p.beta * cont
        V[b:b + k] = np.maximum(0.0, v[b:b + k])
    return V, v


def stationary_mass(act, prob, p):
    """Mass per unit of entrants: n_i = act_i [prob_i + (1-delta) n_{i+k}]."""
    k = p.sub; n = np.zeros_like(prob)
    for b in range(len(prob) - k, -1, -k):
        nxt = n[b + k:b + 2 * k] if b + k < len(prob) else 0.0
        n[b:b + k] = act[b:b + k] * (prob[b:b + k] + (1 - p.delta) * nxt)
    return n


def summarize(blocks, masses, wM, wO, u, M, O, P, size_min=50.0):
    """Aggregates for one period. blocks/masses: lists over firm types."""
    Y = sum((n * b["y"]).sum() for b, n in zip(blocks, masses))
    Krob = sum((n * b["m"]).sum() for b, n in zip(blocks, masses))
    firms = sum(n.sum() for n in masses)
    users = sum((n * b["use"]).sum() for b, n in zip(blocks, masses))
    emp_users = sum((n * b["use"] * (b["lM"] + b["lO"])).sum() for b, n in zip(blocks, masses))
    big = [(b["lM"] + b["lO"]) >= size_min for b in blocks]
    firms_big = sum(n[g].sum() for n, g in zip(masses, big))
    users_big = sum((n * b["use"])[g].sum() for b, n, g in zip(blocks, masses, big))
    emp_big = sum((n * (b["lM"] + b["lO"]))[g].sum() for b, n, g in zip(blocks, masses, big))
    L = M + O
    return dict(wM=wM, wO=wO, u=u, wM_over_wO=wM / wO, wM_over_u=wM / u, Y=Y,
                older_wage_bill_share=wO * O / (wM * M + wO * O),
                Y_per_worker=Y / L, q=np.log(Y / P), robots_per_worker=Krob / L,
                robot_rent_share_of_output=u * Krob / Y,
                robot_rent_over_wage_bill=u * Krob / (wM * M + wO * O),
                firms=firms, avg_firm_size=L / firms,
                adoption_share_all=users / firms,
                adoption_share_50plus=users_big / firms_big if firms_big > 0 else np.nan,
                share_firms_50plus=firms_big / firms, emp_share_50plus=emp_big / L,
                adopter_emp_share=emp_users / L)


def steady_state(M, O, P, u, p, regime="allowed", guess=None):
    """regime: 'allowed' or 'none'. Returns wages, masses and aggregates."""
    z, prob = grid(p)
    typ = "A" if regime == "allowed" else "N"

    def pieces(lw):
        wM, wO = np.exp(lw)
        sb = static_block(wM, wO, u, p, z)
        V, v = stationary_value(sb[typ]["pi"], p)
        n1 = stationary_mass(active_share(v), prob, p)
        return wM, wO, sb, V, v, n1

    def resid(lw):
        wM, wO, sb, V, v, n1 = pieces(lw)
        b = sb[typ]
        return [(prob * V).sum() / p.kappa - 1.0,
                np.log((n1 * b["lM"]).sum() / (n1 * b["lO"]).sum()) - np.log(M / O)]

    if guess is None:
        guess = (0.3, 0.3)
        if regime == "allowed":
            g0 = steady_state(M, O, P, u, p, "none")
            guess = (g0["wM"], g0["wO"])
    sol = root(resid, np.log(guess), tol=1e-13)
    wM, wO, sb, V, v, n1 = pieces(sol.x)
    b = sb[typ]
    Me = M / (n1 * b["lM"]).sum()
    n = n1 * Me
    out = summarize([b], [n], wM, wO, u, M, O, P)
    out.update(converged=bool(sol.success), resid=float(np.max(np.abs(resid(sol.x)))),
               Me=Me, n=n, V=V, sb=sb, z=z, prob=prob,
               c_a_over_c_n=sb["c_a_over_c_n"], adopter_gain=sb["adopter_gain"])
    return out


def transition(Mt, Ot, Pt, ut, p, regime="allowed", T=24, verbose=False):
    """
    Perfect-foresight path. Period 0 is the initial steady state (inputs Mt[0], Ot[0], ut[0],
    adoption allowed); the new paths become known at the start of period 1.
    Mt, Ot, Pt, ut: arrays for periods 0..len-1; the last value is held to period T and beyond.
    regime: 'allowed', 'none' (no firm may automate from period 1) or 'frozen'.
    """
    ext = lambda x: np.concatenate([np.asarray(x, float), np.full(T + 1 - len(x), x[-1])])
    Mt, Ot, Pt, ut = map(ext, (Mt, Ot, Pt, ut))
    z, prob = grid(p); k = p.sub
    ss0 = steady_state(Mt[0], Ot[0], Pt[0], ut[0], p, "allowed")
    end_regime = "allowed" if regime == "allowed" else "none"
    ssT = steady_state(Mt[-1], Ot[-1], Pt[-1], ut[-1], p, end_regime)
    # initial masses by type: flagged users (may automate) and everyone else
    if regime == "allowed":
        n0 = {"A": ss0["n"], "N": np.zeros_like(z)}; entrant = "A"
    elif regime == "none":
        n0 = {"A": np.zeros_like(z), "N": ss0["n"]}; entrant = "N"
    else:
        use0 = ss0["sb"]["A"]["use"]
        n0 = {"A": ss0["n"] * use0, "N": ss0["n"] * (1 - use0)}; entrant = "N"
    # terminal values by type at terminal prices
    sbT = static_block(ssT["wM"], ssT["wO"], ut[-1], p, z)
    VT = {ty: stationary_value(sbT[ty]["pi"], p)[0] for ty in ("A", "N")}

    def simulate(x):
        lw = x.reshape(2, T)
        wM = np.exp(lw[0]); wO = np.exp(lw[1])
        sb = [None] + [static_block(wM[t - 1], wO[t - 1], ut[t], p, z) for t in range(1, T + 1)]
        act = [None] * (T + 1); fe = np.empty(T)
        Vn = dict(VT)
        for t in range(T, 0, -1):
            act[t] = {}; Vt = {}
            for ty in ("A", "N"):
                v = sb[t][ty]["pi"] + p.beta * down(Vn[ty], k)
                Vt[ty] = np.maximum(0.0, v); act[t][ty] = active_share(v)
            fe[t - 1] = (prob * Vt[entrant]).sum() / p.kappa - 1.0
            Vn = Vt
        n = dict(n0); res_O = np.empty(T); path = []
        for t in range(1, T + 1):
            inc = {ty: act[t][ty] * (1 - p.delta) * up(n[ty], k) for ty in ("A", "N")}
            ent = act[t][entrant] * prob
            LM_inc = sum((inc[ty] * sb[t][ty]["lM"]).sum() for ty in ("A", "N"))
            Me = (Mt[t] - LM_inc) / (ent * sb[t][entrant]["lM"]).sum()
            n = dict(inc); n[entrant] = n[entrant] + Me * ent
            LO = sum((n[ty] * sb[t][ty]["lO"]).sum() for ty in ("A", "N"))
            res_O[t - 1] = LO / Ot[t] - 1.0
            path.append((Me, {ty: n[ty] for ty in n}, sb[t]))
        return np.concatenate([fe, res_O]), wM, wO, path

    w0 = np.log([ss0["wM"], ss0["wO"]]); w1 = np.log([ssT["wM"], ssT["wO"]])
    lam = np.minimum(np.arange(1, T + 1) / 4.0, 1.0)
    x0 = np.concatenate([w0[0] + lam * (w1[0] - w0[0]), w0[1] + lam * (w1[1] - w0[1])])
    sol = root(lambda x: simulate(x)[0], x0, method="hybr", tol=1e-11)
    res, wM, wO, path = simulate(sol.x)
    rows = [dict(t=0, year=2025, Me=ss0["Me"],
                 **{k_: v for k_, v in ss0.items() if np.isscalar(v) and k_ not in ("Me",)})]
    for t in range(1, T + 1):
        Me, n, sb = path[t - 1]
        s = summarize([sb["A"], sb["N"]], [n["A"], n["N"]], wM[t - 1], wO[t - 1], ut[t],
                      Mt[t], Ot[t], Pt[t])
        s.update(t=t, year=2025 + YEARS * t, Me=Me)
        rows.append(s)
    info = dict(success=bool(sol.success), max_resid=float(np.max(np.abs(res))),
                min_entry=float(min(r["Me"] for r in rows)), ss0=ss0, ssT=ssT)
    if verbose:
        print(regime, "converged", info["success"], "max resid", f"{info['max_resid']:.2e}",
              "min entry", f"{info['min_entry']:.4f}")
    return rows, info


# ----------------------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------------------
def frontier_growth():
    """Gross growth of the frontier, and hence of wages, per period (g_e)."""
    return Params().g_e


def user_cost_ratio(rel_price_growth_per_year=0.0, r=0.04, dep=0.10, trend=None):
    """
    Rental per period as a share of the current purchase price, u_t / p_t, from eq. (10)
    u_t = (1+r) p_{t-1} - (1-dep) p_t, with five-year rates.
    [Changed 2026-11-21] The model is detrended by the frontier, so a price that is constant
    *relative to wages* grows with the frontier in levels: p_t = p_{t-1} * g_e * (1+g)^5, and
    u_t / p_t = (1+r)^5 / (g_e (1+g)^5) - (1-dep)^5  (0.511 for g = 0).
    trend=1.0 gives the formula used up to 18 November (price constant in levels; 0.626).
    """
    g = frontier_growth() if trend is None else trend
    R5 = (1 + r) ** YEARS; keep = (1 - dep) ** YEARS; gp = (1 + rel_price_growth_per_year) ** YEARS
    return R5 / (g * gp) - keep


def rent_path(decline_per_year=0.0, years_falling=15, r=0.04, dep=0.10, trend=None):
    """
    Path of the robot rental rate (relative to the frontier, hence to wages) and its 2025 level.
    [Changed 2026-11-18; replaces the price path in run_experiments.py of 2026-11-10.]

    The rental rate falls by `decline_per_year` a year for `years_falling` years from 2025
    and is constant afterwards: u_t = u_2025 * d^min(t, n) with d = (1 - decline)^5.
    Firms rent robots, so u_t is the only robot price they face. The 2025 level must be
    consistent with today's purchase price: a robot bought at the end of period t-1 earns
    u_t, u_{t+1}, ... and depreciates, so p_{t-1} = sum_s (1-dep)^(5s) u_{t+s} / (1+r)^(5(s+1))
    (eq. 10 iterated forward). When rents are expected to fall, the owner needs a higher
    rent today (the capital-loss term), so u_2025 / p_2025 rises above its constant-rent value.

    [Changed 2026-11-21] Rents are relative to the frontier (wages), which grows by g_e per
    period, so future rents in levels are rel(t) * u_2025 * g_e^t and the discount rate for
    detrended rents is (1+r)^5 / g_e, as in the firms' discount factor beta = (1-delta) g_e / R.
    Constant rent: u/p = 0.511 (0.626 before, which ignored wage growth). trend=1.0 reproduces
    the 18 November numbers.

    Returns (u_2025 / p_2025, relative rents for 2025, 2030, ..., 2025 + years_falling).
    """
    g = frontier_growth() if trend is None else trend
    R5 = (1 + r) ** YEARS / g; keep = (1 - dep) ** YEARS
    d = (1 - decline_per_year) ** YEARS; n = int(round(years_falling / YEARS))
    rel = lambda t: d ** min(t, n)
    pv = sum(keep ** s * rel(s + 1) / R5 ** (s + 1) for s in range(400))   # p_2025 / u_2025
    return 1.0 / pv, np.array([rel(t) for t in range(n + 1)])


def calibrate_firm_side(M, O, P, p, avg_size, emp_share_50plus):
    """Choose (f, xi) in the economy without robots so that average firm size and the
    employment share of firms with 50+ workers match Korean data. Robots are a small share of
    costs, so these moments barely move when robots are added (checked after calibration)."""
    def gap(x):
        q = replace(p, f=np.exp(x[0]), xi=np.exp(x[1]))
        s = steady_state(M, O, P, 1.0, q, "none")
        return [np.log(s["avg_firm_size"] / avg_size), np.log(s["emp_share_50plus"] / emp_share_50plus)]
    sol = root(gap, [np.log(p.f), np.log(p.xi)], tol=1e-9)
    return replace(p, f=float(np.exp(sol.x[0])), xi=float(np.exp(sol.x[1])))


def calibrate_robots(M, O, P, p, rent_to_wage, density=0.0867, adopt_50plus=0.057, verbose=False):
    """
    Choose (kappa_a, a, u) so that, in the steady state with the 2025 workforce,
      u = rent_to_wage x wM                                         (robot prices and wages)
      robots per worker = density                                   (IFR stock / our employment)
      share of firms with 50+ workers that automate = adopt_50plus  (Survey of Business Activities)
    density: [changed 2026-11-18] default 0.0867 = IFR stock 391,870 (2024) / 4.521 million
      manufacturing workers in our workforce data. The earlier 0.122 was IFR's published density
      (1,220 per 10,000), whose employment count (about 3.2 million) differs from the model's.
    """
    s0 = steady_state(M, O, P, 1.0, p, "none")
    guess = (s0["wM"], s0["wO"]); u = rent_to_wage * s0["wM"]
    a = (0.02 / (1 / rent_to_wage) ** (p.sigma - 1)) ** (1 / p.sigma)      # robot cost share of about 2%

    def solve(ka, a_, u_):
        return steady_state(M, O, P, u_, replace(p, kappa_a=ka, a=a_), "allowed", guess=guess)

    for it in range(12):
        f_ad = lambda lk: solve(np.exp(lk), a, u)["adoption_share_50plus"] - adopt_50plus
        grid_k = np.log(np.geomspace(1e-7, 1e3, 31) * p.f); vals = [f_ad(x) for x in grid_k]
        j = next(i for i in range(len(vals) - 1) if vals[i] > 0 >= vals[i + 1])
        lk = brentq(f_ad, grid_k[j], grid_k[j + 1], xtol=1e-10)
        s = solve(np.exp(lk), a, u)
        err = max(abs(np.log(s["robots_per_worker"] / density)), abs(np.log(u / s["wM"] / rent_to_wage)))
        if verbose:
            print(f"  it {it}: a={a:.5f} kappa_a={np.exp(lk):.4g} density={s['robots_per_worker']:.4f} err={err:.1e}")
        if err < 1e-7:
            break
        a = a * (density / s["robots_per_worker"]) ** (1 / p.sigma)
        u = rent_to_wage * s["wM"]
    return replace(p, kappa_a=float(np.exp(lk)), a=float(a)), float(u), s


# ----------------------------------------------------------------------------------------
# [Added 2026-11-26] Older-worker weight under a CES young-old nest
# ----------------------------------------------------------------------------------------
# Wage data, MOEL Survey on Labor Conditions by Employment Type (KOSIS DT_118N_PAYN42), manufacturing,
# June 2025: monthly total wage of workers 55+ / workers under 55, and 55+ share of the wage bill.
WAGE_RATIO_55_2025 = 1.0074
WAGE_BILL_SHARE_55_2025 = 0.2123


def gamma_for(M, O, eps, target="ratio", value=None):
    """
    Older-worker weight gamma such that, in the economy without robots, the 2025 workforce
    (M, O) gives the target. All firms then use the same mix, so lO/lM = (g/(1-g))^eps (wO/wM)^-eps
    = O/M, and
      target='ratio': wO/wM = value              ->  g/(1-g) = value * (O/M)^(1/eps)
      target='share': wO O/(wM M + wO O) = value ->  g/(1-g) = value/(1-value) * (O/M)^(1/eps - 1)
    With eps = 1 the share target gives gamma = value (the Cobb-Douglas cost share).
    """
    if value is None:
        value = WAGE_RATIO_55_2025 if target == "ratio" else WAGE_BILL_SHARE_55_2025
    om = O / M
    odds = value * om ** (1 / eps) if target == "ratio" else value / (1 - value) * om ** (1 / eps - 1)
    return odds / (1 + odds)
