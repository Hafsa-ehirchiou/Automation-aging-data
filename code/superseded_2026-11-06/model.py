"""
Steady-state (balanced-growth-path) version of an AHKR-type firm-dynamics model
with two worker types and a fixed-cost robot-adoption option.

Everything is DETRENDED by the entrant frontier, which grows by g_e each period,
so a steady state here is a balanced growth path in levels.

Firm side (Asturias, Hur, Kehoe and Ruhl 2023):
  * Entrants pay entry cost kappa, draw relative efficiency z ~ Pareto(1, xi).
  * Incumbents pay fixed cost f each period, exit if their value is negative,
    and die exogenously with probability delta.
  * Continuing firms' efficiency grows by g_c < g_e, so relative efficiency drifts
    down by gz = g_c / g_e each period. With a log grid whose step is -log(gz),
    a surviving firm moves exactly one grid cell down per period.
  * Free entry: expected value of an entry draw = kappa.

Our additions (proposal Sections 3 and 4):
  * Two worker types: younger (M, ages 15-54) and older (O, ages 55+).
      non-automated: y = z (lM^(1-gamma) lO^gamma)^theta
      automated:     y = z (h^(1-gamma)  lO^gamma)^theta,
                     h = [(1-a) lM^rho + a m^rho]^(1/rho), sigma = 1/(1-rho) > 1
  * Automation costs kappa_a every period it is used; robots rent at user cost u.
  * Small open economy: fixed interest rate r; u is exogenous.

Unknowns in a steady state: wages wM and wO (detrended) and the mass of entrants.
Conditions: free entry, and the two labor markets clear.

PARAMETERS ARE PLACEHOLDERS (see PARAMS below) except where they follow AHKR's
U.S. benchmark; they still have to be calibrated to Korea.
"""
import numpy as np
from dataclasses import dataclass, replace
from scipy.optimize import fsolve, brentq

YEARS = 5  # one model period = 5 years


@dataclass
class Params:
    theta: float = 0.67            # returns to scale in the labor bundle (AHKR alpha)
    R: float = 1.04 ** YEARS       # gross interest rate per period (small open economy)
    g_e: float = 1.02 ** YEARS     # frontier growth per period
    gz: float = 1.0726 / 1.1041    # relative drift of incumbents, g_c / g_e (from AHKR g, spillover)
    delta: float = 0.035           # exogenous death probability per period (AHKR)
    xi: float = 6.10               # Pareto tail of entrant draws (AHKR)
    f: float = 2.30                # fixed continuation cost (AHKR: 0.46 x 5)
    kappa: float = 1.89            # entry cost (entry/continuation cost ratio 0.82, AHKR)
    gamma: float = 0.22            # older-worker weight in the labor bundle  [PLACEHOLDER]
    a: float = 0.50                # robot weight inside h                     [PLACEHOLDER]
    sigma: float = 2.0             # robot / younger-worker substitution        [PLACEHOLDER]
    u: float = 1.0                 # robot user cost (detrended, numeraire-like) [PLACEHOLDER]
    kappa_a: float = 1.0           # per-period automation fixed cost            [CALIBRATED]
    automation: bool = True        # False = no firm may automate
    sub: int = 8                   # grid cells per period of drift (finer grid)
    n_grid: int = 8 * 900          # grid cells

    @property
    def beta_d(self):
        # detrended discount factor including survival
        return (1 - self.delta) * self.g_e / self.R


def grid(p: Params):
    step = -np.log(p.gz) / p.sub                          # a firm moves p.sub cells down per period
    lz = np.log(0.3) + step * np.arange(p.n_grid)       # covers relative efficiency 0.3 .. ~5e10
    z = np.exp(lz)
    # Pareto(1, xi) probability of each cell [z_i, z_{i+1}); zero below 1
    edges = np.exp(np.append(lz, lz[-1] + step))
    cdf = np.where(edges >= 1.0, 1.0 - edges ** (-p.xi), 0.0)
    prob = np.diff(cdf)
    return z, prob


def unit_costs(wM, wO, p: Params):
    g = p.gamma
    c_n = (wM / (1 - g)) ** (1 - g) * (wO / g) ** g
    s = p.sigma
    c_h = ((1 - p.a) ** s * wM ** (1 - s) + p.a ** s * p.u ** (1 - s)) ** (1 / (1 - s))
    c_a = (c_h / (1 - g)) ** (1 - g) * (wO / g) ** g
    return c_n, c_a, c_h


def firm_static(z, c, p: Params):
    """Optimal bundle B, output y and variable profit for unit cost c."""
    th = p.theta
    B = (th * z / c) ** (1 / (1 - th))
    y = z * B ** th
    return B, y, y - c * B


def solve_given_wages(wM, wO, p: Params):
    """Firm decisions and stationary distribution per unit mass of entrants."""
    z, prob = grid(p)
    c_n, c_a, c_h = unit_costs(wM, wO, p)
    Bn, yn, pin = firm_static(z, c_n, p)
    Ba, ya, pia = firm_static(z, c_a, p)
    # adoption: the gain (pia - pin) rises with z, so adopters are z >= z_star (eq. 3).
    # Within the grid cell that contains z_star, a fraction of firms adopts, so that
    # aggregates move continuously with prices.
    th = p.theta
    K = (1 - th) * th ** (th / (1 - th))
    gain_coef = K * (c_a ** (-th / (1 - th)) - c_n ** (-th / (1 - th)))
    if p.automation and gain_coef > 0:
        lz_star = (1 - th) * np.log(p.kappa_a / gain_coef)
        step = np.log(z[1] / z[0])
        w_a = np.clip((np.log(z) + step - lz_star) / step, 0.0, 1.0)
    else:
        w_a = np.zeros_like(z)
    pi = w_a * (pia - p.kappa_a) + (1 - w_a) * pin - p.f

    # value: V_i = max(0, pi_i + beta_d * V_{i-sub}); a firm moves p.sub cells down per period
    V = np.zeros_like(z)
    k = p.sub
    for i in range(len(z)):
        V[i] = max(0.0, pi[i] + p.beta_d * (V[i - k] if i >= k else 0.0))
    active = V > 0
    i_hat = np.argmax(active)                     # exit cutoff index

    free_entry = np.sum(prob * V) - p.kappa

    # stationary mass per unit of entrants: mu_i = sum_j (1-delta)^j prob_{i+j*sub}, i >= i_hat
    mu = np.zeros_like(z)
    acc = np.zeros(len(z) + k)
    for i in range(len(z) - 1, -1, -1):
        acc[i] = prob[i] + (1 - p.delta) * acc[i + k]
        mu[i] = acc[i] if i >= i_hat else 0.0

    g = p.gamma
    use_a = w_a
    y = w_a * ya + (1 - w_a) * yn
    lO = g * (w_a * c_a * Ba + (1 - w_a) * c_n * Bn) / wO
    # automated: spending on h = (1-g) c_a B; h = that / c_h; lM, m from CES demands
    h = (1 - g) * c_a * Ba / c_h
    lM_a = (1 - p.a) ** p.sigma * (wM / c_h) ** (-p.sigma) * h
    m_a = p.a ** p.sigma * (p.u / c_h) ** (-p.sigma) * h
    lM = w_a * lM_a + (1 - w_a) * (1 - g) * c_n * Bn / wM
    m = w_a * m_a

    return dict(z=z, mu=mu, use_a=use_a, active=active, i_hat=i_hat, V=V,
                y=y, lM=lM, lO=lO, m=m, free_entry=free_entry,
                c_n=c_n, c_a=c_a, c_h=c_h, prob=prob)


_GUESS = {}


def solve_steady_state(M, O, p: Params, guess=None):
    """Find wages so that free entry holds and lM demand / lO demand = M / O.
    Starts from the wages of the economy without automation (solved exactly),
    which is close to the answer and avoids spurious 'everyone automates' roots."""
    if guess is None:
        if p.automation:
            r0 = solve_steady_state(M, O, replace(p, automation=False), guess=_GUESS.get("noauto", (0.2, 0.2)))
            guess = (r0["wM"], r0["wO"])
        else:
            guess = _GUESS.get("noauto", (0.2, 0.2))
    def resid(lw):
        wM, wO = np.exp(lw)
        s = solve_given_wages(wM, wO, p)
        LM = np.sum(s["mu"] * s["lM"]); LO = np.sum(s["mu"] * s["lO"])
        return [s["free_entry"] / p.kappa, np.log(LM / LO) - np.log(M / O)]

    lw, info, ier, msg = fsolve(resid, np.log(guess), full_output=True, xtol=1e-12)
    wM, wO = np.exp(lw)
    if not p.automation and ier == 1:
        _GUESS["noauto"] = (wM, wO)
    s = solve_given_wages(wM, wO, p)
    LM_per = np.sum(s["mu"] * s["lM"])
    Me = M / LM_per                                # mass of entrants that clears the M market
    mu = s["mu"] * Me
    L_firm = s["lM"] + s["lO"]
    Y = np.sum(mu * s["y"]); K = np.sum(mu * s["m"])
    firms = np.sum(mu); adopters = np.sum(mu * s["use_a"])
    out = dict(
        converged=(ier == 1), resid=np.max(np.abs(resid(lw))),
        wM=wM, wO=wO, wM_wO=wM / wO, wM_u=wM / p.u,
        c_a_over_c_n=s["c_a"] / s["c_n"],
        Y=Y, L=M + O, Y_per_worker=Y / (M + O), robots_per_worker=K / (M + O),
        firms=firms, firms_per_worker=firms / (M + O),
        adoption_share=adopters / firms,
        adopter_emp_share=np.sum(mu * s["use_a"] * L_firm) / (M + O),
        adopter_output_share=np.sum(mu * s["use_a"] * s["y"]) / Y,
        LM_check=np.sum(mu * s["lM"]) / M, LO_check=np.sum(mu * s["lO"]) / O,
        zcut_exit=s["z"][s["i_hat"]],
        zcut_adopt=(s["z"][np.argmax(s["use_a"] > 0.5)] if (s["use_a"] > 0.5).any() else np.nan),
    )
    return out


def calibrate_kappa_a(M, O, p: Params, target=0.057):
    """Choose the automation fixed cost so that the share of firms automating = target."""
    def gap(log_ka):
        q = replace(p, kappa_a=np.exp(log_ka))
        r = solve_steady_state(M, O, q)
        if not (r["converged"] and r["resid"] < 1e-8):
            raise RuntimeError(f"no steady state at kappa_a={np.exp(log_ka):.4g}")
        return r["adoption_share"] - target
    # scan from high cost (no adoption) down until the adoption share passes the target
    prev = None
    for lk in np.log(np.geomspace(200, 0.05, 40)):
        try:
            g = gap(lk)
        except RuntimeError:
            break
        if prev is not None and prev[1] * g < 0:
            log_ka = brentq(gap, lk, prev[0], xtol=1e-6)
            break
        prev = (lk, g)
    else:
        raise RuntimeError("could not bracket kappa_a")
    if prev is None or not (prev[1] * g < 0):
        raise RuntimeError("could not bracket kappa_a")
    return replace(p, kappa_a=np.exp(log_ka))
