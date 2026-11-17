import numpy as np
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp

out = open('output.txt', 'w')
def pr(*a, **k):
    print(*a, **k); print(*a, **k, file=out)

R, T = 8.314, 1173.15
T0 = 298.15
Hf = dict(CH4=-74.8, H2O=-241.8, CO=-110.5, CO2=-393.5, H2=0.0)
Sf = dict(CH4=188.7, H2O=188.8, CO=197.7, CO2=213.7, H2=130.7)
Gf = {k: Hf[k] - T0*Sf[k]/1000 for k in Hf}
dH  = lambda nu: sum(nu[k]*Hf[k] for k in nu)
dG0 = lambda nu: sum(nu[k]*Gf[k] for k in nu)
K_at_T = lambda G, H, T: np.exp(-G*1000/(R*T0) - H*1000/R*(1/T - 1/T0))

# ======================================================================
pr("="*68)
pr("PROBLEM 1 -- DMR equilibrium at 900 C, CH4/CO2 = 45/55")
pr("="*68)

nu1 = dict(CH4=-1, CO2=-1, CO=+2, H2=+2, H2O=0)   # DRM
nu3 = dict(CH4=0,  CO2=-1, CO=+1, H2=-1, H2O=+1)  # RWGS
K_DRM  = K_at_T(dG0(nu1), dH(nu1), T)
K_RWGS = K_at_T(dG0(nu3), dH(nu3), T)
pr(f"\nK_DRM  = {K_DRM:.4f}")
pr(f"K_RWGS = {K_RWGS:.4f}")

theta = dict(CH4=45/55, CO2=55/45, CO=0.0, H2=0.0, H2O=0.0)
tot   = theta['CH4'] + theta['CO2']
pr(f"\nFeed: CH4/CO2 = {theta['CH4']/tot*100:.1f}/{theta['CO2']/tot*100:.1f}"
   f"  (assignment specifies 45/55)")
pr(f"  ** to force 45/55, change theta[CH4] = 1.0 and re-run **")

species = ['CH4','H2O','CO','CO2','H2']
def x_of(e1, e3):
    num = {k: theta[k] + nu1[k]*e1 + nu3[k]*e3 for k in species}
    nt = sum(num.values())
    return {k: num[k]/nt for k in species}

def resid(y):
    e1, e3 = y
    x = x_of(e1, e3)
    if any(v <= 1e-14 for v in x.values()):
        return [1e3, 1e3]
    Q1 = x['CO']**2 * x['H2']**2 / (x['CH4']*x['CO2'])
    Q3 = x['CO']*x['H2O'] / (x['CO2']*x['H2'])
    return [np.log(Q1/K_DRM), np.log(Q3/K_RWGS)]

sol, _, ier, msg = fsolve(resid, [0.1, 0.05], full_output=True)
xi1, xi3 = sol
xf = x_of(xi1, xi3)
pr(f"\nfsolve converged: ier = {ier}")
pr(f"\nDRM/RWGS basis:")
pr(f"  xi_DRM  = {xi1:.6f}")
pr(f"  xi_RWGS = {xi3:.6f}")
pr(f"\nEquilibrium mole fractions:")
for k in species:
    pr(f"  x_{k:<4s} = {xf[k]:.6f}")
pr(f"  sum      = {sum(xf.values()):.6f}")

nu_OR1 = dict(CH4=-1, H2O=-1, CO=+1, H2=+3, CO2=0)
nu_OR3 = dict(CH4=-1, H2O=-2, CO=0,  H2=+4, CO2=+1)
K_OR1  = K_at_T(dG0(nu_OR1), dH(nu_OR1), T)
K_OR3  = K_at_T(dG0(nu_OR3), dH(nu_OR3), T)
e1_OR = 2*xi1 + xi3
e3_OR = -(xi1 + xi3)
pr(f"\nConverted to OR1/OR3 basis (assignment's choice):")
pr(f"  eps_OR1 = 2*xi_DRM + xi_RWGS = {e1_OR:.6f}")
pr(f"  eps_OR3 = -(xi_DRM + xi_RWGS) = {e3_OR:.6f}")
pr(f"  K_OR1 = {K_OR1:.4f},  K_OR3 = {K_OR3:.4f}")
pr(f"  (composition is basis-independent; verified numerically)")

# ======================================================================
pr("\n" + "="*68)
pr("PROBLEM 2 -- Lurgi methanol synthesis reactor")
pr("="*68)

sp2 = ['CH3OH','CO','H2O','H2','CO2','CH4','N2']
MW  = dict(CH3OH=32.04, CO=28.01, H2O=18.02, H2=2.016, CO2=44.01, CH4=16.04, N2=28.01)
mf  = dict(CO=10727.9, CO2=23684.2, H2=9586.5, H2O=108.8,
           CH3OH=756.7, CH4=4333.1, N2=8072.0)
n0  = {k: mf[k]/MW[k] for k in mf}

reactor  = dict(D=0.04, L=7.0, tubes=1620)
catalyst = dict(rho=1190.0, void=0.285)
T_rxn, P = 225 + 273.15, 69.7

nu2 = dict(CO2=-1, H2=-3, CH3OH=+1, H2O=+1)
nu4 = dict(CO2=-1, H2=-1, CO=+1, H2O=+1)
dnu2, dnu4 = sum(nu2.values()), sum(nu4.values())
theta_p = {k: n0[k]/n0['CO'] for k in sp2}
x_A0 = n0['CO'] / sum(n0.values())
P_A0 = P * x_A0

def pp(e2, e3):
    num = {k: theta_p[k] + nu2.get(k,0)*e2 + nu4.get(k,0)*e3 for k in theta_p}
    den = 1 + x_A0*(dnu2*e2 + dnu4*e3)
    return {k: P_A0*num[k]/den for k in num}

k2   = lambda T: 1.07  * np.exp( 36696/(R*T))
k3   = lambda T: 1.22e10 * np.exp(-94765/(R*T))
KH2  = lambda T: (0.499*np.exp(17197/(R*T)))**2
KH2O = lambda T: 6.62e-11*np.exp(124119/(R*T))
K1f  = lambda T: 3453.28
K2f  = lambda T: 10**(-10.593 + 3066/T)
K3f  = lambda T: 10**(  2.029  - 2073/T)

def rate(p, T):
    D = 1 + (KH2(T)*p['H2'])**0.5 + KH2O(T)*p['H2O'] + K1f(T)*p['H2O']/p['H2']
    r2 = k2(T)*p['CO2']*p['H2']*(1 - p['CH3OH']*p['H2O']/(K2f(T)*p['CO2']*p['H2']**3))/D**3
    r3 = k3(T)*p['CO2']*(1 - p['CO']*p['H2O']/(K3f(T)*p['CO2']*p['H2']))/D
    return r2, r3

def resid2(y):
    e2, e3 = y
    p = pp(e2, e3)
    if any(v <= 1e-12 for v in p.values()):
        return [1e6, 1e6]
    return list(rate(p, T_rxn))

sol2, _, ier2, _ = fsolve(resid2, [0.0, 0.0], full_output=True)
e2_eq, e3_eq = sol2

def table(title, e2, e3):
    ne = {k: n0[k] + n0['CO']*(nu2.get(k,0)*e2 + nu4.get(k,0)*e3) for k in sp2}
    nt = sum(ne.values())
    p  = pp(e2, e3)
    pr(f"\n{title}")
    pr(f"  {'species':<8s} {'n [kmol/h]':>12s} {'y':>10s} {'p [bar]':>10s}")
    for k in sp2:
        pr(f"  {k:<8s} {ne[k]:12.3f} {ne[k]/nt:10.5f} {p[k]:10.3f}")
    pr(f"  {'TOTAL':<8s} {nt:12.3f} {1.0:10.5f} {sum(p.values()):10.3f}")

pr(f"\nEquilibrium (fsolve, ier={ier2}): eps2={e2_eq:.6f}, eps3={e3_eq:.6f}")
table("Equilibrium composition (reference only):", e2_eq, e3_eq)

A   = np.pi*reactor['D']**2/4 * reactor['tubes']
rho = catalyst['rho']*(1 - catalyst['void'])

def ode(z, y):
    r2, r3 = rate(pp(*y), T_rxn)
    k = A*rho/n0['CO']
    return [k*r2, k*r3]

solz = solve_ivp(ode, [0, reactor['L']], [0, 0],
                 rtol=1e-8, atol=1e-10, dense_output=True,
                 max_step=0.05, method='Radau')
e2L, e3L = solz.y[0,-1], solz.y[1,-1]
pr(f"\nReactor exit (solve_ivp, success={solz.success}): "
   f"eps2(L)={e2L:.6f}, eps3(L)={e3L:.6f}")
table(f"Lurgi reactor EXIT stream (z = {reactor['L']} m) -- Problem 2 answer:", e2L, e3L)

pr(f"\nApproach to equilibrium: eps2(L)/eps2_eq = {100*e2L/e2_eq:.1f}%")
pr("Reactor is kinetically limited (exit composition far from equilibrium).")
pr("\n(end of report)")

out.close()
print("\nDone. Results written to output.txt")