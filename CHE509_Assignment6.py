import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

R, T = 8.314, 900 + 273.15
T0 = 298.15

Hf = dict(CH4=-74.8, H2O=-241.8, CO=-110.5, CO2=-393.5, H2=0.0)   # kJ/mol
Sf = dict(CH4=188.7, H2O=188.8, CO=197.7, CO2=213.7, H2=130.7)    # J/mol/K
Gf = {k: Hf[k] - T0*Sf[k]/1000 for k in Hf}                        # kJ/mol @298

# R1: CH4 + CO2 -> 2 CO + 2 H2     (dry reforming)
nu1 = dict(CH4=-1, CO2=-1, CO=+2, H2=+2, H2O=0)
# R3: CO2 + H2 -> CO + H2O         (reverse WGS)
nu3 = dict(CH4=0, CO2=-1, CO=+1, H2=-1, H2O=+1)
dnu1 = sum(nu1.values())
dnu3 = sum(nu3.values())
def dH(nu): return sum(nu[k]*Hf[k] for k in nu)
def dG0(nu): return sum(nu[k]*Gf[k] for k in nu)

def K_at_T(Grxn, Hrxn, T):
    lnK = -Grxn*1000/(R*T0) - Hrxn*1000/R*(1/T - 1/T0)
    return np.exp(lnK)

K1_900 = K_at_T(dG0(nu1), dH(nu1), T)
K3_900 = K_at_T(dG0(nu3), dH(nu3), T)
print(f"K1(DRM)  = {K1_900:.3e}\nK3(RWGS) = {K3_900:.3e}")

# --- Feed: moles per mole CH4
x0_CH4 = 0.45
theta  = dict(CH4=45/55, CO2=55/45, CO=0.0, H2=0.0, H2O=0.0)
species = ['CH4','H2O','CO','CO2','H2']

def mole_fracs(e1, e3):
    num = {k: x0_CH4*(theta[k] + nu1[k]*e1 + nu3[k]*e3) for k in species}
    denom = 1 + e1*dnu1 + e3*dnu3
    n = {k: num[k]/denom for k in num}
    nt = sum(n.values())
    return {k: n[k]/nt for k in species}

def residuals(y):
    e1, e3 = y
    x = mole_fracs(e1, e3)
    if any(v <= 1e-14 for v in x.values()):     # keep solver in physical region
        return [1e3, 1e3]
    Q1 = x['CO']**nu1['CO'] * x['H2']**nu1['H2'] / (x['CH4']**nu1['CH4'] * x['CO2']**nu1['CO2'])
    Q3 = x['CO']**nu3['CO'] * x['H2O']**nu3['H2O'] / (x['CO2']**nu3['CO2'] * x['H2']**nu3['H2'])
    return [np.log(Q1/K1_900), np.log(Q3/K3_900)]       # log form, better conditioned

sol, infodict, ier, msg = fsolve(residuals, [0.1, 0.05], full_output=True)
e1=sol[0]
e3=sol[1]
print(f"ε1 = {e1}, ε3 = {e3}, ier = {ier}, msg = {msg}")

xf = mole_fracs(e1, e3)
for k in species:
    print(f"  x_{k:<4s} = {xf[k]:.4f}")
print(f"  sum    = {sum(xf.values()):.6f}")

species1 = ['CH3OH', 'CO', 'H2O', 'H2', 'CO2', 'CH4','N2'] # list of all species considered in the reactor, last two are the inert species
molar_mass = dict(CH3OH=32.04, CO=28.01, H2O=18.02, H2=2.016, CO2=44.01, CH4=16.04, N2=28.01) # kg/kmol
reactor = dict(D=0.04, L=7, tubes=1620) # reactor diameter and length in meters
catalyst = dict(shape='cylindrical',d=5.4E-3,h=5.2E-3,rho=1190,void=0.285) # catalyst particle diameter in meters, height in meters, density in kg/m^3, and void fraction
mass_flow = dict(CO=10727,CO2=23684,H2=9586,H2O=108.8, CH3OH=756.7,CH4=4333,N2=8072) # in kg/h
mole_flow = {k: mass_flow[k]/molar_mass[k] for k in mass_flow} # in kmol/h
feed_cond = dict(T=225+273.15, P=69.7*1e5)

nu2 = dict(CO2=-1, H2=-3, CH3OH=1,H2O=1) # R2: CO2 + 3 H2 -> CH3OH + H2O (methanol synthesis)
nu3 = dict(CO2=-1, H2=-1, CO=1, H2O=1) # R3: CO2 + H2 -> CO + H2O (reverse WGS)

def reaction_rate(p, k2, k3):
    denom = (1 + (K_H2*p['H2'])**0.5 + (K_H2O*p['H2O']) + K1*p['H2O']/p['H2'])**3
    r2= k2*p['CO2']*p['H2']*(1-1/K2 * p['CH3OH']*p['H2O']/(p['CO2']*p['H2']**3))/denom
    r3= k3*p['CO2']*(1-1/K3 * p['CO']*p['H2O']/(p['CO2']*p['H2']))/denom
    return r2, r3

def k2(T):
    return 1.07 * np.exp(36696/(R*T))

def k3(T):
    return 1.22E10*np.exp(-94765/(R*T))

def K_H2(T):
    sqrtK_H2 = 0.499*np.exp(17197/(R*T))
    return sqrtK_H2**2

def K_H2O(T):
    K_H2O = 6.62E-11*np.exp(124119/(R*T))
    return K_H2O

def K1(T):
    K1= 3453.28*np.exp(0/(R*T))
    return K1

dnu2=sum(nu2.values())
dnu3=sum(nu3.values())
theta1 = dict(CO=1,CO2= mole_flow['CO2']/mole_flow['CO'], H2= mole_flow['H2']/mole_flow['CO'], CH4= mole_flow['CH4']/mole_flow['CO'], H2O= mole_flow['H2O']/mole_flow['CO'], CH3OH= mole_flow['CH3OH']/mole_flow['CO'], N2= mole_flow['N2']/mole_flow['CO']) # Feed Ratios for the species in the feed wrt to CO the reference species
nu=[nu2, nu3]
# --- FIX 1: x_A0, P_bar, and correct partial-pressure formula ---
x_A0  = mole_flow['CO'] / sum(mole_flow.values())
P_bar = feed_cond['P'] / 1e5          # 69.7 bar  (K's are in bar)

def partial_pressures(e2, e3):
    num   = {k: theta1[k] + nu2.get(k, 0)*e2 + nu3.get(k, 0)*e3 for k in theta1}
    denom = 1 + x_A0*(dnu2*e2 + dnu3*e3)
    return {k: P_bar * x_A0 * num[k]/denom for k in num}

def K2(T): return 10**(-10.593 + 3066/T)
def K3(T): return 10**(  2.029 - 2073/T)

# --- FIX 3: evaluate the parameter functions; r3 denominator is D (not D**3) ---
def reaction_rate(p, T):
    kk2, kk3       = k2(T), k3(T)
    KK2, KK3       = K2(T), K3(T)
    KH2, KH2O, KK1 = K_H2(T), K_H2O(T), K1(T)
    D = 1 + (KH2*p['H2'])**0.5 + KH2O*p['H2O'] + KK1*p['H2O']/p['H2']
    r2 = kk2*p['CO2']*p['H2']*(1 - (1/KK2)*p['CH3OH']*p['H2O']/(p['CO2']*p['H2']**3))/D**3
    r3 = kk3*p['CO2']*(1 - (1/KK3)*p['CO']*p['H2O']/(p['CO2']*p['H2']))/D
    return r2, r3

def res(y):
    e2, e3 = y
    p = partial_pressures(e2, e3)
    if any(v <= 1e-12 for v in p.values()):
        return [1e6, 1e6]
    r2, r3 = reaction_rate(p, feed_cond['T'])
    return [r2, r3]

sol1, info1, ier1, msg1 = fsolve(res, [0.1, 0.1], full_output=True)
if ier1 != 1:
    print("fsolve warning:", msg1)
    
e2, e3 = sol1
print(f"ε₂ = {e2:.4f}   ε₃ = {e3:.4f}   ier = {ier1}")
pf = partial_pressures(e2, e3)
n_exit = {k: mole_flow[k] + mole_flow['CO']*(nu2.get(k,0)*e2 + nu3.get(k,0)*e3)
          for k in species1}
n_tot_exit = sum(n_exit.values())
print(f"{'species':8s} {'n [kmol/h]':>12s} {'y':>10s} {'p [bar]':>10s}")
for k in species1:
    print(f"  {k:8s} {n_exit[k]:12.3f} {n_exit[k]/n_tot_exit:10.5f} {pf[k]:10.3f}")
print(f"  {'TOTAL':8s} {n_tot_exit:12.3f} {1.0:10.5f} {sum(pf.values()):10.3f}")

from scipy.integrate import solve_ivp
A_total = np.pi*reactor['D']**2/4 * reactor['tubes']
rho_bed = catalyst['rho']*(1 - catalyst['void'])
nA0_SI  = mole_flow['CO']*1000/3600     # mol/s

def ode(z, y):
    r2, r3 = reaction_rate(partial_pressures(*y), feed_cond['T'])
    k = A_total*rho_bed/nA0_SI
    return [k*r2, k*r3]

solz = solve_ivp(ode, [0, reactor['L']], [0, 0],
                 rtol=1e-8, atol=1e-10, dense_output=True, max_step=0.05)
print("ε₂(L) =", solz.y[0,-1], " ε₃(L) =", solz.y[1,-1])