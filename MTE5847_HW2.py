import numpy as np
import matplotlib.pyplot as plt

# ---- Parameters ----
F, R, T = 96485.3, 8.314, 298.15
n, alpha = 1, 0.3
j0 = 96.485          # µA/cm²  (use 9.6485 for k0 = 1e-4 cm/s)

f = n * F / (R * T)  # V^-1

def j_BV(eta_V, j0=j0):
    return j0 * (np.exp((1 - alpha) * f * eta_V)
               - np.exp(-alpha      * f * eta_V))

# fine grid, then find where |j| hits 600 to set axis limits
eta_fine = np.linspace(-0.40, 0.20, 20001)   # V
j_fine   = j_BV(eta_fine)

def eta_at(j_target):
    """Interpolate the eta where j = j_target (µA/cm²)."""
    idx = np.where(np.diff(np.sign(j_fine - j_target)))[0]
    return np.interp(j_target, j_fine[idx[0]:idx[0]+2],
                     eta_fine[idx[0]:idx[0]+2])

eta_a600 = eta_at( 600)
eta_c600 = eta_at(-600)
print(f"eta at +600 µA/cm² = {eta_a600*1e3:.1f} mV")
print(f"eta at -600 µA/cm² = {eta_c600*1e3:.1f} mV")

# ============================================================
# (b) j vs eta
# ============================================================
eta = np.linspace(eta_c600*1.05, eta_a600*1.05, 4000)
j   = j_BV(eta)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(eta*1e3, j, 'b-', lw=2)
ax.axhline(0, color='k', lw=0.6)
ax.axvline(0, color='k', lw=0.6)
ax.set_xlabel('Overpotential  η  (mV)')
ax.set_ylabel('Current density  j  (µA/cm²)')
ax.set_title(f'Butler–Volmer curve   (j₀ = {j0} µA/cm²)')
ax.set_xlim(eta_c600*1e3*1.05, eta_a600*1e3*1.05)
ax.set_ylim(-650, 650)
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('bv_curve.png', dpi=150); plt.show()

# ============================================================
# (c) Tafel plots
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(eta[eta>0]*1e3, np.log10( j[eta>0]), 'r-', lw=2, label='Anodic  log j')
ax.plot(eta[eta<0]*1e3, np.log10(-j[eta<0]), 'b-', lw=2, label='Cathodic  log|j|')

# Tafel asymptotes
eta_a = np.linspace(0.02, eta_a600, 300)
eta_c = np.linspace(eta_c600, -0.03, 300)
b_a = 2.303*R*T/((1-alpha)*F)*1e3
b_c = 2.303*R*T/(  alpha  *F)*1e3
ax.plot(eta_a*1e3, np.log10(j0*np.exp((1-alpha)*f*eta_a)), 'r--', lw=1,
        label=f'Tafel anodic  (b = {b_a:.1f} mV/dec)')
ax.plot(eta_c*1e3, np.log10(j0*np.exp(-alpha*f*eta_c)), 'b--', lw=1,
        label=f'Tafel cathodic (b = {b_c:.1f} mV/dec)')

ax.axhline(np.log10(j0), color='gray', ls=':', lw=1, label=r'$\log j_0$')
ax.axvline(0, color='k', lw=0.6)
ax.set_xlabel('Overpotential  η  (mV)')
ax.set_ylabel(r'$\log_{10}\,|j|$   (j in µA/cm²)')
ax.set_title('Tafel plots')
ax.set_xlim(eta_c600*1e3*1.05, eta_a600*1e3*1.05)
ax.legend(fontsize=8, loc='lower left')
ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig('tafel.png', dpi=150); plt.show()