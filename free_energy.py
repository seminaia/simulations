"""Reaction free energy vs temperature from standard free energies of formation.

    dG_rxn(T) = sum(nu_products * dGf(T)) - sum(nu_reactants * dGf(T))      [kJ/mol]

Elements in their standard state have dGf = 0 (use `Species.element`).

Ways to define a species' dGf(T) (kJ/mol, T in K):
    Species.linear('FeO', dH=-272.0, dS=-0.0646)         dGf = dH - T*dS   (dS in kJ/mol/K)
    Species.table('MgO', T_K, G_kJ)                        interpolated from data/DFT points
    Species('CO2', lambda T: -393.5 + 0.0028 * T)          any function of T
    Species.element('O2')                                  always 0

Example:
    Fe  = Species.element('Fe')
    O2  = Species.element('O2')
    FeO = Species.linear('FeO', dH=-272.0, dS=-0.0646)
    rxn = Reaction({Fe: 2, O2: 1}, {FeO: 2})               # 2Fe + O2 = 2FeO
    rxn.dG(1000)                                           # kJ per reaction as written
    rxn.dG(1000, per=O2)                                   # kJ per mol O2
    plot_reactions([rxn], per=O2, tmin=300, tmax=2000)
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

R_KJ = 8.314462618e-3  # kJ/(mol K)


@dataclass(eq=False)
class Species:
    name: str
    dGf: Callable[[np.ndarray], np.ndarray] = field(repr=False)

    def __call__(self, T):
        return np.asarray(self.dGf(np.asarray(T, dtype=float)), dtype=float)

    @classmethod
    def element(cls, name):
        return cls(name, lambda T: np.zeros_like(T, dtype=float))

    @classmethod
    def linear(cls, name, dH, dS):
        """dGf = dH - T*dS, dH in kJ/mol and dS in kJ/mol/K."""
        return cls(name, lambda T: dH - T * dS)

    @classmethod
    def table(cls, name, T_K, G_kJ):
        """Interpolate tabulated dGf. Outside the table the end slopes are extended linearly."""
        T_K, G_kJ = np.asarray(T_K, float), np.asarray(G_kJ, float)
        order = np.argsort(T_K)
        T_K, G_kJ = T_K[order], G_kJ[order]
        lo = (G_kJ[1] - G_kJ[0]) / (T_K[1] - T_K[0])
        hi = (G_kJ[-1] - G_kJ[-2]) / (T_K[-1] - T_K[-2])

        def f(T):
            out = np.interp(T, T_K, G_kJ)
            out = np.where(T < T_K[0], G_kJ[0] + lo * (T - T_K[0]), out)
            return np.where(T > T_K[-1], G_kJ[-1] + hi * (T - T_K[-1]), out)
        return cls(name, f)


class Reaction:
    """reactants/products: {Species: stoichiometric coefficient}."""

    def __init__(self, reactants: Dict[Species, float], products: Dict[Species, float],
                 label: Optional[str] = None):
        self.reactants = dict(reactants)
        self.products = dict(products)
        self.label = label or self._auto_label()

    def _auto_label(self):
        def side(d):
            return ' + '.join(f'{c:g}{s.name}' if c != 1 else s.name for s, c in d.items())
        return f'{side(self.reactants)} = {side(self.products)}'

    def dG(self, T, per: Optional[Species] = None):
        """Reaction free energy in kJ/mol at T (K). per=<species> normalises to one mole of it,
        e.g. per=O2 for an Ellingham line."""
        T = np.asarray(T, dtype=float)
        g = sum(c * s(T) for s, c in self.products.items()) \
            - sum(c * s(T) for s, c in self.reactants.items())
        if per is not None:
            c = self.reactants.get(per, self.products.get(per))
            if not c:
                raise ValueError(f"'{per.name}' does not appear in reaction '{self.label}'")
            g = g / c
        return g

    def K_eq(self, T, per: Optional[Species] = None):
        """Equilibrium constant exp(-dG/RT)."""
        T = np.asarray(T, dtype=float)
        return np.exp(-self.dG(T, per) / (R_KJ * T))

    def crossover_T(self, other, tmin=300, tmax=3000, per=None):
        """Temperature (K) where this line crosses another, or None."""
        T = np.linspace(tmin, tmax, 4000)
        d = self.dG(T, per) - other.dG(T, per)
        idx = np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0]
        return float(T[idx[0]]) if idx.size else None


def plot_reactions(reactions, tmin=300, tmax=2000, per=None, ax=None, npts=400,
                   kelvin=True, show_zero=True, ylabel=None):
    """Plot dG vs T for one or many reactions. Returns the axes."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6))
    T = np.linspace(tmin, tmax, npts)
    x = T if kelvin else T - 273.15
    for rxn in reactions:
        ax.plot(x, rxn.dG(T, per), label=rxn.label)
    if show_zero:
        ax.axhline(0, color='k', lw=1)
    ax.set_xlabel('Temperature (K)' if kelvin else 'Temperature (°C)')
    unit = f' per mol {per.name}' if per is not None else ''
    ax.set_ylabel(ylabel or f'ΔG° (kJ{unit})')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return ax


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    O2 = Species.element('O2')
    Fe, Mg = Species.element('Fe'), Species.element('Mg')
    # Illustrative numbers only (approximate handbook dH, dS): replace with your data.
    FeO = Species.linear('FeO', dH=-272.0, dS=-0.0646)
    MgO = Species.linear('MgO', dH=-601.6, dS=-0.1080)
    rxns = [Reaction({Fe: 2, O2: 1}, {FeO: 2}), Reaction({Mg: 2, O2: 1}, {MgO: 2})]
    ax = plot_reactions(rxns, per=O2)
    ax.figure.savefig('free_energy_demo.png', dpi=150, bbox_inches='tight')
    print('Saved free_energy_demo.png')
