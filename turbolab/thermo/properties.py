"""Ideal-gas property models for air.

Two interchangeable models share one interface:

* ``NasaAir``      - temperature-dependent specific heats from NASA 7-coefficient
                     polynomials for a fixed N2-O2-Ar mixture (the default model).
* ``ConstantCpAir`` - the cold-air-standard model (c_p = 1.005 kJ/kg-K, R = 0.287
                     kJ/kg-K, k = 1.4) used in introductory thermodynamics.

All quantities are SI on a mass basis: T in K, h in J/kg, s in J/(kg K).

Ideal-gas relations used throughout the project
-----------------------------------------------
    h = h(T)                                   (enthalpy depends on T only)
    s(T, p) = s°(T) - R ln(p / p_ref)          (p_ref = 1 bar for the NASA data)
    s2 - s1 = s°(T2) - s°(T1) - R ln(p2 / p1)

so an isentropic process obeys  s°(T2s) = s°(T1) + R ln(p2 / p1).

NASA 7-coefficient form (per mole, divided by the universal gas constant):
    cp/Ru      = a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4
    h/(Ru T)   = a1 + a2 T/2 + a3 T^2/3 + a4 T^3/4 + a5 T^4/5 + a6/T
    s°/Ru      = a1 ln T + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a7

Coefficients: A. Burcat & B. Ruscic, "Third Millennium Ideal Gas and Condensed
Phase Thermochemical Database for Combustion" (NASA 7-term format), species N2
(G 8/02), O2 (RUS 89) and Ar (G 5/97). Low range 200-1000 K, high range
1000-6000 K. Because every species shares T_mid = 1000 K, the mixture
polynomial is the mole-fraction-weighted sum of the species polynomials.

Air composition (mole fractions) N2 0.7812, O2 0.2096, Ar 0.0092, the
three-component dry-air model of Lemmon et al., J. Phys. Chem. Ref. Data 29
(2000) 331. Molar mass 28.9586 g/mol.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

R_UNIVERSAL = 8.314462618  # J/(mol K), CODATA 2018 exact value
P_REF = 1.0e5  # Pa, standard-state pressure of the NASA polynomials
T_STD = 298.15  # K

# --- species data -------------------------------------------------------------
# (molar mass g/mol, low-range coefficients a1..a7, high-range coefficients a1..a7)
_SPECIES = {
    "N2": (
        28.0134,
        (3.53100528, -1.23660988e-04, -5.02999433e-07, 2.43530612e-09,
         -1.40881235e-12, -1.04697628e03, 2.96747038e00),
        (2.95257637, 1.39690040e-03, -4.92631603e-07, 7.86010195e-11,
         -4.60755204e-15, -9.23948688e02, 5.87188762e00),
    ),
    "O2": (
        31.9988,
        (3.78245636, -2.99673416e-03, 9.84730201e-06, -9.68129509e-09,
         3.24372837e-12, -1.06394356e03, 3.65767573e00),
        (3.66096065, 6.56365811e-04, -1.41149627e-07, 2.05797935e-11,
         -1.29913436e-15, -1.21597718e03, 3.41536279e00),
    ),
    "Ar": (
        39.948,
        (2.5, 0.0, 0.0, 0.0, 0.0, -7.45375000e02, 4.37967491e00),
        (2.5, 0.0, 0.0, 0.0, 0.0, -7.45375000e02, 4.37967491e00),
    ),
}
AIR_MOLE_FRACTIONS = {"N2": 0.7812, "O2": 0.2096, "Ar": 0.0092}
T_MID = 1000.0
T_MIN_VALID = 200.0
T_MAX_VALID = 6000.0


def species_coefficients(name: str) -> tuple[float, np.ndarray, np.ndarray]:
    """Molar mass [g/mol] and (low, high) coefficient arrays of one species."""
    m, lo, hi = _SPECIES[name]
    return m, np.array(lo, dtype=float), np.array(hi, dtype=float)


def species_cp_molar(name: str, T: float) -> float:
    """c_p of a single species [J/(mol K)] - used to check the coefficients."""
    _, lo, hi = species_coefficients(name)
    a = lo if T <= T_MID else hi
    return R_UNIVERSAL * (a[0] + a[1] * T + a[2] * T**2 + a[3] * T**3 + a[4] * T**4)


def species_h_molar(name: str, T: float) -> float:
    """Absolute enthalpy of a single species [J/mol] (0 at 298.15 K for elements)."""
    _, lo, hi = species_coefficients(name)
    a = lo if T <= T_MID else hi
    return R_UNIVERSAL * T * (a[0] + a[1] * T / 2 + a[2] * T**2 / 3 + a[3] * T**3 / 4
                              + a[4] * T**4 / 5 + a[5] / T)


def species_s0_molar(name: str, T: float) -> float:
    """Standard-state entropy of a single species at 1 bar [J/(mol K)]."""
    _, lo, hi = species_coefficients(name)
    a = lo if T <= T_MID else hi
    return R_UNIVERSAL * (a[0] * math.log(T) + a[1] * T + a[2] * T**2 / 2
                          + a[3] * T**3 / 3 + a[4] * T**4 / 4 + a[6])


class PropertyError(ValueError):
    """Raised when a property inversion cannot find a temperature."""


class GasModel:
    """Common interface. Subclasses implement cp, h and s0 for scalar or array T."""

    name: str
    R: float  # J/(kg K)

    # -- to be provided by subclasses --------------------------------------
    def cp(self, T):  # pragma: no cover - interface
        raise NotImplementedError

    def h(self, T):  # pragma: no cover - interface
        raise NotImplementedError

    def s0(self, T):  # pragma: no cover - interface
        raise NotImplementedError

    # -- derived properties -------------------------------------------------
    def cv(self, T):
        return self.cp(T) - self.R

    def gamma(self, T):
        cp = self.cp(T)
        return cp / (cp - self.R)

    def s(self, T, p):
        """Specific entropy s(T, p) = s°(T) - R ln(p/p_ref) [J/(kg K)]."""
        return self.s0(T) - self.R * np.log(np.asarray(p, dtype=float) / P_REF)

    def density(self, T, p):
        """Ideal-gas equation of state rho = p / (R T)."""
        return p / (self.R * T)

    # -- inversions -----------------------------------------------------------
    def T_from_h(self, h_target: float, T_guess: float | None = None, tol: float = 1e-10) -> float:
        """Temperature with h(T) = h_target (Newton on dh/dT = cp, brentq fallback)."""
        T = T_guess if T_guess is not None else self._linear_guess_h(h_target)
        for _ in range(60):
            f = self.h(T) - h_target
            dT = f / self.cp(T)
            T_new = T - dT
            if not (T_MIN_VALID * 0.25 < T_new < T_MAX_VALID * 1.5):
                break
            T = T_new
            if abs(dT) <= tol * max(1.0, T):
                return float(T)
        return self._bracket(lambda x: self.h(x) - h_target)

    def T_from_s0(self, s0_target: float, T_guess: float | None = None, tol: float = 1e-10) -> float:
        """Temperature with s°(T) = s0_target (Newton on ds°/dT = cp/T, brentq fallback)."""
        T = T_guess if T_guess is not None else 300.0
        for _ in range(60):
            f = self.s0(T) - s0_target
            dT = f * T / self.cp(T)
            T_new = T - dT
            if not (T_MIN_VALID * 0.25 < T_new < T_MAX_VALID * 1.5):
                break
            T = T_new
            if abs(dT) <= tol * max(1.0, T):
                return float(T)
        return self._bracket(lambda x: self.s0(x) - s0_target)

    def T_isentropic(self, T1: float, p1: float, p2: float) -> float:
        """Exit temperature of an isentropic process: s°(T2s) = s°(T1) + R ln(p2/p1)."""
        target = self.s0(T1) + self.R * math.log(p2 / p1)
        guess = T1 * (p2 / p1) ** (self.R / self.cp(T1))
        return self.T_from_s0(target, T_guess=guess)

    def _linear_guess_h(self, h_target: float) -> float:
        return T_STD + (h_target - self.h(T_STD)) / self.cp(T_STD)

    @staticmethod
    def _bracket(fun) -> float:
        a, b = 50.0, 8000.0
        fa, fb = fun(a), fun(b)
        if fa * fb > 0:
            raise PropertyError("property inversion failed: target outside 50-8000 K")
        return float(brentq(fun, a, b, xtol=1e-12, rtol=4 * np.finfo(float).eps, maxiter=200))


class NasaAir(GasModel):
    """Air with temperature-dependent cp (NASA 7-coefficient mixture polynomial)."""

    def __init__(self, mole_fractions: dict[str, float] | None = None):
        x = dict(AIR_MOLE_FRACTIONS if mole_fractions is None else mole_fractions)
        total = sum(x.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"mole fractions must sum to 1 (got {total})")
        molar_mass = sum(xi * _SPECIES[k][0] for k, xi in x.items())  # g/mol
        lo = sum(xi * np.array(_SPECIES[k][1]) for k, xi in x.items())
        hi = sum(xi * np.array(_SPECIES[k][2]) for k, xi in x.items())
        setattr(self, "name", "NASA polynomials (variable cp)")
        setattr(self, "R", R_UNIVERSAL / (molar_mass * 1e-3))
        setattr(self, "molar_mass", molar_mass)
        setattr(self, "mole_fractions", x)
        setattr(self, "_lo", tuple(float(v) for v in lo))
        setattr(self, "_hi", tuple(float(v) for v in hi))

    # scalar fast paths (the solver calls these thousands of times) ----------
    def _coeffs(self, T: float):
        return self._lo if T <= T_MID else self._hi

    def cp(self, T):
        if np.ndim(T):
            T = np.asarray(T, dtype=float)
            return np.where(T <= T_MID, self._cp_poly(self._lo, T), self._cp_poly(self._hi, T))
        return self._cp_poly(self._coeffs(T), T)

    def h(self, T):
        if np.ndim(T):
            T = np.asarray(T, dtype=float)
            return np.where(T <= T_MID, self._h_poly(self._lo, T), self._h_poly(self._hi, T))
        return self._h_poly(self._coeffs(T), T)

    def s0(self, T):
        if np.ndim(T):
            T = np.asarray(T, dtype=float)
            return np.where(T <= T_MID, self._s_poly(self._lo, T), self._s_poly(self._hi, T))
        return self._s_poly(self._coeffs(T), T)

    def _cp_poly(self, a, T):
        return self.R * (a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4]))))

    def _h_poly(self, a, T):
        return self.R * (T * (a[0] + T * (a[1] / 2 + T * (a[2] / 3 + T * (a[3] / 4 + T * a[4] / 5)))) + a[5])

    def _s_poly(self, a, T):
        return self.R * (a[0] * np.log(T) + T * (a[1] + T * (a[2] / 2 + T * (a[3] / 3 + T * a[4] / 4))) + a[6])


class ConstantCpAir(GasModel):
    """Cold-air-standard model: cp = 1005 J/(kg K), R = 287 J/(kg K), k = 1.4.

    h(T)  = cp (T - 298.15 K)
    s°(T) = cp ln(T / 298.15 K)
    Any reference state works because only differences enter the balances.
    """

    def __init__(self, cp: float = 1005.0, R: float = 287.0):
        setattr(self, "name", "Constant cp (cold-air standard)")
        setattr(self, "R", float(R))
        setattr(self, "_cp", float(cp))

    def cp(self, T):
        return self._cp + 0.0 * np.asarray(T, dtype=float) if np.ndim(T) else self._cp

    def h(self, T):
        return self._cp * (np.asarray(T, dtype=float) - T_STD) if np.ndim(T) else self._cp * (T - T_STD)

    def s0(self, T):
        return self._cp * np.log(np.asarray(T, dtype=float) / T_STD) if np.ndim(T) else self._cp * math.log(T / T_STD)

    # closed-form inversions (exact)
    def T_from_h(self, h_target, T_guess=None, tol=1e-10):
        return float(T_STD + h_target / self._cp)

    def T_from_s0(self, s0_target, T_guess=None, tol=1e-10):
        return float(T_STD * math.exp(s0_target / self._cp))


_MODELS: dict[str, GasModel] = {}


def get_gas(model: str = "nasa") -> GasModel:
    """Shared, cached gas-model instances: 'nasa' (default) or 'constant'."""
    if model not in _MODELS:
        if model == "nasa":
            _MODELS[model] = NasaAir()
        elif model == "constant":
            _MODELS[model] = ConstantCpAir()
        else:
            raise ValueError(f"unknown property model '{model}'")
    return _MODELS[model]
