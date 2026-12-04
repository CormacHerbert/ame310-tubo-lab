"""Engine boundary sub-model (intake manifold state 3 -> exhaust manifold state 4).

The piston engine is not one of the three SSSF devices; it supplies the air mass
flow drawn from the turbocharger and the exhaust state that drives the turbine.

Air flow, four-stroke speed-density relation (one intake stroke per two revolutions):
    V_dot = V_d * N / 120                  [m^3/s, N in rev/min]
    m_a   = eta_v * rho_3 * V_dot,  rho_3 = p_3 / (R T_3)

Fuel (mixture control = equivalence ratio phi):
    FAR = phi * FAR_st,  m_f = FAR * m_a,  m_e = m_a + m_f

Energy released by combustion (rich mixtures are oxygen-limited):
    eta_comb = 1          for phi <= 1
    eta_comb = 1 / phi    for phi  > 1     (fuel beyond stoichiometric cannot burn)
    Q_rel    = eta_comb * m_f * LHV

Brake power with the gas-exchange (pumping) penalty of exhaust back-pressure:
    W_pump = (p_4 - p_3) * V_dot
    P_b    = eta_b * Q_rel - W_pump

Exhaust (turbine inlet) temperature from the engine first law. A fraction x of
the released energy leaves as exhaust sensible enthalpy (enthalpies referenced
to ambient temperature T_0, fuel enters at T_0):
    m_e [h(T_4) - h(T_0)] = m_a [h(T_3) - h(T_0)] + x(phi) * Q_rel
    x(phi) = x_0                         for phi <= 1
    x(phi) = x_0 [1 - k_rich (phi - 1)]  for phi  > 1
The rich-side term is an empirical representation of the cooling effect of excess
fuel (unburned products, dissociation, higher product heat capacity), calibrated so
full-rich TIT is about 350 °F below peak (Lycoming Figure 3-1).

Remaining energy (cooling air, oil, friction, radiation, plus the pumping work
dissipated in the engine) closes the balance exactly:
    Q_loss = (1 - eta_b - x) Q_rel + W_pump
    m_f LHV + m_a (h3 - h0) = P_b + Q_loss + (m_f LHV - Q_rel) + m_e (h4 - h0)
"""

from __future__ import annotations

from dataclasses import dataclass

from turbolab.thermo.properties import GasModel


@dataclass(frozen=True)
class EngineParams:
    displacement_m3: float
    eta_v: float  # volumetric efficiency (constant, assumption 8)
    eta_b: float  # brake efficiency relative to released energy (calibrated)
    x_exh: float  # exhaust energy fraction at phi <= 1 (calibrated)
    k_rich: float  # rich-side exhaust-energy reduction (calibrated)
    LHV: float  # J/kg
    FAR_st: float


@dataclass(frozen=True)
class EngineResult:
    rpm: float
    V_dot: float  # m^3/s swept volume flow (V_d N / 120)
    rho3: float
    m_a: float
    m_f: float
    m_e: float
    phi: float
    FAR: float
    eta_comb: float
    x_exh: float
    Q_fuel: float  # W, m_f * LHV
    Q_rel: float  # W, energy released
    Q_unburned: float  # W
    W_pump: float  # W (positive = loss)
    P_ind: float  # W, eta_b * Q_rel (before pumping)
    P_b: float  # W
    Q_loss: float  # W
    T3: float
    p3: float
    T4: float
    p4: float
    h4: float
    T_ref: float

    @property
    def bmep(self) -> float:
        """Brake mean effective pressure [Pa] = P_b / V_dot."""
        return self.P_b / self.V_dot if self.V_dot > 0 else 0.0

    @property
    def bsfc(self) -> float:
        """Brake-specific fuel consumption [kg/J]."""
        return self.m_f / self.P_b if self.P_b > 0 else float("inf")

    @property
    def eta_brake_thermal(self) -> float:
        """Brake thermal efficiency based on fuel supplied, P_b / (m_f LHV)."""
        return self.P_b / self.Q_fuel if self.Q_fuel > 0 else 0.0

    def energy_balance_residual(self, gas: GasModel) -> float:
        """(In - out) / (m_f LHV) for the engine control volume; zero by construction."""
        h0 = gas.h(self.T_ref)
        e_in = self.Q_fuel + self.m_a * (gas.h(self.T3) - h0)
        e_out = self.P_b + self.Q_loss + self.Q_unburned + self.m_e * (gas.h(self.T4) - h0)
        return (e_in - e_out) / self.Q_fuel if self.Q_fuel > 0 else 0.0


def exhaust_fraction(params: EngineParams, phi: float) -> float:
    if phi <= 1.0:
        return params.x_exh
    return params.x_exh * max(0.05, 1.0 - params.k_rich * (phi - 1.0))


def engine_airflow(gas: GasModel, params: EngineParams, p3: float, T3: float, rpm: float) -> tuple[float, float, float]:
    """(V_dot, rho3, m_a) from the speed-density relation."""
    V_dot = params.displacement_m3 * rpm / 120.0
    rho3 = p3 / (gas.R * T3)
    return V_dot, rho3, params.eta_v * rho3 * V_dot


def exhaust_temperature(gas: GasModel, params: EngineParams, T3: float, phi: float, T_ref: float) -> float:
    """T4 from the engine first law (independent of mass flow: all terms scale with m_a)."""
    FAR = phi * params.FAR_st
    eta_comb = 1.0 if phi <= 1.0 else 1.0 / phi
    q_rel_per_kg_air = eta_comb * FAR * params.LHV
    x = exhaust_fraction(params, phi)
    h0 = gas.h(T_ref)
    h4 = h0 + ((gas.h(T3) - h0) + x * q_rel_per_kg_air) / (1.0 + FAR)
    return gas.T_from_h(h4, T_guess=1100.0)


def engine(gas: GasModel, params: EngineParams, p3: float, T3: float, rpm: float, phi: float,
           p4: float, T_ref: float) -> EngineResult:
    if rpm <= 0:
        raise ValueError("engine speed must be positive while running")
    if phi <= 0:
        raise ValueError("equivalence ratio must be positive")
    V_dot, rho3, m_a = engine_airflow(gas, params, p3, T3, rpm)
    FAR = phi * params.FAR_st
    m_f = FAR * m_a
    m_e = m_a + m_f
    eta_comb = 1.0 if phi <= 1.0 else 1.0 / phi
    Q_fuel = m_f * params.LHV
    Q_rel = eta_comb * Q_fuel
    x = exhaust_fraction(params, phi)
    W_pump = (p4 - p3) * V_dot
    P_ind = params.eta_b * Q_rel
    P_b = P_ind - W_pump
    T4 = exhaust_temperature(gas, params, T3, phi, T_ref)
    Q_loss = (1.0 - params.eta_b - x) * Q_rel + W_pump
    return EngineResult(
        rpm=rpm, V_dot=V_dot, rho3=rho3, m_a=m_a, m_f=m_f, m_e=m_e, phi=phi, FAR=FAR,
        eta_comb=eta_comb, x_exh=x, Q_fuel=Q_fuel, Q_rel=Q_rel, Q_unburned=Q_fuel - Q_rel,
        W_pump=W_pump, P_ind=P_ind, P_b=P_b, Q_loss=Q_loss, T3=T3, p3=p3, T4=T4, p4=p4,
        h4=gas.h(T4), T_ref=T_ref,
    )
