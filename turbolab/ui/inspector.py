"""Equation inspector: the governing equations of the selected diagram element with
the current numbers substituted (LaTeX), so every displayed value can be traced."""

from __future__ import annotations

import math
import re

import streamlit as st

from turbolab.devices.restriction import critical_pressure_ratio, psi
from turbolab.thermo.atmosphere import EXPONENT, LAPSE, P_SL, T_SL
from turbolab.thermo.properties import P_REF
from turbolab.thermo.units import HP, INHG, K_to_F

NAMES = {
    "inlet": "Induction inlet (ambient, ISA)", "compressor": "Compressor", "intercooler": "Intercooler",
    "turbine": "Turbine", "shaft": "Turbocharger shaft", "wastegate": "Wastegate", "mixer": "Tailpipe junction",
    "engine": "Engine (boundary model)", "propeller": "Propeller", "intake": "Intake manifold",
    "exhaust": "Exhaust manifold", "stc_in": "Station c (ram air into the intercooler)",
    "stc_out": "Station c′ (ram air out of the intercooler)",
}


# a thousands separator: a comma between a digit and exactly three digits ("101,325", "1,400.0")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def _kJ(x):
    return x / 1e3


def latex_for(sol, eid: str) -> list[str]:
    g = sol.gas
    R = g.R
    st_ = sol.stations
    out: list[str] = []
    if eid.startswith("st"):
        k = eid[2:]
        s = st_[k]
        rho = s.p / (R * s.T)
        out.append(rf"\rho_{{{k}}} = \frac{{p}}{{R\,T}} = \frac{{{s.p:,.0f}\ \mathrm{{Pa}}}}{{{R:.3f}\times{s.T:.2f}\ \mathrm{{K}}}}"
                   rf" = {rho:.4f}\ \mathrm{{kg/m^3}}")
        out.append(rf"s = s^\circ(T) - R\ln\frac{{p}}{{p_{{ref}}}} = {g.s0(s.T):.2f} - {R:.3f}\ln\frac{{{s.p:,.0f}}}{{{P_REF:,.0f}}}"
                   rf" = {s.s:.2f}\ \mathrm{{J/(kg\,K)}}")
        out.append(rf"T = {s.T:.2f}\ \mathrm{{K}} = {K_to_F(s.T):,.1f}\ ^\circ\mathrm{{F}},\qquad p = {s.p / 1e3:.2f}\ \mathrm{{kPa}}"
                   rf" = {s.p / INHG:.2f}\ \mathrm{{in\,Hg}},\qquad \dot m = {s.mdot:.4f}\ \mathrm{{kg/s}}")
        return out
    if eid == "inlet":
        a = sol.amb
        z = a.altitude_m
        out.append(rf"T_1 = T_{{SL}} - L z + \Delta T_{{ISA}} = {T_SL} - {LAPSE}\times{z:,.1f} + ({sol.inputs.isa_dev_K:+.1f})"
                   rf" = {a.T:.2f}\ \mathrm{{K}}")
        out.append(rf"p_1 = p_{{SL}}\left(\frac{{T_{{SL}} - L z}}{{T_{{SL}}}}\right)^{{g_0/(R L)}} = {P_SL:,.0f}"
                   rf"\left(\frac{{{a.T_std:.2f}}}{{{T_SL}}}\right)^{{{EXPONENT:.4f}}} = {a.p:,.1f}\ \mathrm{{Pa}}")
        out.append(rf"\rho_1 = \frac{{p_1}}{{R T_1}} = {a.rho:.4f}\ \mathrm{{kg/m^3}},\qquad \sigma = \rho_1/\rho_{{SL}}"
                   rf" = {a.density_ratio:.3f}")
        return out
    if not sol.running:
        return [r"\text{Engine stopped: no flow, all stations at ambient conditions.}"]
    eng = sol.eng
    # bypass flow through the wastegate path (includes the leak of the Troubleshooter's leak fault)
    byp = r"\dot m_{wg}" if sol.m_leak <= 0 else r"(\dot m_{wg} + \dot m_{leak})"
    if eid == "engine":
        out.append(rf"\dot m_a = \eta_v\,\rho_3\,\frac{{V_d N}}{{120}} = {sol.inputs.eta_v:.3f}\times{eng.rho3:.4f}"
                   rf"\times{eng.V_dot:.5f} = {eng.m_a:.4f}\ \mathrm{{kg/s}}")
        out.append(rf"\dot m_f = \phi\,(F/A)_{{st}}\,\dot m_a = {eng.phi:.3f}\times{eng.FAR / eng.phi:.5f}\times{eng.m_a:.4f}"
                   rf" = {eng.m_f:.5f}\ \mathrm{{kg/s}}")
        out.append(rf"\dot Q_{{rel}} = \eta_{{comb}}\,\dot m_f\,LHV = {eng.eta_comb:.4f}\times{eng.m_f:.5f}\times 43.5\times10^6"
                   rf" = {_kJ(eng.Q_rel):,.1f}\ \mathrm{{kW}}")
        out.append(rf"P_b = \eta_b\,\dot Q_{{rel}} - (p_4 - p_3)\dot V = {_kJ(eng.P_ind):,.2f} - {_kJ(eng.W_pump):.2f}"
                   rf" = {_kJ(eng.P_b):,.2f}\ \mathrm{{kW}} = {eng.P_b / HP:,.1f}\ \mathrm{{hp}}")
        h0 = g.h(eng.T_ref)
        out.append(rf"\dot m_e[h(T_4) - h_0] = \dot m_a[h(T_3) - h_0] + x(\phi)\dot Q_{{rel}}\ \Rightarrow\ "
                   rf"{eng.m_e:.4f}\times{_kJ(g.h(eng.T4) - h0):.2f} = {eng.m_a:.4f}\times{_kJ(g.h(eng.T3) - h0):.2f}"
                   rf" + {eng.x_exh:.4f}\times{_kJ(eng.Q_rel):.2f}\ \Rightarrow\ T_4 = {eng.T4:.1f}\ \mathrm{{K}}")
        return out
    if eid == "propeller":
        w = 2 * math.pi * eng.rpm / 60
        out.append(rf"\tau = \frac{{P_b}}{{\omega}} = \frac{{{eng.P_b:,.0f}\ \mathrm{{W}}}}{{2\pi\times{eng.rpm:,.0f}/60}}"
                   rf" = {eng.P_b / w:,.1f}\ \mathrm{{N\,m}}")
        return out
    if eid == "intake":
        p3, T3 = st_["3"].p, st_["3"].T
        out.append(rf"\rho_3 = \frac{{p_3}}{{R T_3}} = \frac{{{p3:,.0f}}}{{{R:.3f}\times{T3:.2f}}} = {eng.rho3:.4f}\ \mathrm{{kg/m^3}}")
        out.append(rf"\mathrm{{MAP}} = p_3 = {p3 / INHG:.2f}\ \mathrm{{in\,Hg}}\quad(\text{{limit }} 42.0)")
        return out
    if eid == "exhaust":
        p4, T4 = st_["4"].p, st_["4"].T
        out.append(rf"\dot m_e = \dot m_a + \dot m_f = {eng.m_a:.5f} + {eng.m_f:.5f} = {eng.m_e:.5f}\ \mathrm{{kg/s}}")
        if sol.turbocharged:
            out.append(rf"\dot m_t + \dot m_{{wg}} + \dot m_{{leak}} = {sol.m_t:.5f} + {sol.m_wg:.5f} + {sol.m_leak:.5f}"
                       rf" = {sol.m_t + sol.m_wg + sol.m_leak:.5f}\ \mathrm{{kg/s}}\quad(\text{{residual }}{sol.residuals['mass']:.1e})")
            out.append(rf"\frac{{p_4}}{{p_3}} = \frac{{{p4 / 1e3:.2f}}}{{{st_['3'].p / 1e3:.2f}}} = {p4 / st_['3'].p:.4f}")
        return out
    if not sol.turbocharged:
        return [r"\text{Naturally aspirated case: this device is not installed } (p_3 = p_1,\ p_4 = p_1)."]
    c, ic, t, wg, mx = sol.comp, sol.ic, sol.turb, sol.wg, sol.mix
    eff = sol.effective
    if eid == "compressor":
        out.append(rf"s^\circ(T_{{2s}}) = s^\circ(T_1) + R\ln\frac{{p_2}}{{p_1}} = {g.s0(c.T1):.2f} + {R:.3f}\ln({c.pressure_ratio:.4f})"
                   rf" = {g.s0(c.T2s):.2f}\ \Rightarrow\ T_{{2s}} = {c.T2s:.2f}\ \mathrm{{K}}")
        out.append(rf"h_2 - h_1 = \frac{{h_{{2s}} - h_1}}{{\eta_c}} = \frac{{{_kJ(c.w_s):.3f}}}{{{eff['eta_c']:.3f}}}"
                   rf" = {_kJ(c.w):.3f}\ \mathrm{{kJ/kg}}\ \Rightarrow\ T_2 = {c.T2:.2f}\ \mathrm{{K}}")
        out.append(rf"\dot W_c = \dot m_a(h_2 - h_1) = {sol.m_a:.5f}\times{_kJ(c.w):.3f} = {_kJ(c.W):.3f}\ \mathrm{{kW}}")
        out.append(rf"\dot S_{{gen}} = \dot m_a\left[s^\circ(T_2) - s^\circ(T_1) - R\ln\frac{{p_2}}{{p_1}}\right] = {c.S_gen:.3f}"
                   rf"\ \mathrm{{W/K}} \ge 0")
    elif eid == "intercooler":
        mmin = min(ic.m_hot, ic.m_cold)
        out.append(rf"\dot Q_{{max}} = \min(\dot m_a, \dot m_c)\,[h(T_2) - h(T_{{c,in}})] = {mmin:.5f}\times"
                   rf"{_kJ(g.h(ic.T2) - g.h(ic.Tc_in)):.3f} = {_kJ(ic.Q_max):.3f}\ \mathrm{{kW}}")
        out.append(rf"\dot Q_{{ic}} = \varepsilon\,\dot Q_{{max}} = {eff['eps']:.3f}\times{_kJ(ic.Q_max):.3f} = {_kJ(ic.Q):.3f}"
                   rf"\ \mathrm{{kW}}")
        out.append(rf"h_3 = h_2 - \frac{{\dot Q_{{ic}}}}{{\dot m_a}}\ \Rightarrow\ T_3 = {ic.T3:.2f}\ \mathrm{{K}};\qquad"
                   rf"p_3 = p_2(1 - \Delta p) = {ic.p2 / 1e3:.2f}\times(1 - {eff['dp']:.3f}) = {ic.p3 / 1e3:.2f}\ \mathrm{{kPa}}")
        out.append(rf"\dot S_{{gen}} = {ic.S_gen_hot:.3f}\ (\text{{charge}}) + {ic.S_gen_cold:.3f}\ (\text{{ram air}})"
                   rf" = {ic.S_gen:.3f}\ \mathrm{{W/K}} \ge 0")
    elif eid == "turbine":
        out.append(rf"s^\circ(T_{{5s}}) = s^\circ(T_4) - R\ln\frac{{p_4}}{{p_5}} = {g.s0(t.T4):.2f} - {R:.3f}\ln({t.expansion_ratio:.4f})"
                   rf" \Rightarrow T_{{5s}} = {t.T5s:.2f}\ \mathrm{{K}}")
        out.append(rf"h_4 - h_5 = \eta_t(h_4 - h_{{5s}}) = {eff['eta_t']:.3f}\times{_kJ(t.w_s):.3f} = {_kJ(t.w):.3f}"
                   rf"\ \mathrm{{kJ/kg}}\ \Rightarrow\ T_5 = {t.T5:.2f}\ \mathrm{{K}}")
        out.append(rf"\dot W_t = \dot m_t(h_4 - h_5) = {sol.m_t:.5f}\times{_kJ(t.w):.3f} = {_kJ(t.W):.3f}\ \mathrm{{kW}}")
        gam = g.gamma(t.T4)
        r = sol.p1 / t.p4
        out.append(rf"\dot m_t = C_dA_t\frac{{p_4}}{{\sqrt{{R T_4}}}}\Psi(r),\ r = \frac{{p_1}}{{p_4}} = {r:.4f}"
                   rf"\ (r^* = {critical_pressure_ratio(gam):.4f},\ \gamma = {gam:.4f}),\ \Psi = {psi(r, gam):.4f}")
        out.append(rf"\dot S_{{gen}} = {t.S_gen:.3f}\ \mathrm{{W/K}} \ge 0")
    elif eid == "shaft":
        out.append(rf"\eta_m \dot W_t = {eff['eta_m']:.3f}\times{_kJ(t.W):.4f} = {_kJ(eff['eta_m'] * t.W):.4f}\ \mathrm{{kW}}"
                   rf"\quad\text{{vs}}\quad \dot W_c = {_kJ(c.W):.4f}\ \mathrm{{kW}}")
        out.append(rf"\text{{relative residual}} = {sol.residuals['shaft']:.2e}")
        out.append(rf"\eta_{{TC}} = \frac{{\dot m_a (h_{{2s}} - h_1)}}{{\dot m_t (h_4 - h_{{5s}})}} = {100 * sol.turbo_efficiency:.3f}\%"
                   rf" = \eta_c\eta_t\eta_m = {100 * eff['eta_c'] * eff['eta_t'] * eff['eta_m']:.3f}\%")
    elif eid == "wastegate":
        th = 90 * sol.wastegate_opening
        out.append(rf"\theta = 90^\circ\times w = {th:.2f}^\circ,\qquad \frac{{A_{{wg}}}}{{A_{{wg,max}}}} = 1 - \cos\theta"
                   rf" = {1 - math.cos(math.radians(th)):.4f}")
        out.append(rf"\dot m_{{wg}} = \dot m_e \frac{{C_dA_{{wg}}}}{{C_dA_t + C_dA_{{wg}} + C_dA_{{leak}}}} = {sol.m_wg:.5f}\ \mathrm{{kg/s}}")
        out.append(rf"h_6 = h_4\ \Rightarrow\ T_6 = {wg.T6:.2f}\ \mathrm{{K}} = T_4")
        out.append(rf"\dot S_{{gen}} = {byp} R \ln\frac{{p_4}}{{p_6}} = {sol.m_wg + sol.m_leak:.5f}\times{R:.3f}"
                   rf"\ln({wg.p4 / wg.p6:.4f}) = {wg.S_gen:.3f}\ \mathrm{{W/K}}")
    elif eid == "mixer":
        out.append(rf"\dot m_e h_7 = \dot m_t h_5 + {byp} h_6\ \Rightarrow\ T_7 = {mx.T7:.2f}\ \mathrm{{K}}"
                   rf"\quad(\dot m_t = {mx.m5:.5f},\ T_5 = {mx.T5:.1f};\ {byp} = {mx.m6:.5f},\ T_6 = {mx.T6:.1f})")
        out.append(rf"\dot S_{{gen}} = \dot m_t[s^\circ(T_7) - s^\circ(T_5)] + {byp}[s^\circ(T_7) - s^\circ(T_6)]"
                   rf" = {mx.S_gen:.4f}\ \mathrm{{W/K}}")
    return out


def render_inspector(sol, eid: str | None) -> None:
    if not eid:
        st.caption("Click any component or numbered station on the diagram to see its governing equations evaluated "
                   "with the current numbers.")
        return
    name = NAMES.get(eid) or (f"Station {eid[2:]}" if eid.startswith("st") else eid)
    with st.container(border=True):
        st.markdown(f"**Equation inspector: {name}**")
        for line in latex_for(sol, eid):
            # KaTeX treats "," as punctuation and adds a space ("101, 325"); braces keep thousands separators tight
            st.latex(_THOUSANDS.sub("{,}", line))
