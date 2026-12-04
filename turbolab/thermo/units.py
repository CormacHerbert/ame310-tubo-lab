"""Unit conversions (exact or standard definitions)."""

INHG = 3386.389  # Pa per inch of mercury (0 °C, standard gravity; 29.92 inHg = 101.325 kPa)
HP = 745.69987158227  # W per mechanical horsepower (550 ft·lbf/s)
LB = 0.45359237  # kg per pound mass (exact)
FT = 0.3048  # m per foot (exact)
IN3 = 1.6387064e-5  # m^3 per cubic inch (exact)
AVGAS_LB_PER_GAL = 6.0  # lb/US gal, standard planning density of 100LL
KWH = 3.6e6  # J per kWh


def K_to_C(T):
    return T - 273.15


def K_to_F(T):
    return (T - 273.15) * 9.0 / 5.0 + 32.0


def F_to_K(T_F):
    return (T_F - 32.0) * 5.0 / 9.0 + 273.15


def C_to_K(T_C):
    return T_C + 273.15


def Pa_to_inHg(p):
    return p / INHG


def inHg_to_Pa(p_inhg):
    return p_inhg * INHG


def W_to_hp(P):
    return P / HP


def hp_to_W(P_hp):
    return P_hp * HP


def kgps_to_lbph(m):
    return m / LB * 3600.0


def kgps_to_gph(m_fuel):
    """Fuel mass flow [kg/s] to US gallons per hour of 100LL (6.0 lb/gal)."""
    return kgps_to_lbph(m_fuel) / AVGAS_LB_PER_GAL


def bsfc_si_to_lb_hp_h(bsfc_kg_per_J):
    """BSFC [kg/J] -> [lb/(hp·h)]."""
    return bsfc_kg_per_J / LB * HP * 3600.0


def bsfc_lb_hp_h_to_si(bsfc_lb):
    """BSFC [lb/(hp·h)] -> [kg/J]."""
    return bsfc_lb * LB / (HP * 3600.0)
