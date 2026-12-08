import numpy as np

"""
Empirical functions for calculating models of sediment dynamics
"""


def get_ew(U, Ch, R, g, umin=0.01, out=None):
    """calculate entrainment coefficient of ambient water to a turbidity
    current layer

    Parameters
    ----------
    U : ndarray, float
       Flow velocities of a turbidity current.
    Ch : ndarray, float
       Flow height times sediment concentration of a turbidity current.
    R : float
       Submerged specific density of sediment
    g : float
       gravity acceleration
    umin: float
       minimum threshold value of velocity to calculate water entrainment

    out : ndarray
       Outputs

    Returns
    ---------
    e_w : ndarray, float
       Entrainment coefficient of ambient water

    """
    if out is None:
        out = np.zeros(U.shape)

    Ri = np.zeros(U.shape)
    flowing = np.where(U > umin)
    Ri[flowing] = R * g * Ch[flowing] / U[flowing] ** 2
    out[:] = 0.075 / np.sqrt(1 + 718.0 * Ri**2.4)  # Parker et al. (1987)

    return out


def get_det_rate(ws, Ch_i, h, det_factor=1.0, out=None):
    """Calculate rate of detrainment caused by sediment
      settling

      The detrainment rate at the flow interface is assumed
      to be proportional to the sediment settling rate.
      The default value for the proportionality factor is 1.0,
      but Salinas et al. (2019) estimate that 3.05 is
      an appropriate value based on DNS calculations.

    Parameters
    ----------
    ws : ndarray, float
       sediment settling rate
    C_i: ndarray(2d), float
        Sediment concentration for the ith grain size class
    det_factor: float
        Factor for detrainment rate. The default value is
        1.0.

    out : ndarray
       Outputs

    Returns
    ---------
    e_d : ndarray, float
       Detrainment coefficient of water (positive when
       fluid exits the flow)

    """

    if out is None:
        out = np.zeros(h.shape)

    eps = 1.0e-15
    C_i = Ch_i / h + eps

    out[:] = det_factor * np.sum((ws * C_i / np.sum(C_i, axis=0)), axis=0)

    return out


def get_ws(R, g, Ds, nu):
    """Calculate settling velocity of sediment particles
        on the basis of Ferguson and Church (1982)

    Return
    ------------------
    ws : settling velocity of sediment particles [m/s]

    """

    # Coefficients for natural sands
    C_1 = 18.0
    C_2 = 1.0

    ws = R * g * Ds**2 / (C_1 * nu + (0.75 * C_2 * R * g * Ds**3) ** 0.5)

    return ws


# Names of the empirical functions available in get_es()
ES_FUNCTIONS = ("GP1991field", "GP1991exp", "deleeuw25", "dorrell18", "van_rijn84")


def get_es(R, g, Ds, nu, u_star, function="GP1991field", out=None, *,
           depth=None, speed=None, dorrell_epsilon=None, van_rijn_exchange_fraction=0.10):
    """Dimensionless grain-by-node entrainment, before active-layer weighting.

    The upward flux is bed_fraction * clear_water_ws * Es [m/s].
    Ds is in metres and u_star is the near-bed shear velocity [m/s].
    The new closures require positive wet-node depth [m]. deleeuw25 also
    needs depth-mean speed [m/s] and treats model shear as skin shear.
    dorrell_epsilon defaults to the published single/mixed-size fit.
    van_rijn_exchange_fraction is z/h for the reference concentration.
    """
    if function not in ES_FUNCTIONS:
        raise ValueError(f"Unknown sediment entrainment function {function!r}. Choose from {ES_FUNCTIONS}.")
    Ds = np.asarray(Ds, dtype=float).reshape(-1, 1)
    u_star = np.atleast_1d(np.asarray(u_star, dtype=float))
    if out is None:
        out = np.empty((len(Ds), len(u_star)))
    if function in ("GP1991field", "GP1991exp"):
        coefficient = 0.1 if function == "GP1991field" else 1.0
        return _gp1991(R, g, Ds, nu, u_star, p=coefficient, out=out)

    if depth is None:
        raise ValueError(f"{function} requires wet-node depth in metres.")
    depth = np.asarray(depth, dtype=float)
    if np.any(~np.isfinite(depth) | (depth <= 0)):
        raise ValueError(f"{function} requires positive, finite wet-node depths.")
    ws = get_ws(R, g, Ds, nu)
    if function == "deleeuw25":
        if speed is None:
            raise ValueError("deleeuw25 requires depth-mean speed in m/s.")
        # de Leeuw et al. (2020), Eq. 25 at z/h=0.10: ordinary Froude number.
        froude = np.asarray(speed) / np.sqrt(g * depth)
        out[:] = 4.74e-4 * (u_star / ws)**1.77 * froude**1.18
        return out

    dstar = Ds * (R * g / nu**2)**(1.0 / 3.0)
    theta_c = 0.30 / (1 + 1.2 * dstar) + 0.055 * (-np.expm1(-0.020 * dstar))
    critical_shear2 = theta_c * R * g * Ds
    excess = np.maximum(u_star**2 - critical_shear2, 0.0)
    if function == "dorrell18":
        # Eq. 6 is dimensional. get_es returns flux normalized by clear-water ws.
        if dorrell_epsilon is None:
            dorrell_epsilon = 4.90 if len(Ds) == 1 else 13.2
        if not np.isfinite(dorrell_epsilon) or dorrell_epsilon < 0:
            raise ValueError("dorrell_epsilon must be finite and nonnegative.")
        out[:] = dorrell_epsilon * excess**1.5 / (R * g * depth * ws)
        return out

    # van Rijn (1984), Part II, Eq. 38. Use a/h=0.01 (plane bed).
    # Transfer the equilibrium concentration to z/h with a clear-water Rouse
    # profile; at the original reference level the transfer factor is one.
    z = van_rijn_exchange_fraction
    if not 0.01 <= z < 1:
        raise ValueError("van_rijn_exchange_fraction must be in [0.01, 1).")
    stage = excess / critical_shear2
    out[:] = 0.015 * (Ds / (0.01 * depth)) * stage**1.5 / dstar**0.3
    if z > 0.01:
        moving = u_star > 0
        geometry = ((1.0 - z) / z) / 99.0
        out[:, moving] *= geometry**(ws / (0.40 * u_star[moving]))
    return out


def _gp1991(R, g, Ds, nu, u_star, p=1.0, out=None):
    """Calculate entrainment rate of basal sediment to suspension
    Based on Garcia and Parker (1991)

    Parameters
    --------------
    u_star : ndarray
        flow shear velocity
    out : ndarray
        Outputs (entrainment rate of basal sediment)

    Returns
    ---------------
    out : ndarray
        dimensionless entrainment rate of basal sediment into
        suspension
    """

    if out is None:
        out = np.zeros([len(Ds), len(u_star)])

    # basic parameters
    ws = get_ws(R, g, Ds, nu)

    # calculate subordinate parameters
    Rp = np.sqrt(R * g * Ds) * Ds / nu
    sus_index = u_star / ws

    # coefficients for calculation
    a = 1.3 * 10**-7
    Rp_func = np.where(Rp > 2.36, 1.0 * Rp ** 0.6, 0.586 * Rp ** 1.23)

    # calculate entrainment rate
    Z = sus_index * Rp_func
    out[:, :] = p * a * Z**5 / (1 + (a / 0.3) * Z**5)

    return out

def get_bedload(u_star, Ds, R=1.65, g=9.81, function="MPM", out=None):
    """Get bedload discharge from empirical formulation

       Parameters
       ------------------------------
       u_star: 1d ndarray
          friction velocity

       Ds: 1d ndarray
          grain diameters

       R: float, optional
          Submerged specific density of sediment particles.
          Default is 1.65

       g: float, optional
          gravity acceleration.
          Default is 9.81

       function: str, optional
          Function name for prediting bedload discharge
          Default is "MPM". Other options are:
          "WP2006": Wong and Parker (2006)

       out: 1d ndarray
          Outputs (1d array of sediment bedload discharge)

       Returns
       ---------------
       out : ndarray
         1d array of sediment bedload discharge
       
    """

    if out is None:
        out = np.zeros([len(Ds), len(u_star)])

    if function == "MPM":
        _MPM(u_star, Ds, R, g, a=8.0, b=1.5, out=out)
    elif function == "WP2006":
        _MPM(u_star, Ds, R, g, a=4.93, b=1.6, out=out)
    else:
        _MPM(u_star, Ds, R, g, a=8.0, b=1.5, out=out)

    return out

def _MPM(u_star, Ds, R=1.65, g=9.81, a=8.0, b=1.5, out=None):
    """Bedload prediction by Meyer=Peter and
       Muller (1948)-type equations

       Parameters
       ------------------------------
       u_star: 1d ndarray
          friction velocity

       Ds: 1d ndarray
          grain diameters

       R: float, optional
          Submerged specific density of sediment particles.
          Default is 1.65

       g: float, optional
          gravity acceleration.
          Default is 9.81

       a: float, optional
          coefficient used in the MPM equation
          Default is 8.0

       b: float, optional
          exponent used in the MPM-type equation
          
       out: 1d ndarray
          Outputs (1d array of sediment bedload discharge)

       Returns
       ---------------
       out : ndarray
         1d array of sediment bedload discharge
       
    """

    if out is None:
        out = np.zeros([len(Ds), len(u_star)])

    tau_c = 0.047

    tau_star_c = u_star * u_star / (R * g * Ds) - tau_c

    tau_star_c = np.where(
        tau_star_c > 0.0,
        tau_star_c,
        0.0
    )

    out[:, :] = a * tau_star_c ** b * np.sqrt(R * g * Ds ** 3)

    return out
