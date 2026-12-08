"""Simulated satellite pictures beyond the IR window (hurricane.ir_brightness): visible, water vapour and passive
microwave, each a column calculation on the device from the model's own vapour, clouds and precipitation.

visible      cloud brightness 0..1: the clouds' optical depth from each hydrometeor's water path and effective
             radius (tau = 3 W / (2 rho r_e), Stephens 1978), the two-stream albedo of a conservatively scattering
             layer (1 - g) tau / (2 + (1 - g) tau), g = 0.85, and the cloud tops lit by a sun 50 deg up from the
             south-east (their slopes shaded); the page lays it over the satellite basemap
water_vapour GOES band 8 (6.2 um): the window channel's emission with water vapour's strong absorption, so the
             picture comes from the upper troposphere (~300-450 hPa in the tropics): its moisture, dry slots,
             outflow jets and the cold tops of deep convection
microwave    89 and 37 GHz, horizontal polarisation (SSMIS / AMSR2 / GMI's, ~53 deg from the vertical): the sea's
             low emissivity (cold, ~0.6 at 89, ~0.35 at 37 GHz), land's high one, emission by vapour, cloud water
             and rain, and scattering by ice (graupel, snow, hail), which reflects the cold sky in place of the warm
             column below: 89 GHz shows the deep convection's ice as cold rings and bands, 37 GHz the rain below the
             melting level and the low-level eyewall.  Scattering as two-stream diffusion: the share of the upwelling
             through a scattering depth S (forward-scattering g taken off) is 1 / (1 + 0.75 (1 - g) S), the rest the
             sky above reflected.  Coefficients are mass extinction (m2/kg) of each species' typical particles at each
             frequency (Liebe 1989; Bennartz and Petty 2001; Wiedner et al. 2004), and the picture is blurred to the
             radiometer's footprint (~5 km at 89, ~15 km at 37 GHz).
"""
from __future__ import annotations

import numpy as np

from .sounding import KAPPA, P0

# visible: effective radius (m) of each species' particles (WRF's microphysics' typical values)
VIS_RE = {"qc": 10e-6, "qi": 30e-6, "qs": 300e-6, "qg": 800e-6, "qr": 600e-6, "qh": 3e-3}
VIS_G = 0.85                       # asymmetry parameter of cloud drops and ice
SUN_ELEV, SUN_AZ = 50.0, 135.0     # deg: the light on the cloud tops (from the south-east, mid-morning)

WV_VAPOUR = 2.2                    # m2/kg: 6.2 um vapour absorption (tau 1 at ~350 hPa in the tropical sounding)

# microwave: (absorption by vapour, cloud water, rain; scattering by snow, graupel, hail, cloud ice) m2/kg, and the
# sea's / land's horizontal-polarisation emissivity at ~53 deg
MW = {
    89: {"vap": 0.012, "abs": {"qc": 1.2, "qr": 0.8}, "scat": {"qs": 0.35, "qg": 0.8, "qh": 0.8, "qi": 0.05},
         "sea": 0.60, "land": 0.92, "g": 0.5, "foot": 5000.0},
    37: {"vap": 0.0035, "abs": {"qc": 0.3, "qr": 0.35}, "scat": {"qs": 0.02, "qg": 0.2, "qh": 0.35, "qi": 0.0},
         "sea": 0.35, "land": 0.92, "g": 0.3, "foot": 15000.0},
}
T_SPACE = 2.7


def _column(patch):
    """(T (K), air density, layer depth, the state, the environment) of a patch, all on the device."""
    import cupy as cp
    env, st = patch.env, patch.state
    thb = cp.asarray(np.asarray(env.base.thb, dtype=np.float32))[:, None, None]
    T = (thb + st.thp) * (st.p / P0) ** KAPPA
    dz = cp.asarray(np.diff(np.asarray(env.z_w)).astype(np.float32))[:, None, None]
    return T, 1.0 / st.alt, dz, st, env


def _surface(patch, T0):
    """(surface temperature K, water mask or None) under the patch: the sea's (hurricane runs) or the lowest air's."""
    import cupy as cp
    ocean = getattr(patch.env, "ocean", None)
    if ocean is not None:
        sst, water = ocean.maps(patch, patch.env.clock)
        return cp.where(water, sst, T0 + 2.0), water
    return T0 + 1.0, None


def visible(patch):
    """Cloud brightness 0..1 of each column (see the module's notes)."""
    import cupy as cp
    _, rho, dz, st, env = _column(patch)
    tau = cp.zeros(st.thp.shape, dtype=cp.float32)
    for name, re in VIS_RE.items():
        q = getattr(st, name, None)
        if q is not None:
            tau = tau + 1.5 * cp.maximum(q, 0.0) * rho * dz / (1000.0 * re)
    total = tau.sum(axis=0)
    a = (1.0 - VIS_G) * total
    albedo = a / (2.0 + a)
    # the cloud tops: the height where the optical depth from above reaches 1, their slope lit by the sun
    zh = cp.asarray(np.asarray(env.z_h, dtype=np.float32))[:, None, None]
    above = cp.cumsum(tau[::-1], axis=0)[::-1]
    top = cp.where(above >= 1.0, zh, 0.0).max(axis=0)
    dx = float(env.grid.dx)
    gy, gx = cp.gradient(top, dx)
    az, el = np.radians(SUN_AZ), np.radians(SUN_ELEV)
    sx, sy, sz = np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)
    lit = (-gx * sx - gy * sy + sz) / cp.sqrt(gx * gx + gy * gy + 1.0) / sz     # 1 on a flat top
    shade = cp.clip(0.55 + 0.45 * lit, 0.35, 1.25)
    return cp.clip(albedo * cp.where(total > 2.0, shade, 1.0), 0.0, 1.0)


def water_vapour(patch):
    """6.2 um brightness temperature (C) of each column (see the module's notes)."""
    import cupy as cp
    from .hurricane import IR_KAPPA
    T, rho, dz, st, _ = _column(patch)
    k = WV_VAPOUR * cp.maximum(st.qv, 0.0)
    for name, kq in IR_KAPPA.items():
        q = getattr(st, name, None)
        if q is not None:
            k = k + kq * cp.maximum(q, 0.0)
    tau = k * rho * dz
    above = cp.cumsum(tau[::-1], axis=0)[::-1] - tau
    tb = (cp.exp(-above) * (1.0 - cp.exp(-tau)) * T).sum(axis=0)
    ts, _ = _surface(patch, T[0])
    return tb + cp.exp(-(above[0] + tau[0])) * ts - 273.15


def microwave(patch, ghz: int):
    """Horizontally polarised brightness temperature (K) at 89 or 37 GHz of each column (see the module's notes)."""
    import cupy as cp
    c = MW[ghz]
    T, rho, dz, st, _ = _column(patch)
    mass = rho * dz
    ka = c["vap"] * cp.maximum(st.qv, 0.0)
    for name, k in c["abs"].items():
        q = getattr(st, name, None)
        if q is not None:
            ka = ka + k * cp.maximum(q, 0.0)
    ks = cp.zeros_like(ka)
    for name, k in c["scat"].items():
        q = getattr(st, name, None)
        if q is not None:
            ks = ks + k * cp.maximum(q, 0.0)
    ta = ka * mass                                 # absorption optical depth of each layer
    S = cp.cumsum((1.0 - c["g"]) * ks * mass, axis=0)   # scattering depth from the ground up to each layer's top
    # the sky's brightness seen looking up from each layer's top (absorption alone above it)
    nz = T.shape[0]
    down = cp.full(T.shape[1:], T_SPACE, dtype=cp.float32)
    sky = cp.empty_like(T)
    for k in range(nz - 1, -1, -1):
        sky[k] = down
        down = down * cp.exp(-ta[k]) + (1.0 - cp.exp(-ta[k])) * T[k]
    ts, water = _surface(patch, T[0])
    eps = c["land"] if water is None else cp.where(water, c["sea"], c["land"])
    tb = eps * ts + (1.0 - eps) * down              # the surface's emission and its reflection of the whole sky
    below = cp.zeros_like(tb)
    for k in range(nz):
        e = cp.exp(-ta[k])
        tb = tb * e + (1.0 - e) * T[k]
        tr = (1.0 + 0.75 * below) / (1.0 + 0.75 * S[k])       # this layer's share of the column's diffusion
        tb = tb * tr + (1.0 - tr) * sky[k]
        below = S[k]
    sigma = c["foot"] / 2.355 / float(patch.env.grid.dx)     # the footprint's half-power width as a Gaussian
    if sigma > 0.4:
        from cupyx.scipy.ndimage import gaussian_filter
        tb = gaussian_filter(tb, sigma, mode="nearest")
    return tb
