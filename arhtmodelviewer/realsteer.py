"""Real steering for hurricane runs: the environment's wind profile taken from the GFS or ERA5 around the storm.

The run's environment (the wind every patch is held to) is horizontally uniform; here it is the real atmosphere's
wind round the cyclone: on each of the data's pressure levels, its east and north wind and height averaged over a
disc of RADIUS around the storm (the storm's own symmetric circulation cancels in the mean: the steering flow and
the vertical wind shear are what is left), turned onto the map's axes there and put on the model's levels by height.
It is taken where the storm is and when the run's clock says, between the data's hours linearly, so the storm meets
the ridges and troughs of that day as it moves.

The data come from initdata's downloads (gfs.py, era5.py) over the same area as the Weather tab's real-data map
round the map centre, so a preview there first leaves them in the disk cache."""
from __future__ import annotations

import datetime as _dt
import math
import threading
from collections import OrderedDict

import numpy as np

RADIUS = 600e3                     # m: the averaging disc round the storm
_RAW: OrderedDict = OrderedDict()
_LOCK = threading.Lock()


def parse(spec: dict) -> tuple[str, _dt.datetime, float]:
    """(source, run / first time, hour of the data at model time 0) from the Tropics tab's steering settings."""
    from .initdata import SOURCES, parse_time
    src = str(spec.get("source") or "gfs")
    if src not in SOURCES:
        raise ValueError(f"steering source must be one of {', '.join(SOURCES)}")
    return src, parse_time(str(spec["base"])), float(spec.get("fh") or 0.0)


def _hours(source: str, h: float) -> tuple[int, int, float]:
    """The data hours either side of hour h and h's place between them (the GFS: hourly to F120, then 3-hourly)."""
    from .gfs import HOURLY_TO
    step = 3 if source == "gfs" and h >= HOURLY_TO else 1
    h0 = int(math.floor(h / step) * step)
    return h0, h0 + step, (h - h0) / step


def _raw(source: str, base: _dt.datetime, fh: int, area: tuple) -> dict:
    from .initdata import _fetch
    key = (source, base, fh, area)
    with _LOCK:
        if key in _RAW:
            return _RAW[key]
    d = _fetch(source, base, fh, area, None)
    with _LOCK:
        _RAW[key] = d
        while len(_RAW) > 6:
            _RAW.popitem(last=False)
    return d


def _disc(d: dict, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Height, east and north wind on each pressure level, averaged over RADIUS round (lat, lon)."""
    from .hrrr import LVARS
    g, L = d["grid"], d["levels"]
    ny, nx = L.shape[-2:]
    la = g["lat0"] + g["d"] * np.arange(ny)
    lo = g["lon0"] + g["d"] * np.arange(nx)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    dl = ((LO - lon + 180.0) % 360.0) - 180.0
    r = 6.371e6 * np.hypot(np.radians(LA - lat), np.radians(dl) * math.cos(math.radians(lat)))
    w = (r <= RADIUS) * np.cos(np.radians(LA))
    if w.sum() <= 0:
        raise ValueError(f"the storm at {lat:.1f}, {lon:.1f} is outside the steering data's area")
    mean = lambda a: (a * w).sum(axis=(-2, -1)) / w.sum()
    return (mean(L[LVARS.index("HGT")]), mean(L[LVARS.index("UGRD")]), mean(L[LVARS.index("VGRD")]))


def profile(spec: dict, t: float, lat: float, lon: float, map_lat0: float, map_lon0: float, z_h, north_angle: float):
    """The environment's wind (u, v m/s on the model's levels z_h, along the map's x and y) at model time t (s) round
    the storm at (lat, lon); north_angle is north's angle (rad, clockwise) from the map's +y there."""
    from .initdata import _world
    src, base, fh0 = parse(spec)
    area = _world(map_lat0, map_lon0)["area"]
    h = fh0 + t / 3600.0
    h0, h1, f = _hours(src, h)
    cols = [_disc(_raw(src, base, hh, area), lat, lon) for hh in ((h0,) if f < 1e-6 else (h0, h1))]
    z, ue, vn = (c if len(cols) == 1 else (1.0 - f) * c + f * cols[1][i] for i, c in enumerate(cols[0]))
    k = np.argsort(z)
    zh = np.asarray(z_h, dtype=np.float64)
    ue, vn = np.interp(zh, z[k], ue[k]), np.interp(zh, z[k], vn[k])
    c, s = math.cos(north_angle), math.sin(north_angle)      # north = (s, c) on the map, east = (c, -s)
    return ue * c + vn * s, -ue * s + vn * c


def summary(u, v, z_h) -> str:
    """The 850-200 hPa-ish (1.5-12 km) mean wind and the 0-12 km shear, for the Log."""
    zh = np.asarray(z_h)
    m = (zh >= 1500.0) & (zh <= 12000.0)
    su, sv = float(np.mean(u[m])), float(np.mean(v[m]))
    hu = float(np.interp(12000.0, zh, u) - np.interp(1500.0, zh, u))
    hv = float(np.interp(12000.0, zh, v) - np.interp(1500.0, zh, v))
    to = (math.degrees(math.atan2(su, sv)) + 360.0) % 360.0
    return (f"steering {math.hypot(su, sv) / 0.514444:.0f} kt toward {to:.0f} deg, "
            f"shear {math.hypot(hu, hv) / 0.514444:.0f} kt")
