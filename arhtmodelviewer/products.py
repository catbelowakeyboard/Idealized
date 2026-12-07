"""Map products of the ArWen patches, packed as 8-bit codes for the browser.

Every product is a (ny, nx) uint8 array per patch; ``CODECS`` gives the
value of a code (value = (code - offset) / scale, code 0 = no data), the
same convention the Level II moments use.
"""
from __future__ import annotations

import logging
import zlib

import numpy as np

from . import backend
log = logging.getLogger(__name__)

# name: (scale, offset, units, label)
CODECS = {
    "cref": (2.0, 66.0, "dBZ", "Composite reflectivity"),
    "ref1km": (2.0, 66.0, "dBZ", "1 km AGL reflectivity"),
    "reflow": (2.0, 66.0, "dBZ", "Lowest-level reflectivity"),
    "etops": (10.0, 1.0, "km", "Echo tops (18 dBZ)"),                    # 0 .. 25.4 km in 100 m steps
    "thp": (8.0, 128.0, "K", "Surface theta' (cold pools)"),
    "wmax": (2.0, 1.0, "m/s", "Max updraft"),
    "uh25": (0.1, 1.0, "m2/s2", "2-5 km updraft helicity"),
    "wspd": (2.0, 1.0, "m/s", "Lowest-level wind speed"),
    "wspd1km": (2.0, 1.0, "m/s", "1 km AGL wind speed"),
    "vort": (500.0, 128.0, "1/s", "Lowest-level vertical vorticity"),    # +-0.254: tornado-like vortices fit
    "simvel": (2.0, 128.0, "m/s", "Simulated velocity, 1 km AGL (+ moving right / east)"),
    "simsrv": (2.0, 128.0, "m/s", "Simulated storm-relative velocity, 1 km AGL (+ moving right / east)"),
    "uhtrack": (0.1, 1.0, "m2/s2", "Run-max 2-5 km UH (storm tracks)"),
    "uhtrack30": (0.1, 1.0, "m2/s2", "30-min max 2-5 km UH (storm tracks)"),
    "windtrack": (2.0, 1.0, "m/s", "Run-max lowest-level wind (wind swaths)"),
    # the radar network's mosaic, as MRMS samples it (mrms.py): no radar needs adding to the run
    "mrmsref": (2.0, 66.0, "dBZ", "MRMS composite reflectivity"),
    "mrmsbase": (2.0, 66.0, "dBZ", "MRMS base reflectivity (lowest beam)"),
    "mrmsvel": (2.0, 128.0, "m/s", "MRMS velocity (+ moving left / west)"),
    "efswath": (2.0, 1.0, "m/s", "EF swath: the tornadoes' run-max wind (grids of 200 m or finer)"),
    # hurricane runs (hurricane.py)
    "ir": (1.5, 166.0, "C", "Simulated IR satellite (10.3 um)"),
    "sst": (7.0, 1.0, "C", "Sea-surface temperature"),
    "slp": (1.6, -1407.0, "hPa", "Sea-level pressure"),
    "wind10": (2.0, 1.0, "m/s", "10 m wind (1-min sustained)"),
    # the forecast fork's model-viewer products (surface_products, RainStore): every run, in the units model
    # graphics use
    "t2m": (1.5, 61.0, "°F", "2 m temperature"),                       # -40 .. 129 F
    "td2m": (1.5, 61.0, "°F", "2 m dewpoint"),
    "rh2m": (2.5, 1.0, "%", "2 m relative humidity"),
    "mslp": (2.5, -2399.0, "hPa", "Mean sea-level pressure"),           # 960 .. 1061.6 hPa in 0.4 hPa steps
    "wspd10": (1.5, 1.0, "mph", "10 m wind speed"),
    "gust": (1.5, 1.0, "mph", "10 m wind gust"),
    "u10": (2.0, 128.0, "m/s", "10 m wind, grid east"),                 # the barbs (+-63.5 m/s)
    "v10": (2.0, 128.0, "m/s", "10 m wind, grid north"),
    "uh03": (0.5, 1.0, "m2/s2", "0-3 km updraft helicity"),
    "qpf": (25.0, 1.0, "in", "Total precipitation (run)"),               # 0 .. 10.2 in
    # the severe-weather parameters of the run's own air (instability_products)
    "sbcape": (0.025, 1.0, "J/kg", "Surface-based CAPE"),                # 0 .. 10160 J/kg in 40 J/kg steps
    "mlcape": (0.025, 1.0, "J/kg", "Mixed-layer CAPE"),
    "srh3": (0.2, 41.0, "m2/s2", "0-3 km storm-relative helicity"),      # -200 .. 1070
    "scp": (5.0, 21.0, "", "Supercell composite parameter"),            # -4 .. 46.8
}

# hurricane cheap mode (Tropics tab): the map products a frame keeps -- IR, the SST, surface theta' (cold pools), the
# winds, composite and 1 km reflectivity
CHEAP_PRODUCTS = frozenset({"ir", "sst", "thp", "wind10", "wspd", "wspd1km", "cref", "ref1km"})

TRACK_TILE = 64


class TrackStore:
    """Run-max swaths on world-anchored tiles (they outlive the patches)."""

    def __init__(self):
        self.tiles = {}   # (name, ti, tj) -> (T, T) array

    def _merge(self, name: str, rect, arr: np.ndarray, dtype, op) -> None:
        """``op(tile part, arr part, out=tile part)`` over the world tiles under ``arr`` at ``rect``'s origin."""
        T = TRACK_TILE
        i0, j0, ny, nx = rect.i0, rect.j0, arr.shape[0], arr.shape[1]
        for tj in range(j0 // T, (j0 + ny - 1) // T + 1):
            for ti in range(i0 // T, (i0 + nx - 1) // T + 1):
                a0, a1 = max(ti * T, i0), min((ti + 1) * T, i0 + nx)
                b0, b1 = max(tj * T, j0), min((tj + 1) * T, j0 + ny)
                sub = arr[b0 - j0:b1 - j0, a0 - i0:a1 - i0]
                if not sub.any():
                    continue
                key = (name, ti, tj)
                tile = self.tiles.get(key)
                if tile is None:
                    tile = self.tiles[key] = np.zeros((T, T), dtype)
                view = tile[b0 - tj * T:b1 - tj * T, a0 - ti * T:a1 - ti * T]
                op(view, sub, out=view)

    def update(self, name: str, rect, codes: np.ndarray) -> None:
        self._merge(name, rect, codes, np.uint8, np.maximum)

    def _codes(self, name: str, tile: np.ndarray) -> np.ndarray:
        return tile.copy()

    def pack(self, t: float, name: str, dx: float) -> bytes | None:
        T = TRACK_TILE
        items = [((ti, tj), a) for (n, ti, tj), a in self.tiles.items() if n == name]
        if not items:
            return None
        lst = [({"x0": ti * T * dx, "y0": tj * T * dx, "x1": (ti + 1) * T * dx, "y1": (tj + 1) * T * dx,
                 "nx": T, "ny": T}, self._codes(name, a)) for (ti, tj), a in items]
        return pack_frame_product(t, name, lst)


class WindowTrackStore:
    """Max swaths over the last ``window`` s of model time: one TrackStore per ``bucket`` s, the window's buckets
    maxed when packed (so the window reaches back between ``window`` and ``window + bucket`` s)."""

    def __init__(self, window: float = 1800.0, bucket: float = 60.0):
        self.window, self.bucket = window, bucket
        self.buckets: dict[int, TrackStore] = {}

    def update(self, t: float, name: str, rect, codes: np.ndarray) -> None:
        b = int(t // self.bucket)
        # older than the window, or ahead of now (from a run a rollback discarded)
        for k in [k for k in self.buckets if not self._live(k, t)]:
            del self.buckets[k]
        self.buckets.setdefault(b, TrackStore()).update(name, rect, codes)

    def _live(self, b: int, t: float) -> bool:
        """Bucket ``b`` overlaps the window ending at ``t``."""
        return (b + 1) * self.bucket > t - self.window and b * self.bucket <= t

    def pack(self, t: float, name: str, dx: float) -> bytes | None:
        tiles = {}
        for b, store in self.buckets.items():
            if not self._live(b, t):
                continue
            for (n, ti, tj), a in store.tiles.items():
                if n == name:
                    have = tiles.get((n, ti, tj))
                    tiles[(n, ti, tj)] = a.copy() if have is None else np.maximum(have, a, out=have)
        if not tiles:
            return None
        out = TrackStore()
        out.tiles = tiles
        return out.pack(t, name, dx)


QPF_MIN_IN = 0.005           # in: less than this of run-total precipitation is not drawn


class RainStore(TrackStore):
    """Run-total precipitation (mm) on world-anchored tiles, summed as TrackStore's swaths are maxed: it outlives
    the patches (gpuwm's own rain total is each patch's, gone when a patch is rebuilt)."""

    def add(self, rect, mm: np.ndarray) -> None:
        self._merge("qpf", rect, mm.astype(np.float32, copy=False), np.float32, np.add)

    def _codes(self, name: str, tile: np.ndarray) -> np.ndarray:
        scale, offset = CODECS[name][:2]
        inch = tile / 25.4
        code = np.clip(np.rint(inch * scale + offset), 1, 255).astype(np.uint8)
        return np.where(inch >= QPF_MIN_IN, code, 0).astype(np.uint8)


_ENCODE_KERNEL = None


def _encode_device(val, name, mask=None):
    import cupy as cp
    scale, offset, _, _ = CODECS[name]
    if not backend.is_cpu() and val.dtype in (np.dtype('float32'), np.dtype('float64')):
        global _ENCODE_KERNEL
        if _ENCODE_KERNEL is None:
            # Match the original separate multiply/add, round-to-even, clip and cast.
            # Contracting the multiply/add changes codes at half-integer boundaries, so the
            # product and sum are the never-contracted __*_rn intrinsics: an --fmad=false option
            # is dropped by CuPy once gpuwm's compiler hook is installed, as it is in a run.
            _ENCODE_KERNEL = cp.ElementwiseKernel(
                'T val, T scale, T offset, bool valid', 'uint8 code',
                '''T c = rint(oarht_mul_add(val, scale, offset));
                   if (c < 1) c = 1;
                   if (c > 255) c = 255;
                   code = valid ? (unsigned char)c : 0;''',
                'oarht_product_codes_rn', preamble='''
                __device__ float oarht_mul_add(float v, float s, float o) { return __fadd_rn(__fmul_rn(v, s), o); }
                __device__ double oarht_mul_add(double v, double s, double o) { return __dadd_rn(__dmul_rn(v, s), o); }''')
        return _ENCODE_KERNEL(val, val.dtype.type(scale), val.dtype.type(offset),
                              True if mask is None else mask)
    code = cp.clip(cp.rint(val * scale + offset), 1, 255)
    if mask is not None:
        code = cp.where(mask, code, 0)
    return code.astype(cp.uint8)


def _encode(val, name, mask=None):
    import cupy as cp
    return cp.asnumpy(_encode_device(val, name, mask))


def _host_products(codes):
    """One contiguous transfer for equally shaped map products; no GPU work on CPU."""
    import cupy as cp
    if backend.is_cpu():
        return {name: cp.asnumpy(a) for name, a in codes.items()}
    packed = cp.asnumpy(cp.stack(tuple(codes.values())))
    return {name: packed[i] for i, name in enumerate(codes)}


def updraft_helicity(patch):
    """2-5 km updraft helicity (m2/s2, WRF's definition: the integral of w * zeta, >= 0), (ny, nx)."""
    import cupy as cp
    env, st = patch.env, patch.state
    zh, dx = env.z_h, env.grid.dx
    k2 = int(np.searchsorted(zh, 2000.0))
    k5 = int(np.searchsorted(zh, 5000.0))
    dz = cp.asarray(np.diff(env.z_w)[k2:k5], dtype=cp.float32)[:, None, None]
    u = st.u[k2:k5]
    v = st.v[k2:k5]
    # vorticity at cell centres from the C-grid winds
    um = 0.5 * (u[:, :, 1:] + u[:, :, :-1])
    vm = 0.5 * (v[:, 1:, :] + v[:, :-1, :])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(vm, dx, axis=2) - cp.gradient(um, dx, axis=1))   # cyclonic +
    wm = 0.5 * (st.w[k2:k5] + st.w[k2 + 1:k5 + 1])
    return cp.maximum((wm * zeta * dz).sum(axis=0), 0.0)


def updraft_helicity_03(patch):
    """0-3 km updraft helicity (m2/s2): the sum of w x vertical vorticity x dz over updrafts, (ny, nx) -- the
    low-level mesocyclone (nest.uh03_peak, the tornado track generator's UH points)."""
    import cupy as cp
    st, env = patch.state, patch.env
    dx = env.grid.dx
    k3 = max(int(np.searchsorted(env.z_h, 3000.0)), 2)
    u = 0.5 * (st.u[:k3, :, 1:] + st.u[:k3, :, :-1])
    v = 0.5 * (st.v[:k3, 1:, :] + st.v[:k3, :-1, :])
    zeta = getattr(env, "cyc", 1.0) * (cp.gradient(v, dx, axis=2) - cp.gradient(u, dx, axis=1))   # cyclonic +
    w = cp.maximum(0.5 * (st.w[:k3] + st.w[1:k3 + 1]), 0.0)
    dz = cp.asarray(np.diff(np.asarray(env.z_w))[:k3], dtype=cp.float32)[:, None, None]
    return (w * zeta * dz).sum(axis=0)


UH_POINT_MIN = 25.0        # m2/s2 of 2-5 km UH: a storm's UH maximum worth a point on its UH track
UH_POINT_R = 10000.0       # m: one point per storm within this; its 0-3 km UH and wind are the maxima within it
UH_POINT_MAX = 24          # points per patch and sample at most (the strongest)
UH_POINT_EDGE = 8          # cells from a patch edge with no points (edge-relaxation noise)


def uh_points(patch, uh, wind):
    """The patch's storms on their UH tracks now: [(x, y, 2-5 km UH, 0-3 km UH, lowest-level wind m/s)] at each
    local maximum of the 2-5 km UH ``uh`` of UH_POINT_MIN or more (ground m), strongest first."""
    import cupy as cp
    from cupyx.scipy.ndimage import maximum_filter
    dx = patch.env.grid.dx
    n = max(1, int(round(UH_POINT_R / dx)))
    size = 2 * n + 1
    peak = (uh >= UH_POINT_MIN) & (uh == maximum_filter(uh, size=size, mode="constant"))
    e = UH_POINT_EDGE
    peak[:e], peak[-e:], peak[:, :e], peak[:, -e:] = False, False, False, False
    jj, ii = cp.nonzero(peak)
    if not len(jj):
        return []
    order = cp.argsort(-uh[jj, ii])[:UH_POINT_MAX]
    jj, ii = jj[order], ii[order]
    uh03 = maximum_filter(updraft_helicity_03(patch), size=size, mode="constant")
    wmax = maximum_filter(wind, size=size, mode="constant")
    got = cp.asnumpy(cp.stack([ii.astype(cp.float32), jj.astype(cp.float32), uh[jj, ii], uh03[jj, ii],
                               wmax[jj, ii]]))
    x0, y0 = patch.world_x0(), patch.world_y0()
    return [(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dx, float(a), float(b), float(c)) for i, j, a, b, c in got.T]


def low_wind(patch):
    """Lowest-level ground-relative wind speed (m/s) and the cell-centre grid-relative winds."""
    import cupy as cp
    st = patch.state
    u0 = 0.5 * (st.u[0, :, 1:] + st.u[0, :, :-1])
    v0 = 0.5 * (st.v[0, 1:, :] + st.v[0, :-1, :])
    mx, my = patch.env.motion
    return cp.sqrt((u0 + mx) ** 2 + (v0 + my) ** 2), u0, v0


ROUGHNESS = 0.1               # m: the 10 m wind's log law over land (the METARs use each site's own)
SURFACE_PRODUCTS = ("t2m", "td2m", "rh2m", "mslp", "u10", "v10", "wspd10", "gust")
MPH = 2.2369363


def ground_height(patch):
    """The model's ground under each cell (m above the model's zero: 0 without terrain), on the device; kept on the
    patch while its place on the ground stays the same."""
    import cupy as cp
    env = patch.env
    terrain = getattr(env, "terrain", None)
    if terrain is None:
        return 0.0
    r = patch.rect
    key = (r.i0, r.j0, r.nx, r.ny, tuple(round(float(o), 1) for o in env.offset_at(env.clock)))
    got = getattr(patch, "_forecast_ground", None)
    if got is None or got[0] != key:
        X, Y = env.ground_xy(r)
        got = patch._forecast_ground = (key, cp.asarray(terrain.height(X, Y), dtype=cp.float32))
    return got[1]


def surface_products(patch):
    """The model-viewer surface maps of a patch, on the device: 2 m temperature and dewpoint (F), 2 m RH (%), mean
    sea-level pressure (hPa), the 10 m wind (grid-relative m/s), its speed and gust (mph).  Worked out from the
    lowest level as the simulated METARs do (metars.py): dry-adiabatic to 2 m, the pressure reduced from the
    model's ground (the sounding's elevation plus the terrain) to sea level, the wind brought to 10 m by the log
    law, the gust the 10 m wind plus GUST_SIGMA standard deviations of the turbulence (at least GUST_MIN more)."""
    import cupy as cp
    from .hurricane import RD
    from .metars import GUST_MIN, GUST_SIGMA
    from .sounding import G, KAPPA, P0
    env, st = patch.env, patch.state
    thb = st.thb[0] if getattr(st, "thb", None) is not None and st.thb.ndim == 3 else float(env.base.thb[0])
    p1, qv = st.p[0], cp.maximum(st.qv[0], 1.0e-6)
    T1 = (thb + st.thp[0]) * (p1 / P0) ** KAPPA
    hg = ground_height(patch)
    z1 = float(env.z_h[0]) * (1.0 - hg / float(env.z_w[-1]))         # squeezed over terrain
    t_c = T1 - 273.15 - 0.0098 * (2.0 - z1)
    e = cp.maximum(qv * p1 / (0.622 + qv), 1.0) / 100.0
    a = cp.log(e / 6.112)
    td_c = cp.minimum(243.5 * a / (17.67 - a), t_c)
    es = lambda x: 6.112 * cp.exp(17.67 * x / (x + 243.5))
    tv = T1 * (1.0 + 0.61 * qv)
    psfc = p1 * cp.exp(G * z1 / (RD * tv))
    snd = getattr(env, "sounding", None)
    hs = (float(snd.zsfc) if snd is not None else 0.0) + hg
    slp = psfc * cp.exp(G * hs / (RD * (tv + 0.00325 * hs))) / 100.0
    _, u0, v0 = low_wind(patch)
    z0 = ROUGHNESS
    fac = cp.clip(cp.log(10.0 / z0) / cp.log(cp.maximum(z1, 10.0) / z0), 0.4, 1.0)
    u10, v10 = (u0 + env.motion[0]) * fac, (v0 + env.motion[1]) * fac
    spd = cp.sqrt(u10 * u10 + v10 * v10)
    tke = getattr(st, "tke", None)
    sig = cp.sqrt(cp.maximum(tke[0], 0.0) * 2.0 / 3.0) * fac if tke is not None else 0.0
    gust = spd + cp.maximum(GUST_SIGMA * sig, GUST_MIN * spd)
    return {"t2m": t_c * 1.8 + 32.0, "td2m": td_c * 1.8 + 32.0,
            "rh2m": cp.minimum(100.0 * es(td_c) / es(t_c), 100.0), "mslp": slp, "u10": u10, "v10": v10,
            "wspd10": spd * MPH, "gust": gust * MPH}


def rain_rate(patch):
    """Surface precipitation rate (mm/s, i.e. kg/m2/s): the lowest level's precipitating condensate falling at the
    Kessler rain speed (Klemp & Wilhelmson 1978), on the device."""
    import cupy as cp
    from .forcing import precipitation
    st = patch.state
    q = precipitation(st, 1)
    if q is None:
        rate = cp.zeros((patch.rect.ny, patch.rect.nx), cp.float32)
    else:
        rq = cp.maximum(q[0], 0.0) / st.alt[0]                        # kg/m3
        rate = rq * 36.34 * (1.0e-3 * rq) ** 0.1364
    # a cumulus scheme's own rain (hurricane mode's Kain-Fritsch): gpuwm's persistent convective rate, mm/s
    cu = getattr(getattr(st, "physics", None), "cu_pratec", None)
    if cu is not None and cu.shape == rate.shape:
        rate = rate + cp.maximum(cu, 0.0).astype(rate.dtype, copy=False)
    return rate


def wind_at_height(patch, height=1000.0):
    """Cell-centred, ground-relative horizontal winds, interpolated on mass heights."""
    env, st = patch.env, patch.state
    zh = env.z_h
    k = int(np.clip(np.searchsorted(zh, height) - 1, 0, len(zh) - 2))
    weight = float(np.clip((height - zh[k]) / (zh[k + 1] - zh[k]), 0.0, 1.0))
    u = (0.5 * (st.u[k, :, 1:] + st.u[k, :, :-1]) * (1 - weight)
         + 0.5 * (st.u[k + 1, :, 1:] + st.u[k + 1, :, :-1]) * weight)
    v = (0.5 * (st.v[k, 1:, :] + st.v[k, :-1, :]) * (1 - weight)
         + 0.5 * (st.v[k + 1, 1:, :] + st.v[k + 1, :-1, :]) * weight)
    return u + env.motion[0], v + env.motion[1]


def swath_codes(patch):
    """One patch's part of the run-max swaths now: ({"uhtrack": codes, "windtrack": codes}, the
    2-5 km UH itself and the lowest-level wind, on the GPU)."""
    uh = updraft_helicity(patch)
    wind = low_wind(patch)[0]
    return _host_products({"uhtrack": _encode_device(uh, "uhtrack"),
                           "windtrack": _encode_device(wind, "windtrack")}), uh, wind


ECHO_TOP_DBZ = 18.0           # the NEXRAD echo-tops threshold (18.3 dBZ there)


def echo_tops(dbz, zh, thresh: float = ECHO_TOP_DBZ):
    """Echo tops: the height (m, the model levels' own) of the highest ``thresh`` dBZ in each column of
    ``dbz`` (nz, ny, nx) on the levels ``zh`` (nz), read between the top level that has it and the one
    above; and where a column has any: (top (ny, nx), has (ny, nx))."""
    import cupy as cp
    nz = dbz.shape[0]
    z = cp.asarray(np.asarray(zh, np.float32))
    echo = dbz >= thresh
    has = echo.any(axis=0)
    k = (nz - 1 - cp.argmax(echo[::-1], axis=0))[None]             # the highest level with echo
    ka = cp.minimum(k + 1, nz - 1)
    d0 = cp.take_along_axis(dbz, k, axis=0)[0]
    d1 = cp.maximum(cp.take_along_axis(dbz, ka, axis=0)[0], -30.0)  # no echo above: as -30, not the scheme's floor
    z0, z1 = z[k[0]], z[ka[0]]
    f = cp.clip((d0 - thresh) / cp.maximum(d0 - d1, 1e-3), 0.0, 1.0)
    return cp.where(has, z0 + f * (z1 - z0), 0.0), has


SIMVEL_MIN_DBZ = 5.0          # dBZ of 1 km reflectivity: the simulated velocity shows only where the echo is


INSTABILITY_PRODUCTS = ("sbcape", "mlcape", "srh3", "scp")
CAPE_TOP = 16000.0            # m: parcels are followed this high (above every equilibrium level)
CAPE_BLOCK = 2_000_000       # cells of a 3-D temporary at most (instability_products works by row blocks)
_MOIST = None                 # the pseudo-adiabats' table (_moist_table)


def _moist_table():
    """T (K) on the saturated pseudo-adiabats, by theta_e (230 .. 430 K, 0.5 K apart) and pressure (50 .. 1100 hPa,
    5 hPa apart), worked out once by sounding._moist_T (Bolton's theta_e held) and kept on the device: every
    column's parcel above its LCL is then a bilinear look-up, not an iteration."""
    global _MOIST
    if _MOIST is None:
        import cupy as cp
        from .sounding import _moist_T
        the = np.arange(230.0, 430.01, 0.5)
        pp = np.arange(5000.0, 110000.01, 500.0)
        TH, PP = np.meshgrid(the, pp, indexing="ij")
        T = _moist_T(TH.ravel(), PP.ravel(), np.full(TH.size, 280.0)).reshape(TH.shape)
        _MOIST = (cp.asarray(T, dtype=cp.float32), float(the[0]), 0.5, float(pp[0]), 500.0)
    return _MOIST


def _moist_lookup(the, p):
    import cupy as cp
    lut, t0, dt, p0, dp = _moist_table()
    fi = cp.clip((the - t0) / dt, 0.0, lut.shape[0] - 1.001)
    fj = cp.clip((p - p0) / dp, 0.0, lut.shape[1] - 1.001)
    i, j = fi.astype(cp.int32), fj.astype(cp.int32)
    a, b = fi - i, fj - j
    return ((lut[i, j] * (1 - b) + lut[i, j + 1] * b) * (1 - a)
            + (lut[i + 1, j] * (1 - b) + lut[i + 1, j + 1] * b) * a)


def _parcel_cape(p, tve, dz, live, p0, t0, q0):
    """CAPE (J/kg) of each column's parcel (p0, t0, q0: (ny, nx)), lifted dry-adiabatically to its LCL (Bolton
    1980) and pseudo-adiabatically above it; its virtual temperature against the air's (tve), its positive
    buoyancy summed over the levels ``live`` (at or above where it starts, below CAPE_TOP)."""
    import cupy as cp
    from .sounding import EPS, G, KAPPA, P0
    q0 = cp.maximum(q0, 1.0e-6)
    th0 = t0 * (P0 / p0) ** KAPPA
    e = cp.maximum(q0 * p0 / (EPS + q0), 1.0)
    tlcl = 2840.0 / (3.5 * cp.log(t0) - cp.log(e / 100.0) - 4.805) + 55.0
    plcl = P0 * (tlcl / th0) ** (1.0 / KAPPA)
    the = (t0 * (P0 / p0) ** (0.2854 * (1.0 - 0.28 * q0)) * cp.exp((3376.0 / tlcl - 2.54) * q0 * (1.0 + 0.81 * q0)))
    dry = p >= plcl
    tp = cp.where(dry, th0 * (p / P0) ** KAPPA, _moist_lookup(cp.broadcast_to(the, p.shape), p))
    es = 611.2 * cp.exp(17.67 * (tp - 273.15) / (tp - 29.65))
    es = cp.minimum(es, 0.5 * p)
    qp = cp.where(dry, q0, EPS * es / (p - es))
    tvp = tp * (1.0 + qp / EPS) / (1.0 + qp)
    b = G * (tvp - tve) / tve
    return cp.sum(cp.where(live & (b > 0.0), b * dz, 0.0), axis=0)


def instability_products(patch, want=lambda name: True) -> dict:
    """The severe-weather parameters of the run's own air, on the device, as the sounding's diagnostics work them
    out (sounding.diagnostics) but for every column: surface-based CAPE (the lowest level's parcel), mixed-layer
    CAPE (the lowest 100 hPa's mean theta and qv), 0-3 km storm-relative helicity about the run's storm motion
    (env.storm_motion, cyclonic positive), and the supercell composite parameter, Thompson et al.'s (MUCAPE/1000)
    (SRH 0-3/50)(0-6 km shear/20 m/s, 0 under 10, at most 1) with the most unstable parcel of the lowest 300 hPa."""
    import cupy as cp
    from .sounding import EPS, KAPPA, P0
    env, st = patch.env, patch.state
    zh, zw = np.asarray(env.z_h, dtype=np.float64), np.asarray(env.z_w, dtype=np.float64)
    nk = int(np.searchsorted(zh, CAPE_TOP))
    hg = ground_height(patch)
    squeeze = 1.0 - hg / float(zw[-1])                                   # terrain-following levels
    out = {}
    if want("sbcape") or want("mlcape") or want("scp"):
        ny, nx = st.p.shape[1:]
        cape = {k: cp.zeros((ny, nx), cp.float32) for k in ("sbcape", "mlcape", "mucape")
                if want(k if k != "mucape" else "scp")}
        dz_all = cp.asarray(np.diff(zw)[:nk], dtype=cp.float32)[:, None, None]
        kk = cp.arange(nk, dtype=cp.int32)[:, None, None]
        step = max(1, CAPE_BLOCK // max(nk * nx, 1))                    # rows a block: its 3-D temporaries stay small
        for j0 in range(0, ny, step):
            rows = slice(j0, min(ny, j0 + step))
            thb = st.thb[:nk, rows] if getattr(st, "thb", None) is not None and st.thb.ndim == 3                 else cp.asarray(env.base.thb[:nk], dtype=cp.float32)[:, None, None]
            p = st.p[:nk, rows]
            qv = cp.maximum(st.qv[:nk, rows], 0.0)
            th = thb + st.thp[:nk, rows]
            T = th * (p / P0) ** KAPPA
            tve = T * (1.0 + qv / EPS) / (1.0 + qv)
            dz = dz_all * (squeeze[rows] if getattr(squeeze, "ndim", 0) else squeeze)
            if "sbcape" in cape:
                cape["sbcape"][rows] = _parcel_cape(p, tve, dz, kk >= 0, p[0], T[0], qv[0])
            if "mlcape" in cape:
                w = (p >= p[0] - 10000.0) * dz
                w = w / w.sum(axis=0)
                th_ml, q_ml = (th * w).sum(axis=0), (qv * w).sum(axis=0)
                cape["mlcape"][rows] = _parcel_cape(p, tve, dz, kk >= 0, p[0], th_ml * (p[0] / P0) ** KAPPA, q_ml)
            if "mucape" in cape:
                r = cp.maximum(qv, 1.0e-10)
                e = r * p / (EPS + r)
                tl = 2840.0 / (3.5 * cp.log(T) - cp.log(e / 100.0) - 4.805) + 55.0
                the = T * (P0 / p) ** (0.2854 * (1.0 - 0.28 * r)) * cp.exp((3376.0 / tl - 2.54) * r * (1.0 + 0.81 * r))
                kmu = cp.argmax(cp.where(p >= p[0] - 30000.0, the, -1.0), axis=0)[None]
                pick = lambda a: cp.take_along_axis(a, kmu, axis=0)[0]
                cape["mucape"][rows] = _parcel_cape(p, tve, dz, kk >= kmu, pick(p), pick(T), pick(qv))
        out.update({k: v for k, v in cape.items() if k != "mucape"})
        mucape = cape.get("mucape")
    if want("srh3") or want("scp"):
        lowest = float(cp.min(squeeze)) if getattr(squeeze, "ndim", 0) else float(squeeze)
        k3 = int(np.searchsorted(zh, 3000.0 / max(lowest, 0.1))) + 1          # every column's 3 km AGL is below it
        u = 0.5 * (st.u[:k3, :, 1:] + st.u[:k3, :, :-1]) + env.motion[0] - env.storm_motion[0]
        v = 0.5 * (st.v[:k3, 1:, :] + st.v[:k3, :-1, :]) + env.motion[1] - env.storm_motion[1]
        top = cp.asarray(zh[1:k3], dtype=cp.float32)[:, None, None] * squeeze <= 3000.0
        srh = getattr(env, "cyc", 1.0) * cp.sum(cp.where(top, u[1:] * v[:-1] - u[:-1] * v[1:], 0.0), axis=0)
        if want("srh3"):
            out["srh3"] = srh
    if want("scp"):
        u6, v6 = wind_at_height(patch, 6000.0)
        _, u0, v0 = low_wind(patch)
        sh6 = cp.sqrt((u6 - u0 - env.motion[0]) ** 2 + (v6 - v0 - env.motion[1]) ** 2)
        shear = cp.where(sh6 >= 10.0, cp.minimum(sh6 / 20.0, 1.0), 0.0)
        out["scp"] = (mucape / 1000.0) * (srh / 50.0) * shear
    return out


def patch_products(patch, fields=None, *, proj=None, only=None) -> dict:
    """{name: uint8 (ny, nx)} for one patch.  ``fields`` (radar.PatchRadarFields)
    supplies the ArWen reflectivity if it is already computed; ``proj`` is the run's Lambert map (MRMS).
    ``only``: just these products (hurricane cheap mode, CHEAP_PRODUCTS), the others not computed; without
    ``fields`` their reflectivity is the scheme's own (radar.model_reflectivity), not the radars' fields.
    """
    import cupy as cp
    from .radar import PatchRadarFields, couplet_wind, model_reflectivity

    env, st = patch.env, patch.state
    want = (lambda name: True) if only is None else only.__contains__
    out = {}
    mrms = proj is not None and any(want(n) for n in ("mrmsref", "mrmsbase", "mrmsvel"))
    vel = want("simvel") or want("simsrv")
    if want("cref") or want("ref1km") or want("reflow") or want("etops") or vel or mrms:
        # the radars' fields: the echo with the tornadoes' debris balls (map_dbz), and their sub-grid winds
        if fields is None or fields.patch_id != patch.id or fields.nx != patch.rect.nx:
            fields = PatchRadarFields(patch) if only is None else None
        dbz = fields.map_dbz if fields is not None else model_reflectivity(patch)
        if want("cref"):
            composite = dbz.max(axis=0)
            out["cref"] = _encode_device(composite, "cref", composite > -30)
        zh = env.z_h
        k1 = int(np.clip(np.searchsorted(zh, 1000.0) - 1, 0, len(zh) - 2))
        t1 = float((1000.0 - zh[k1]) / (zh[k1 + 1] - zh[k1]))
        if want("ref1km") or vel:
            d1 = dbz[k1] * (1 - t1) + dbz[k1 + 1] * t1
        if want("ref1km"):
            out["ref1km"] = _encode_device(d1, "ref1km", d1 > -30)
        if vel:
            # the 1 km AGL ground-relative wind along the map's x, as a radar far to the west sees it: + (red) moving
            # right / east, - (green) moving left / west; only where the 1 km reflectivity has echo.  Storm-relative:
            # less the storm motion's x part (the radars' SRV's, env.storm_motion: Bunkers right mover).  A tornado
            # the grid cannot hold shows as the radars' couplet (radar.couplet_wind)
            u1, echo = wind_at_height(patch)[0], d1 >= SIMVEL_MIN_DBZ
            tor = couplet_wind(fields, k1, t1, 1000.0) if fields is not None else None
            if tor is not None:
                u1 = u1 + tor[0]
            if want("simvel"):
                out["simvel"] = _encode_device(u1, "simvel", echo)
            if want("simsrv"):
                out["simsrv"] = _encode_device(u1 - env.storm_motion[0], "simsrv", echo)
        if want("reflow"):
            out["reflow"] = _encode_device(dbz[0], "reflow", dbz[0] > -30)
        if want("etops"):
            top, has = echo_tops(dbz, zh)
            out["etops"] = _encode_device(top / 1000.0, "etops", has)
    if mrms:
        from . import mrms as M
        for name, (val, mask) in M.fields(patch, dbz, proj, {n for n in M.NAMES if want(n)}).items():
            out[name] = _encode_device(val, name, mask)
    if want("thp"):
        out["thp"] = _encode_device(st.thp[0], "thp")
    if want("wmax"):
        out["wmax"] = _encode_device(cp.maximum(st.w.max(axis=0), 0.0), "wmax")
    if want("uh25"):
        out["uh25"] = _encode_device(updraft_helicity(patch), "uh25")
    dx = env.grid.dx
    if want("wspd") or want("vort"):
        wspd, u0, v0 = low_wind(patch)
        if want("wspd"):
            out["wspd"] = _encode_device(wspd, "wspd")
    if want("wspd1km"):
        u1, v1 = wind_at_height(patch)
        out["wspd1km"] = _encode_device(cp.sqrt(u1 ** 2 + v1 ** 2), "wspd1km")
    if want("vort"):
        z0 = cp.gradient(v0, dx, axis=1) - cp.gradient(u0, dx, axis=0)
        out["vort"] = _encode_device(z0, "vort")
    if want("uh03"):
        out["uh03"] = _encode_device(cp.maximum(updraft_helicity_03(patch), 0.0), "uh03")
    if (getattr(st, "qv", None) is not None and getattr(st, "p", None) is not None
            and any(want(n) for n in SURFACE_PRODUCTS)):
        for name, val in surface_products(patch).items():
            if want(name):
                out[name] = _encode_device(val, name)
    if (getattr(st, "qv", None) is not None and getattr(st, "p", None) is not None
            and any(want(n) for n in INSTABILITY_PRODUCTS)):
        for name, val in instability_products(patch, want).items():
            out[name] = _encode_device(val, name)
    from . import hurricane
    # the simulated IR satellite in every run (its anvils, overshooting tops and cold rings), not only hurricanes
    if want("ir"):
        try:
            out["ir"] = _encode_device(hurricane.ir_brightness(patch), "ir")
        except Exception:                                # a state without what it needs: no IR, never no frame
            log.debug("no IR for patch %s", patch.id, exc_info=True)
    ocean = getattr(env, "ocean", None)
    if ocean is not None:
        if want("sst"):
            sst, water = ocean.maps(patch, env.clock)
            out["sst"] = _encode_device(sst - 273.15, "sst", water)
        if want("slp"):
            out["slp"] = _encode_device(hurricane.surface_pressure(env, st) / 100.0, "slp")
        if want("wind10"):
            out["wind10"] = _encode_device(hurricane.ten_metre_wind(env, st), "wind10")
    return _host_products(out)


def pack_frame_product(t: float, name: str, patches: list, codec=None) -> bytes:
    """Binary payload: u32 header length, JSON header, then each patch's codes.
    ``patches``: list of (rect_json, uint8 array); ``codec``: (scale, offset, units), else CODECS[name]'s."""
    import json
    header = {"t": t, "product": name, "codec": codec or CODECS[name][:3], "patches": []}
    blobs = []
    off = 0
    for meta, arr in patches:
        m = dict(meta)
        m["offset"] = off
        header["patches"].append(m)
        b = np.ascontiguousarray(arr).tobytes()
        blobs.append(b)
        off += len(b)
    hj = json.dumps(header).encode()
    pad = (-(4 + len(hj))) % 4
    return len(hj + b" " * pad).to_bytes(4, "little") + hj + b" " * pad + b"".join(blobs)


def compress(b: bytes) -> bytes:
    return zlib.compress(b, 1)
