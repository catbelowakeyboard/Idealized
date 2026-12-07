"""Cloud-to-ground lightning over the last 10 minutes, for GR2Analyst / Supercell-Wx (/poll/lightning.txt).

Every EVERY model seconds the storms' flash rates (flash_rates: McCaul et al. 2009, from each column's graupel
flux and ice) give each column a Poisson number of flashes over the interval, CG_SHARE of them to the ground, each at
a random moment of it and a random spot of its column: anywhere in the cell and a little past its edges (a
grid's worth of strikes at the cell centres showed the grid on coarse runs).  The strikes of the last KEEP model
seconds are kept and drawn with PlacefileNation's strike icons (ICON_URL), one per 200 s of age (newest 12, then
23, then 34), each with "Strike within last 3 min" (6, 10) on hover.
"""
from __future__ import annotations

import numpy as np

EVERY = 60.0            # s of model time between draws
KEEP = 600.0            # s: strikes older than this drop off (10 minutes)
CG_SHARE = 0.25         # of all flashes, those that reach the ground (IC:CG about 3:1 in severe storms)
SPOT = 1000.0           # m: the least spread of a column's strikes (fine grids; else its cell's size)
BLUR = 0.3              # of that: a gaussian spread on top of the even one, so the cells' edges do not show
MAX_STRIKES = 30000     # the newest kept beyond that
ICON_URL = "http://placefilenation.com/Placefiles/images/strikes.png"
BINS = ((200.0, 12, "Strike within last 3 min"), (400.0, 23, "Strike within last 6 min"),
        (600.0, 34, "Strike within last 10 min"))
WHOLE = (-1e7, -1e7, 1e7, 1e7)       # km: every patch of the run


# McCaul et al. (2009, Wea. Forecasting 24, 709-729): the total flash rate density from the model's own fields, per
# column of each storm patch (the parent grids; the nests are too small a share of a storm to matter):
#   F1 = 0.042 w qg   at the -15 C level (w m/s, graupel + hail g/kg)  -- the graupel flux, the storm's charging
#   F2 = 0.20 VII     (vertically integrated ice: graupel, hail, snow and cloud ice, kg/m2) -- its anvil's spread
#   F  = 0.95 F1 + 0.05 F2   flashes per km2 per 5 min
# LightningLog draws flashes at these rates (a Poisson process in each column), CG_SHARE of them to the ground.
LTG_MIN = 0.02          # flashes per km2 per 5 min: weaker columns left out
LTG_MAX = 3000          # columns sent at most (the strongest)


def flash_rates(sim, box_km) -> dict:
    """{"t", "cells": [[x km, y km, flashes/s, z of -15 C m, z of the cloud top m, the cell's size km], ...],
    "total": flashes/s} in the box (world km).  Caller holds sim.lock."""
    import cupy as cp
    x0, y0, x1, y1 = (float(v) * 1000.0 for v in box_km)
    eng = sim.engine
    cells, total = [], 0.0
    for p in list(eng.patches):
        st, env = p.state, p.env
        if st is None or getattr(st, "w", None) is None:
            continue
        dx = float(env.grid.dx)
        px0, py0, nx, ny = p.world_x0(), p.world_y0(), p.rect.nx, p.rect.ny
        if px0 > x1 or py0 > y1 or px0 + nx * dx < x0 or py0 + ny * dx < y0:
            continue
        nz = len(env.z_h)
        zh = cp.asarray(np.asarray(env.z_h, np.float32))
        zw = np.asarray(env.z_w, np.float32)
        dz = cp.asarray(zw[1:nz + 1] - zw[:nz])[:, None, None]
        thb = st.thb if getattr(st, "thb", None) is not None and st.thb.ndim == 3 else \
            cp.asarray(np.asarray(env.base.thb, np.float32)[:nz])[:, None, None]
        pr = st.p[:nz]
        T = (st.thp[:nz] + thb) * (pr / 1e5) ** 0.2857
        rho = pr / (287.04 * T)
        rimed = None
        for name in ("qg", "qh"):
            a = getattr(st, name, None)
            if a is not None:
                rimed = a[:nz] if rimed is None else rimed + a[:nz]
        if rimed is None:
            continue                                   # a warm-rain scheme: no graupel, no charging
        ice = rimed
        for name in ("qi", "qs"):
            a = getattr(st, name, None)
            if a is not None:
                ice = ice + a[:nz]
        vii = (rho * ice * dz).sum(axis=0)
        cold = T <= 258.15
        has = cold.any(axis=0)
        k = cp.argmax(cold, axis=0)
        w = 0.5 * (st.w[:nz] + st.w[1:nz + 1])
        wk = cp.take_along_axis(w, k[None], axis=0)[0]
        gk = cp.take_along_axis(rimed, k[None], axis=0)[0] * 1000.0
        F = 0.95 * 0.042 * cp.maximum(wk, 0.0) * gk + 0.05 * 0.20 * vii
        F = cp.where(has, F, 0.0)
        cloud = ice >= 1e-5
        top = cp.where(cloud.any(axis=0), zh[nz - 1 - cp.argmax(cloud[::-1], axis=0)], 0.0)
        jj, ii = cp.nonzero(F >= LTG_MIN)
        if jj.size == 0:
            continue
        xs = px0 + (ii.astype(cp.float64) + 0.5) * dx
        ys = py0 + (jj.astype(cp.float64) + 0.5) * dx
        inb = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
        rate = F[jj, ii] * (dx / 1000.0) ** 2 / 300.0
        z15 = zh[k[jj, ii]]
        tp = top[jj, ii]
        a = cp.asnumpy(cp.stack([xs / 1000.0, ys / 1000.0, rate, z15, tp, cp.full_like(xs, dx / 1000.0)])[:, inb]).T
        total += float(a[:, 2].sum()) if a.size else 0.0
        cells.extend(a.tolist())
    if len(cells) > LTG_MAX:
        cells.sort(key=lambda c: -c[2])
        cells = cells[:LTG_MAX]
    out = [[round(c[0], 3), round(c[1], 3), round(c[2], 5), round(c[3]), round(c[4])] for c in cells]
    return {"t": float(eng.t), "cells": out, "total": round(total, 4)}


class LightningLog:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(int(seed) * 7919 + 11)
        self.t = np.zeros(0)
        self.x = np.zeros(0)
        self.y = np.zeros(0)
        self.last = None

    def reset(self) -> None:
        self.t, self.x, self.y, self.last = np.zeros(0), np.zeros(0), np.zeros(0), None

    def step(self, sim, t: float) -> None:
        """Draw the strikes since the last draw (a rolled-back run starts again).  Caller holds sim.lock."""
        if self.last is not None and t < self.last - 1.0:
            self.reset()
        if self.last is not None and t - self.last < EVERY:
            return
        dt = EVERY if self.last is None else t - self.last
        self.last = t
        cells = flash_rates(sim, WHOLE)["cells"]
        if cells:
            c = np.asarray(cells, dtype=float)
            n = self.rng.poisson(np.maximum(c[:, 2], 0.0) * dt * CG_SHARE)
            k = np.repeat(np.arange(len(c)), n)
            if len(k):
                size = np.maximum(c[k, 5] * 1000.0 if c.shape[1] > 5 else 0.0, SPOT)
                spot = lambda: size * (self.rng.uniform(-0.5, 0.5, len(k)) + BLUR * self.rng.standard_normal(len(k)))
                self.t = np.concatenate([self.t, t - dt * self.rng.random(len(k))])
                self.x = np.concatenate([self.x, c[k, 0] * 1000.0 + spot()])
                self.y = np.concatenate([self.y, c[k, 1] * 1000.0 + spot()])
        keep = self.t >= t - KEEP
        if keep.sum() > MAX_STRIKES:
            keep &= self.t >= np.sort(self.t)[-MAX_STRIKES]
        self.t, self.x, self.y = self.t[keep], self.x[keep], self.y[keep]

    def placefile(self, proj, now: float, refresh: int = 15) -> str:
        """The strikes of the last 10 minutes of model time ``now``, oldest first (the newest drawn on top)."""
        lines = ["Title: 10 Min Lightning", f"RefreshSeconds: {int(refresh)}", 'Font: 1, 12, 1, "Arial"',
                 f"IconFile: 1,30,30,15,15,{ICON_URL}"]
        if proj is not None and len(self.t):
            age = now - self.t
            ok = (age >= -1.0) & (age <= KEEP)
            la, lo = (np.ravel(v) for v in proj.inv(self.x[ok], self.y[ok]))
            age = age[ok]
            lows = [-np.inf] + [b[0] for b in BINS[:-1]]
            for (lim, icon, text), low in reversed(list(zip(BINS, lows))):
                sel = (age > low) & (age <= lim)
                lines += [f"Icon: {a:.5f},{b:.5f},0,1,{icon},{text}" for a, b in zip(la[sel], lo[sel])]
        return "\n".join(lines) + "\n"


def empty_placefile() -> str:
    return LightningLog().placefile(None, 0.0)
