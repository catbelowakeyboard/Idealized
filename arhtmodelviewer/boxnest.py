"""Fixed nests: finer grids of 1, 2 or 3 km on rectangles drawn on the map, fixed to the domain.

Each box is a pinned chain of nests (nest.Nests with max_nests 0, only the pins), as the hurricane nests are
(eyenest.py): as many levels as it takes from the run's grid to the spacing asked (each 2-4x finer), the finest the
box drawn, each level out eyenest.OUT x its next one in.  A box is kept where it was drawn relative to the domain:
a fixed-size domain's patch (when the patch shifts or the grid moves, the box goes with it), else the grid itself
(which moves with the grid motion).  All the boxes share one spacing; a new spacing builds them all again."""
from __future__ import annotations

from .eyenest import OUT, plan

PIN = "box"
DX_CHOICES = (1000.0, 2000.0, 3000.0)   # m: the spacings offered (the nests keep the run's vertical levels and mixing)
SIDE_CELLS = 8                     # the smallest box side, in the nest's own cells
BOXES_MAX = 6


def spacing(dx: float) -> float:
    """The offered spacing (DX_CHOICES) nearest to ``dx`` m."""
    return min(DX_CHOICES, key=lambda c: abs(c - float(dx)))


class BoxNests:
    def __init__(self, eng, dx: float):
        from .nest import Nests
        if eng.tornado is not None:
            raise ValueError("remove the tornado zoom first: fixed nests would be the levels it sits in")
        if eng.cyc_nests is not None:
            raise ValueError("turn the hurricane nests off first (Tropics tab): a run has one chain of nests")
        if eng.nests is not None:
            raise ValueError("this run has refinement nests on its storms (Domain tab, Refinement): fixed nests "
                             "need a run without them")
        self.eng = eng
        g = eng.env.grid
        self.want_dx = spacing(dx)
        if self.want_dx > g.dx / 2.0:
            raise ValueError(f"a {self.want_dx / 1000:g} km fixed nest needs a run grid of at least "
                             f"{2 * self.want_dx / 1000:g} km (this run's is {g.label}): pick a finer nest spacing")
        self.ratios = plan(g.dx, self.want_dx) or [2]
        self.dxs = []
        d = g.dx
        for r in self.ratios:
            d /= r
            self.dxs.append(d)
        self.levels = []
        last = None
        for r in self.ratios:
            lvl = Nests(eng, r, 40.0, 0, parent=last)
            lvl.replace_pin = 0.02                    # fixed: back on its spot as soon as the domain moves it
            if last is None:
                eng.nests = lvl
            else:
                last.inner = lvl
            self.levels.append(lvl)
            last = lvl
        self.boxes: dict = {}                         # key -> (x, y off the anchor, w, h) m of the finest box
        self._kind = None                             # what the anchor was ("patch" / "grid") when last measured
        self._next = 1
        steps = " -> ".join(f"{q:.0f} m" for q in [g.dx] + self.dxs)
        eng.note("nest", f"fixed nests: {steps} (each level out {OUT:g}x the next)")

    @property
    def dx(self) -> float:
        return self.dxs[-1]

    def anchor(self) -> tuple[float, float]:
        """The ground point (m) the boxes are fixed to: a fixed-size domain's patch's corner, else the grid's origin.
        A run's boxes are drawn before its domain patch exists (Simulation.build): when the anchor turns from the grid
        to the patch, the boxes' offsets are moved by the difference, so they stay where they were drawn."""
        eng = self.eng
        ox, oy = eng.env.offset
        kind, (ax, ay) = "grid", (ox, oy)
        if eng.fixed and eng.patches:
            r, dx = eng.patches[0].rect, eng.env.grid.dx
            kind, (ax, ay) = "patch", (ox + r.i0 * dx, oy + r.j0 * dx)
        if self._kind is not None and kind != self._kind:
            bx, by = (ox, oy) if self._kind == "grid" else self._last     # the old anchor (now, or last seen)
            self.boxes = {k: (x + bx - ax, y + by - ay, w, h) for k, (x, y, w, h) in self.boxes.items()}
        self._kind, self._last = kind, (ax, ay)
        return ax, ay

    def _bytes(self, w: float, h: float) -> float:
        per, nz = self.eng.nest_cell_bytes(), len(self.eng.env.z_h)
        n, total, pdx = len(self.ratios), 0.0, self.eng.env.grid.dx
        for k, (r, d) in enumerate(zip(self.ratios, self.dxs)):
            s = OUT ** (n - 1 - k)
            cx = max(8, -(-int(round(w * s / pdx)) // 4) * 4)
            cy = max(8, -(-int(round(h * s / pdx)) // 4) * 4)
            total += cx * r * cy * r * nz * per
            pdx = d
        return total

    def add(self, x0: float, y0: float, x1: float, y1: float) -> str:
        """A box over ground x0..x1, y0..y1 (m), fixed to the domain where it is now; its key."""
        if len(self.boxes) >= BOXES_MAX:
            raise ValueError(f"already {BOXES_MAX} fixed nests: remove one first")
        w, h = abs(x1 - x0), abs(y1 - y0)
        side = SIDE_CELLS * self.dx
        if min(w, h) < side:
            raise ValueError(f"draw a bigger box: at least {side / 1000:.0f} km a side for {self.dx / 1000:.3g} km cells")
        room = self.eng.gpu_room()
        need = self._bytes(w, h)
        if need > room:
            raise ValueError(f"a {w / 1000:.0f} x {h / 1000:.0f} km box of {self.dx:.0f} m does not fit in the GPU "
                             f"memory left ({need / 2**30:.1f} GB needed, {room / 2**30:.1f} GB free): draw a smaller "
                             "box or ask for a coarser spacing")
        ax, ay = self.anchor()
        key = f"{PIN}{self._next}"
        self._next += 1
        self.boxes[key] = (0.5 * (x0 + x1) - ax, 0.5 * (y0 + y1) - ay, w, h)
        self.update()
        self.eng.note("nest", f"fixed nest {key[len(PIN):]}: {w / 1000:.0f} x {h / 1000:.0f} km of {self.dx:.0f} m, "
                              "fixed to the domain")
        return key

    def remove(self, key: str) -> bool:
        if self.boxes.pop(key, None) is None:
            return False
        self.update()
        return True

    def update(self) -> None:
        """Every level's pins onto the boxes where the domain is now (the engine calls it before each nest manage)."""
        ax, ay = self.anchor()
        n = len(self.levels)
        for k, lvl in enumerate(self.levels):
            s = OUT ** (n - 1 - k)
            for key in [key for key in lvl.pins if key not in self.boxes]:
                lvl.pins.pop(key)
            for key, (x, y, w, h) in self.boxes.items():
                lvl.pins[key] = (ax + x, ay + y, w * s, h * s)
        if self.eng.nests is not None:
            self.eng.nests.manage_pins()

    def clear(self) -> None:
        self.boxes.clear()
        for lvl in self.levels:
            lvl.pins.clear()
        for lvl in reversed(self.levels):
            lvl.clear("the fixed nests were removed")
        if self.eng.nests is self.levels[0]:
            self.eng.nests = None
        self.eng.note("nest", "fixed nests removed")

    def to_json(self) -> dict:
        ax, ay = self.anchor()
        return {"dx": self.dx, "ask_dx": self.want_dx, "levels": [round(q, 1) for q in self.dxs],
                "boxes": [{"key": k, "x0": ax + x - w / 2, "y0": ay + y - h / 2, "x1": ax + x + w / 2,
                           "y1": ay + y + h / 2} for k, (x, y, w, h) in self.boxes.items()]}
