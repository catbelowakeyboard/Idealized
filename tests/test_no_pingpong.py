"""A patch at its size limit with storms wider than it (a long squall line) must not ping-pong a block back and
forth (engine._reverses, FLIP_HOLD): each move chopped the storms at one edge, then the other."""
import unittest
from types import SimpleNamespace

from arhtmodelviewer import engine as E
from arhtmodelviewer.patch import Rect


def _engine(t, main):
    eng = E.Engine.__new__(E.Engine)
    eng.t, eng.trigger = t, 8
    eng._main_updraft = lambda p: main
    return eng


class NoPingPongTest(unittest.TestCase):
    def setUp(self):
        # moved a block north (j0 -80 -> -64) at t = 1000 s
        self.p = SimpleNamespace(rect=Rect(-208, -64, 224, 224), prev_rect=Rect(-208, -80, 224, 224), moved_at=1000.0)
        self.back = Rect(-208, -80, 224, 224)
        self.on = Rect(-208, -48, 224, 224)
        self.inside = Rect(-120, 40, 20, 20)            # the strongest storm, well inside

    def test_moving_back_is_held_while_the_strongest_storm_is_inside(self):
        eng = _engine(1180.0, self.inside)
        self.assertTrue(eng._reverses(self.p, self.back))
        self.assertFalse(eng._reverses(self.p, self.on))           # on the same way: allowed

    def test_it_may_go_back_once_the_hold_is_over_or_the_strongest_storm_is_leaving(self):
        self.assertFalse(_engine(1000.0 + E.FLIP_HOLD + 1, self.inside)._reverses(self.p, self.back))
        leaving = Rect(-120, -64, 20, 20)                         # at the south edge
        self.assertFalse(_engine(1180.0, leaving)._reverses(self.p, self.back))
        self.assertFalse(_engine(1180.0, None)._reverses(self.p, self.back))


if __name__ == "__main__":
    unittest.main()
