import unittest
from types import SimpleNamespace

import cupy as cp
import numpy as np

from arhtmodelviewer import radar


def fields_with_tornado(aw=1.0, spin=40.0):
    """A 1 km patch, 20 x 20 cells, one sub-grid tornado at its centre (cyclonic) and no model vortex."""
    f = SimpleNamespace(x0=0.0, y0=0.0, nx=20, ny=20, dx=1000.0)
    core = 300.0
    f.tornadoes = cp.asarray([[10000.0, 10000.0, spin, core, 4000.0, 2500.0, aw]], dtype=cp.float32)
    f.tornado_winds = cp.zeros((1, 6, radar.TORNADO_RADII), cp.float32)
    return f


class CoupletTests(unittest.TestCase):
    def test_a_cyclonic_couplet_on_the_east_west_velocity(self):
        du, dv = (cp.asnumpy(a) for a in radar.couplet_wind(fields_with_tornado(), 2, 0.5, 1000.0))
        # counter-clockwise: north of it the air moves west (green), south of it east (red)
        self.assertLess(du[11, 10], -5.0)
        self.assertGreater(du[8, 9], 5.0)
        self.assertGreater(dv[10, 11], 5.0, 'east of it, north')
        self.assertEqual(float(np.abs(du[:, :4]).max()), 0.0, 'nothing past its reach')

    def test_none_without_tornadoes_and_nothing_before_it_grows_in(self):
        f = fields_with_tornado()
        f.tornadoes = None
        self.assertIsNone(radar.couplet_wind(f, 2, 0.5, 1000.0))
        du, dv = radar.couplet_wind(fields_with_tornado(aw=0.0), 2, 0.5, 1000.0)
        self.assertEqual(float(cp.abs(du).max()), 0.0)


class DebrisFadeTests(unittest.TestCase):
    def strength(self, wind):
        return (wind - radar.DEBRIS_V0) / (radar.DEBRIS_V1 - radar.DEBRIS_V0)

    def test_the_ball_fades_below_the_strong_threshold_instead_of_going_at_once(self):
        at = lambda w: radar.debris_fade(SimpleNamespace(s=0.0, a=self.strength(w)))    # noqa: E731
        self.assertEqual(at(radar.DEBRIS_STRONG), 1.0)
        self.assertEqual(at(70.0), 1.0)
        self.assertTrue(0.0 < at(radar.DEBRIS_STRONG - 2.0) < 1.0, 'just under the threshold: part of it')
        self.assertLess(at(radar.DEBRIS_STRONG - 4.0), at(radar.DEBRIS_STRONG - 2.0))
        self.assertEqual(at(radar.DEBRIS_V0), 0.0)


if __name__ == '__main__':
    unittest.main()
