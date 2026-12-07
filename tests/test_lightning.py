import re
import unittest
from unittest.mock import patch

from arhtmodelviewer import geo, lightning as L


class LightningTests(unittest.TestCase):
    def test_strikes_of_the_last_10_minutes_with_placefilenation_icons_by_age(self):
        log = L.LightningLog(seed=4)
        cells = {"cells": [[10.0, 20.0, 0.5, 6000, 14000]]}            # 0.5 flashes/s in one column
        with patch.object(L, "flash_rates", lambda sim, box: cells):
            for t in range(0, 4800, 60):
                log.step(None, float(t))
        self.assertGreater(len(log.t), 30)
        self.assertEqual(L.KEEP, 600.0)
        self.assertGreaterEqual(log.t.min(), 4740.0 - L.KEEP - 1.0)       # the last 10 minutes only
        text = log.placefile(geo.Lambert(35.2, -97.6), 4740.0)
        self.assertIn("IconFile: 1,30,30,15,15,http://placefilenation.com/Placefiles/images/strikes.png", text)
        icons = re.findall(r"^Icon: [-\d.]+,[-\d.]+,0,1,(\d+),Strike within last (\d+) min$", text, re.M)
        self.assertEqual(len(icons), len(log.t))
        self.assertEqual({(i, m) for i, m in icons}, {("12", "3"), ("23", "6"), ("34", "10")})
        self.assertEqual([i for i, _ in icons], sorted((i for i, _ in icons), key=lambda i: -int(i)))   # newest on top

    def test_a_coarse_grid_spreads_its_strikes_over_each_cell(self):
        # 3 km cells: the strikes fill the cell (and a little past it), not a cluster at its centre
        log = L.LightningLog(seed=1)
        with patch.object(L, "flash_rates", lambda sim, box: {"cells": [[30.0, 30.0, 40.0, 6000, 14000, 3.0]]}):
            for t in range(0, 600, 60):
                log.step(None, float(t))
        dx, dy = log.x - 30000.0, log.y - 30000.0
        self.assertGreater(len(dx), 1000)
        self.assertGreater(min(dx.std(), dy.std()), 1000.0)          # ~1.25 km: an even 3 km and a 0.9 km blur
        self.assertLess((abs(dx) < 500).mean(), 0.4)
        self.assertGreater((abs(dx) > 1500).mean(), 0.05)             # past the cell's edges: no lines between cells

    def test_a_rolled_back_run_starts_again_and_no_run_gives_an_empty_file(self):
        log = L.LightningLog()
        with patch.object(L, "flash_rates", lambda sim, box: {"cells": [[0.0, 0.0, 1.0, 0, 0]]}):
            log.step(None, 600.0); log.step(None, 660.0)
            self.assertTrue(len(log.t))
            log.step(None, 60.0)
        self.assertTrue((log.t <= 60.0).all())
        self.assertNotIn("Icon:", L.empty_placefile())


if __name__ == "__main__":
    unittest.main()
