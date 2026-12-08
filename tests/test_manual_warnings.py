"""Warnings drawn by hand (the Warnings tab, warnings_auto.add_manual): kept apart from the automatic ones, which never
change them; listed, drawn and in the placefile with the rest; they run out at their own time and can be deleted."""
import unittest
from types import SimpleNamespace

import numpy as np
from arhtmodelviewer import geo
from arhtmodelviewer.warnings_auto import WarningCenter, MANUAL

SQUARE = [[-10e3, -10e3], [10e3, -10e3], [10e3, 10e3], [-10e3, 10e3]]


def center(t=3600.0):
    notes = []
    sim = SimpleNamespace(settings={"seed": 5}, engine=SimpleNamespace(t=t, note=lambda *a: notes.append(a)),
                          env=SimpleNamespace(towns=np.empty((0, 3))), storm_scale=lambda x, y: 1.0)
    c = WarningCenter(sim)
    c.rm = (10.0, 5.0)
    return c, notes


class ManualWarningTests(unittest.TestCase):
    def test_every_product_the_page_offers_gives_its_own_code(self):
        c, _ = center()
        for code in MANUAL:
            with self.subTest(code):
                w = c.add_manual(code, SQUARE, 30, c.sim.engine.t, mph=70, hail=1.75)
                self.assertEqual(c.code(w), code)
                self.assertTrue(w["hazard"])

    def test_listed_with_the_automatic_ones_and_marked_drawn(self):
        c, notes = center()
        w = c.add_manual("TORP", SQUARE, 20, c.sim.engine.t)
        got = c.to_json()
        self.assertEqual([(g["id"], g["code"], g["manual"], g["active"]) for g in got], [(w["id"], "TORP", True, True)])
        self.assertEqual(got[0]["poly"][0], [-10.0, -10.0])                  # km, as the page draws them
        self.assertTrue(any("drawn by hand" in n[1] for n in notes))

    def test_runs_out_after_its_minutes(self):
        c, _ = center(t=1000.0)
        c.add_manual("SVR", SQUARE, 10, 1000.0)
        c.sim.engine.t = 1000.0 + 599.0
        self.assertTrue(c.to_json()[0]["active"])
        c.sim.engine.t = 1000.0 + 600.0
        self.assertFalse(c.to_json()[0]["active"])

    def test_deleted_drawn_or_automatic(self):
        c, _ = center()
        mine = c.add_manual("SVR", SQUARE, 30, c.sim.engine.t)
        auto = dict(id=99, kind="SPS", tags=[], storm=1, storms=[1], t0=0.0, t1=9e9, wall0=0.0, wall1=None,
                    active=True, poly=np.array(SQUARE), anchor=(0.0, 0.0), hazard="Gusty winds")
        c.items.append(auto)
        self.assertTrue(c.remove(mine["id"]))
        self.assertTrue(c.remove(99))
        self.assertFalse(c.remove(12345))
        self.assertEqual(c.to_json(), [])

    def test_the_automatic_warnings_never_take_a_drawn_one_over(self):
        c, _ = center()
        w = c.add_manual("SVR", SQUARE, 30, c.sim.engine.t)
        s = dict(storm=1, x=0.0, y=0.0, tx=0.0, ty=0.0, cx=0.0, cy=0.0, vx=10.0, vy=5.0, wind=30.0, hail=1.0, twind=0.0,
                 tornado=False, vrot=0.0, uh=0.0, w=40.0, age=1800.0, observed=False, sev_obs=False, report=None)
        c._carry_on("SVR", s, [], c.sim.engine.t, 0.0)          # a storm right inside it
        self.assertEqual((w["storms"], w["tags"], w["active"]), ([], [], True))

    def test_in_the_placefile_with_its_nws_text(self):
        proj = geo.Lambert(35.2, -97.6)
        c, _ = center()
        c.sim.proj = proj
        c.add_manual("TORE", SQUARE, 30, c.sim.engine.t, mph=80, hail=2.75)
        text = c.placefile(proj, 1779300000.0, 80.0)
        self.assertIn("TORNADO EMERGENCY", text)
        self.assertEqual(text.count("End:"), 2)                    # casing and colour line

    def test_bad_polygons_are_refused(self):
        c, _ = center()
        for poly in ([[0, 0], [1, 1]], [[0, 0], [10, 0], [0, 10]], [[0, 0], [np.nan, 0], [0, 1e4]]):
            with self.assertRaises(ValueError):
                c.add_manual("SVR", poly, 30, 0.0)
        with self.assertRaises(ValueError):
            c.add_manual("XYZ", SQUARE, 30, 0.0)


if __name__ == "__main__":
    unittest.main()
