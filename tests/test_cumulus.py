"""The built-in core runs no cumulus scheme on any grid; only the physics suites that carry Kain-Fritsch
(Morrison, NSSL2) run it, on grids of 3 km and coarser.  The page offers no cumulus setting."""
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

try:
    import gpuwm  # noqa: F401
    HAVE_GPUWM = True
except ImportError:
    HAVE_GPUWM = False


@unittest.skipUnless(HAVE_GPUWM, "needs ArWen (gpuwm)")
class NoCumulusTests(unittest.TestCase):
    def test_only_kain_fritsch_suites_run_it_and_only_on_coarse_grids(self):
        from arhtmodelviewer import sounding as snd
        from arhtmodelviewer.environment import Environment, GRID_PRESETS, PhysicsOptions, physics_suites
        sounding = snd.weisman_klemp()
        kf = "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1"
        self.assertIn(kf, {s["id"] for s in physics_suites()})
        for suite, grid, want in (("", "12km", 0), ("", "5km", 0), ("", "1km", 0),
                                  (kf, "12km", 1), (kf, "5km", 1), (kf, "1km", 0)):
            with self.subTest(suite=suite or "built-in", grid=grid):
                env = Environment(sounding, GRID_PRESETS[grid], PhysicsOptions(suite=suite))
                self.assertEqual(env.run_config(48, 48).cu_physics, want)


class NoCumulusSettingTests(unittest.TestCase):
    def test_the_page_offers_no_cumulus_setting(self):
        html = (PROJECT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("hurCumulus", html)


if __name__ == "__main__":
    unittest.main()
