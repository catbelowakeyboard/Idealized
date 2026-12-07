"""Hurricane mode's cumulus scheme (Tropics tab, hurricane "cumulus"): Kain-Fritsch on the storm patches of grids
coarser than 3 km only, never on the periodic reference / spin-up columns, and gpuwm takes the configuration (no PBL
scheme or surface stack needed).  The page offers exactly the schemes the server runs."""
import re
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

try:
    import gpuwm  # noqa: F401
    HAVE_GPUWM = True
except ImportError:
    HAVE_GPUWM = False


@unittest.skipUnless(HAVE_GPUWM, "needs ArWen (gpuwm)")
class CumulusConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from arhtmodelviewer import sounding as snd
        cls.snd = snd.weisman_klemp()

    def env(self, grid, cu):
        from arhtmodelviewer.environment import Environment, GRID_PRESETS, PhysicsOptions
        return Environment(self.snd, GRID_PRESETS[grid], PhysicsOptions(cu_physics=cu))

    def test_kain_fritsch_runs_on_the_patches_of_coarse_grids(self):
        for grid in ("12km", "9km", "5km"):
            with self.subTest(grid):
                env = self.env(grid, 1)
                cfg = env.run_config(48, 48)
                self.assertEqual(cfg.cu_physics, 1)
                self.assertEqual(cfg.bl_pbl_physics, 0, "the built-in core has no PBL scheme")
                self.assertTrue(env.needs_driver(cfg), "the scheme lives in gpuwm's physics driver")

    def test_three_km_and_finer_resolve_the_convection_themselves(self):
        for grid in ("3km", "1km"):
            with self.subTest(grid):
                env = self.env(grid, 1)
                cfg = env.run_config(48, 48)
                self.assertEqual(cfg.cu_physics, 0)
                self.assertFalse(env.needs_driver(cfg))

    def test_the_reference_column_stays_the_undisturbed_environment(self):
        cfg = self.env("12km", 1).run_config(16, 16, bc="periodic")
        self.assertEqual(cfg.cu_physics, 0)

    def test_off_by_default_and_for_unknown_schemes(self):
        self.assertEqual(self.env("12km", 0).run_config(48, 48).cu_physics, 0)
        self.assertEqual(self.env("12km", 3).run_config(48, 48).cu_physics, 0, "Grell-Freitas needs a PBL scheme")


class CumulusSettingsTests(unittest.TestCase):
    def test_the_page_offers_the_schemes_the_server_runs(self):
        html = (PROJECT / "web" / "index.html").read_text(encoding="utf-8")
        sel = re.search(r'<select id="hurCumulus">(.*?)</select>', html, re.S)
        self.assertIsNotNone(sel, "the Tropics tab's cumulus selector")
        offered = {int(v) for v in re.findall(r'<option value="(\d+)"', sel.group(1))}
        src = (PROJECT / "arhtmodelviewer" / "environment.py").read_text(encoding="utf-8")
        table = re.search(r"^CUMULUS = \{(.*?)\}", src, re.M)
        self.assertIsNotNone(table)
        server = {int(k) for k in re.findall(r"(\d+):", table.group(1))}
        self.assertEqual(offered, server)

    def test_off_in_the_default_settings(self):
        src = (PROJECT / "arhtmodelviewer" / "sim.py").read_text(encoding="utf-8")
        self.assertRegex(src, r'"hurricane": \{[^}]*"cumulus": 0')


if __name__ == "__main__":
    unittest.main()
