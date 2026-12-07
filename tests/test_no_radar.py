"""Idealized is a WRF-style viewer: no radar sites, no DOWs (sim.RADARS), no Radar tab, no radar group in the
Maps menu; the placefiles, warning colours and phone remote moved to Settings."""
import unittest
from pathlib import Path

from arhtmodelviewer import sim as S

PROJECT = Path(__file__).resolve().parents[1]


class NoRadarTest(unittest.TestCase):
    def test_no_radar_by_default_and_none_can_be_added(self):
        self.assertFalse(S.RADARS)
        self.assertEqual(S.DEFAULT_SETTINGS["radars"], [])
        sim = S.Simulation.__new__(S.Simulation)
        for kw in ({"icao": "KTLX"}, {"icao": "DOW7", "kind": "dow", "lat": 35.0, "lon": -97.0}):
            with self.assertRaises(ValueError):
                sim._add_radar(kw)

    def test_the_page_has_no_radar_tab_and_keeps_the_placefiles_in_settings(self):
        html = (PROJECT / "web/index.html").read_text(encoding="utf-8")
        self.assertNotIn('data-tab="radars"', html)
        self.assertNotIn('id="tab-radars"', html)
        settings = html[html.index('<section id="tab-settings"'):]
        settings = settings[:settings.index("</section>")]
        for el in ("placeLightning", "placeWarn", "placeMetar", "warnColors", "rmWatch"):
            self.assertIn(f'id="{el}"', settings)
        menu = (PROJECT / "web/js/forecast.js").read_text(encoding="utf-8")
        self.assertNotIn("'Radar products'", menu)


if __name__ == "__main__":
    unittest.main()
