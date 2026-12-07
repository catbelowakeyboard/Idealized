"""The gridded severe-weather maps (products.instability_products) against the sounding's own diagnostics."""
import unittest
from types import SimpleNamespace

import cupy as cp
import numpy as np

from arhtmodelviewer import products, sounding as snd


def uniform_patch(s, ny=3, nx=4, dz=100.0, motion=(4.0, 2.0)):
    """A patch whose every column is the sounding s, on levels dz apart (theta in thb, no perturbation)."""
    zw = np.arange(0.0, 18000.0 + 1.0, dz)
    zh = 0.5 * (zw[1:] + zw[:-1])
    zagl = s.agl()
    col = lambda a: cp.asarray(np.broadcast_to(a[:, None, None], (zh.size, ny, nx)).astype("f"))
    p = np.exp(np.interp(zh, zagl, np.log(s.p)))
    T = np.interp(zh, zagl, s.T)
    qv = np.exp(np.interp(zh, zagl, np.log(np.maximum(s.qv, 1e-8))))
    u, v = np.interp(zh, zagl, s.u) - motion[0], np.interp(zh, zagl, s.v) - motion[1]
    st = SimpleNamespace(p=col(p), thb=col(T * (snd.P0 / p) ** snd.KAPPA), thp=col(0.0 * zh), qv=col(qv),
                         u=cp.asarray(np.broadcast_to(u[:, None, None], (zh.size, ny, nx + 1)).astype("f")),
                         v=cp.asarray(np.broadcast_to(v[:, None, None], (zh.size, ny + 1, nx)).astype("f")))
    d = snd.diagnostics(s)
    env = SimpleNamespace(z_h=zh, z_w=zw, motion=motion, storm_motion=tuple(d["rm"]), cyc=1.0)
    return SimpleNamespace(state=st, env=env, rect=SimpleNamespace(nx=nx, ny=ny)), d


class InstabilityTests(unittest.TestCase):
    def test_the_maps_match_the_soundings_diagnostics_in_a_uniform_run(self):
        for s in (snd.weisman_klemp(), snd.weisman_klemp(theta_sfc=302.0, qv0=16.0, shear_ms=25.0)):
            patch, d = uniform_patch(s)
            got = {k: cp.asnumpy(v) for k, v in products.instability_products(patch).items()}
            for k, ref, tol in (("sbcape", d["sbcape"], 0.08), ("mlcape", d["mlcape"], 0.08),
                                ("srh3", d["srh3"], 0.08), ("scp", d["scp"], 0.12)):
                with self.subTest(sounding=s.title, product=k):
                    self.assertTrue(np.allclose(got[k], got[k].flat[0]), "uniform air, uniform map")
                    self.assertAlmostEqual(float(got[k].flat[0]), ref, delta=tol * abs(ref) + 1.0)

    def test_the_pseudo_adiabat_table_matches_the_iteration(self):
        rng = np.random.default_rng(5)
        the, p = rng.uniform(300, 380, 400), rng.uniform(15000, 100000, 400)
        ref = snd._moist_T(the, p, np.full(400, 280.0))
        got = cp.asnumpy(products._moist_lookup(cp.asarray(the, dtype=cp.float32), cp.asarray(p, dtype=cp.float32)))
        np.testing.assert_allclose(got, ref, atol=0.15)

    def test_only_what_is_asked_is_worked_out(self):
        patch, _ = uniform_patch(snd.weisman_klemp())
        self.assertEqual(set(products.instability_products(patch, {"srh3"}.__contains__)), {"srh3"})


if __name__ == "__main__":
    unittest.main()
