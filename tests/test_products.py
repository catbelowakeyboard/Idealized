import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arhtmodelviewer
import cupy as cp
import numpy as np
from arhtmodelviewer import backend, geo, products


def reference_encode(val, name, mask=None):
    scale, offset, _, _ = products.CODECS[name]
    code = cp.clip(cp.rint(val * scale + offset), 1, 255)
    if mask is not None:
        code = cp.where(mask, code, 0)
    return cp.asnumpy(code.astype(cp.uint8))


def product_patch():
    rng = np.random.default_rng(981)
    nz, ny, nx = 8, 12, 16
    st = SimpleNamespace(u=cp.asarray(rng.normal(size=(nz, ny, nx+1)).astype('f')),
                         v=cp.asarray(rng.normal(size=(nz, ny+1, nx)).astype('f')),
                         w=cp.asarray(rng.normal(size=(nz+1, ny, nx)).astype('f')),
                         thp=cp.asarray(rng.normal(size=(nz, ny, nx)).astype('f')),
                         _scratch={'mp_rainnc': cp.asarray(rng.uniform(0, 8, (ny, nx)).astype('f'))})
    env = SimpleNamespace(z_h=np.linspace(100, 7000, nz), z_w=np.linspace(0, 7500, nz+1),
                          motion=(6.3, -2.4), storm_motion=(9.1, 4.2), grid=SimpleNamespace(dx=1000))
    p = SimpleNamespace(state=st, env=env, id=7, rect=SimpleNamespace(nx=nx, ny=ny),
                        world_x0=lambda: -8000., world_y0=lambda: -6000.)
    dbz = cp.asarray(rng.uniform(-99, 80, (nz, ny, nx)).astype('f'))
    f = SimpleNamespace(dbz=dbz, map_dbz=dbz, patch_id=7, nx=nx, tornadoes=None, tornado_winds=None)
    return p, f


class ProductTests(unittest.TestCase):
    def test_fused_encoding_keeps_rounding_clipping_masks_and_nonfinite_codes(self):
        rng = np.random.default_rng(81)
        for dtype in (np.float32, np.float64):
            for name, (scale, offset, _, _) in products.CODECS.items():
                ties = (np.arange(-3, 260) + .5 - offset) / scale
                values = np.r_[rng.uniform(-2000, 2000, 2000), ties,
                               np.nextafter(ties.astype(dtype), dtype(-np.inf)),
                               np.nextafter(ties.astype(dtype), dtype(np.inf)),
                               np.nan, np.inf, -np.inf].astype(dtype)
                vals = cp.asarray(values)[::2]  # also exercise noncontiguous inputs
                for mask in (None, cp.asarray(np.arange(vals.size) % 3 != 0)):
                    with self.subTest(dtype=dtype, product=name, masked=mask is not None):
                        np.testing.assert_array_equal(products._encode(vals, name, mask), reference_encode(vals, name, mask))

    def test_fused_encoding_keeps_half_integer_rounding_with_gpuwm_compiler_hook(self):
        # gpuwm's hook (installed in every run) makes CuPy drop --fmad=false: the kernel must not contract
        import gpuwm.cuda_subnormals
        gpuwm.cuda_subnormals.install()
        rng = np.random.default_rng(3)
        for name in ('vort', 'uh25', 'uhtrack', 'cref'):
            scale, offset, _, _ = products.CODECS[name]
            for dtype in (np.float32, np.float64):
                k = rng.integers(1, 254, 50000).astype(np.float64)
                v = ((k + 0.5 - offset) / scale).astype(dtype)
                v = np.nextafter(v, np.where(rng.random(v.size) < .5, np.inf, -np.inf).astype(dtype)).astype(dtype)
                val = cp.asarray(v)
                np.testing.assert_array_equal(products._encode(val, name), reference_encode(val, name),
                                              err_msg=f'{name} {dtype.__name__}')

    def test_patch_products_match_original_and_use_one_gpu_transfer(self):
        p, f = product_patch()
        st, env, dbz = p.state, p.env, f.dbz
        k = int(np.clip(np.searchsorted(env.z_h, 1000)-1, 0, len(env.z_h)-2))
        t = float((1000-env.z_h[k])/(env.z_h[k+1]-env.z_h[k]))
        d1 = dbz[k]*(1-t) + dbz[k+1]*t
        wspd, u0, v0 = products.low_wind(p)
        u1 = (.5 * (st.u[k, :, 1:] + st.u[k, :, :-1]) * (1-t)
              + .5 * (st.u[k+1, :, 1:] + st.u[k+1, :, :-1]) * t + env.motion[0])
        vals = {'cref': (dbz.max(axis=0), dbz.max(axis=0)>-30), 'ref1km': (d1, d1>-30),
                'simvel': (u1, d1 >= 5),          # + moving right (east), only where the 1 km echo is
                'simsrv': (u1 - env.storm_motion[0], d1 >= 5),     # less the storm motion's east part
                'reflow': (dbz[0], dbz[0]>-30),
                'etops': (lambda th: (th[0] / 1000.0, th[1]))(products.echo_tops(dbz, env.z_h)),
                'thp': (st.thp[0], None),
                'wmax': (cp.maximum(st.w.max(axis=0), 0), None),
                'uh25': (products.updraft_helicity(p), None), 'wspd': (wspd, None),
                'wspd1km': (cp.sqrt((.5 * (st.u[k, :, 1:] + st.u[k, :, :-1]) * (1-t)
                                    + .5 * (st.u[k+1, :, 1:] + st.u[k+1, :, :-1]) * t + env.motion[0]) ** 2
                                   + (.5 * (st.v[k, 1:, :] + st.v[k, :-1, :]) * (1-t)
                                      + .5 * (st.v[k+1, 1:, :] + st.v[k+1, :-1, :]) * t + env.motion[1]) ** 2), None),
                'vort': (cp.gradient(v0, 1000, axis=1)-cp.gradient(u0, 1000, axis=0), None),
                'uh03': (cp.maximum(products.updraft_helicity_03(p), 0), None)}
        want = {n: reference_encode(v, n, m) for n, (v, m) in vals.items()}
        with patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
            got = products.patch_products(p, f)
        self.assertEqual(list(got), list(want))
        for name in want:
            np.testing.assert_array_equal(got[name], want[name], err_msg=name)
        if not backend.is_cpu():
            self.assertEqual(transfer.call_count, 1, 'all same-shaped products share one host transfer')

    def test_hurricane_products_join_the_single_transfer(self):
        from arhtmodelviewer import hurricane
        p, f = product_patch()
        ny, nx = p.state.thp.shape[1:]
        rng = np.random.default_rng(5)
        fields = {'ir': cp.asarray(rng.uniform(-90, 40, (ny, nx))),
                  'sst': cp.asarray(rng.uniform(296, 305, (ny, nx)).astype('f')),
                  'slp': cp.asarray(rng.uniform(90000, 102000, (ny, nx))),
                  'wind10': cp.asarray(rng.uniform(0, 70, (ny, nx)).astype('f'))}
        water = cp.asarray(rng.random((ny, nx)) < .7)
        p.env.clock = 0.0
        p.env.ocean = SimpleNamespace(maps=lambda patch_, t: (fields['sst'], water))
        want = {'ir': reference_encode(fields['ir'], 'ir'),
                'sst': reference_encode(fields['sst'] - 273.15, 'sst', water),
                'slp': reference_encode(fields['slp'] / 100.0, 'slp'),
                'wind10': reference_encode(fields['wind10'], 'wind10')}
        with patch.object(hurricane, 'ir_brightness', lambda patch_: fields['ir']), \
             patch.object(hurricane, 'surface_pressure', lambda env, st: fields['slp']), \
             patch.object(hurricane, 'ten_metre_wind', lambda env, st: fields['wind10']), \
             patch.object(cp, 'asnumpy', wraps=cp.asnumpy) as transfer:
            got = products.patch_products(p, f)
        for name in want:
            np.testing.assert_array_equal(got[name], want[name], err_msg=name)
        if not backend.is_cpu():
            self.assertEqual(transfer.call_count, 1, 'hurricane products share the single host transfer')

    def test_one_km_winds_interpolate_nonuniform_levels_and_destagger_without_mutation(self):
        p, _ = product_patch()
        p.env.z_h = np.array([100., 400., 1600., 2500., 3500., 4500., 5500., 7000.])
        p.env.motion = (7., -4.)
        p.state.u[:] = cp.asarray(p.env.z_h / 100)[:, None, None] + cp.arange(17)[None, None, :]
        p.state.v[:] = cp.asarray(-p.env.z_h / 200)[:, None, None] + cp.arange(13)[None, :, None]
        before = (cp.asnumpy(p.state.u).copy(), cp.asnumpy(p.state.v).copy())
        u, v = products.wind_at_height(p, 1000.)
        np.testing.assert_allclose(cp.asnumpy(u), np.broadcast_to(17.5 + np.arange(16), (12, 16)))
        np.testing.assert_allclose(cp.asnumpy(v), np.broadcast_to((-8.5 + np.arange(12))[:, None], (12, 16)))
        np.testing.assert_array_equal(cp.asnumpy(p.state.u), before[0])
        np.testing.assert_array_equal(cp.asnumpy(p.state.v), before[1])

    def test_surface_products_follow_the_metar_formulas(self):
        from arhtmodelviewer import metars
        from arhtmodelviewer.hurricane import RD
        from arhtmodelviewer.sounding import G, KAPPA, P0
        p, f = product_patch()
        st, env = p.state, p.env
        ny, nx = st.thp.shape[1:]
        st.p = cp.full(st.thp.shape, 96000., 'f')
        st.qv = cp.full(st.thp.shape, 0.012, 'f')
        st.alt = cp.full(st.thp.shape, 1 / 1.1, 'f')
        st.thp[0] = 0.
        env.base = SimpleNamespace(thb=np.full(8, 300.))
        env.sounding = SimpleNamespace(zsfc=350.)
        got = products.surface_products(p)
        T = 300. * (96000. / P0) ** KAPPA
        t_c = T - 273.15 - .0098 * (2. - env.z_h[0])
        td_c = metars.dewpoint(T, .012, 96000.)
        np.testing.assert_allclose(cp.asnumpy(got['t2m']), t_c * 1.8 + 32, rtol=1e-5)
        np.testing.assert_allclose(cp.asnumpy(got['td2m']), td_c * 1.8 + 32, rtol=1e-4)
        np.testing.assert_allclose(cp.asnumpy(got['rh2m']), metars.rel_humidity(t_c, td_c), rtol=1e-4)
        tv = T * (1 + .61 * .012)
        psfc = 96000. * np.exp(G * env.z_h[0] / (RD * tv))
        slp = psfc * np.exp(G * 350. / (RD * (tv + .00325 * 350.))) / 100.
        np.testing.assert_allclose(cp.asnumpy(got['mslp']), slp, rtol=1e-5)
        spd = cp.asnumpy(cp.hypot(got['u10'], got['v10']))
        np.testing.assert_allclose(cp.asnumpy(got['wspd10']), spd * products.MPH, rtol=1e-5)
        self.assertTrue((cp.asnumpy(got['gust']) >= cp.asnumpy(got['wspd10']) * (1 + metars.GUST_MIN) - 1e-3).all())
        codes = products.patch_products(p, f)
        for name in products.SURFACE_PRODUCTS:
            self.assertEqual(codes[name].shape, (ny, nx), name)

    def test_rain_store_sums_across_tiles_and_packs_inches(self):
        rs = products.RainStore()
        T = products.TRACK_TILE
        rect = SimpleNamespace(i0=T - 2, j0=0, nx=4, ny=1)
        rs.add(rect, np.full((1, 4), 12.7))
        rs.add(rect, np.full((1, 4), 12.7))
        self.assertEqual(sorted(k[1:] for k in rs.tiles), [(0, 0), (1, 0)])
        self.assertAlmostEqual(float(rs.tiles[('qpf', 1, 0)][0, 1]), 25.4, places=4)
        blob = rs.pack(0., 'qpf', 1000.)
        import json
        hl = int.from_bytes(blob[:4], 'little')
        head = json.loads(blob[4:4 + hl])
        data = np.frombuffer(blob[4 + hl:], np.uint8)
        scale, offset = products.CODECS['qpf'][:2]
        self.assertEqual(int(data.max()), round(1.0 * scale + offset))
        self.assertEqual(int((data > 0).sum()), 4)
        self.assertEqual(len(head['patches']), 2)


class WindowTrackStoreTests(unittest.TestCase):
    def packed(self, store, t):
        got = []
        with patch.object(products, 'pack_frame_product', lambda t_, name, lst: got.append(lst) or b'x'):
            blob = store.pack(t, 'uhtrack30', 1000.0)
        return None if blob is None else {(m['x0'], m['y0']): a for m, a in got[0]}

    def test_keeps_the_max_of_the_last_30_minutes_only(self):
        store = products.WindowTrackStore()
        rect = SimpleNamespace(i0=0, j0=0)
        store.update(0.0, 'uhtrack30', rect, np.full((2, 2), 200, np.uint8))
        store.update(600.0, 'uhtrack30', rect, np.full((2, 2), 50, np.uint8))
        self.assertEqual(self.packed(store, 900.0)[(0.0, 0.0)][0, 0], 200, 'the stronger, older swath is in the window')
        store.update(1900.0, 'uhtrack30', rect, np.full((1, 1), 10, np.uint8))
        tile = self.packed(store, 1900.0)[(0.0, 0.0)]
        self.assertEqual(tile[0, 0], 50, 'the swath from 31+ min ago has left the window')
        self.assertEqual(tile[1, 1], 50)
        self.assertNotIn(0, store.buckets, 'and its bucket is dropped')

    def test_a_rollback_drops_the_discarded_future(self):
        store = products.WindowTrackStore()
        rect = SimpleNamespace(i0=0, j0=0)
        store.update(300.0, 'uhtrack30', rect, np.full((1, 1), 90, np.uint8))
        store.update(100.0, 'uhtrack30', rect, np.full((1, 1), 30, np.uint8))
        self.assertEqual(self.packed(store, 100.0)[(0.0, 0.0)][0, 0], 30)
        self.assertIsNone(products.WindowTrackStore().pack(0.0, 'uhtrack30', 1000.0))


if __name__ == '__main__':
    unittest.main()

    def test_cheap_mode_keeps_only_its_products_with_the_same_values(self):
        from arhtmodelviewer import hurricane, radar
        p, f = product_patch()
        ny, nx = p.state.thp.shape[1:]
        field = cp.ones((ny, nx), 'f')
        p.env.clock = 0.0
        p.env.ocean = SimpleNamespace(maps=lambda patch_, t: (field + 300, field > 0))
        with patch.object(hurricane, 'ir_brightness', lambda patch_: field * -40), \
             patch.object(hurricane, 'surface_pressure', lambda env, st: field * 1e5), \
             patch.object(hurricane, 'ten_metre_wind', lambda env, st: field * 30):
            full = products.patch_products(p, f)
            with patch.object(radar, 'model_reflectivity', lambda patch_: f.dbz) as refl, \
                 patch.object(radar, 'PatchRadarFields', side_effect=AssertionError('radar fields built')):
                cheap = products.patch_products(p, None, only=products.CHEAP_PRODUCTS)
        self.assertEqual(set(cheap), products.CHEAP_PRODUCTS)
        for name in cheap:
            np.testing.assert_array_equal(cheap[name], full[name], err_msg=name)
