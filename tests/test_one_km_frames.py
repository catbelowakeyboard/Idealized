import json
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

from arhtmodelviewer import geo, server
from test_frames import frame_simulation
from test_products import product_patch


def unpack(blob):
    raw = zlib.decompress(blob)
    length = int.from_bytes(raw[:4], 'little')
    return json.loads(raw[4:4 + length]), raw[4 + length:]


class OneKmFrameTests(unittest.TestCase):
    def test_capture_snapshots_winds_before_compression(self):
        sim = frame_simulation()
        p, fields = product_patch()
        p.state.u.fill(10.); p.state.v.fill(0.); p.env.motion = (0., 0.)
        p.env.offset = (0., 0.)
        p.world_x0 = lambda: p.env.offset[0]
        p.world_y0 = lambda: -.5 * p.env.grid.dx + p.env.offset[1]
        p.to_json = lambda: dict(x0=p.world_x0(), y0=p.world_y0(), x1=p.world_x0() + 16000.,
                                  y1=p.world_y0() + 12000., nx=16, ny=12)
        sim.engine.patches = [p]
        sim.env = p.env
        sim.proj = geo.Lambert(35., -97.)
        sim.radars = []
        try:
            sim._make_frame({p.id: fields})
            p.state.u.fill(-30.)
            p.env.offset = (50000., 10000.)
            sim._drain_frames(wait=True)
            frame = sim.frames[0]
            self.assertFalse(any(k.startswith('vel1km') for k in frame.products))
            wind_head, wind = unpack(frame.products['wspd1km'])
            self.assertEqual(wind_head['patches'][0]['x0'], 0.)
            self.assertEqual(set(wind), {21}, 'captured winds must survive model mutation')
            self.assertEqual(wind_head['product'], 'wspd1km')
        finally:
            sim._frame_pool.shutdown(wait=True)

    def test_frame_endpoint_serves_a_product_and_rejects_a_missing_one(self):
        handler = server.Handler.__new__(server.Handler)
        handler._send, handler._error = Mock(), Mock()
        frame = SimpleNamespace(products={'wspd1km': b'wind'})
        with patch.object(server.APP, 'sim', SimpleNamespace(frames=[frame])):
            handler._frame({'product': 'wspd1km'})
            handler._send.assert_called_with(200, b'wind', 'application/octet-stream', encoding='deflate')
            handler._send.reset_mock()
            handler._frame({'product': 'vel1km', 'icao': 'KEAST'})
            handler._send.assert_not_called()
            self.assertEqual(handler._error.call_args.args[0], 404)

if __name__ == '__main__':
    unittest.main()
