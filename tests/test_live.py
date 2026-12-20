import struct
import unittest
import uuid
import zlib
from autonomind.center import CenterError, run_parameters
from autonomind.live import LiveError, xwd_to_png


class LiveTests(unittest.TestCase):
    def test_png_frame_converts_bgra(self):
        h = [100, 7, 2, 24, 2, 1, 0, 0, 32, 0, 32, 32, 8, 4,
             0xff0000, 0xff00, 0xff, 8, 256, 0, 2, 1, 0, 0, 0]
        png = xwd_to_png(struct.pack('>25I', *h) + bytes([1, 2, 3, 255, 4, 5, 6, 255]))
        self.assertTrue(png.startswith(b'\x89PNG\r\n\x1a\n'))
        length = struct.unpack('>I', png[33:37])[0]
        self.assertEqual(png[37:41], b'IDAT')
        self.assertEqual(zlib.decompress(png[41:41 + length]), b'\0\x03\x02\x01\x06\x05\x04')
        with self.assertRaises(LiveError):
            xwd_to_png(b'bad')

    def test_live_view_is_opt_in_for_api_and_validated(self):
        params = {'request_id': str(uuid.uuid4()), 'scenario': 'first-battle',
                  'seed': 4242, 'ticks': 120, 'chunks': 3}
        self.assertFalse(run_parameters(params)['live_view'])
        self.assertTrue(run_parameters({**params, 'live_view': True})['live_view'])
        with self.assertRaises(CenterError):
            run_parameters({**params, 'live_view': 'yes'})


if __name__ == '__main__':
    unittest.main()
