import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from kit import calibration as cal


def touch(base, *keys):
    base.mkdir(parents=True, exist_ok=True)
    for k in keys:
        for ext in ('.npz', '.png'):(base/(k+ext)).write_bytes(b'')


class Manifest(unittest.TestCase):
    def test_fallback_without_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            touch(folder/'local/views', 'auto1', 'capture-20260101-000000-1')
            self.assertEqual(cal.manifest(folder), [])
            self.assertEqual(cal.views(folder), {'Overhead':'auto1', 'F9 / 20260101-000000-1':'capture-20260101-000000-1'})

    def test_manifest_labels_and_order(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            keys = [f'capture-20260101-000000-{n}' for n in (1, 2, 3)]
            touch(folder/'local/views', 'side', *keys[:2])   # third view missing on disk
            (folder/'local/views/views.json').write_text(json.dumps(
                [dict(key=k, label=l) for k, l in zip(keys, ['Front', 'Overhead', 'Rear 3/4'])]))
            self.assertEqual(list(cal.views(folder).items()), [('Side','side'), ('Front',keys[0]), ('Overhead',keys[1])])

    def test_record_appends_and_dedupes(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            a = [f'capture-20260101-000000-{n}' for n in (1, 2)]
            b = ['capture-20260102-000000-1']
            touch(folder/'local/views', *a, *b)
            cal.record(folder, a)
            cal.record(folder, b)
            self.assertEqual([e['label'] for e in cal.manifest(folder)], ['Overhead', 'Front', 'Overhead / 20260102-000000-1'])
            self.assertEqual(len(cal.views(folder)), 3)

    def test_retake_replaces_one_angle(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); base = folder/'local/views'
            a = [f'capture-20260101-000000-{n}' for n in (1, 2, 3, 4)]; b = 'capture-20260102-000000-1'
            touch(base, *a); cal.record(folder, a)
            touch(base, b); cal.record(folder, [b], 3, replace=True)
            self.assertEqual({e['label']:e['key'] for e in cal.manifest(folder)}, {'Overhead':a[0], 'Front':a[1], 'Front 3/4':b, 'Rear 3/4':a[3]})
            self.assertTrue((base/'replaced'/(a[2]+'.npz')).exists() and not (base/(a[2]+'.npz')).exists())


class Movement(unittest.TestCase):
    def test_camera_nudge_is_noticed(self):
        import numpy as np, cv2
        from tools import studio_capture as c
        rng = np.random.default_rng(0); grey = np.full((500, 800, 3), 220, np.uint8)
        grey[:, 620:] = np.repeat(np.repeat(rng.integers(0, 255, (63, 23, 1), np.uint8), 8, 0), 8, 1)[:500, :180]      # the window's own panels stay put
        grey[120:400, 100:500] = cv2.resize(rng.integers(60, 130, (28, 40, 1), np.uint8), (400, 280), interpolation=cv2.INTER_CUBIC)[..., None]
        def painted(img, col):
            out = img.copy(); out[120:400, 100:500] = np.clip(img[120:400, 100:500] * np.array(col), 0, 255); return out
        still = painted(grey, (1.6, .8, .6)); nudged = still.copy(); nudged[:, :600] = np.roll(still[:, :600], 6, 1)
        self.assertLess(c.shift(grey, still, still), .5)
        self.assertGreater(c.shift(grey, nudged, still), 4)


class Clearance(unittest.TestCase):
    def test_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'cars/plain').mkdir(parents=True)
            (root/'cars/plain/car.json').write_text(json.dumps(dict(size=2048)))
            (root/'cars/fields').mkdir(parents=True)
            (root/'cars/fields/car.json').write_text(json.dumps(dict(number_fields=[[10, 20, 30, 40]])))
            with patch.object(cal, 'ROOT', root):
                self.assertFalse(cal.clearance('plain', 2048).any())
                self.assertFalse(cal.clearance('missing', 1024).any())
                self.assertTrue(cal.clearance('plain', 2048, [(1, 2, 3, 4)])[3, 2])
                mask = cal.clearance('fields', 2048)
                self.assertTrue(mask[25, 15] and mask.sum() == 400)
        with self.assertRaises(ValueError):cal.clearance(cal.P217, 1024)


class Paths(unittest.TestCase):
    def setUp(self):
        from tools import studio_capture
        self.c = studio_capture
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        (self.root/'config.json').write_text(json.dumps(dict(customer_id='123', paint_root=str(self.root/'paint'))))
        for car, pf in (('porsche963gtp', 'porsche963gtp'), ('caterham420r', 'caterham caterham420r'), ('bad', '../x')):
            (self.root/'cars'/car).mkdir(parents=True)
            (self.root/'cars'/car/'car.json').write_text(json.dumps(dict(paint_folder=pf, size=2048)))

    def tearDown(self):
        self.td.cleanup()

    def test_any_car(self):
        with patch.object(self.c, 'R', self.root):
            paint, spec, mip = self.c.paths('porsche963gtp')
            self.assertEqual(paint, self.root/'paint/porsche963gtp/car_123.tga')
            self.assertEqual(mip.name, 'car_spec_123.mip')
            self.assertEqual(self.c.paths('caterham420r')[0].parent.name, 'caterham caterham420r')
            for car in ('nope', '..', '../cars/porsche963gtp'):
                with self.assertRaises(ValueError):self.c.paths(car)
            with self.assertRaises(ValueError):self.c.paths('bad')
            self.assertFalse((self.root/'paint').exists())


if __name__ == '__main__':
    unittest.main()
