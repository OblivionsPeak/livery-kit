import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from kit import deploy


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.live = self.root / 'paint'
        deploy.save_config(self.root, dict(paint_root=str(self.live), customer_id='22'))
        self.watcher = deploy.ExportWatcher(self.root)
        self.events = []

    def send(self, name='seattle', car='p217'):
        folder = self.root / 'liveries' / name
        out = folder / 'out'
        out.mkdir(parents=True)
        (folder / 'recipe.json').write_text('{}')
        paint, spec = out / 'car.tga', out / 'car_spec.tga'
        paint.write_bytes(name.encode())
        spec.write_bytes(b'spec-' + name.encode())
        live = deploy.deploy_files(self.root, car, paint, spec, log=lambda _: None)
        return live / 'car_spec_22.mip', out / 'trading-paints'

    def tick(self, count=1):
        for _ in range(count):
            self.watcher.poll(lambda *event: self.events.append(event))

    def pair(self, dest):
        return tuple((dest / f).read_bytes() for f in ('1 - CAR PAINT.tga','2 - SPEC MAP.mip'))

    def test_restart_and_partial_write(self):
        m,d = self.send()
        self.tick(3)
        m.write_bytes(b'')
        self.tick(3)
        self.assertFalse(d.exists())
        m.write_bytes(b'part')
        self.tick(2)
        m.write_bytes(b'part-two')
        self.tick(2)
        self.assertFalse(d.exists())
        self.watcher = deploy.ExportWatcher(self.root)
        self.tick(5)
        self.assertEqual(self.pair(d),(b'seattle',b'part-two'))
        self.assertEqual(len(self.events),1)
        self.assertFalse(list((self.root / '.tp-pending').glob('*.json')))

    def test_redeploy_and_two_cars(self):
        m,first = self.send()
        m.write_bytes(b'previous')
        self.tick(2)
        m,second = self.send('shogun')
        self.assertFalse(m.exists())
        other,third = self.send('opmo','cadillac')
        self.tick(3)
        m.write_bytes(b'gold')
        other.write_bytes(b'navy')
        self.tick(3)
        self.assertFalse(first.exists())
        self.assertEqual(self.pair(second),(b'shogun',b'gold'))
        self.assertEqual(self.pair(third),(b'opmo',b'navy'))

    def test_stale_and_swapped(self):
        m,d = self.send()
        m.write_bytes(b'old')
        os.utime(m,(1000,1000))
        self.tick(3)
        self.assertFalse(d.exists())
        m.write_bytes(b'new')
        spec=m.parent/'car_spec_22.tga'
        spec.write_bytes(b'bad')
        self.tick(3)
        self.assertFalse(d.exists())
        spec.write_bytes(b'spec-seattle')
        (m.parent/'car_22.tga').write_bytes(b'bad')
        m.write_bytes(b'again')
        self.tick(3)
        self.assertFalse(d.exists())

    def test_manual_preserves_previous(self):
        m,d = self.send()
        d.mkdir()
        (d/'1 - CAR PAINT.tga').write_bytes(b'old')
        (d/'2 - SPEC MAP.mip').write_bytes(b'older')
        (d/'notes.txt').write_text('keep')
        with self.assertRaises(deploy.NotReady):
            deploy.trading_paints_files(self.root,'p217',d.parent.parent)
        self.assertEqual(self.pair(d),(b'old',b'older'))
        m.write_bytes(b'valid')
        deploy.trading_paints_files(self.root,'p217',d.parent.parent)
        self.tick(3)
        self.assertFalse(self.events)
        self.assertEqual(self.pair(d),(b'seattle',b'valid'))
        self.assertEqual((d/'notes.txt').read_text(),'keep')

    def test_locked_second_file(self):
        m,d = self.send()
        d.mkdir()
        (d/'1 - CAR PAINT.tga').write_bytes(b'old')
        (d/'2 - SPEC MAP.mip').write_bytes(b'older')
        m.write_bytes(b'valid')
        replace = Path.replace
        def fail(src,dst):
            if dst.name.startswith('2 -'):
                raise PermissionError('in use')
            return replace(src,dst)
        with patch.object(Path,'replace',fail):
            self.tick(3)
        self.assertEqual(self.pair(d),(b'old',b'older'))
        self.tick(3)
        self.assertEqual(self.pair(d),(b'seattle',b'valid'))

    def test_calibration_cancels(self):
        m,d = self.send()
        deploy.deploy_files(self.root,'p217',d.parent/'car.tga',log=lambda _:None)
        m.write_bytes(b'wrong')
        self.tick(3)
        self.assertFalse(d.exists())


if __name__ == '__main__':
    unittest.main()

