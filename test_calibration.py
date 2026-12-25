import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
import numpy as np
from PIL import Image
from kit import calibration as cal, concept


class Mapping(unittest.TestCase):
    def test_angle_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'cars'/cal.GTP
            a=np.ones((256,256),int)
            pairs=[((x,y),(x,y)) for x,y in [(55,55),(155,55),(155,155),(55,155)]]
            key=cal.save_angle(folder,'Rear',Image.new('RGB',(256,256)),pairs,a)
            self.assertIn(key,cal.views(folder).values())
            view=concept.camera(td,cal.GTP,key)
            u,v,panels=cal.projected(view,a)
            self.assertEqual((u[40,40],v[40,40]),(55,55))
            self.assertFalse(cal.stretch(view,panels).any())
            view['uv'][:,:,0]*=4
            self.assertTrue(cal.stretch(view,panels).any())
            with self.assertRaises(ValueError):
                cal.save_angle(folder,'Rear',Image.new('RGB',(256,256)),pairs,a)
            data=dict(names={'1':'Roof'},boxes=[[1,2,3,4]])
            cal.write(folder,data)
            self.assertEqual(cal.read(folder),data)

    def test_fold_guard(self):
        a=np.ones((30,30),int)
        pts=[(2,2),(2,20),(20,20),(20,2)]
        with self.assertRaises(ValueError):
            cal.interpolate((30,30),list(zip(pts,[pts[1],pts[0],*pts[2:]])),a)
        a[2,2]=2
        with self.assertRaises(ValueError):
            cal.interpolate((30,30),list(zip(pts,pts)),a)

    def test_clearance(self):
        mask=cal.clearance(cal.GTP,2048,[(1,2,3,4)])
        self.assertTrue(mask[3,2] and mask[1600,450] and mask[640,450] and mask[260,1500])
        self.assertFalse(mask[1000,1000])
        self.assertTrue(cal.clearance(cal.P217,2048)[1024,1800])


class Session(unittest.TestCase):
    def test_moved_angle_is_retaken(self):
        from tools import studio_capture as c
        n=len(c.STATES)-1                                    # shots compared with the grey one, per angle
        with patch.object(c,'shift',side_effect=[0]*(n-1)+[80]+[0]*n*4) as s,patch.object(c.time,'sleep'):
            self.exercise(cal.P217,[1]*4)
        self.assertEqual(s.call_count,n*5)

    def exercise(self,car,keys,fail=False):
        from tools import studio_capture as c
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            folder=root/'cars'/car
            folder.mkdir(parents=True)
            (folder/'car.json').write_text(json.dumps(dict(paint_folder=car)))
            (root/'config.json').write_text(json.dumps(dict(customer_id='123',paint_root=str(root/'paint'))))
            def prepare(d):
                d.mkdir(parents=True)
                for k in c.STATES+['spec']:(d/(k+'.tga')).write_bytes(k.encode())
            def nextkey(p,*args):
                p._obj.message=0x0312
                p._obj.wParam=keys.pop(0)
                return 1
            mock=Mock()
            mock.GetForegroundWindow.return_value=1
            mock.GetMessageW.side_effect=nextkey
            mock.PeekMessageW.return_value=0
            finish=Mock(side_effect=lambda car,out,n:list(range(n)))
            tone=Mock()
            with patch.multiple(c,R=root,u32=mock,iracing_window=lambda:1,
                    ensure_paints=prepare,ctrl_r=Mock(),finish=finish,winsound=tone,
                    wait_reload=Mock(return_value=not fail),grab=lambda _:np.zeros((40,40,3),np.uint8)),                     patch('kit.deploy.trading_paints_running',return_value=False):
                files=c.paths(car)
                files[0].parent.mkdir(parents=True)
                for f in files:f.write_bytes(f.name.encode())
                if fail:
                    with self.assertRaises(RuntimeError):c.run(car)
                else:c.run(car)
                for f in files:self.assertEqual(f.read_bytes(),f.name.encode())
                self.assertFalse((root/'calib'/car/'studio-interrupted.json').exists())
                return tone.Beep.call_count

    def test_four(self):
        self.assertEqual(self.exercise(cal.P217,[1,1,1,1]),5)

    def test_early(self):
        self.assertEqual(self.exercise(cal.GTP,[1,2]),2)

    def test_abort(self):
        self.assertEqual(self.exercise(cal.GTP,[1],True),0)

