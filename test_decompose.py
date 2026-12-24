import unittest
from pathlib import Path
import numpy as np
from kit import geometry as g, decompose as dec

class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).parent
        folder=cls.root/'cars'/g.cal.P217
        cls.isl=np.load(folder/'islands.npz')['islands']
        cls.guard=g.cal.clearance(g.cal.P217,2048,g.cal.read(folder)['boxes'])
        cls.a,cls.report=g.plan(cls.root,cls.isl,cls.guard,'Solar Rift',5,100,mode='Balanced',split=True)

    def test_split(self):
        self.assertGreater(self.report['radius'],75)
        self.assertGreater(self.report['evaluated'],10)
        self.assertGreaterEqual(self.report['clearance_px'],5)
        self.assertEqual(set(self.report['panels']),{'115','200'})
        self.assertFalse(self.a[self.guard].any())
        self.assertGreater(np.count_nonzero((self.isl==200)&(self.a==1)),2000)
        self.assertGreater(np.count_nonzero((self.isl==115)&(self.a==2)),15000)

    def test_pairing(self):
        for src,dest in ((115,115),(200,40)):
            match=(self.isl==src)&(self.isl[::-1]==dest)&~self.guard&~self.guard[::-1]
            self.assertTrue(match.any())
            np.testing.assert_array_equal(self.a[match],self.a[::-1][match])

    def test_other_layouts(self):
        for style in ('Orbit','Chevron'):
            a,r=g.plan(self.root,self.isl,self.guard,style,5,90,mode='Reference',choice=2,split=True)
            self.assertTrue(min(r['panels'].values())>0)
            self.assertFalse(a[self.guard].any())

    def test_no_space(self):
        with self.assertRaises(ValueError):
            g.plan(self.root,self.isl,np.ones_like(self.guard),'Solar Rift',5,100,mode='Balanced',split=True)
    
    def test_preview(self):
        cam=g.concept.camera(self.root,g.cal.P217,'side')
        im=dec.preview(self.isl,g.cal.projected(cam,self.isl),self.a,g.SOLAR)
        self.assertEqual(im.size,(754,351))

