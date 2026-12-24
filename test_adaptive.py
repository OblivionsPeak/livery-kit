from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from kit import adaptive as ad, geometry as g

class AdaptiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).parent
        folder=cls.root/'cars'/g.cal.P217
        cls.isl=np.load(folder/'islands.npz')['islands']
        cls.guard=g.cal.clearance(g.cal.P217,2048,g.cal.read(folder)['boxes'])
    def compose(self,**kwargs):
        return g.plan(self.root,self.isl,self.guard,'Solar Rift',5,100,**kwargs)
    def test_rank(self):
        a,r=self.compose(mode='Balanced')
        self.assertGreater(r['evaluated'],100)
        self.assertEqual(len(r['finalists']),3)
        scores=[k['score'] for k in r['finalists']]
        self.assertEqual(scores,sorted(scores,reverse=True))
        self.assertFalse(a[self.guard].any())
        y,x=np.where((self.isl==208)&(np.arange(2048)[None,:]<1100))
        self.assertFalse(a[y,x][ad.obstacles(y,x)].any())
        b,s=self.compose(mode='Balanced',choice=2)
        self.assertEqual(r['finalists'],s['finalists'])
        self.assertTrue(np.any(a!=b))
    def test_priority(self):
        _,r=self.compose(mode='Clearance')
        self.assertEqual(r['finalists'][0]['width'],0)
        _,s=self.compose(mode='Reference')
        self.assertNotEqual(r['finalists'][0]['width'],s['finalists'][0]['width'])
    def test_side_input(self):
        with self.assertRaises(ValueError):ad.signature(Image.new('RGB',(200,70),'black'))
        im=Image.new('RGB',(200,70),'black')
        im.paste((255,50,0),(0,0,40,70))
        sig=np.array(ad.signature(im))
        self.assertAlmostEqual(sig[:, :, 8:].sum(),1,places=4)
    def test_blocked(self):
        with self.assertRaises(ValueError):
            g.plan(self.root,self.isl,np.ones_like(self.guard),'Solar Rift',5,100,mode='Balanced')

