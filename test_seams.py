import unittest
from unittest.mock import patch
import numpy as np
from kit import seams,design

class SeamTests(unittest.TestCase):
    def test_curve(self):
        t=np.arange(240.,600.,.25)
        y,r=seams.arc(t,{'width':.09})
        self.assertLess(np.abs(np.diff(y)).max(),.5)
        self.assertTrue((r>0).all())
        self.assertLess(r[-1],r[0])

    def test_four_bars(self):
        a=np.zeros((80,80),'uint8')
        a[:38]=2
        for i in (40,50,60,70):a[i:i+6]=1
        y=np.arange(150.,260.)
        zone,result=seams.stripe(np.zeros((216,974)),(497,0,577,80),a,np.full_like(y,467),y)
        self.assertEqual(seams.nd.label(result>0)[1],4)
        self.assertTrue(zone[result>0].all())
        self.assertIsNone(seams.stripe(a,(0,0,80,80),a*0,y,y))

    def test_gap(self):
        l=np.zeros((2048,2048),'uint8')
        l[1600:1670,650:810]=200
        l[1688:1760,650:810]=208
        l[1677,720]=151
        g=np.zeros_like(l,bool)
        g[1677,722]=True
        g[2047-1677,725]=True
        y,x=np.indices((250,500))
        u=np.rint(221+x*1.58).astype(int)
        v=y*2+1290
        seam,hit=seams.joined(l,g,u,v,l[v,u])
        self.assertTrue(seam[1677,730])
        self.assertFalse(seam[1677,[720,722,725]].any())
        self.assertFalse(seam[l>0].any())
        self.assertFalse(seam[1400,1500])
        self.assertFalse(seams.joined(l,g,u*0,v*0,l[v,u])[0].any())
    def test_inverse(self):
        y,x=np.indices((260,720))
        u=np.rint(221+x*1.58).astype(int)
        v=2*y+1290
        a,b,dist=seams.chart(u,v,(x>260)&(x<624)&(y>161)&(y<249),np.array([1700]),np.array([853]))
        self.assertAlmostEqual(float(b[0]),205,places=2)
        self.assertLess(abs(a[0]-400),1)
    def test_legacy_starter(self):
        with patch.object(design.concept,'create') as make:
            design.generate(None,'Test',None,dict(side=[0]*4,auto1=[0]*4),continuity=False)
            self.assertFalse(make.call_args.kwargs['starter']['continuity'])
    def test_no_confident_pattern(self):
        l=np.zeros((10,10))
        self.assertIs(seams.apply(None,None,l,None,None,None,None,None,dict(reference=dict(method='retain'))),l)

