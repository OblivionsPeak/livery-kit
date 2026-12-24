import unittest
from pathlib import Path
import numpy as np
from kit import geometry as g

class GeometryTest(unittest.TestCase):
    def test_finds_clear_space(self):
        safe=np.zeros((327,1014),bool)
        safe[35:120,200:405]=True
        first=g.fit(safe,5,100)
        safe[:,290:330]=False
        x,y,r,gap=g.fit(safe,5,100)
        self.assertNotEqual(first[0],x)
        self.assertGreaterEqual(gap,5)
        self.assertLess(g.fit(safe,5,85)[2],r)
        with self.assertRaises(ValueError):g.fit(safe&False,5,100)

    def test_styles(self):
        y,x=np.mgrid[-45:46,-45:46]
        for style in g.STYLES:
            a=g.emblem(x,y,36,style)
            self.assertEqual(set(a.flat),{0,1,2})
            self.assertFalse(a[x*x+y*y>36**2].any())

    def test_p217(self):
        root=Path(__file__).parent
        folder=root/'cars'/g.cal.P217
        isl=np.load(folder/'islands.npz')['islands']
        protected=g.cal.clearance(g.cal.P217,2048,g.cal.read(folder)['boxes'])
        a,rep=g.plan(root,isl,protected,'Solar Rift',5,100)
        self.assertFalse(a[protected].any())
        self.assertGreaterEqual(rep['clearance_px'],5)
        self.assertGreaterEqual(rep['radius'],30)
        mask=(isl==115)&(isl[::-1]==115)&~protected&~protected[::-1]
        np.testing.assert_array_equal(a[mask],a[::-1][mask])
        u,v,p=g.cal.projected(g.concept.camera(root,g.cal.P217,'side'),isl)
        x,y=rep['side_center']
        self.assertEqual(a[v[y,x],u[y,x]],2)
        self.assertTrue(np.all(a[v[y-12:y+12,x+80],u[y-12:y+12,x+80]]==0))

