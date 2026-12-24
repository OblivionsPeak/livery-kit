import unittest
import numpy as np
from kit import contours as c

class ContourTests(unittest.TestCase):
    def test_corners(self):
        p=np.array([[0,0],[80,0],[80,60],[0,60]],'int32')[:,None]
        cmd,curve=c.fit(p,3,6)
        self.assertIn('C',cmd)
        for corner in p[:,0]:
            self.assertLess(np.linalg.norm(curve-corner,axis=1).min(),.1)

    def test_small_detail(self):
        p=np.array([[2,1],[9,4],[2,6]],'int32')[:,None]
        self.assertEqual(c.fit(p,.55,3)[0],c.vectors.curve(p,.55)[0])

    def test_area(self):
        a=np.ones((30,30),'uint8')
        b=a.copy()
        b[:6]=0
        self.assertFalse(c.stable(a,b,a>0))
        b[:5]=1
        self.assertTrue(c.stable(a,b,a>0))

    def test_no_duplicate_on_lip(self):
        v,u=np.indices((20,20))
        view=(u,v,np.full_like(u,162))
        a=np.zeros_like(u)
        b=a.copy()
        b[:1]=1
        self.assertFalse(c.lip_safe(a,b,view))
        self.assertTrue(c.lip_safe(b,a,view))

    def test_matching_svg_groups(self):
        svg='<clipPath id="p25"></clipPath>\n<g></g><clipPath id="p208"></clipPath>\n<g></g>'
        parts=c.paths(svg)
        self.assertEqual(set(parts),{25,208})
        self.assertEqual(parts[25]+parts[208],svg)

    def test_paired_tips(self):
        a=np.full((2048,1500),3,'uint8')
        isl=np.zeros_like(a)
        isl[1400:1650,750:1400]=162
        isl[:1024]=np.where(isl[::-1][:1024]==162,69,0)
        a[1490:1510]=4
        a[:1024]=a[::-1][:1024].copy()
        before=a.copy()
        c.taper(a,isl,dict(count=6,metal=3,accent=4))
        self.assertTrue((a!=before).any())
        self.assertTrue(np.array_equal(a,a[::-1]))
        self.assertTrue(np.all(a[(isl==0)|(before==4)]==before[(isl==0)|(before==4)]))
