import unittest
import numpy as np
import cv2 as cv
from kit import shapes as s

class ShapeTests(unittest.TestCase):
    def test_corner(self):
        c=np.array([[1,3],[92,12],[45,88]],'int32')[:,None]
        self.assertEqual(s.features(c),'angular')
        cmd,poly=s.trace(c,3,'angular')
        np.testing.assert_equal(c[:,0],poly)
        self.assertNotIn('C',cmd)

    def test_round(self):
        img=np.zeros((128,128),'uint8')
        cv.circle(img,(64,64),48,2,-1)
        self.assertEqual(s.describe(img),{'round':1.})
        self.assertEqual(s.describe(img*0),{})

    def test_thin_arc(self):
        img=np.zeros((180,240),'uint8')
        cv.ellipse(img,(120,130),(100,90),0,185,335,1,8)
        self.assertIn('ribbon',s.describe(img))

    def test_symmetric_score(self):
        a=np.zeros((50,50),bool)
        a[12:26,4]=1
        b=np.roll(a,3,1)
        self.assertAlmostEqual(s.match(a,a),100)
        self.assertEqual(s.match(a,b),s.match(b,a))
        self.assertGreater(s.match(a,b),s.match(a,np.roll(a,5,1)))
        self.assertEqual(s.match(a,~np.ones_like(b)),0.)

    def test_boundary_mask(self):
        a=np.zeros((20,20),int)
        a[10:]=1
        self.assertFalse(s.edges(a,a>0).any())
        self.assertEqual(s.edges(a,a>=0).sum(),20)

    def test_feather(self):
        a=np.full((2048,1500),3,'uint8')
        isl=np.zeros_like(a)
        isl[1400:1650,750:1400]=162
        isl[:1024]=np.where(isl[::-1][:1024]==162,69,0)
        a[1490:1510]=4
        a[:1024]=a[::-1][:1024].copy()
        before=a.copy()
        s.feather(a,isl,dict(count=6,metal=3,accent=4),.5)
        self.assertTrue((a!=before).any())
        self.assertTrue(np.array_equal(a,a[::-1]))
        self.assertTrue(np.all(a[(isl==0)|(before==4)]==before[(isl==0)|(before==4)]))

    def test_detail(self):
        c=np.array([[1,3],[9,12],[4,8]],'int32')[:,None]
        self.assertEqual(s.trace(c,.55,'ribbon')[0],s.vectors.curve(c,.55)[0])

    def test_registration(self):
        r,c=np.mgrid[1390:1660:3,720:1420:3]
        pattern=dict(metal=1,accent=2,count=6)
        cols=np.array([[10,25,50],[160,167,174],[90,199,60]])
        truth=s.blade_field(r,c,pattern,[-48,690,18,80,.12,.01,.5,.85])
        planes=np.full_like(r,162)
        obs={'side':(c,r,planes*0),'auto1':(c,r,planes,truth,r>0,r>0)}
        out=s.register(obs,pattern,cols,np.zeros((2048,2048),'uint8'))
        self.assertGreater(out['end'],out['start']+.1)
        self.assertTrue(np.array_equal(truth,s.blade_field(2047-r,c,pattern,[-48,690,18,80,.12,.01,.5,.85])))
        obs['auto1']=(c,r,planes,truth*0,r>0,r>0)
        self.assertIsNone(s.register(obs,pattern,cols,truth))

