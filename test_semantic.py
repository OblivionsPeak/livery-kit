import unittest
from pathlib import Path
from PIL import Image
import numpy as np
from kit import design as d, semantic as s

class SemanticTest(unittest.TestCase):
    def test_parallel(self):
        a=np.zeros((220,900),'uint8')
        a[60:123,419:547]=1
        for j in (130,150,170):a[j:j+11,419:547]=2
        c=np.array([[0,0,0],[242,171,3],[251,35,20]],'uint8')
        badge=s.badges(a,c,'side')
        self.assertIsNotNone(badge)
        self.assertEqual(set(badge[1].flat),{0,1,2})
        a[130:]=0
        self.assertIsNone(s.badges(a,c,'side'))
    def test_plate(self):
        c=np.array([[22,44,68],[255,255,255]],'uint8')
        a=np.zeros((120,540),'uint8')
        a[85:110,170:192]=1
        clean,mask,_,_=s.separate(c[a].astype(float),(a,np.ones_like(a,bool),np.zeros((*a.shape,3))),c,'side')
        self.assertEqual(mask[95,180],4)
        self.assertFalse(clean[0][95,180])
        self.assertTrue(a[95,180])
    def test_stamp(self):
        y,x=np.indices((40,40))
        a=s.stamp(np.ones((8,8),'uint8'),x,y,20,20,6,6)
        self.assertEqual(a.sum(),169)
    def test_guard(self):
        isl=np.zeros((2048,2048),'uint8')
        isl[800:1250,1738:]=125
        isl[800:1250,1500:1690]=130
        guard=np.zeros_like(isl,bool)
        guard[952:1096,1776:1892]=1
        label=np.zeros_like(isl)
        src=np.zeros((100,500),'uint8')
        src[53:55,10:153]=2
        report=s.recompose(None,isl,guard,label,np.zeros_like(isl),dict(side=(None,None),auto1=(None,None)),{'auto1':(src,None,None)})
        self.assertEqual(report['routed_stripe'],2)
        self.assertFalse(label[guard].any())
        self.assertTrue(label[960:1088,1689].any())
        # Opposite sides of the gutter are adjacent samples on a curve.
        a,b=[np.where(label[:,i]>0)[0] for i in (1689,1738)]
        self.assertEqual(len(a),len(b))
        self.assertLessEqual(abs(a-b).max(),2)
        self.assertTrue(label[930:950,1830].any())
        self.assertTrue(label[1100:1125,1830].any())

