import unittest,tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from kit import vectors as v

class VectorTest(unittest.TestCase):
    def test_sharp(self):
        c=np.array([[1,1],[51,3],[4,50]],'int32')
        d,p=v.curve(c,.6)
        self.assertNotIn('Q',d)
        self.assertEqual(set(map(tuple,c)),set(map(tuple,p)))
    def test_bend(self):
        t=np.arange(20)*np.pi/10
        c=np.stack([60*np.cos(t),60*np.sin(t)],1).astype('int32')
        self.assertIn('Q',v.curve(c,.8)[0])
    def test_cutouts_and_seams(self):
        a=np.zeros((90,120),'uint8')
        isl=np.ones_like(a)
        isl[:,60:]=2
        mask=np.zeros_like(a,bool)
        mask[40:50,75:83]=True
        a[12:70,5:105]=1
        a[24:52,22:39]=0
        a[mask]=0
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'art.svg'
            second,alpha,count=v.render(a,isl,mask,np.array([[0,0,0],[230,230,230]]),f)
            self.assertGreaterEqual(count,3)
            self.assertEqual(len(ET.parse(f).findall('{*}g')),2)
            self.assertTrue((a[30:60,56:65]==1).all())
            self.assertFalse(a[mask].any())
            self.assertEqual(a[38,30],0)
            self.assertTrue(np.all((alpha>=0)&(alpha<=.5)))
    def test_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=np.zeros((20,20),'uint8')
            self.assertEqual(v.render(a,np.ones_like(a),a>0,np.array([[0,0,0]]),Path(tmp)/'out.svg')[2],0)

