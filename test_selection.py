import unittest
import numpy as np
from kit import selection as s
class SelectionTest(unittest.TestCase):
    def test_ragged_boundary(self):
        a=np.zeros((144,144),'uint8')
        a[:,72:]=1
        b=a.copy()
        b[::2,69:72]=1
        m=np.ones_like(a,bool)
        self.assertGreater(s.relief(b,m)[0],s.relief(a,m)[0])
    def test_guard(self):
        a=np.zeros((120,120),'uint8')
        a[:,40:]=1
        guard=np.zeros_like(a,bool)
        guard[60:70,50:100]=1
        sm=s.regularize(a,np.ones_like(a),None,guard)
        self.assertFalse(sm[guard].any())
        self.assertTrue(sm[40,60])
    def test_fractional(self):
        a=np.zeros((100,100),'uint8')
        a[np.triu_indices(100)]=1
        sec,alpha=s.coverage(a,np.ones_like(a))
        self.assertGreater((alpha>0).sum(),20)
        self.assertLessEqual(alpha.max(),1)
        self.assertTrue((sec[alpha>0]!=a[alpha>0]).all())
    def test_no_bleed(self):
        a=np.zeros((50,50),'uint8')
        a[:,25:]=1
        sec,alpha=s.coverage(a,a+1)
        self.assertFalse(alpha.any())
    def test_detail(self):
        lab=np.ones((80,80),'uint8')
        idx=np.where(lab>0)
        one=lab[idx]
        obs={'test':(*idx,one,one,one)}
        def score(a):return s.evaluate(a,[1],obs,lab,lab,lab.astype(bool))['score']
        self.assertGreater(score(lab),score(lab*0))
    def test_plain_deck(self):
        self.assertIsNone(s.repeat({'auto1':np.zeros((200,600,3))},np.array([[0,0,0]])))

    def test_repeated_deck(self):
        from pathlib import Path
        isl=np.load(Path(__file__).parent/'cars/dallarap217/islands.npz')['islands']
        a=s.blades(np.zeros_like(isl),isl,dict(count=6,accent=4,metal=3))
        for panel in (162,69):
            cc,n=s.nd.label((a>0)&(isl==panel))
            self.assertEqual(int(np.count_nonzero(np.bincount(cc.ravel())[1:]>350)),6)

