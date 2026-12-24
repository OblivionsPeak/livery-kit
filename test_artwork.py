import unittest
import numpy as np
from kit import artwork as a

class ReferenceMarks(unittest.TestCase):
    def setUp(self):
        self.colors=np.array([[14,23,46],[250,190,23],[53,60,67],[247,248,249]])
        self.src=np.zeros((60,110),'uint8')
        self.mask=np.zeros_like(self.src)
    def run_marks(self):
        return a.components(self.colors[self.src],np.zeros_like(self.src),self.src>=0,self.mask,self.colors)
    def test_fine_stroke(self):
        self.src[20,10:80]=1
        ink,_,stats=self.run_marks()
        self.assertTrue(stats[0]['thin'])
        self.assertEqual(int(ink.sum()),70)
    def test_negative_space(self):
        self.src[10:50,20:90]=1
        self.src[20:40,35:55]=0
        ink,_,stats=self.run_marks()
        self.assertEqual(stats[0]['holes'],400)
        np.testing.assert_array_equal(ink,self.src)
    def test_wheel_number_and_logo(self):
        self.src[8:55,4:100]=1
        for cls in (25,100,200,225):
            self.mask[:,30:55]=cls
            ink,good,_=self.run_marks()
            self.assertFalse(ink[:,30:55].any() or good[:,30:55].any())
    def test_highlights(self):
        self.src[4:7,8:11]=1
        self.src[24:39,20:50]=2
        self.assertEqual(self.run_marks()[2],[])
    def test_white_mark(self):
        self.src[17:28,4:90]=3
        np.testing.assert_equal(self.run_marks()[0],self.src)
    def test_block_validation(self):
        v,u=np.indices(self.src.shape)
        inside=np.ones_like(self.src,bool)
        obs={'example':(u,v,np.full_like(u,158),self.src,inside,inside,u,v)}
        bad=self.src.copy()
        bad[:4,:4]=1
        bad[:4,4:8]=1
        self.assertEqual(a.withheld(bad,self.src,obs,[158]),16)
        self.assertEqual(a.withheld(self.src,bad,obs,[158]),-16)
        self.assertEqual(a.withheld(bad,self.src,obs,[130]),0)
    def test_no_cross_panel_overlap(self):
        ids=sum(a.GROUPS.values(),())
        self.assertEqual(len(ids),len(set(ids)))
        self.assertTrue({115,162,69}.isdisjoint(ids))
    def test_sparse_mapping(self):
        v,u=np.indices((6,6))
        self.assertIsNone(a.field(None,None,'side',158,(u,v,np.full_like(u,158),None,None,None,u,v),(16,16)))
