import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from kit import transfer_v5 as v

class Intelligent(unittest.TestCase):
    def test_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            v.memory(root,'a').parent.mkdir(parents=True)
            adj=dict(v.DEFAULT,side=[1,-2,100,97])
            v.remember(root,'a',adj)
            self.assertEqual(v.recall(root,'a'),adj)
            self.assertEqual(v.recall(root,'b'),v.DEFAULT)

    def test_alignment(self):
        z=np.indices((30,40)).reshape(2,-1).T
        pred,gap=v.field(z,z/100,z[:,1],z[:,0])
        np.testing.assert_allclose(pred,z/100,atol=.001)
        self.assertLess(gap.max(),10)

    def test_join_and_clearance(self):
        paint=np.zeros((2048,20),np.uint8)
        paint[1024:,10:]=1
        y,x=np.indices((12,20))
        data=x,y+1024,np.where(x<10,115,200),x/20,y/12
        guard=np.zeros_like(paint,bool)
        guard[1024,:]=True
        result=v.join(paint,data,np.ones((12,20),np.uint8),v.SIDE,guard)
        self.assertGreater(result['before'],result['after'])
        self.assertEqual(paint[1024,9],0)
        self.assertEqual(paint[1025,9],1)

    def test_incompatible_crop(self):
        with self.assertRaises(ValueError):
            v.reference(Image.new('RGB',(100,100)),'side',[0,0,110,100],v.DEFAULT['side'],[])

    def test_colour_order(self):
        im=Image.new('RGB',(120,12),'#500556')
        im.paste('#ff4510',(60,0,120,12))
        im.paste('#ffdd00',(100,0,120,12))
        self.assertEqual(v.palette(im),[[80,5,86],[255,69,16],[255,221,0]])

    def test_intake(self):
        labels=np.zeros((1120,1240),np.uint8)
        isl=np.full_like(labels,115)
        self.assertFalse(v.fair_scoop(labels,isl))
        labels[1024:1064,970:1240]=1
        labels[1095:1097,760:900]=1
        self.assertTrue(v.fair_scoop(labels,isl))
        self.assertFalse(labels[1095:1097].any())
        width=labels[1024:1078,900:1240].sum(0).astype(int)
        self.assertTrue((np.diff(width)>=0).all())
        self.assertEqual(width[-1],39)


    def test_contour_cleanup(self):
        labels=np.zeros((100,120),np.uint8)
        isl=np.full_like(labels,115)
        isl[:,90:]=40
        labels[:,90:]=2
        labels[40:70,10:75]=1
        labels[52:54,72:88]=1
        guard=np.zeros_like(labels,bool)
        guard[55,45]=True
        out,mix,stats=v.clean_edges(labels,isl,guard)
        self.assertEqual(out[52,85],0)
        self.assertEqual(out[55,45],0)
        self.assertFalse(mix[:,:90,2].any())
        self.assertTrue((mix.sum(2)==255).all())
        self.assertGreater(stats['fractional_edges'],0)
        self.assertEqual(out[50,23],1)

