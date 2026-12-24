import unittest
import numpy as np
from PIL import Image,ImageDraw
from kit import design as d

class DesignTest(unittest.TestCase):
    def setUp(self):
        self.im=Image.new('RGB',(580,400),'#eeeeee')
        pen=ImageDraw.Draw(self.im)
        for y in [40,226]:
            pen.rectangle((14,y,550,y+120),fill='#0b5278')
            for x,c in enumerate(['#ffa102','#fd1040','#71ff34','#11dceb','#cf11fb']):
                pen.rectangle((40+x*86,y+42,99+x*86,y+98),fill=c)
    def test_sheet(self):
        self.assertEqual(set(d.detect(self.im)),{'side','auto1'})
        self.assertFalse(d.detect(self.im.crop((0,0,580,203))))
    def test_multicolour(self):
        views=d.crops(self.im,d.detect(self.im))
        pal=d.palette(views,8)
        self.assertGreaterEqual(len(pal),6)
        self.assertEqual(len(d.palette(views,4)),4)
        lab,valid,residual,info=d.analyze(views['side'],pal)
        self.assertGreaterEqual(len(info['regions']),5)
        self.assertEqual(residual.shape,(*lab.shape,3))
    def test_invalid(self):
        with self.assertRaises(ValueError):d.crops(self.im,{'side':[0,0,5,2]})
        with self.assertRaises(ValueError):d.generate(None,'',self.im,limit=13)
    def test_bridge(self):
        a=np.zeros((40,40),'uint8')
        a[5:35,5:35]=1
        a[:,19]=0
        guard=np.zeros_like(a,bool)
        guard[17,19]=True
        yes=np.ones_like(a)
        self.assertGreater(d.bridge(a,yes,yes,yes,guard),0)
        self.assertFalse(a[17,19])
        self.assertTrue(a[22,19])
    def test_speck(self):
        lab=np.ones((50,50),'uint8')
        lab[21,23]=2
        fixed,count=d.smooth(lab,np.ones_like(lab),3)
        self.assertEqual(count,1)
        self.assertEqual(fixed[21,23],1)
    def test_finishes(self):
        self.assertEqual(d.material([180,180,180],1)[0],'Metallic')
        self.assertEqual(d.material([230,210,12],1)[0],'Gloss')
        self.assertEqual(d.material([1,2,3],0)[0],'Pearl')
