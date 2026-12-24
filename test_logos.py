import tempfile,unittest
from pathlib import Path
from PIL import Image
import numpy as np
from kit import logos,local_review as review

class AssetTests(unittest.TestCase):
    def test_library(self):
        with tempfile.TemporaryDirectory() as root:
            f=Path(root)/'art.png'
            Image.new('RGBA',(80,30),'red').save(f)
            key=logos.store(root,f)
            self.assertEqual(key,logos.store(root,f))
            self.assertEqual(logos.fetch(root,key).size,(80,30))
            with self.assertRaises(ValueError):logos.fetch(root,'../unsafe')
            (Path(root)/'logo-library'/(key+'.png')).write_bytes(b'changed')
            with self.assertRaises(ValueError):logos.fetch(root,key)
    def test_transparency(self):
        with self.assertRaises(ValueError):logos.normalize(Image.new('RGBA',(18,18)))
        im=Image.new('RGBA',(84,78))
        im.paste('white',(7,9,10,16))
        self.assertEqual(logos.normalize(im).size,(3,7))
    def test_panel_and_guard(self):
        isl=np.full((2048,60),115,'uint8')
        isl[:,34:]=0
        blocked=np.zeros_like(isl,bool)
        blocked[:,28:30]=True
        raster=np.full((16,16,4),255,'uint8')
        plan=[(115,30,1120,16,16,raster,False)]
        c=np.zeros_like(isl)
        table=np.array([[0,0,0],[255,255,255]])
        ops=logos.layers(plan,isl,blocked,c,table)
        self.assertTrue(np.array_equal(c,c[::-1]))
        self.assertTrue(c[1120,31])
        self.assertFalse(c[blocked|(isl==0)].any())
        for paint in (True,False):
            a=np.zeros((*isl.shape,3),'f')
            logos.apply(a,ops,table,paint)
            self.assertTrue(np.array_equal(a[:,:,0]>0,c>0))
    def test_alpha_mix(self):
        a=np.zeros((5,5,3),'f')
        op=[((np.array([1]),np.array([2])),np.full((1,3),200),np.array([[.5]]),False)]
        logos.apply(a,op,np.zeros((1,3)),True)
        self.assertEqual(a[1,2,1],100)
    def test_empty_heat(self):
        self.assertEqual(review.regions(np.zeros((327,1014,3))),[])
    def test_constrained_review(self):
        heat=np.zeros((327,1014,3))
        heat[100:122,200:305]=[246,83,58]
        heat[170:185,430:500]=[246,83,58]
        picks=review.regions(heat)
        self.assertEqual(len(picks),2)
        im=Image.new('RGB',(1014,327))
        with tempfile.TemporaryDirectory() as folder:
            for reply,choice in [('Row 2.',2),('0',0),('3',0),('missing wing',0)]:
                audit={}
                review.rank(Path(folder),im,im,picks,audit,lambda images:dict(summary=reply))
                self.assertEqual(audit['model_row'],choice)
                self.assertNotIn('wing',audit['summary'])
                self.assertIn('sidepod' if choice==2 else 'rear fin',audit['summary'])

