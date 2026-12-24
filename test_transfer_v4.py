import unittest
import numpy as np
from PIL import Image
from kit import transfer_v4 as v4, first_pass as fp


class TransferV4(unittest.TestCase):
    def test_guard(self):
        mask=np.zeros((2048,2048),bool)
        mask[2047-500-30:2047-500+30,470:530]=True
        slot=['flank','badge',500,500,12,0]
        image=Image.new('RGBA',(20,20),'white')
        panel=np.ones_like(mask)
        support=np.ones_like(mask,dtype='uint8')
        self.assertIsNone(v4.placement(image,slot,panel,mask,support,True))
        self.assertEqual(v4.placement(image,slot,panel,mask,support,False)['height'],12)

    def test_fit(self):
        colors=[[15,30,50],[200,210,220],[110,210,44]]
        x,y=np.meshgrid(np.arange(120,240),np.arange(1100,1190))
        rgb=np.array(colors)[((x>=152)&(x<=202)&(y>=1130)&(y<=1150)).astype(int)]
        samples={'auto1':(x.ravel(),y.ravel(),np.ones(x.size),rgb.reshape(-1,3))}
        steps=[dict(op='poly',islands=['nose'],material='trim',points=[[[140,1130],[190,1130],[190,1150],[140,1150]]])]
        result=v4.fit_group(steps,('nose',),samples,{'nose':[1]},colors)
        self.assertGreater(result['final'],result['initial'])
        self.assertEqual(result['offset'],[12,0])

    def test_empty_crops(self):
        with self.assertRaises(ValueError):
            v4.observations(None,Image.new('RGB',(32,32)),{},None)

    def test_swatches(self):
        p=v4.palette(Image.new('RGB',(20,20),'white'))
        self.assertEqual(np.shape(p),(3,3))
        self.assertLessEqual(np.max(p),255)

