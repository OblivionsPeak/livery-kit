import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from kit import concept, first_pass as fp


class FirstPassTests(unittest.TestCase):
    def test_smooth_alignment(self):
        im = Image.fromarray(np.arange(225,dtype='uint8').reshape(15,15)).convert('RGB')
        pts = [(2,2),(12,2),(12,12),(2,12),(7,7)]
        rgb, valid = concept.fit(im, im.size, [(p,p) for p in pts], smooth=True)
        self.assertEqual(valid.sum(), 121)
        np.testing.assert_allclose(rgb[valid], np.array(im)[valid], atol=1)

    def test_clearance(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t)/'check.png'
            im = Image.new('RGBA',(8,8),'red')
            im.save(path)
            with self.assertRaises(ValueError):
                fp.read_alpha(path,8)
            im.putpixel((3,4),(255,0,0,0))
            im.save(path)
            a = fp.read_alpha(path,8)
            mask = fp.reserve(fp.CAR,8,False,a)
            self.assertEqual(mask.sum(),63)
            self.assertFalse(mask[4,3])
            with self.assertRaises(ValueError):
                fp.read_alpha(path,16)

    def test_number_fields(self):
        mask = fp.reserve(fp.CAR,2048,True,None)
        self.assertTrue(mask[1024,1810] and mask[290,1300] and mask[1758,1300])
        np.testing.assert_array_equal(mask,mask[::-1])
        self.assertFalse(fp.reserve('other',2048,True,None).any())   # no FIELDS or number_fields: nothing reserved

    def test_starter(self):
        options = dict.fromkeys(fp.FEATURES, True)
        options['palette'] = fp.palette(Image.new('RGB',(32,32),'navy'))
        full = fp.layout('Test',options,False)
        self.assertFalse(full['template_decals'])
        self.assertEqual(full['art'],{})
        for k in fp.FEATURES:
            reduced = fp.layout('Test',dict(options,**{k:False}),False)
            self.assertLess(len(reduced['steps']),len(full['steps']))


if __name__ == '__main__':
    unittest.main()

