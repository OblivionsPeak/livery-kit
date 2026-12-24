import unittest
from PIL import Image
from kit import design,sheet_layout as sl

class LayoutTests(unittest.TestCase):
    def test_wrong_strips(self):
        self.assertFalse(sl.plausible({'side':[50,110,1080,220],'auto1':[30,400,1200,500]}))
        self.assertFalse(sl.plausible({}))

    def test_valid(self):
        self.assertTrue(sl.plausible({'side':[50,100,1050,350],'auto1':[40,400,1000,800]}))

    def test_empty(self):
        self.assertEqual(design.detect(Image.new('RGB',(800,450))),{})
        self.assertEqual(sl.panels(Image.new('RGB',(220,220))),{})

    def test_two_bands(self):
        im=Image.new('RGB',(1200,800))
        im.paste('orange',(50,50,1150,300))
        im.paste('green',(80,400,1120,780))
        self.assertEqual(design.detect(im),design.detect_bands(im))
        self.assertTrue(sl.plausible(design.detect(im)))
