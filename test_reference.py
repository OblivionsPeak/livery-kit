import json,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from kit import reference as ref,local_review as ai,design

class GuidanceTests(unittest.TestCase):
    def test_scenery(self):
        a=np.ones((128,500),'uint8')
        a[60:90,200:240]=2
        a[63,211]=0
        a[15,20]=2
        v=ref.simplify(a,np.array([[10,2,3],[245,245,245],[200,30,44]]))
        self.assertEqual(v[63,211],2)
        self.assertEqual(v[15,20],0)
        self.assertEqual(v[80,400],0)

    def test_two_view_balance(self):
        colors=np.array([[1,2,4],[50,150,30]],'uint8')
        a=np.full((20,30,3),[65,195,39],dtype='f')
        np.testing.assert_array_equal(ref.balance({'a':a,'b':a*0},colors),colors)
        improved=ref.balance({'a':a,'b':a},colors)
        self.assertGreater(improved[1,1],150)
        np.testing.assert_array_equal(colors[0],improved[0])

    def test_legacy_mode(self):
        with patch.object(design.concept,'create') as make:
            design.generate(None,'test',None,dict(side=[0]*4,auto1=[0]*4),guided=False)
            self.assertFalse(make.call_args.kwargs['starter']['guided'])

    def test_no_untrusted_actions(self):
        for answer in [dict(summary='!'*90,focus='shape'),dict(focus='shape',summary='a b c d',run='edit'),{},None]:
            with self.assertRaises(ValueError):ai.validate(answer)

    def test_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'out').mkdir()
            (d/'_cache/concept').mkdir(parents=True)
            (d/'design.json').write_text(json.dumps(dict(boxes=dict(side=[0,0,80,32]))))
            for f in ['_cache/concept/source.png','out/side.png']:
                Image.new('RGB',(90,50)).save(d/f)
            def fail(images):raise TimeoutError()
            self.assertIn('error',ai.review(d,fail))
            before=(d/'out/side.png').read_bytes()
            result=ai.review(d,lambda images:dict(focus='palette',summary='Green is too dark.'))
            self.assertEqual(result['status'],'Advisory only')
            self.assertEqual(before,(d/'out/side.png').read_bytes())

    def test_shelf_reserved_for_overhead(self):
        isl=np.full((2048,2),162,'uint8')
        paint=np.full_like(isl,2)
        with patch.object(ref.concept,'camera',return_value={}),patch.object(ref.cal,'projected',return_value=(isl,isl,isl)):
            mapped=ref.project_side(None,isl,paint,np.ones((100,600),'uint8'),(250,55,390,90))
        self.assertEqual(mapped,{})
        self.assertTrue(np.all(paint==2))

