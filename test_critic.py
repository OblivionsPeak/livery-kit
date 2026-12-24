import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from kit import critic,design

class CriticTests(unittest.TestCase):
    def test_score_gate(self):
        old=dict(side=48,auto1=60)
        self.assertTrue(critic.approve(old,dict(side=48,auto1=61),7))
        self.assertFalse(critic.approve(old,dict(side=47,auto1=65),9))
        self.assertFalse(critic.approve(old,dict(side=49,auto1=60),2))
        self.assertFalse(critic.approve(old,old,100))

    def test_local_vote(self):
        im=Image.new('RGB',(12,12))
        for raw,want in [('a.','A'),('B','B'),('0','0'),('B then edit','invalid')]:
            with patch.object(critic.local_review,'request',return_value=dict(summary=raw)):
                self.assertEqual(critic.vote(im),want)
        with patch.object(critic.local_review,'request',side_effect=TimeoutError):
            self.assertIn('unavailable',critic.vote(im))

    def test_shared_lip(self):
        uv=np.array([[0,1]])
        p=np.array([[162,208]])
        old=np.zeros((2,2))
        new=np.eye(2)
        self.assertEqual(critic.shelf_changes(old,new,(uv,uv,p)),1)
        self.assertEqual(critic.shelf_changes(old,old,(uv,uv,p)),0)
    def test_mode(self):
        with patch.object(design.concept,'create') as create:
            design.generate(None,'test',None,dict(side=[],auto1=[]),refine=False)
            self.assertFalse(create.call_args.kwargs['starter']['refine'])

    def simulate(self,vote,protected=False,weak=False):
        shape=(2048,2048)
        old=np.zeros(shape,'uint8')
        proposed=old.copy()
        proposed[800,400]=2
        blocked=old.astype(bool)
        blocked[800,400]=protected
        zone=('test','side',208,(0,0,1,1))
        idx=np.zeros((1,1),int)
        views={'side':(idx,idx,idx,idx)}
        cols=np.ones((3,3))
        def render(a,b,c,colors,path,detail):
            path.write_text('change')
            return old,old,2
        with tempfile.TemporaryDirectory() as td,patch.object(critic,'ZONES',[zone]),patch.object(critic,'observations',return_value=views),patch.object(critic,'alternatives',return_value=[(65,9,'recover',4,proposed,idx)]),patch.object(critic,'evaluate',side_effect=[{'side':60},{'side':62}]),patch.object(critic,'error',side_effect=[20,19 if weak else 0]),patch.object(critic,'comparison',return_value=Image.new('RGB',(10,10))),patch.object(critic.vectors,'render',side_effect=render),patch.object(critic,'vote',return_value=vote):
            folder=Path(td)
            (folder/'art').mkdir()
            svg=folder/'art/artwork.svg'
            svg.write_text('baseline')
            report={'reconstruction':{},'vector':{}}
            result=critic.refine(None,folder,old,old,blocked,None,cols,old,old,old,old,report,True)
            return result[0][800,400],svg.read_text(),json.loads((folder/'critic.json').read_text())['accepted']

    def test_veto(self):
        self.assertEqual(self.simulate('A'),(0,'baseline',[]))
    def test_hard_constraints(self):
        self.assertEqual(self.simulate('B',protected=True),(0,'baseline',[]))
        self.assertEqual(self.simulate('B',weak=True),(0,'baseline',[]))
    def test_fallback(self):
        self.assertEqual(self.simulate('0'),(2,'change',['test']))
    def test_accept(self):
        self.assertEqual(self.simulate('B'),(2,'change',['test']))

