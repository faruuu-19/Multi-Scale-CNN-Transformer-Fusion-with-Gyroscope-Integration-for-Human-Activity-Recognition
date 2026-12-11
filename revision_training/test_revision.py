"""Fast CPU tests using synthetic data; no downloads or research results."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import train_revision as tr


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tr.get_device('cpu')

    def test_architectures_and_parameter_counts(self):
        for name in tr.VARIANTS:
            m=tr.RevisionModel(name,18)
            logits=m(torch.randn(2,24,m.channels))
            self.assertEqual(tuple(logits.shape),(2,18))
            logits.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        self.assertEqual(sum(p.numel() for p in tr.RevisionModel('full6',18).parameters()),874010)
        self.assertEqual(sum(p.numel() for p in tr.RevisionModel('full6',6).parameters()),872462)

    def test_baseline_matches_stated_paper_dimensions(self):
        m=tr.RevisionModel('baseline3',18)
        self.assertEqual(m.front.in_features,3); self.assertEqual(m.front.out_features,128)
        self.assertEqual(len(m.blocks),2)
        self.assertEqual(m.blocks[0].self_attn.num_heads,4)
        self.assertFalse(m.blocks[0].norm_first)
        self.assertEqual(m.se.fc[0].in_features,128); self.assertEqual(m.se.fc[0].out_features,8)
        self.assertIsInstance(m.pool,tr.Pool)
        self.assertEqual(m.pool.fc[0].out_features,64)
        self.assertIsInstance(m.pool.fc[1],torch.nn.Tanh)
        self.assertEqual(m.head.in_features,128); self.assertEqual(m.head.out_features,18)

    def test_windows_respect_gaps_and_labels(self):
        n=20
        frame=pd.DataFrame(dict(subject=[1600]*n,label=['A']*10+['B']*10,
                    timestamp=list(range(10))+list(range(100,110))))
        for c in ['x','y','z','gx','gy','gz']: frame[c]=np.arange(n,dtype=np.float32)
        x,y,prov,raw,gap=tr.continuous_windows(frame,4,2,3)
        self.assertEqual(len(x),8)
        self.assertTrue(all(end-start==3 for _,start,end in prov))
        self.assertEqual(y,['A']*4+['B']*4)

    def test_subject_disjoint_and_repeatable(self):
        a=tr.split_subjects(range(1600,1651),42,(35,8,8))
        self.assertEqual(a,tr.split_subjects(range(1600,1651),42,(35,8,8)))
        self.assertEqual(len(set(a['train']+a['val']+a['test'])),51)

    def test_reject_ambiguous_sensor_keys(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'sensor.txt'; p.write_text('1600,A,10,1,2,3;\n1600,A,10,4,5,6;\n')
            with self.assertRaisesRegex(ValueError,'Conflicting timestamp'): tr.read_sensor(p)

    def test_train_resume_and_separate_test(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); cache=root/'prepared'; cache.mkdir()
            rng=np.random.default_rng(9)
            for part,n in [('train',12),('val',6),('test',6)]:
                np.save(cache/f'{part}_x.npy',rng.normal(size=(n,16,6)).astype(np.float32))
                np.save(cache/f'{part}_y.npy',np.arange(n,dtype=np.int64)%2)
                np.save(cache/f'{part}_provenance.npy',np.full((n,3),1600))
            np.savez(cache/'scaler.npz',mean=np.zeros(6,dtype=np.float32),std=np.ones(6,dtype=np.float32))
            tr.save_json(cache/'manifest.json',{'synthetic':True})
            meta={'classes':['A','B']}
            args=argparse.Namespace(dataset='wisdm',output=root,epochs=2,batch_size=2,lr=.0003,
                                    patience=15,resume=False,stage='train')
            original=tr.save_checkpoint; interrupted=False
            def interrupt(path,state):
                nonlocal interrupted
                original(path,state)
                if path.name=='last.pt' and not interrupted:
                    interrupted=True; raise InterruptedError('simulated interruption')
            real_init=tr.HARData.__init__
            def forbid_test(self,cache,part,*a,**kw):
                if part=='test': raise AssertionError('Training touched test data')
                real_init(self,cache,part,*a,**kw)
            with patch.object(tr.HARData,'__init__',forbid_test):
                with patch.object(tr,'save_checkpoint',interrupt):
                    with self.assertRaises(InterruptedError): tr.run_one(args,cache,meta,'full6',42,torch.device('cpu'))
                args.resume=True
                tr.run_one(args,cache,meta,'full6',42,torch.device('cpu'))
            folder=root/'runs/wisdm/full6/seed_42'
            self.assertFalse((folder/'test_metrics.json').exists())
            self.assertEqual(len(json.loads((folder/'history.json').read_text())),2)
            # Resuming at an epoch boundary must reproduce the uninterrupted CPU run.
            resumed=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)['model']
            args.output=root/'uninterrupted'; args.resume=False
            tr.run_one(args,cache,meta,'full6',42,torch.device('cpu'))
            uninterrupted=torch.load(args.output/'runs/wisdm/full6/seed_42/last.pt',map_location='cpu',weights_only=False)['model']
            for key in resumed: self.assertTrue(torch.equal(resumed[key],uninterrupted[key]),key)
            args.output=root; args.resume=True
            args.stage='test'; tr.run_one(args,cache,meta,'full6',42,torch.device('cpu'))
            metrics=json.loads((folder/'test_metrics.json').read_text())
            self.assertEqual(sum(sum(r) for r in metrics['confusion_matrix']),6)
            tr.summarize(root); self.assertTrue((root/'summary_test.csv').exists())


if __name__=='__main__': unittest.main()
