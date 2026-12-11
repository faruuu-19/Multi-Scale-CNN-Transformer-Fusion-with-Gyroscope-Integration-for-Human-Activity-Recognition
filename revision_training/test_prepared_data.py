"""Real-data checks, optional when local caches are absent. No test model evaluation."""
from pathlib import Path
import json,unittest
import numpy as np
import torch
import train_revision as tr

PREPARED=Path(__file__).resolve().parents[1]/'prepared_validation/prepared'


class PreparedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PREPARED.exists():raise unittest.SkipTest('Local prepared caches are absent')

    def test_wisdm_real_partitions_have_no_shared_raw_samples(self):
        cache=next(PREPARED.glob('wisdm_*'));m=json.loads((cache/'manifest.json').read_text())
        self.assertEqual(m['config']['protocol'],'within_person_raw_blocks_64_16_20')
        self.assertTrue(m['no_raw_sample_overlap_verified'])
        provenance={p:np.load(cache/f'{p}_provenance.npy') for p in ['train','val','test']}
        for p in provenance:
            self.assertEqual(set(provenance[p][:,0]),set(range(1600,1651)))
        for a,b in [('train','val'),('train','test'),('val','test')]:
            self.assertFalse(tr.intervals_overlap(provenance[a],provenance[b]))

    def test_scaler_matches_only_training_windows(self):
        cache=next(PREPARED.glob('wisdm_*'));x=np.load(cache/'train_x.npy',mmap_mode='r')
        sums=np.zeros(6);sq=np.zeros(6);n=0
        for start in range(0,len(x),256):
            v=np.asarray(x[start:start+256]).reshape(-1,6).astype(np.float64)
            sums+=v.sum(0);sq+=(v*v).sum(0);n+=len(v)
        stats=np.load(cache/'scaler.npz');mean=sums/n;std=np.sqrt(sq/n-mean*mean)
        np.testing.assert_allclose(stats['mean'],mean,rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(stats['std'],std,rtol=1e-6,atol=1e-6)

    def test_sensor_fusion_uses_identical_accelerometer_examples(self):
        cache=next(PREPARED.glob('wisdm_*'))
        for part in ['train','val','test']:
            a=tr.HARData(cache,part,3,False);b=tr.HARData(cache,part,6,False)
            for i in [0,len(a)//2,len(a)-1]:
                self.assertEqual(a[i][1],b[i][1]);self.assertTrue(torch.equal(a[i][0],b[i][0][:,:3]))

    def test_uci_official_split_remains_subject_disjoint(self):
        cache=next(PREPARED.glob('uci_*'))
        sets={p:set(np.load(cache/f'{p}_provenance.npy').tolist()) for p in ['train','val','test']}
        for a,b in [('train','val'),('train','test'),('val','test')]:self.assertFalse(sets[a]&sets[b])
        self.assertEqual(len(np.load(cache/'test_y.npy')),2947)


if __name__=='__main__':unittest.main()
