"""Check nine embedded notebooks, prepared cache reuse, and result collection."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).parent/'revision_training'
if not (ROOT/'train_revision.py').exists(): ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import train_revision as tr
spec=importlib.util.spec_from_file_location('collector',ROOT/'colab_cuda/collect_results.py')
collector=importlib.util.module_from_spec(spec); spec.loader.exec_module(collector)


class ColabTests(unittest.TestCase):
    def test_nine_notebooks_same_source_full_settings(self):
        source=(ROOT/'train_revision.py').read_text(encoding='utf-8')
        expected_hash=hashlib.sha256(source.encode()).hexdigest()
        paths=sorted((ROOT/'colab_cuda').glob('*.ipynb')); self.assertEqual(len(paths),9)
        jobs=set()
        for path in paths:
            n=json.loads(path.read_text()); self.assertEqual(n['metadata']['accelerator'],'GPU')
            values={}
            for cell in n['cells']:
                if cell['cell_type']!='code': continue
                code=''.join(cell['source']); tree=ast.parse(code)
                self.assertNotIn('--time-limit',code)
                for statement in tree.body:
                    if isinstance(statement,ast.Assign) and len(statement.targets)==1 and isinstance(statement.targets[0],ast.Name):
                        try: values[statement.targets[0].id]=ast.literal_eval(statement.value)
                        except (ValueError,TypeError): pass
            self.assertEqual(values['RUNNER_SOURCE'],source)
            self.assertEqual(values['RUNNER_SHA256'],expected_hash)
            self.assertEqual(values['SEEDS'],[42,43,44]); self.assertEqual(values['EPOCHS'],100)
            self.assertEqual(values['BATCH_SIZE'],32); self.assertEqual(values['PATIENCE'],15)
            self.assertFalse(values['RUN_FINAL_TEST'])
            jobs.add((values['DATASET'],values['VARIANT']))
        self.assertEqual(jobs,{(d,v) for d,v,s in collector.EXPECTED})

    def test_prepared_cache_bypasses_original_download(self):
        from argparse import Namespace
        prepared=ROOT/'revision_results/prepared'
        if not prepared.exists(): self.skipTest('Optional real-data caches are not present locally')
        for dataset in ['wisdm','uci']:
            with tempfile.TemporaryDirectory() as t:
                args=Namespace(dataset=dataset,split_seed=42,stride=50,gap_factor=3.,
                        prepared_dir=prepared,output=Path(t),data_dir=Path(t)/'absent_raw')
                with patch.object(tr,'download_data',side_effect=AssertionError('Original server should not be used')):
                    cache,meta=tr.prepare(args)
                self.assertEqual(meta['config']['dataset'],dataset)
                self.assertTrue((cache/'scaler.npz').exists())

    def test_collector_complete_missing_and_duplicate(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for d,v,s in collector.EXPECTED:
                folder=root/f'{d}_{v}'/'runs'/d/v/f'seed_{s}'; folder.mkdir(parents=True)
                cfg=dict(dataset=d,variant=v,seed=s,manifest_sha256=d+'-manifest',script_sha256='shared-code',
                    epochs=100,batch_size=32,lr=.0003,patience=15,torch='test-version',parameters=123)
                tr.save_json(folder/'config.json',cfg)
                tr.save_json(folder/'train_complete.json',dict(best_val_accuracy=.8,epochs_completed=50,stop_reason='early_stopping'))
                tr.save_json(folder/'test_metrics.json',dict(dataset=d,variant=v,seed=s,accuracy=.75,macro_f1=.74,checkpoint_epoch=40))
            with redirect_stdout(io.StringIO()): status=collector.collect(root)
            self.assertEqual(status['test_complete'],27)
            import pandas as pd
            self.assertEqual(len(pd.read_csv(root/'combined_results/summary_test.csv')),9)
            self.assertEqual(len(pd.read_csv(root/'combined_results/paired_seed_deltas.csv')),21)
            one=next(root.rglob('test_metrics.json')); backup=one.read_text(); one.unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete study'): collector.collect(root)
            with redirect_stdout(io.StringIO()): status=collector.collect(root,True)
            self.assertEqual(status['test_complete'],26)
            one.write_text(backup)
            config=next(root.rglob('config.json')); (root/'duplicate').mkdir()
            (root/'duplicate/config.json').write_text(config.read_text())
            with self.assertRaisesRegex(ValueError,'Duplicate experiment'): collector.collect(root)


if __name__=='__main__': unittest.main()
