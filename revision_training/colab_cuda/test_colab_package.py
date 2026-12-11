from pathlib import Path
import ast,hashlib,json,tempfile,unittest,sys,io,csv
from contextlib import redirect_stdout
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT))
import collect_results as collector
import train_revision as tr


class ColabPackageTests(unittest.TestCase):
    def test_all_nine_notebooks_have_full_original_settings_and_one_source(self):
        source=(ROOT/'train_revision.py').read_text(encoding='utf8');sha=hashlib.sha256(source.encode()).hexdigest()
        paths=sorted(HERE.glob('*.ipynb'));self.assertEqual(len(paths),9);jobs=set()
        for path in paths:
            n=json.loads(path.read_text(encoding='utf8'));values={}
            self.assertEqual(n['metadata']['accelerator'],'GPU')
            for cell in n['cells']:
                if cell['cell_type']!='code':continue
                code=''.join(cell['source']);self.assertNotIn('--time-limit',code)
                for node in ast.parse(code).body:
                    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                        try:values[node.targets[0].id]=ast.literal_eval(node.value)
                        except (ValueError,TypeError):pass
            self.assertEqual(values['RUNNER_SOURCE'],source);self.assertEqual(values['RUNNER_SHA256'],sha)
            self.assertEqual(values['EPOCHS'],100);self.assertEqual(values['BATCH_SIZE'],128)
            self.assertEqual(values['PATIENCE'],15);self.assertEqual(values['SEEDS'],[42,43,44])
            self.assertFalse(values['RUN_FINAL_TEST'])
            jobs.add((values['DATASET'],values['VARIANT']))
            full=''.join(''.join(c['source']) for c in n['cells'])
            self.assertIn('HAR_original_scope_v2',full)
            self.assertEqual(values['ASSET']['protocol'],n['metadata']['har_revision']['evaluation_protocol'])
        self.assertEqual(jobs,{(d,v) for d,v,s in collector.EXPECTED})

    def make_study(self,root):
        policy=json.loads((HERE/'runner_compatibility.json').read_text())['allowed_script_sha256_by_variant']
        for d,v,s in collector.EXPECTED:
            folder=root/f'{d}_{v}'/'runs'/d/v/f'seed_{s}';folder.mkdir(parents=True)
            protocol='within_person_raw_blocks_64_16_20' if d=='wisdm' else 'official_uci_subject_test_validation_from_train'
            cfg=dict(version='revision-2-original-scope',dataset=d,variant=v,seed=s,manifest_sha256=d+'-manifest',
                script_sha256=policy[v][0],epochs=100,batch_size=128,lr=.0003,patience=15,torch='test-version',parameters=123,evaluation_protocol=protocol)
            tr.save_json(folder/'config.json',cfg)
            tr.save_json(folder/'train_complete.json',dict(best_val_accuracy=.8,epochs_completed=50,stop_reason='early_stopping'))
            labels=list('ABCDEFGHIJKLMOPQRS') if d=='wisdm' else ['Walking','Walking Upstairs','Walking Downstairs','Sitting','Standing','Laying']
            predicted=labels.copy();predicted[-1]=labels[0]
            with open(folder/'test_predictions.csv','w',newline='') as f:
                w=csv.writer(f);w.writerow(['index','subject','true_code','predicted_code','raw_start_timestamp','raw_end_timestamp'])
                for i,(y,p) in enumerate(zip(labels,predicted)):w.writerow([i,1600 if d=='wisdm' else 2,y,p,i*200,i*200+199])
            metric=dict(dataset=d,variant=v,seed=s,accuracy=accuracy_score(labels,predicted),
                macro_f1=f1_score(labels,predicted,labels=labels,average='macro',zero_division=0),checkpoint_epoch=40,
                evaluated_examples=len(labels),prediction_sha256=tr.digest(folder/'test_predictions.csv'))
            tr.save_json(folder/'test_metrics.json',metric)

    def test_collector_combines_only_matching_complete_study(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.make_study(root)
            with redirect_stdout(io.StringIO()):status=collector.collect(root)
            self.assertEqual(status['test_complete'],27)
            self.assertEqual(len(pd.read_csv(root/'combined_results/summary_test.csv')),9)
            self.assertEqual(len(pd.read_csv(root/'combined_results/paired_seed_deltas.csv')),21)
            one=next(root.rglob('test_metrics.json'));backup=one.read_text();one.unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete study'):collector.collect(root)
            with redirect_stdout(io.StringIO()):partial=collector.collect(root,True)
            self.assertEqual(partial['test_complete'],26);one.write_text(backup)
            config=next(root.rglob('config.json'));cfg=json.loads(config.read_text());cfg['version']='revision-1';tr.save_json(config,cfg)
            with self.assertRaisesRegex(ValueError,'Old or different evaluation protocol'):collector.collect(root)

    def test_collector_rejects_corrupted_predictions(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.make_study(root)
            prediction=next(root.rglob('test_predictions.csv'))
            prediction.write_text(prediction.read_text()+'corrupted\n')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):collector.collect(root)

    def test_collector_recomputes_metrics_from_predictions(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.make_study(root);metric=next(root.rglob('test_metrics.json'))
            obj=json.loads(metric.read_text());obj['accuracy']=.01;tr.save_json(metric,obj)
            with self.assertRaisesRegex(ValueError,'metrics do not match'):collector.collect(root)


if __name__=='__main__':unittest.main()
