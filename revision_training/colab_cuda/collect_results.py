"""Combine nine notebook folders after the three collaborators finish.

python collect_results.py --root /path/to/full_e100_b32_split42
Use --allow-incomplete only for an explicitly partial progress report.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

VARIANTS=['baseline3','full3','full6','no_cnn','single_scale','no_outer_skip','no_se','mean_pool']
EXPECTED={(d,v,s) for d,variants in [('wisdm',VARIANTS),('uci',['full6'])] for v in variants for s in [42,43,44]}


def collect(root,allow_incomplete=False,source_policy=True):
    records={}; manifests={}; shared=None; script=None; torch_version=None; script_hashes=set()
    policy_path=Path(__file__).with_name('runner_compatibility.json')
    policy=json.loads(policy_path.read_text())['allowed_script_sha256_by_variant'] if source_policy and policy_path.exists() else None
    for path in sorted(root.rglob('config.json')):
        cfg=json.loads(path.read_text())
        if not all(k in cfg for k in ['dataset','variant','seed','manifest_sha256','script_sha256']): continue
        key=(cfg['dataset'],cfg['variant'],cfg['seed'])
        if key not in EXPECTED: raise ValueError(f'Unexpected experiment: {key} at {path}')
        if key in records: raise ValueError(f'Duplicate experiment: {key}. Keep one authoritative result for each job.')
        settings=tuple(cfg[k] for k in ['epochs','batch_size','lr','patience'])
        if shared is not None and shared!=settings: raise ValueError('Training settings differ; do not combine different studies.')
        shared=settings
        if policy is not None:
            if cfg['script_sha256'] not in policy.get(cfg['variant'],[]):
                raise ValueError(f'Unapproved implementation for {key}. For baseline3, rerun the corrected notebook 01; old baseline results are not accepted.')
        elif script is not None and script!=cfg['script_sha256']: raise ValueError('Runner code hashes differ; investigate before pooling.')
        script=cfg['script_sha256']
        script_hashes.add(script)
        if torch_version is not None and torch_version!=cfg['torch']: raise ValueError('Torch versions differ; investigate before pooling.')
        torch_version=cfg['torch']
        if cfg['dataset'] in manifests and manifests[cfg['dataset']]!=cfg['manifest_sha256']:
            raise ValueError('Dataset preprocessing or subject splits differ.')
        manifests[cfg['dataset']]=cfg['manifest_sha256']
        folder=path.parent; completion_path=folder/'train_complete.json'; metric_path=folder/'test_metrics.json'
        record=dict(dataset=key[0],variant=key[1],seed=key[2],parameters=cfg['parameters'],
                    complete=False,accuracy=None,macro_f1=None,best_validation_accuracy=None,epochs_completed=None)
        if completion_path.exists():
            completion=json.loads(completion_path.read_text())
            record.update(best_validation_accuracy=completion['best_val_accuracy'],epochs_completed=completion['epochs_completed'],
                          stop_reason=completion.get('stop_reason','unknown'))
        if metric_path.exists():
            if not completion_path.exists(): raise ValueError('Test metrics exist without training completion')
            metric=json.loads(metric_path.read_text())
            if (metric['dataset'],metric['variant'],metric['seed'])!=key: raise ValueError('Metric identity mismatch')
            if not (np.isfinite(metric['accuracy']) and np.isfinite(metric['macro_f1'])): raise ValueError('Nonfinite metrics')
            record.update(complete=True,accuracy=metric['accuracy'],macro_f1=metric['macro_f1'],checkpoint_epoch=metric['checkpoint_epoch'])
        records[key]=record
    missing=sorted(EXPECTED-set(records)); pending=sorted(k for k,r in records.items() if not r['complete'])
    status=dict(expected_runs=len(EXPECTED),found_runs=len(records),test_complete=sum(r['complete'] for r in records.values()),
                missing_jobs=missing,pending_test=pending,runner_sha256s=sorted(script_hashes),torch=torch_version,
                note='Training seed variability on a fixed subject split; no significance test is performed.')
    if (missing or pending) and not allow_incomplete:
        raise ValueError(f'Incomplete study: {len(missing)} missing jobs, {len(pending)} without final test. Finish these first, or use --allow-incomplete for a labeled progress report. Details: {status}')
    dest=root/'combined_results'; dest.mkdir(exist_ok=True)
    (dest/'completion_status.json').write_text(json.dumps(status,indent=2))
    df=pd.DataFrame(records.values()); df.to_csv(dest/'all_runs.csv',index=False)
    done=df[df.complete] if not df.empty else df
    if done.empty:
        print('Progress report saved; no final test results yet.'); return status
    summary=done.groupby(['dataset','variant']).agg(runs=('seed','count'),accuracy_mean=('accuracy','mean'),
        accuracy_std=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_std=('macro_f1','std')).reset_index()
    summary.to_csv(dest/'summary_test.csv',index=False)
    contrasts=[('full3','baseline3'),('full6','full3'),('full3','no_cnn'),('full3','single_scale'),
               ('full3','no_outer_skip'),('full3','no_se'),('full3','mean_pool')]
    deltas=[]
    for left,right in contrasts:
        for seed in [42,43,44]:
            a=records.get(('wisdm',left,seed)); b=records.get(('wisdm',right,seed))
            if a and b and a['complete'] and b['complete']:
                deltas.append(dict(comparison=f'{left} minus {right}',seed=seed,
                    accuracy_delta_pp=100*(a['accuracy']-b['accuracy']),macro_f1_delta_pp=100*(a['macro_f1']-b['macro_f1'])))
    if deltas:
        delta=pd.DataFrame(deltas); delta.to_csv(dest/'paired_seed_deltas.csv',index=False)
        delta.groupby('comparison').agg(runs=('seed','count'),accuracy_delta_mean_pp=('accuracy_delta_pp','mean'),
            accuracy_delta_std_pp=('accuracy_delta_pp','std'),macro_f1_delta_mean_pp=('macro_f1_delta_pp','mean'),
            macro_f1_delta_std_pp=('macro_f1_delta_pp','std')).reset_index().to_csv(dest/'paired_delta_summary.csv',index=False)
    print(summary.to_string(index=False)); print('Saved to',dest)
    if missing or pending: print('PARTIAL results only:',status)
    return status


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--allow-incomplete',action='store_true'); args=p.parse_args()
    if not args.root.is_dir(): p.error('Results root does not exist')
    collect(args.root,args.allow_incomplete)
