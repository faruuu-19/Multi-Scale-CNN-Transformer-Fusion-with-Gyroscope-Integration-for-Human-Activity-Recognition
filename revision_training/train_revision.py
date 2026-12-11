"""Original-scope HAR experiments with separated raw-data evaluation blocks. Run --help; no training runs on import."""
from __future__ import annotations
import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
import tempfile
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

VERSION = 'revision-2-original-scope'
WISDM_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00507/wisdm-dataset.zip'
UCI_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip'
VARIANTS = ['baseline3', 'full3', 'full6', 'no_cnn', 'single_scale', 'no_outer_skip', 'no_se', 'mean_pool']


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8'); tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def download_data(root, dataset):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    marker = root / ('wisdm-dataset/raw/phone/accel' if dataset == 'wisdm' else 'UCI HAR Dataset/train')
    if marker.exists(): return
    target = root / (dataset + '.zip')
    if not target.exists():
        print('Downloading', dataset, flush=True)
        partial = target.with_suffix('.zip.part')
        url=WISDM_URL if dataset=='wisdm' else UCI_URL
        # Bound stalled network reads and show progress on a large download.
        with urllib.request.urlopen(url,timeout=60) as response, open(partial,'wb') as f:
            downloaded=0; last_report=0
            while True:
                block=response.read(1024*1024)
                if not block: break
                f.write(block); downloaded+=len(block)
                if downloaded-last_report>=16*1024*1024:
                    print(f'Downloaded {downloaded/1024**2:.0f} MiB',flush=True); last_report=downloaded
        partial.replace(target)
    with zipfile.ZipFile(target) as z:
        for info in z.infolist():
            dest = (root / info.filename).resolve()
            if not dest.is_relative_to(root.resolve()): raise ValueError('Unsafe archive path')
        z.extractall(root)
    if not marker.exists(): raise FileNotFoundError(f'Unexpected dataset layout: {marker}')


def read_sensor(path):
    rows = []; invalid = 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                s, label, t, x, y, z = line.strip().rstrip(';').split(',')
                vals = [float(x), float(y), float(z)]
                if not np.isfinite(vals).all(): raise ValueError('nonfinite')
                rows.append([int(s), label.strip(), int(t), *vals])
            except ValueError: invalid += 1
    df = pd.DataFrame(rows, columns=['subject', 'label', 'timestamp', 'x', 'y', 'z'])
    if df.empty: raise ValueError(f'No valid records: {path}')
    # Exact duplicate records are harmless; ambiguous same-time values are not.
    duplicates = int(df.duplicated().sum()); df = df.drop_duplicates()
    if df.duplicated(['subject', 'timestamp']).any():
        raise ValueError(f'Conflicting timestamp keys in {path}; inspect source rather than silently joining')
    return df, {'invalid_rows': invalid, 'exact_duplicate_rows': duplicates, 'sha256': digest(path)}






def blocked_roles(labels, train_fraction=.64, development_fraction=.80):
    """Assign chronological raw rows inside each contiguous activity recording.

    The same people may occur in each partition. Roles are assigned BEFORE windows.
    """
    labels=np.asarray(labels)
    roles=np.empty(len(labels),dtype=np.int8); blocks=[]
    cuts=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1,len(labels)]
    for recording,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
        a=int(lo)+int((int(hi)-int(lo))*train_fraction)
        b=int(lo)+int((int(hi)-int(lo))*development_fraction)
        roles[lo:a]=0; roles[a:b]=1; roles[b:hi]=2
        blocks.append(dict(recording=recording,label=str(labels[lo]),start=int(lo),train_end=a,val_end=b,end=int(hi)))
    return roles,blocks


def blocked_windows(df, length=200, stride=50):
    """Original single-label sliding windows, dropping all split-crossing windows.

    No timestamp-gap exclusion is added: the original pipeline's matched readings
    are retained. Gap statistics are audited, rather than silently filtering rows.
    """
    if df.empty:raise ValueError('No aligned sensor rows')
    df=df.sort_values('timestamp',kind='stable').reset_index(drop=True)
    t=df.timestamp.to_numpy(dtype=np.int64)
    if len(t)>1 and not np.all(np.diff(t)>0): raise ValueError('Timestamp keys must be unique and ordered')
    labels=df.label.to_numpy(); roles,blocks=blocked_roles(labels)
    values=df[['x','y','z','gx','gy','gz']].to_numpy(dtype=np.float32)
    out={name:[[],[],[]] for name in ['train','val','test']}
    discarded=dict(mixed_activity=0,cross_partition=0)
    for start in range(0,len(df)-length+1,stride):
        end=start+length
        if np.any(labels[start:end]!=labels[start]): discarded['mixed_activity']+=1; continue
        if np.any(roles[start:end]!=roles[start]): discarded['cross_partition']+=1; continue
        part=['train','val','test'][int(roles[start])]
        out[part][0].append(values[start:end]);out[part][1].append(str(labels[start]))
        out[part][2].append([int(df.subject.iloc[0]),int(t[start]),int(t[end-1])])
    for part,(xs,ys,ps) in out.items():
        out[part]=[np.stack(xs) if xs else np.empty((0,length,6),dtype=np.float32),ys,
                   np.asarray(ps,dtype=np.int64).reshape(-1,3)]
    for block in blocks:
        for name,lo,hi in [('train',block['start'],block['train_end']),('val',block['train_end'],block['val_end']),('test',block['val_end'],block['end'])]:
            block[name+'_raw_rows']=hi-lo
            block[name+'_first_timestamp']=int(t[lo]) if hi>lo else None
            block[name+'_last_timestamp']=int(t[hi-1]) if hi>lo else None
    positive=np.diff(t);positive=positive[positive>0]
    median=float(np.median(positive)) if len(positive) else None
    audit=dict(raw_rows=len(df),raw_partition_rows={name:int(np.sum(roles==i)) for i,name in enumerate(out)},
               blocks=blocks,discarded_windows=discarded,median_timestamp_step=median,
               large_timestamp_gaps=int(np.sum(np.diff(t)>3*median)) if median else 0,
               timestamp_gap_filter_applied=False)
    return out,audit


def intervals_overlap(a,b):
    """Conservative raw-sample separation check for monotonic source timestamps."""
    if len(a)==0 or len(b)==0:return False
    for subject in set(a[:,0])&set(b[:,0]):
        left=a[a[:,0]==subject];right=b[b[:,0]==subject]
        left=left[np.argsort(left[:,1])];right=right[np.argsort(right[:,1])]
        i=j=0
        while i<len(left) and j<len(right):
            if left[i,1]<=right[j,2] and right[j,1]<=left[i,2]:return True
            if left[i,2]<right[j,1]:i+=1
            else:j+=1
    return False


def prepare_wisdm(args, cache):
    root=args.data_dir/'wisdm-dataset/raw/phone'
    paths=sorted((root/'accel').glob('*.txt'))
    if len(paths)!=51:raise ValueError('Expected the original 51 WISDM phone files')
    classes=list('ABCDEFGHIJKLMOPQRS');accum={p:[[],[],[]] for p in ['train','val','test']};audit=[]
    sums=np.zeros(6);squares=np.zeros(6);n_observations=0
    for path in paths:
        match=re.search(r'(\d{4})',path.name)
        if not match:raise ValueError('Unknown subject filename')
        subject=int(match[1]);gyro=root/'gyro'/path.name.replace('accel','gyro')
        acc,a=read_sensor(path);gyr,g=read_sensor(gyro)
        if set(acc.subject)!={subject} or set(gyr.subject)!={subject}:raise ValueError('Subject mismatch')
        gyr=gyr.rename(columns={'x':'gx','y':'gy','z':'gz'})
        df=acc.merge(gyr,on=['subject','label','timestamp'],validate='one_to_one',sort=False)
        portions,quality=blocked_windows(df,200,args.stride)
        for part,(x,y,provenance) in portions.items():
            if not set(y).issubset(classes):raise ValueError('Unknown activity code')
            accum[part][0].append(x);accum[part][1].extend(classes.index(c) for c in y);accum[part][2].append(provenance)
            if part=='train' and len(x):
                raw=x.reshape(-1,6).astype(np.float64)
                sums+=raw.sum(0);squares+=(raw*raw).sum(0);n_observations+=len(raw)
        audit.append(dict(subject=subject,accel=a,gyro=g,aligned_rows=len(df),accel_unmatched_rows=len(acc)-len(df),
                         gyro_unmatched_rows=len(gyr)-len(df),windows={k:len(v[0]) for k,v in portions.items()},**quality))
        print(subject,{k:len(v[0]) for k,v in portions.items()},flush=True)
    subjects={};provenances={}
    for part,(xs,ys,ps) in accum.items():
        if set(ys)!=set(range(18)):raise ValueError(f'Missing activity in {part}')
        x=np.concatenate(xs);y=np.asarray(ys,dtype=np.int64);prov=np.concatenate(ps)
        np.save(cache/f'{part}_x.npy',x);np.save(cache/f'{part}_y.npy',y);np.save(cache/f'{part}_provenance.npy',prov)
        subjects[part]=sorted(np.unique(prov[:,0]).tolist());provenances[part]=prov
    for a,b in [('train','val'),('train','test'),('val','test')]:
        if intervals_overlap(provenances[a],provenances[b]):raise AssertionError(f'Shared raw samples: {a}/{b}')
    if not (set(subjects['val'])|set(subjects['test'])).issubset(subjects['train']):
        raise ValueError('The known-participant experiment contains an unseen evaluation participant')
    mean=sums/n_observations;std=np.sqrt(np.maximum(squares/n_observations-mean*mean,0))
    std=np.where(std>0,std,1.)
    np.savez(cache/'scaler.npz',mean=mean.astype(np.float32),std=std.astype(np.float32))
    return dict(subjects=subjects,classes=classes,audit=audit,
        evaluation_scope='subject-dependent, within-recording chronological blocks; not unseen-person or unseen-session generalization',
        nominal_raw_fractions=dict(train=.64,val=.16,test=.20),
        split_rule='For each participant/activity recording, assign chronological raw rows to train/val/test before windowing; discard split-crossing windows.',
        scaler_fit='training windows only, preserving the original full-pipeline normalization weighting',
        no_raw_sample_overlap_verified=True,participants_shared_intentionally=True,
        sensor_channels=['phone_accel_x','phone_accel_y','phone_accel_z','phone_gyro_x','phone_gyro_y','phone_gyro_z'],
        activity_names='Official activity codes retained')




def prepare_uci(args, cache):
    root = args.data_dir/'UCI HAR Dataset'
    def load(part):
        names = [f'{sensor}_{axis}_{part}.txt' for sensor in ['body_acc','body_gyro'] for axis in 'xyz']
        x = np.stack([np.loadtxt(root/part/'Inertial Signals'/n, dtype=np.float32) for n in names], -1)
        y = np.loadtxt(root/part/f'y_{part}.txt', dtype=np.int64) - 1
        s = np.loadtxt(root/part/f'subject_{part}.txt', dtype=np.int64)
        return x, y, s
    x, y, s = load('train'); tx, ty, ts = load('test')
    ids = np.random.default_rng(args.split_seed).permutation(sorted(set(s.tolist())))
    val = set(ids[:4].tolist()); train = set(ids[4:].tolist()); test = set(ts.tolist())
    assert not (train & val or train & test or val & test)
    mask = np.isin(s, list(train)); vm = ~mask
    for part,px,py,ps in [('train',x[mask],y[mask],s[mask]),('val',x[vm],y[vm],s[vm]),('test',tx,ty,ts)]:
        if set(py) != set(range(6)): raise ValueError(f'Missing UCI class in {part}')
        np.save(cache/f'{part}_x.npy',px); np.save(cache/f'{part}_y.npy',py); np.save(cache/f'{part}_provenance.npy',ps)
    # Statistics are fitted exclusively to windows of training subjects.
    np.savez(cache/'scaler.npz', mean=x[mask].mean((0,1)), std=np.maximum(x[mask].std((0,1)),1e-6))
    hashes={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob('*.txt'))}
    return dict(subjects=dict(train=sorted(train),val=sorted(val),test=sorted(test)),
                classes=['Walking','Walking Upstairs','Walking Downstairs','Sitting','Standing','Laying'],
                raw_file_sha256=hashes, scaler_fit='official train-subject subset windows only',
                sensor_channels=['body_acc_x','body_acc_y','body_acc_z','body_gyro_x','body_gyro_y','body_gyro_z'])


def prepare(args):
    config = dict(version=VERSION,dataset=args.dataset,split_seed=args.split_seed,
                  stride=args.stride if args.dataset=='wisdm' else 64,
                  protocol='within_person_raw_blocks_64_16_20' if args.dataset=='wisdm' else 'official_uci_subject_test_validation_from_train')
    key = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
    cache = (getattr(args,'prepared_dir',None) or args.output/'prepared')/f'{args.dataset}_{key}'
    if not (cache/'manifest.json').exists():
        download_data(args.data_dir,args.dataset); cache.mkdir(parents=True,exist_ok=True)
        meta = prepare_wisdm(args,cache) if args.dataset=='wisdm' else prepare_uci(args,cache)
        meta['config']=config
        meta['window_counts']={p:len(np.load(cache/f'{p}_y.npy')) for p in ['train','val','test']}
        meta['class_counts']={p:np.bincount(np.load(cache/f'{p}_y.npy'), minlength=len(meta['classes'])).tolist() for p in ['train','val','test']}
        meta['array_sha256']={p.name:digest(p) for p in sorted(cache.glob('*.npy'))}
        meta['scaler_sha256']=digest(cache/'scaler.npz')
        save_json(cache/'manifest.json',meta)
    meta=json.loads((cache/'manifest.json').read_text())
    if meta['config'] != config: raise ValueError('Cache configuration mismatch')
    for name,expected in meta['array_sha256'].items():
        if digest(cache/name)!=expected: raise ValueError(f'Cache checksum mismatch: {name}')
    if digest(cache/'scaler.npz')!=meta['scaler_sha256']: raise ValueError('Scaler checksum mismatch')
    provenance={}
    for part in ['train','val','test']:
        x=np.load(cache/f'{part}_x.npy',mmap_mode='r');y=np.load(cache/f'{part}_y.npy')
        provenance[part]=np.load(cache/f'{part}_provenance.npy')
        if x.shape!=(len(y),200 if args.dataset=='wisdm' else 128,6):raise ValueError('Cached input dimensions mismatch')
        if len(provenance[part])!=len(y):raise ValueError('Provenance/label dimensions mismatch')
        if set(y.tolist())!=set(range(len(meta['classes']))):raise ValueError('Missing class in cached partition')
    if args.dataset=='wisdm':
        for a,b in [('train','val'),('train','test'),('val','test')]:
            if intervals_overlap(provenance[a],provenance[b]):raise ValueError('Cached WISDM partitions share raw samples')
        if not (set(provenance['val'][:,0])|set(provenance['test'][:,0])).issubset(set(provenance['train'][:,0])):
            raise ValueError('Known-participant protocol contains unseen evaluation people')
    else:
        for a,b in [('train','val'),('train','test'),('val','test')]:
            if set(provenance[a])&set(provenance[b]):raise ValueError('Official UCI subject separation violated')
    return cache,meta


class HARData(Dataset):
    def __init__(self,cache,part,channels,augment=False):
        self.x=np.load(cache/f'{part}_x.npy',mmap_mode='r'); self.y=np.load(cache/f'{part}_y.npy',mmap_mode='r')
        stats=np.load(cache/'scaler.npz'); self.mean=stats['mean'][:channels]; self.std=stats['std'][:channels]
        self.channels=channels; self.augment=augment
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        x=torch.from_numpy(((self.x[i,:,:self.channels]-self.mean)/self.std).copy())
        if self.augment:
            x=x+torch.randn_like(x)*.05; x=x*(.9+.2*torch.rand(1))
            if torch.rand(1).item()<.1: x=x.flip(0)
        return x, int(self.y[i])


class SE(nn.Module):
    def __init__(self,d,reduction=16):
        super().__init__(); b=max(d//reduction,4)
        self.fc=nn.Sequential(nn.Linear(d,b),nn.ReLU(),nn.Linear(b,d),nn.Sigmoid())
    def forward(self,x): return x*self.fc(x.mean(1)).unsqueeze(1)


class Pool(nn.Module):
    def __init__(self,d):
        super().__init__(); self.fc=nn.Sequential(nn.Linear(d,64,bias=False),nn.Tanh(),nn.Linear(64,1,bias=False))
    def forward(self,x): return (x*self.fc(x).softmax(1)).sum(1)


class CNN(nn.Module):
    def __init__(self,c,kernels):
        super().__init__()
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv1d(c,64,k,padding=k//2),nn.BatchNorm1d(64),nn.GELU(),
            nn.Conv1d(64,128,k,padding=k//2),nn.BatchNorm1d(128),nn.GELU()) for k in kernels])
        self.proj=nn.Sequential(nn.Conv1d(128*len(kernels),128,1),nn.BatchNorm1d(128),nn.GELU())
    def forward(self,x): return self.proj(torch.cat([b(x.transpose(1,2)) for b in self.branches],1)).transpose(1,2)


class Block(nn.Module):
    def __init__(self,skip):
        super().__init__(); self.norm=nn.LayerNorm(128); self.skip=skip
        self.layer=nn.TransformerEncoderLayer(128,4,512,dropout=0.,batch_first=True,norm_first=True)
    def forward(self,x):
        y=self.layer(self.norm(x)); return x+y if self.skip else y


class RevisionModel(nn.Module):
    def __init__(self,variant,classes):
        super().__init__(); self.variant=variant
        self.channels=6 if variant=='full6' else 3
        if variant=='baseline3':
            # Paper Sections 3.3-3.7/Table 1: width 128, 2 layers, 4 heads,
            # SE reduction 16, tanh attention hidden width 64, no positional encoding.
            # FFN width 512/dropout .1 are disclosed choices: paper does not state them.
            # Output classes and training protocol are adapted to the matched study.
            self.front=nn.Linear(3,128)
            layer=nn.TransformerEncoderLayer(128,4,512,dropout=.1,batch_first=True)
            self.blocks=nn.ModuleList([deepcopy(layer) for _ in range(2)])
            self.se=SE(128,16); self.pool=Pool(128); self.head=nn.Linear(128,classes)
        else:
            self.front=nn.Linear(self.channels,128) if variant=='no_cnn' else CNN(self.channels,(7,) if variant=='single_scale' else (3,7,15))
            self.blocks=nn.ModuleList([Block(variant!='no_outer_skip') for _ in range(3)])
            self.se=nn.Identity() if variant=='no_se' else SE(128)
            self.pool=None if variant=='mean_pool' else Pool(128)
            self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(128,classes))
    def forward(self,x):
        x=self.front(x)
        for b in self.blocks: x=b(x)
        x=self.se(x)
        if self.variant=='baseline3': x=self.pool(x)
        else: x=x.mean(1) if self.pool is None else self.pool(x)
        return self.head(x)


def get_device(name):
    if name=='auto': name='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable. Use native Apple Silicon Python/PyTorch or --device cpu.')
    if name=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    # Avoid device-dependent fused inference paths; preserve standard attention semantics.
    torch.backends.mha.set_fastpath_enabled(False)
    return torch.device(name)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available(): torch.mps.manual_seed(seed)
    if hasattr(torch.backends,'cudnn'): torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True


def rng_state():
    state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())
    if torch.cuda.is_available(): state['cuda']=torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available(): state['mps']=torch.mps.get_rng_state()
    return state


def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'])
    if 'cuda' in s and torch.cuda.is_available(): torch.cuda.set_rng_state_all(s['cuda'])
    if 'mps' in s and torch.backends.mps.is_available(): torch.mps.set_rng_state(s['mps'])


def save_checkpoint(path,state):
    tmp=path.with_suffix('.tmp'); torch.save(state,tmp); tmp.replace(path)


@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); truth=[]; preds=[]; loss=0.; n=0
    for x,y in loader:
        x=x.to(device); y=y.to(device); logits=model(x)
        loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item(); n+=len(y)
        truth.extend(y.cpu().tolist()); preds.extend(logits.argmax(1).cpu().tolist())
    return dict(loss=loss/n,accuracy=float(accuracy_score(truth,preds)),
                macro_f1=float(f1_score(truth,preds,labels=list(range(model.head.out_features if isinstance(model.head,nn.Linear) else model.head[-1].out_features)),average='macro',zero_division=0))),truth,preds


def run_one(args,cache,meta,variant,seed,device):
    seed_all(seed); model=RevisionModel(variant,len(meta['classes'])).to(device)
    code_hash=hashlib.sha256(Path(__file__).read_text(encoding='utf-8').encode()).hexdigest()
    cfg=dict(version=VERSION,script_sha256=code_hash,dataset=args.dataset,variant=variant,seed=seed,manifest_sha256=digest(cache/'manifest.json'),
             epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,patience=args.patience,
             parameters=sum(p.numel() for p in model.parameters()),device=str(device),torch=torch.__version__,
             evaluation_protocol=meta.get('config',{}).get('protocol','synthetic_test'),
             training_recipe='original full v2: AdamW, OneCycleLR, smoothing 0.1, original augmentation')
    if variant=='baseline3':
        cfg['baseline_specification']='paper-stated architecture; FFN=512/dropout=0.1 assumed; output classes and shared training protocol adapted; not exact score reproduction'
    folder=args.output/'runs'/args.dataset/variant/f'seed_{seed}'; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'config.json').exists() and json.loads((folder/'config.json').read_text()) != cfg:
        raise ValueError(f'Configuration changed at {folder}; choose a new --output directory')
    save_json(folder/'config.json',cfg)
    env=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,
             device=str(device),cuda_version=torch.version.cuda,
             gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
             mps_fallback=os.getenv('PYTORCH_ENABLE_MPS_FALLBACK','unset'))
    save_json(folder/'environment.json',env)
    def loader(part,augment=False):
        return DataLoader(HARData(cache,part,model.channels,augment),batch_size=args.batch_size,
                          shuffle=augment,num_workers=0,pin_memory=device.type=='cuda')
    if args.stage in ['train','all'] and not (folder/'train_complete.json').exists():
        train=loader('train',True); val=loader('val')
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=args.lr,epochs=args.epochs,
                    steps_per_epoch=len(train),pct_start=.1,anneal_strategy='cos')
        start=0; best=-1.; stale=0; history=[]
        if (folder/'last.pt').exists():
            if not args.resume: raise ValueError(f'Existing interrupted run: {folder}; use --resume')
            ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
            start=ck['epoch']+1; best=ck['best']; stale=ck['stale']; history=ck['history']; restore_rng(ck['rng'])
            print('Resuming at epoch',start+1,flush=True)
        stop_reason='max_epochs'
        for epoch in range(start,args.epochs):
            if stale>=args.patience: stop_reason='early_stopping'; break
            t=time.time(); model.train(); total=0.; n=0; train_correct=0
            for x,y in train:
                x=x.to(device); y=y.to(device); optimizer.zero_grad(set_to_none=True)
                logits=model(x); loss=nn.functional.cross_entropy(logits,y,label_smoothing=.1)
                train_correct+=(logits.argmax(1)==y).sum().item()
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step(); scheduler.step()
                total+=loss.item()*len(y); n+=len(y)
            metrics,_,_=evaluate(model,val,device)
            row=dict(epoch=epoch+1,train_loss=total/n,train_accuracy=train_correct/n,learning_rate=optimizer.param_groups[0]['lr'],val_loss=metrics['loss'],val_accuracy=metrics['accuracy'],
                     val_macro_f1=metrics['macro_f1'],seconds=time.time()-t); history.append(row)
            if metrics['accuracy']>best:
                best=metrics['accuracy']; stale=0
                save_checkpoint(folder/'best.pt',dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},epoch=epoch+1,validation=metrics,config=cfg))
            else: stale+=1
            save_checkpoint(folder/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                epoch=epoch,best=best,stale=stale,history=history,rng=rng_state()))
            save_json(folder/'history.json',history)
            print(f'{args.dataset}/{variant}/{seed} epoch {epoch+1}: train={train_correct/n:.4f}, val={metrics["accuracy"]:.4f}, best={best:.4f}, {row["seconds"]:.1f}s',flush=True)
        save_json(folder/'train_complete.json',dict(best_val_accuracy=best,epochs_completed=len(history),
                  stop_reason=stop_reason,training_validation_seconds=sum(r['seconds'] for r in history)))
    if args.stage in ['test','all']:
        if (folder/'test_metrics.json').exists() and (folder/'test_predictions.csv').exists():
            previous=json.loads((folder/'test_metrics.json').read_text())
            if previous.get('best_checkpoint_sha256')!=digest(folder/'best.pt'):
                raise ValueError('Best checkpoint changed after test evaluation; preserve the existing study.')
            if previous.get('prediction_sha256')==digest(folder/'test_predictions.csv'):
                print('Keeping previously saved test evaluation:',folder,flush=True); return
        if not (folder/'train_complete.json').exists(): raise RuntimeError('Complete training before test evaluation')
        ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=False); model.load_state_dict(ck['model'])
        metrics,truth,preds=evaluate(model,loader('test'),device)
        labels=list(range(len(meta['classes'])))
        completion=json.loads((folder/'train_complete.json').read_text())
        record=dict(**metrics,checkpoint_epoch=ck['epoch'],seed=seed,variant=variant,dataset=args.dataset,
            training_stop_reason=completion.get('stop_reason','unknown'),
            report=classification_report(truth,preds,labels=labels,target_names=meta['classes'],output_dict=True,zero_division=0),
            confusion_matrix=confusion_matrix(truth,preds,labels=labels).tolist(),
            evaluated_examples=len(truth),best_checkpoint_sha256=digest(folder/'best.pt'))
        prov=np.load(cache/'test_provenance.npy')
        temporary_predictions=folder/'test_predictions.csv.tmp'
        with open(temporary_predictions,'w',newline='') as f:
            w=csv.writer(f); w.writerow(['index','subject','true_code','predicted_code','raw_start_timestamp','raw_end_timestamp'])
            for i,(y,p) in enumerate(zip(truth,preds)):
                subject=int(prov[i,0]) if prov.ndim==2 else int(prov[i])
                start=int(prov[i,1]) if prov.ndim==2 else ''
                end=int(prov[i,2]) if prov.ndim==2 else ''
                w.writerow([i,subject,meta['classes'][y],meta['classes'][p],start,end])
        temporary_predictions.replace(folder/'test_predictions.csv')
        record['prediction_sha256']=digest(folder/'test_predictions.csv')
        save_json(folder/'test_metrics.json',record)
        print('TEST:',metrics,flush=True)


def summarize(output):
    rows=[]
    for p in sorted((output/'runs').glob('*/*/seed_*/test_metrics.json')):
        r=json.loads(p.read_text()); rows.append({k:r[k] for k in ['dataset','variant','seed','accuracy','macro_f1']})
    if not rows: return
    df=pd.DataFrame(rows); df.to_csv(output/'per_run_test.csv',index=False)
    summary=df.groupby(['dataset','variant']).agg(runs=('seed','count'),accuracy_mean=('accuracy','mean'),
                accuracy_std=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_std=('macro_f1','std')).reset_index()
    summary.to_csv(output/'summary_test.csv',index=False); print(summary.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['wisdm','uci'],default='wisdm')
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    p.add_argument('--output',type=Path,default=Path('revision_results'))
    p.add_argument('--prepared-dir',type=Path,help='Keep verified prepared arrays separate from persistent checkpoint storage')
    p.add_argument('--device',choices=['auto','mps','cuda','cpu'],default='auto')
    p.add_argument('--stage',choices=['prepare','train','test','all'],default='train')
    p.add_argument('--suite',choices=['core','full'],default='core')
    p.add_argument('--variants',nargs='+',choices=VARIANTS)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--split-seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--stride',type=int,default=50)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true',help='Check model forward/backward and checkpoint I/O on the chosen device without downloading data')
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.patience,args.stride)<=0 or args.lr<=0: p.error('Invalid training or preprocessing values')
    if len(set(args.seeds))!=len(args.seeds): p.error('Training seeds must be unique')
    args.output.mkdir(parents=True,exist_ok=True)
    device=get_device(args.device); print('Device:',device,flush=True)
    if args.smoke:
        for variant in (args.variants or VARIANTS[:3]):
            model=RevisionModel(variant,18 if args.dataset=='wisdm' else 6).to(device)
            logits=model(torch.randn(2,200,model.channels,device=device)); logits.square().mean().backward()
            if not all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
                raise RuntimeError('Nonfinite smoke gradients')
            with tempfile.TemporaryDirectory() as t:
                torch.save(model.state_dict(),Path(t)/'smoke.pt')
                model.load_state_dict(torch.load(Path(t)/'smoke.pt',map_location='cpu',weights_only=True))
            print('Smoke passed:',variant,device,flush=True)
            del model
        print('Smoke checks only; no dataset accuracy was measured.',flush=True)
        return
    cache,meta=prepare(args); print('Subjects:',meta['subjects'],'Windows:',meta['window_counts'],flush=True)
    if args.stage=='prepare': return
    variants=args.variants or (['full6'] if args.dataset=='uci' else VARIANTS if args.suite=='full' else VARIANTS[:3])
    for variant in variants:
        for seed in args.seeds:
            run_one(args,cache,meta,variant,seed,device)
            if device.type=='mps': torch.mps.empty_cache()
            if device.type=='cuda': torch.cuda.empty_cache()
    summarize(args.output)


if __name__=='__main__': main()
