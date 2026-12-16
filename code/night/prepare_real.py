"""Validate the paired 30 Hz SO-101 recordings and cache decoded RGB for local training."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import av
import numpy as np
import pyarrow.parquet as pq

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def validate(condition, context):
    if not condition:
        raise ValueError(context)

def prepare(job):
    real=job.parents[1]/'data/real'
    root=job/'real'
    root.mkdir(exist_ok=True)
    info=json.loads((real/'meta/info.json').read_text())
    validate(info['fps']==30 and info['total_episodes']==78,'unexpected real dataset')
    task=pq.read_table(real/'meta/tasks.parquet').to_pylist()
    validate(len(task)==1 and task[0]['task_index']==0,'unexpected tasks')
    joints=info['features']['action']['names']
    validate(joints==info['features']['observation.state']['names'] and len(joints)==6,'joint mismatch')
    with (real/'meta/selection.csv').open(encoding='utf-8-sig') as file:
        selection={int(x['episode'].split('_')[-1]):x for x in csv.DictReader(file)
                   if x['dataset']=='real' and x['decision']=='train'}
    rng=random.Random(61400)
    ids=list(range(78))
    validate(len({selection[i]['source'] for i in ids})==78,'source repeated')
    val=[]
    for date, size in [('20261123',6),('20261130',12)]:
        group=[i for i in ids if date in selection[i]['source']]
        validate(len(group)==size*26//6,'recording session mismatch')
        val.extend(rng.sample(group,size))
    train=sorted(set(ids)-set(val))
    meta=pq.read_table(real/'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    stats={'action':[], 'observation.state':[]}
    episodes=[]
    offset=0
    for i in ids:
        name=f'episode_{i:06d}'
        steps=real/'data'/name/'steps.parquet'
        t=pq.read_table(steps)
        n=t.num_rows
        validate(n==meta[i]['length']==int(selection[i]['steps']) and meta[i]['episode_index']==i
            and np.all(t['episode_index'].to_numpy()==i) and np.all(t['task_index'].to_numpy()==0)
            and np.array_equal(t['index'].to_numpy(),offset+np.arange(n))
            and np.array_equal(t['frame_index'].to_numpy(),np.arange(n))
            and np.allclose(t['timestamp'].to_numpy(),np.arange(n)/30,rtol=0,atol=.0002),name)
        offset+=n
        record=dict(id=i,source=selection[i]['source'],first_raw_frame=int(selection[i]['first_inclusive']),
                    frames=n,sha256={'steps':digest(steps)})
        for key in stats:
            x=np.asarray(t[key].to_pylist(),dtype='float32')
            validate(x.shape==(n,6) and np.isfinite(x).all(),(i,key))
            if i in train:
                stats[key].append(x)
            np.save(root/f'{i}_{key}.npy',x)
        for cam,w,h,rh in [('front',1536,1200,400),('wrist',640,480,384)]:
            p=real/'videos'/name/f'observation.images.{cam}.mp4'
            record['sha256'][cam]=digest(p)
            out=root/f'{i}_{cam}.npy'
            stamp=out.with_suffix('.sha256')
            if stamp.exists() and stamp.read_text()==record['sha256'][cam] and out.exists() and np.load(out,'r').shape==(n,3,rh,512):
                continue
            tmp=out.with_suffix('.partial')
            arr=np.lib.format.open_memmap(tmp,mode='w+',dtype='uint8',shape=(n,3,rh,512))
            count=0
            with av.open(str(p)) as stream:
                v=stream.streams.video[0]
                v.thread_count=2
                validate((v.width,v.height,v.average_rate)==(w,h,30),(i,cam))
                for k,frame in enumerate(stream.decode(v)):
                    validate(k<n and abs(float(frame.pts*frame.time_base)-k/30)<.001,(i,cam,k))
                    arr[k]=frame.reformat(width=512,height=rh,format='rgb24',interpolation='BILINEAR').to_ndarray().transpose(2,0,1)
                    count+=1
            validate(count==n,(i,cam,count,n))
            arr.flush()
            del arr
            tmp.replace(out)
            stamp.write_text(record['sha256'][cam])
        episodes.append(record)
        print(f'{i+1}/78 · {offset} paired frames',flush=True)
    validate(offset==info['total_frames'],'frame count')
    for k in stats:
        x=np.concatenate(stats[k]).astype('float64')
        validate(x.std(0).min()>1e-6,'constant channel')
        stats[k]=dict(mean=x.mean(0).tolist(),std=x.std(0).tolist(),count=len(x))
    manifest=dict(real=str(real),seed=61400,train=train,val=sorted(val),task=task[0]['task'],fps=30,
                  joints=joints,episodes=episodes,stats=stats,cameras=['front','wrist'],
                  preprocessing='RGB uint8 PyAV bilinear width 512, preserve aspect. SmolVLA pads top to 512.')
    tmp=root/'split.tmp'
    tmp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    tmp.replace(root/'split.json')
    print('READY',len(train),len(val),offset)
if __name__=='__main__':
    prepare(Path(sys.argv[1]).resolve())
