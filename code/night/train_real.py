"""Local real-only SmolVLA pilot. Never sends actions or uploads a checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
from lerobot.configs import PolicyFeature, FeatureType
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, SmolVLAConfig
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

BASE='lerobot/smolvla_base/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
VLM='HuggingFaceTB/SmolVLM2-500M-Video-Instruct/4cde9d208e19519c36917aa170fffc7e381aa0ad'
SEED=61400
STEPS=3000
CAMS={'front':400,'wrist':384}

class Samples:
    def __init__(self, path, split, meta, chunk):
        self.chunk=chunk
        self.task=meta['task']
        self.episodes={}
        self.index=[]
        for i in meta[split]:
            arrays={key:np.load(path/f'{i}_{key}.npy',mmap_mode='r')
                    for key in ('action','observation.state',*CAMS)}
            n=len(arrays['action'])
            if n!=meta['episodes'][i]['frames'] or any(len(a)!=n for a in arrays.values()):
                raise ValueError(f'Bad cache length {i}')
            self.episodes[i]=arrays
            self.index.extend((i,k) for k in range(n))

    def batch(self, indices):
        rows=[]
        for idx in indices:
            i,k=self.index[idx]
            e=self.episodes[i]
            horizon=k+np.arange(self.chunk)
            n=len(e['action'])
            row={'observation.state':e['observation.state'][k],
                 'action':e['action'][horizon.clip(max=n-1)],
                 'action_is_pad':horizon>=n}
            row.update({'observation.images.'+c:e[c][k] for c in CAMS})
            rows.append(row)
        return {'task':[self.task]*len(rows),
                **{k:torch.from_numpy(np.stack([x[k] for x in rows])) for k in rows[0]}}

def main(job, mode, micro):
    training=mode=='train'
    device='cuda' if training else 'cpu'
    if training and (not (job/'DONE').is_file() or not torch.cuda.is_available()):
        raise RuntimeError('Waiting for collection and CUDA')
    split=job/'real/split.json'
    meta=json.loads(split.read_text())
    signature=hashlib.sha256(split.read_bytes()).hexdigest()
    if (len(meta['train']),len(meta['val']),len(set(meta['train']+meta['val'])))!=(60,18,78):
        raise ValueError('Bad partition')
    torch.manual_seed(SEED)
    models=job.parents[1]/'models'
    base=models/BASE
    cfg=SmolVLAConfig.from_pretrained(base)
    cfg.device=device
    cfg.vlm_model_name=str(models/VLM)
    cfg.load_vlm_weights=False  # The complete SmolVLA checkpoint already contains the VLM.
    cfg.push_to_hub=False
    cfg.input_features={'observation.state':PolicyFeature(FeatureType.STATE,(6,)),
        **{'observation.images.'+c:PolicyFeature(FeatureType.VISUAL,(3,h,512)) for c,h in CAMS.items()}}
    out=job/'real_only'
    out.mkdir(exist_ok=True)
    checkpoints=sorted(out.glob('step_[0-9][0-9][0-9][0-9]')) if training else []
    source=checkpoints[-1] if checkpoints else base
    if mode=='structure':
        policy=SmolVLAPolicy(cfg)
    else:
        policy=SmolVLAPolicy.from_pretrained(source,config=cfg,strict=True,local_files_only=True)
    stats={key:{k:torch.tensor(v,dtype=torch.float32) for k,v in d.items() if k!='count'}
           for key,d in meta['stats'].items()}
    pre,post=make_smolvla_pre_post_processors(cfg,stats)
    train,val=[Samples(split.parent,s,meta,cfg.chunk_size) for s in ('train','val')]
    params=[p for p in policy.parameters() if p.requires_grad]
    print('mode',mode,'frames',len(train.index),len(val.index),'trainable',sum(p.numel() for p in params),flush=True)
    def forward(data,indices):
        batch=pre(data.batch(indices))
        with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=training):
            loss,_=policy(batch)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        return loss
    if not training:
        end=train.batch([len(train.index)-1])
        assert end['action_is_pad'].sum()==cfg.chunk_size-1
        batch=pre(end)
        assert batch['action_is_pad'].sum()==cfg.chunk_size-1
        assert torch.allclose(batch['action'],(end['action']-stats['action']['mean'])/stats['action']['std'],atol=1e-5)
        policy.train()
        loss=forward(train,[0])
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if not grad>0: raise ValueError('Zero gradient')
        with tempfile.TemporaryDirectory(dir=out) as d:
            pre.save_pretrained(Path(d))
            post.save_pretrained(Path(d))
        print('CPU PASS',mode,float(loss.detach()),float(grad),flush=True)
        return
    opt=torch.optim.AdamW(params,lr=cfg.optimizer_lr,betas=cfg.optimizer_betas,
                          eps=cfg.optimizer_eps,weight_decay=cfg.optimizer_weight_decay)
    start=0
    if checkpoints:
        state=torch.load(source/'resume.pt',map_location='cpu',weights_only=True)
        if state['split']!=signature: raise RuntimeError('Split changed')
        opt.load_state_dict(state['optimizer'])
        start=state['step']
    valid_ids=[i for i,(ep,k) in enumerate(val.index)
               if k in np.linspace(0,len(val.episodes[ep]['action'])-1,8,dtype=int)]
    policy.train()
    t=time.monotonic()
    for step in range(start+1,STEPS+1):
        torch.manual_seed(SEED+step)
        rng=np.random.default_rng(SEED+step)
        ids=rng.integers(len(train.index),size=8)
        lr=cfg.optimizer_lr*min(1.,step/150)*(.1+.9*.5*(1+math.cos(math.pi*max(0,step-150)/(STEPS-150))))
        for group in opt.param_groups: group['lr']=lr
        opt.zero_grad(set_to_none=True)
        total=0.
        for j in range(0,8,micro):
            loss=forward(train,ids[j:j+micro])*(micro/8)
            loss.backward()
            total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params,cfg.optimizer_grad_clip_norm,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%25==0:
            print(step,'loss',round(total,5),'lr',lr,'sec/step',round((time.monotonic()-t)/(step-start),3),
                  'peak_MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
        if step%500==0 or step==STEPS:
            policy.eval()
            torch.manual_seed(SEED)
            with torch.no_grad():
                vl=np.mean([float(forward(val,valid_ids[i:i+micro])) for i in range(0,len(valid_ids),micro)])
            print(step,'val_loss',vl,flush=True)
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                folder=Path(tmp)/'checkpoint'
                folder.mkdir()
                policy.save_pretrained(folder)
                pre.save_pretrained(folder)
                post.save_pretrained(folder)
                torch.save(dict(step=step,optimizer=opt.state_dict(),split=signature),folder/'resume.pt')
                (folder/'metrics.json').write_text(json.dumps(dict(step=step,val_loss=float(vl),split=signature,
                    base=BASE,vlm=VLM,microbatch=micro,batch=8,seed=SEED,train=meta['train'],val=meta['val'])))
                folder.rename(out/f'step_{step:04d}')
            policy.train()
    print('TRAINING COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('job',type=Path)
    parser.add_argument('mode',choices=['structure','preflight','train'])
    parser.add_argument('--micro',type=int,choices=[1,2,4,8],default=2)
    a=parser.parse_args()
    main(a.job.resolve(),a.mode,a.micro)
