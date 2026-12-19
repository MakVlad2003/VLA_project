"""Offline SO-101 Pi05 LoRA pilot, LeRobot 0.4.4. No robot access, no Hub uploads.
Run from the training container with --mode data, --mode check, or --mode train --run <fresh-id>.
The dataset is not rewritten. Images are letterboxed once in CPU RAM (~10.4 GB).
"""
import argparse, signal, hashlib, importlib.metadata as md, json, math, os, re, shutil, time
from pathlib import Path
for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[name] = "1"
os.environ["WANDB_MODE"] = "disabled"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(os.getenv("VLA_WORKSPACE", "/workspace"))
S = ROOT / "storage"
import io, socket, http.client, tarfile, tempfile
from collections import OrderedDict
DATA = S / "data/real/so101_trajectories"
class UnixHTTP(http.client.HTTPConnection):
    def connect(self):
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect("/workspace/storage/runtime/pi05-train/sim-io.sock")
def io_request(method,path,payload=None,limit=220*1024**2):
    hdr={} if payload is None else {"X-SHA256":hashlib.sha256(payload).hexdigest(),"Content-Length":str(len(payload))}
    c=UnixHTTP("localhost",timeout=600)
    try:
        c.request(method,path,body=payload,headers=hdr)
        res=c.getresponse()
        require(res.status==(200 if method=="GET" else 201), f"{method} {path}: HTTP {res.status}")
        n=res.getheader("Content-Length")
        require(n is None or int(n)<=limit, "remote response too large: "+path)
        out=res.read(limit+1)
        require(len(out)<=limit and (n is None or len(out)==int(n)),"remote read incomplete/too large")
        return out
    finally:
        c.close()
def fetch(p,limit=220*1024**2):
    for attempt in range(13):
        try:
            return io_request("GET","/data/"+p,limit=limit)
        except (OSError,http.client.HTTPException,RuntimeError) as error:
            if attempt == 12:
                raise
            print(f"Waiting for sim data ({attempt+1}/12): {error}",flush=True)
            time.sleep(45)
RAM=OrderedDict()

TOKENIZER_REV = "35e4f46485b4d07967e7e9935bc3786aad50687c"
HF_CACHE = S / ".cache/huggingface"
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE / "datasets")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
TOKENIZER = HF_CACHE / "hub/models--google--paligemma-3b-pt-224/snapshots" / TOKENIZER_REV
os.environ.pop("COMET_MODE",None)
def on_timeout(signum,frame):
    raise TimeoutError("bounded runner time limit exceeded")
def sufficient_ram():
    mem = Path("/proc/meminfo").read_text()
    avail = int(re.search(r"MemAvailable:\s+(\d+)",mem).group(1))*1024
    for limit, used in (("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        if Path(limit).is_file() and Path(used).is_file():
            n=Path(limit).read_text().strip()
            if n.isdigit():
                avail=min(avail,int(n)-int(Path(used).read_text().strip()))
    require(avail>46*1024**3,"CPU RAM headroom under 32 GiB; predecode not started")
    out({"cpu_available_gib":round(avail/2**30,1),"decoded_cache_bytes":34472*2*224*224*3})
BASE = HF_CACHE / "hub/models--lerobot--pi05_base/snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
SPLIT = Path(__file__).with_name("sim_split.json")
REV = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
SHA = "0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f"
SEED = 61400
H = 50
B = 16
CAMS = ["observation.images.front", "observation.images.wrist"]
KEYS = ["observation.state", "action"]
START_STEP = 10000
VALIDATE_EVERY = 1000
CONTINUATION_LR = 3e-6
JOINT_MAE = "val/joint_mae_midpoints"

def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def out(obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)

def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

sys_path = os.fspath(ROOT / "models/pi05")
import sys
sys.path.insert(0, sys_path)
from sim_dataset import TASK, load_episodes, make_video_loader, training_stats
from sim_sampling import episode_balanced_windows
from early_stop import Deterioration
from dataclasses import asdict
from itertools import count


def inspect_data():
    raw = json.loads(SPLIT.read_text())
    episodes = load_episodes(raw, fetch)
    split = {kind: raw[kind] for kind in ("train", "val")}
    counts = {kind: sum(len(episodes[i]["action"]) for i in ids) for kind, ids in split.items()}
    out({"ok": "dataset", "domain": "sim", "frames": counts, "episodes": {k: len(v) for k, v in split.items()}, "stats_scope": "train_only"})
    return episodes, split, training_stats(episodes, split["train"]), TASK


load_views = make_video_loader(fetch, encoded_cache_bytes=28*1024**3)


def verify_base():
    import json
    w = BASE / "model.safetensors"
    require(BASE.name==REV and w.stat().st_size==14467165872 and digest(w)==SHA,"wrong base revision or SHA")
    d=json.loads((BASE / "config.json").read_text())
    require(d["type"]=="pi05" and d["chunk_size"]==H and d["action_expert_variant"]=="gemma_300m" and d["paligemma_variant"]=="gemma_2b" and d["max_state_dim"]==d["max_action_dim"]==32 and d["image_resolution"]==[224,224],"base config mismatch")
    out({"ok":"base","revision":REV,"sha256":SHA})

def native_probe():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/so101_real",root=DATA,video_backend="pyav")
    for idx in (0,len(ds)-1):
        row=ds[idx]
        require(all(row[k].shape[-1]==6 for k in KEYS) and all(row[k].shape[0]==3 for k in CAMS), "bad native loader row")
    out({"ok":"native_pyav","frames":len(ds)})

def run(args):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    require(md.version("lerobot")=="0.4.4","this runner requires LeRobot 0.4.4")
    eps,split,stats,task=inspect_data()
    def ensure(i):
        if i not in RAM:
            if len(RAM)>=3:
                j,_=RAM.popitem(last=False)
                for camera in CAMS:
                    eps[j].pop(camera, None)
            load_views(eps[i]); RAM[i]=None
        RAM.move_to_end(i)
    if args.mode=="data":
        for i in [split["train"][0],split["val"][0]]:
            load_views(eps[i])
        out({"ok":"two_video_pairs"})
        return
    from lerobot.configs.types import PolicyFeature, FeatureType
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
    torch.manual_seed(SEED)
    input_features = {k:PolicyFeature(FeatureType.VISUAL,(3,224,224)) for k in CAMS}
    input_features[KEYS[0]]=PolicyFeature(FeatureType.STATE,(6,))
    cfg = PI05Config(device="cuda" if args.mode=="train" else "cpu",dtype="bfloat16",input_features=input_features,
        output_features={"action":PolicyFeature(FeatureType.ACTION,(6,))},push_to_hub=False,chunk_size=H,n_action_steps=10,
        gradient_checkpointing=True,empty_cameras=1,freeze_vision_encoder=True,train_expert_only=True)
    cfg.pretrained_path=BASE
    cfg.validate_features()
    stats_t = {k:{name:torch.tensor(value,dtype=torch.float32) for name,value in v.items()} for k,v in stats.items()}
    from transformers import AutoTokenizer
    from unittest.mock import patch
    if os.getenv("PI05_TOKENIZER_SOURCE","google-openpi")=="google-openpi":
        d=S/"runtime/pi05-train/tokenizer-google-openpi"
        source=json.loads((d/"SOURCE.json").read_text())
        expected="8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
        require(source["model_sha256"]==expected and digest(d/"tokenizer.model")==expected,"wrong OpenPI tokenizer")
        for f in ("tokenizer.model","tokenizer_config.json","special_tokens_map.json"):
            require(digest(d/f)==source["file_sha256"][f],"tokenizer manifest mismatch: "+f)
        tok=AutoTokenizer.from_pretrained(str(d),local_files_only=True,trust_remote_code=False,use_fast=False)
        tok_record={"tokenizer_source":"google-openpi","tokenizer_openpi_revision":source["openpi_revision"],"tokenizer_sha256":expected}
    else:
        require(os.getenv("PI05_TOKENIZER_SOURCE")=="hf","invalid tokenizer selection")
        require(all((TOKENIZER / f).is_file() for f in ("tokenizer.json","tokenizer_config.json","config.json")), "missing offline PaliGemma tokenizer snapshot: "+str(TOKENIZER))
        tok=AutoTokenizer.from_pretrained(str(TOKENIZER),local_files_only=True,trust_remote_code=False)
        tok_record={"tokenizer_source":"hf","tokenizer_revision":TOKENIZER_REV}
    # LeRobot 0.4.4 hardcodes a Hub ID and uses the default revision. Supply the verified local snapshot instead.
    with patch.object(AutoTokenizer,"from_pretrained",return_value=tok):
        pre,post=make_pi05_pre_post_processors(cfg,stats_t)
    def batch(rows):
        result={"task":[task]*len(rows)}
        for cam in CAMS:
            selected=[]
            for i,j in rows:
                ensure(i); selected.append(eps[i][cam][j].copy())
            frames=np.stack(selected)
            result[cam]=torch.from_numpy(frames).permute(0,3,1,2).float().div_(255.)
        result[KEYS[0]]=torch.from_numpy(np.stack([eps[i][KEYS[0]][j] for i,j in rows]))
        a=torch.from_numpy(np.stack([eps[i]["action"][j:j+H] for i,j in rows]))
        require(a.shape==(len(rows),H,6),"chunk crossed episode boundary")
        result["action"]=a.clone()
        return pre(result), a
    if args.mode=="check":
        ensure(0)
        b,y=batch([(0,0)])
        require(torch.allclose(post(b["action"]).cpu(),y,atol=1e-4,rtol=1e-5),"normalizer roundtrip failed")
        out({"ok":"offline_tokenizer_and_processors","batch_keys":list(b)})
        return
    require(args.mode=="train" and args.run and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",args.run),"require safe --run ID")
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"),"select exactly one GPU by UUID")
    require(torch.cuda.mem_get_info()[0]>=24*1024**3,"less than 24 GiB free; wait for GPU")
    require(B%args.micro==0, "micro must divide 16")
    sufficient_ram()
    verify_base()
    dst=S/"runtime/pi05-train/logs"/args.run
    resume_dir=dst/"resume"
    previous=None
    candidates=sorted(path for path in resume_dir.glob("step_*")
                      if path.is_dir() and re.fullmatch(r"step_[0-9]{6,}",path.name)
                      and (path/"state.pt").is_file() and (path/"verified.json").is_file())
    if candidates:
        previous=max(candidates,key=lambda path:int(path.name.split("_")[1]))
    require(shutil.disk_usage(S).free>10*1024**3, "insufficient disk for a new training-state snapshot")
    from safetensors.torch import load_file, save_file
    # The upstream 0.4.4 from_pretrained catches failed loads; fail closed here instead.
    model=PI05Policy(cfg)
    weights=load_file(str(BASE/"model.safetensors"),device="cpu")
    fixed=model._fix_pytorch_state_dict_keys(weights,cfg)
    state={k if k.startswith("model.") else "model."+k:v for k,v in fixed.items()}
    sd=model.state_dict()
    for k in set(sd)-set(state):
        require(k.endswith(".embed_tokens.weight"),"missing base key: "+k)
        aliases=[j for j in state if j in sd and sd[j].data_ptr()==sd[k].data_ptr() and sd[j].shape==sd[k].shape]
        require(len(aliases)==1 and aliases[0].endswith("lm_head.weight"),"unverified missing embedding "+k)
        state[k]=state[aliases[0]]
    model.load_state_dict(state,strict=True)
    del sd,state,fixed,weights
    policy=model
    trainable=[(name, param) for name, param in policy.named_parameters() if param.requires_grad]
    require(trainable and not any(".paligemma." in name for name, _ in trainable), "expected frozen PaliGemma")
    require(any("gemma_expert" in name for name, _ in trainable), "action expert is frozen")
    for _, param in trainable:
        param.data=param.data.float()
    params=[param for _, param in trainable]
    source=previous or Path(__file__).with_name("handoff")
    init_path=source/"expert.safetensors"
    init_sha=json.loads((source/"verified.json").read_text())["expert_sha256"]
    require(digest(init_path)==init_sha, "wrong initial expert weights")
    expert=load_file(str(init_path),device="cpu")
    require(set(expert)=={name for name,_ in trainable},"initial expert keys differ")
    with torch.no_grad():
        for name, param in trainable:
            require(expert[name].shape==param.shape,"initial expert shape mismatch: "+name)
            param.copy_(expert.pop(name))
    optim=torch.optim.AdamW(params,lr=CONTINUATION_LR,betas=(0.9,0.95),weight_decay=0.01)
    saved=None
    start=START_STEP
    if previous:
        saved=torch.load(previous/"state.pt",map_location="cpu",weights_only=True)
        start=saved["step"]
        require(previous.name==f"step_{start:06d}" and saved["split_sha256"]==digest(SPLIT),"resume metadata mismatch")
        optim.load_state_dict(saved["optimizer"])
        del saved["optimizer"]
        stopping=Deterioration(**saved["stopping"])
        require(not saved["stopped"],"early stopping already triggered")
    else:
        historical=Path(__file__).with_name("handoff")/"metrics.jsonl"
        checks=[row for row in map(json.loads,historical.read_text().splitlines()) if JOINT_MAE in row]
        require(checks and checks[-1]["step"]==START_STEP,"handoff validation is incomplete")
        best=min(checks,key=lambda row:row[JOINT_MAE])
        stopping=Deterioration(best[JOINT_MAE],best["step"])
    out({"ok":"verified_initial_expert","source_step":start,"sha256":init_sha,"optimizer_restored":saved is not None})
    meta={**tok_record,"training_domain":"sim-only","source_manifest_sha256":digest(SPLIT.with_name("manifest.json")),"seed":SEED,"base_repo":"lerobot/pi05_base","base_revision":REV,"base_sha256":SHA,"effective_batch":B,
          "micro_batch":args.micro,"sampling":"32 temporally stratified windows per episode per sweep, grouped by source", "init_step":START_STEP,"init_expert_sha256":init_sha,"trainable":sum(p.numel() for p in params),"split_sha256":digest(SPLIT),
          "runner_sha256":digest(__file__),"gpu":torch.cuda.get_device_name(0),"chunk_size":H,"validation_every":VALIDATE_EVERY,"early_stop_metric":JOINT_MAE,"relative_tolerance":0.10,"patience":3,
          "fine_tune":"full_action_expert","trainable_weights_dtype":"float32","peak_lr":CONTINUATION_LR,"warmup_updates":0,"versions":{k:md.version(k) for k in ("lerobot","transformers","torch","peft","comet-ml","av","safetensors")}}
    out(meta)
    dst.mkdir(parents=True,exist_ok=True)
    resume_dir.mkdir(exist_ok=True)
    if previous and stopping.best_step == start:
        best_dir=resume_dir/f"best_{start:06d}"
        if not best_dir.exists():
            with tempfile.TemporaryDirectory(dir=resume_dir) as work:
                folder=Path(work)/best_dir.name
                folder.mkdir()
                for member in previous.iterdir():
                    if member.name != "state.pt":
                        os.link(member,folder/member.name)
                folder.rename(best_dir)
    if not previous:
        write(dst/"run.json",meta)
        write(dst/"train_stats.json",stats)
        write(dst/"split.json",split)
    import comet_ml
    (dst/"comet").mkdir(exist_ok=True)
    exp=comet_ml.OfflineExperiment(project_name="so101-pi05",offline_directory=str(dst/"comet"),log_code=False,
        log_env_details=False,auto_output_logging=False,auto_metric_logging=False,auto_param_logging=False)
    exp.set_name(args.run)
    exp.log_parameters(meta)
    def log(step,metrics):
        out({"step":step,**metrics})
        with (dst/"metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step":step,**metrics}, allow_nan=False)+"\n")
        exp.log_metrics(metrics,step=step)
    def forward(data):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,_=policy(data)
        require(torch.isfinite(loss).item(),"nonfinite loss")
        return loss
    @torch.no_grad()
    def predict(data):
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(SEED+7)
            policy.eval()
            model.reset()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result=post(model.predict_action_chunk(data)).cpu().float()
            require(torch.isfinite(result).all() and result.shape[-1]==6,"invalid action output")
            return result
    def stage_for_upload(generation):
        target=dst/generation.name
        if target.exists():
            return
        with tempfile.TemporaryDirectory(dir=dst) as work:
            folder=Path(work)/generation.name
            folder.mkdir()
            for member in generation.iterdir():
                if member.name != "state.pt":
                    os.link(member,folder/member.name)
            folder.rename(target)

    if previous:
        stage_for_upload(previous)

    @torch.no_grad()
    def save(step, probe, metrics, improved, stopped):
        name = f"step_{step:06d}"
        before = predict(probe)
        with tempfile.TemporaryDirectory(dir=dst) as temp:
            folder = Path(temp) / name
            folder.mkdir()
            weights = folder / "expert.safetensors"
            save_file({key: value.detach().cpu().contiguous() for key, value in trainable}, str(weights))
            cfg.save_pretrained(folder)
            pre.save_pretrained(folder)
            post.save_pretrained(folder)
            write(folder/"run.json", {**meta, "step": step, "val": metrics})
            write(folder/"train_stats.json", stats)
            write(folder/"split.json", split)
            loaded = load_file(str(weights), device="cpu")
            require(set(loaded) == {key for key, _ in trainable}, "expert checkpoint keys mismatch")
            for key, param in trainable:
                require(torch.equal(param.cpu(), loaded[key]), "expert checkpoint tensor mismatch: "+key)
                param.zero_()
                param.copy_(loaded.pop(key))
            after = predict(probe)
            torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-4)
            write(folder/"verified.json", {"expert_sha256": digest(weights), "reloaded": True, "step": step,
                                          "max_action_delta": float((after-before).abs().max())})
            generation=resume_dir/name
            # Resume assets are committed before the uploader can see a checkpoint.
            require(not generation.exists(),"resume generation already exists")
            with tempfile.TemporaryDirectory(dir=resume_dir) as work:
                slot=Path(work)/name
                slot.mkdir()
                for member in folder.iterdir():
                    os.link(member,slot/member.name)
                state_path=slot/"state.pt"
                torch.save({"step":step,"optimizer":optim.state_dict(),"cpu_rng":torch.get_rng_state(),
                            "cuda_rng":torch.cuda.get_rng_state(),"stopping":asdict(stopping),
                            "stopped":stopped,"split_sha256":digest(SPLIT)},state_path)
                with state_path.open("rb") as stream:
                    os.fsync(stream.fileno())
                slot.rename(generation)
            if improved:
                best_dir=resume_dir/f"best_{step:06d}"
                # Only keep inference artifacts for the best step.
                folder.rename(best_dir)
                for path in resume_dir.glob("best_*"):
                    if path != best_dir and re.fullmatch(r"best_[0-9]{6,}",path.name) and path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
            for path in resume_dir.iterdir():
                if path != generation and re.fullmatch(r"step_[0-9]{6,}",path.name) and path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
        stage_for_upload(generation)
        out({"ok":"resume_checkpoint","step":step,"best_step":stopping.best_step})
    @torch.no_grad()
    def validate(step):
        policy.eval()
        vals,errors=[],[]
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(SEED+19)
            rows=[(i,max(0,(len(eps[i]["action"])-H)//2)) for i in split["val"]]
            for k in range(0,len(rows),args.micro):
                chunk=rows[k:k+args.micro]
                data,y=batch(chunk)
                vals.extend([float(forward(data))]*len(chunk))
                errors.append((predict(data)-y).abs())
            e=torch.cat(errors).mean((0,1))
            metrics={"val/flow_loss_midpoints":float(np.mean(vals)),"val/joint_mae_midpoints":float(e[:5].mean()),
                     "val/gripper_mae_midpoints":float(e[5]),"val/episodes":len(rows)}
            log(step,metrics)
            return metrics
    try:
        signal.alarm(0)
        rows=[(i,j) for i in split["train"] for j in range(len(eps[i]["action"])-H+1)]
        out({"valid_train_windows":len(rows),"padding":"exclude last 49 start indices in each episode"})
        probe,y=batch([(split["val"][0],0)])
        require(torch.allclose(post(probe["action"]).cpu(),y,atol=1e-4,rtol=1e-5),"normalizer roundtrip failed")
        split_data=json.loads(SPLIT.read_text())
        order=episode_balanced_windows(split_data["episodes"],split["train"],H,SEED)
        seen=set()
        for _ in range(start*B):
            episode, _frame=next(order)
            seen.add(episode)
        if saved:
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            del saved

        def getrow():
            episode, frame = next(order)
            seen.add(episode)
            return episode, frame
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        last=time.monotonic()
        laststep=start
        for step in count(start+1):
            policy.train()
            lr=CONTINUATION_LR
            for group in optim.param_groups:
                group["lr"]=lr
            optim.zero_grad(set_to_none=True)
            tot=0.
            for _ in range(B//args.micro):
                data,_=batch([getrow() for _ in range(args.micro)])
                loss=forward(data)*(args.micro/B)
                loss.backward()
                tot+=float(loss.detach())
            grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            require(step!=1 or grad.item()>0,"zero gradient")
            optim.step()
            if step in (1,5,10,20,50) or step%50==0:
                torch.cuda.synchronize()
                now=time.monotonic()
                log(step,{"train/episodes_seen":len(seen),"train/loss":tot,"train/lr":lr,"train/grad_norm":float(grad),
                          "runtime/sec_per_update":(now-last)/(step-laststep),"runtime/peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                          "runtime/peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30})
                last,laststep=now,step
            if step % VALIDATE_EVERY == 0:
                metrics=validate(step)
                improved, stopped=stopping.observe(step,metrics[JOINT_MAE])
                log(step,{"early_stop/best_joint_mae":stopping.best,"early_stop/bad_checks":stopping.bad_checks})
                save(step,probe,metrics,improved,stopped)
                if stopped:
                    out({"ok":"early_stopped","step":step,"best_step":stopping.best_step,"best_joint_mae":stopping.best})
                    break
                last=time.monotonic()
    finally:
        exp.end()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("data","check","train"),required=True)
    p.add_argument("--run")
    p.add_argument("--micro",type=int,choices=(1,2,4,8,16),default=4)
    signal.signal(signal.SIGALRM,on_timeout)
    signal.alarm(1800)
    run(p.parse_args())
