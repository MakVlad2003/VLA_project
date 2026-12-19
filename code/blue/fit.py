"""Train from a pinned base, validate each epoch and score the selected checkpoint once."""
from copy import copy
import fcntl
import json
from itertools import islice
import os
import re
import shutil
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from blue_dataset import digest, read_arrays, require
from blue_protocol import PROTOCOL, WINDOWS
from blue_training import BlueWindows
from experiment import BATCH, EXECUTE, SEED, precision, predict
from blue_pipeline import panel_loss, prefetch, training_batches
from blue_stop import RULE, WARMUP, append, log, rank, stop_evidence, write_json
from pi05.trajectory_metrics import score


def prediction_batches(ds, micro):
    def decode(i):
        reader = copy(ds)
        return [reader[i, t] for t in range(0, ds.rows[i]["frames"], EXECUTE)]

    rows = (x for pack in prefetch(decode, ds.ids, 8) for x in pack)
    while batch := list(islice(rows, micro)):
        yield default_collate(batch)


def evaluate(bundle, folder, profile, partition, device, micro=2):
    require(partition in ("val", "test"), "wrong evaluation split")
    ds = BlueWindows(folder, profile, partition, observations_only=True)
    refs = {i: read_arrays(ds.root, row)["action"] for i, row in ds.rows.items()}
    predictions = {i: np.full_like(ref, np.nan) for i, ref in refs.items()}
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(SEED + 7)
        for raw in prediction_batches(ds, micro):
            require("action" not in raw, "label in evaluation observation")
            actions = predict(bundle, raw, device).numpy()
            for i, t, chunk in zip(raw["episode_index"].tolist(), raw["frame_index"].tolist(),
                                   actions, strict=True):
                count = min(EXECUTE, len(refs[i]) - t)
                predictions[i][t:t+count] = chunk[:count]
    return score(refs, predictions), predictions


def snapshot(path, payload):
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    tmp.replace(path)


def restore(params, checkpoint):
    weights = checkpoint["weights"]
    require(weights.keys() == params.keys(), "different set of trainable weights")
    with torch.no_grad():
        for key, tensor in params.items():
            require(tensor.shape == weights[key].shape, f"shape mismatch {key}")
            tensor.copy_(weights[key])


def adamw(params, lr):
    groups = {}
    for key, tensor in params.items():
        # The pretrained Qwen backbone needs smaller updates than the adapted action head.
        scale = 0.1 if key.startswith("model.qwen.") else 1.
        groups.setdefault(scale, []).append(tensor)
    return torch.optim.AdamW([{"params": group, "scale": scale} for scale, group in groups.items()],
                             lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)


def train_epoch(bundle, train, params, optimizer, args, folder, epoch, steps):
    policy, pre, _ = bundle
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    torch.manual_seed(SEED + epoch)
    started = time.monotonic()
    totals, recent = {}, {}
    samples, reported = 0, 0
    for raw in training_batches(train, epoch-1, args.micro):
        batch = pre(raw)
        with precision("cuda"):
            loss, terms = policy(batch)
        values = {"train_loss": loss.item()}
        if train.profile == "jepa-wm":
            values.update(train_action_loss=terms["action_loss"], train_wm_loss=terms["wm_loss"])
        require(all(np.isfinite(v) for v in values.values()), "invalid training loss")
        for key, value in values.items():
            addition = float(value) * args.micro
            totals[key] = totals.get(key, 0.) + addition
            recent[key] = recent.get(key, 0.) + addition
        (loss * (args.micro / BATCH)).backward()
        samples += args.micro
        if samples % BATCH:
            continue
        step = (epoch-1)*steps + samples//BATCH
        lr = args.lr * min(1., step / WARMUP)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["scale"]
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if samples == BATCH or step % 20 == 0 or samples == steps*BATCH:
            metrics = {k: v / (samples-reported) for k, v in recent.items()}
            metrics.update(lr=lr, grad_norm=float(norm), examples_per_second=samples/(time.monotonic()-started),
                           peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30)
            log(folder, step, epoch, metrics)
            recent.clear()
            reported = samples
    require(samples == steps*BATCH, "uneven training budget")
    return {k: v/samples for k, v in totals.items()}


def report(identity, selected, history, split, metrics):
    return {**identity, "stopped": history[-1]["evidence"]["stop"], "epoch": selected["epoch"], "partition": split, "metrics": metrics,
            "trained_epochs": history[-1]["epoch"], "lr": selected["lr"],
            "training_seconds_including_validation": sum(r["seconds"] for r in history)}


def run_experiment(args, storage, data, train, revision, build):
    require(args.run and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.run), "set --run")
    if args.mode == "train":
        require(args.lr and np.isfinite(args.lr) and args.lr > 0, "positive --lr required")
        require(args.until_overfit != (args.epochs is not None), "choose --until-overfit or --epochs")
    else:
        require(not args.resume and not args.until_overfit and args.epochs is None and args.lr is None,
                "unexpected training options")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"), "select one allocated GPU UUID")
    folder = storage / "runs" / PROTOCOL / train.profile / args.run
    if args.mode == "train" and not args.resume:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (folder / "test.json").exists(), "run finalized on test")
        execute(args, folder, storage, data, train, revision, build)


def execute(args, folder, storage, data, train, revision, build):
    training = args.mode == "train"
    identity = {"profile": train.profile, "revision": revision, "seed": SEED, "batch": BATCH,
                "manifest_sha256": digest(data / "manifest.json"), "split_sha256": digest(data / "split.json"),
                "windows_per_episode": WINDOWS, "execute": EXECUTE, "protocol": RULE}
    steps = len(train.ids)*WINDOWS//BATCH
    last = folder / "last.pt"
    best = folder / "best.pt"
    history = []
    state = None
    if args.resume or not training:
        state = torch.load(last if training else best, weights_only=True, map_location="cpu")
        require(state["identity"] == identity, "incompatible checkpoint")
        args.micro = state["micro"]
        if training:
            history = state["history"]
            require(args.lr == state["lr"] and args.until_overfit == state["until_overfit"], "changed recipe")
        else:
            history = json.loads((folder / "history.json").read_text())
    else:
        require(not any(p.exists() for p in (last, best, folder / "metrics.jsonl")), "new run ID required")
    print("initializing", identity, "micro", args.micro, flush=True)
    bundle = build(storage, train.stats, "cuda")
    policy, _, _ = bundle
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    require(params, "no trainable parameters")
    for p in params.values():
        p.data = p.data.float()
    if state:
        restore(params, state)
    if training:
        size = sum(p.numel()*4 for p in params.values())
        require(shutil.disk_usage(folder).free > 7*size + 2**30, "insufficient checkpoint space on NFS")
        optimizer = adamw(params, args.lr)
        if state:
            optimizer.load_state_dict(state["optimizer"])
            del state
        else:
            settings = {**identity, "lr": args.lr, "warmup": WARMUP, "micro": args.micro,
                        "until_overfit": args.until_overfit, "trainable": size//4,
                        "optimizer": "AdamW", "weight_decay": 0.01, "betas": "0.9,0.95",
                        "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "torch": str(torch.__version__)}
            if train.profile == "jepa-wm":
                settings["qwen_lr"] = 0.1*args.lr
            write_json(folder / "settings.json", settings)
            append(folder / "metrics.jsonl", {"parameters": settings})
        val = BlueWindows(data, train.profile, "val")
        require(args.until_overfit or args.epochs > len(history), "requested epochs complete")
        while args.until_overfit or len(history) < args.epochs:
            if args.until_overfit and history and history[-1]["evidence"]["stop"]:
                break
            epoch = len(history) + 1
            started = time.monotonic()
            losses = train_epoch(bundle, train, params, optimizer, args, folder, epoch, steps)
            print("validation", epoch, flush=True)
            train_panel = panel_loss(bundle, train, args.micro)
            val_panel = panel_loss(bundle, val, args.micro)
            scores, preds = evaluate(bundle, data, train.profile, "val", "cuda", args.micro)
            improved = not history or rank(scores) > max(rank(r["validation"]) for r in history)
            row = {"epoch": epoch, "lr": args.lr, "micro": args.micro, **losses,
                   "train_probe_loss": train_panel["loss"], "val_loss": val_panel["loss"],
                   "validation": scores, "seconds": time.monotonic()-started}
            history.append(row)
            row["evidence"] = stop_evidence(history)
            current = {"identity": identity, "epoch": epoch, "lr": args.lr, "micro": args.micro,
                       "weights": {k: v.detach() for k, v in params.items()}}
            if improved:
                snapshot(best, current)
                np.savez_compressed(folder / "val.npz", **{str(i): v for i, v in preds.items()})
            snapshot(last, {**current, "history": history, "optimizer": optimizer.state_dict(),
                            "until_overfit": args.until_overfit})
            write_json(folder / "history.json", history)
            chosen = max(history, key=lambda x: rank(x["validation"]))
            write_json(folder / "val.json", report(identity, chosen, history, "val", chosen["validation"]))
            metrics = {"train_epoch_loss": losses["train_loss"], "train_probe_loss": train_panel["loss"],
                       "best_epoch": chosen["epoch"], "epoch_seconds": row["seconds"],
                       **{"val_"+k: v for k, v in {**scores, **val_panel}.items()},
                       **{"early_"+k: int(v) for k, v in row["evidence"].items()}}
            log(folder, steps*epoch, epoch, metrics)
        if not args.until_overfit:
            return
        del optimizer
        torch.cuda.empty_cache()
        state = torch.load(best, weights_only=True, map_location="cpu")
        require(state["identity"] == identity, "wrong finalist")
        restore(params, state)
    split = "test" if training else args.mode
    if split == "test":
        validation = json.loads((folder / "val.json").read_bytes())
        require(validation["epoch"] == state["epoch"] and validation["partition"] == "val"
                and all(validation[k] == value for k, value in identity.items()), "validation is stale")
    selected = history[state["epoch"]-1]
    require(selected["epoch"] == state["epoch"], "inconsistent checkpoint")
    del state
    scores, preds = evaluate(bundle, data, train.profile, split, "cuda", args.micro)
    np.savez_compressed(folder / f"{split}.npz", **{str(i): v for i, v in preds.items()})
    if split == "test":
        scores.update(panel_loss(bundle, BlueWindows(data, train.profile, split), args.micro))
        metrics = {"test_"+k: v for k, v in scores.items()}
        log(folder, steps*selected["epoch"], selected["epoch"], metrics)
    write_json(folder / f"{split}.json", report(identity, selected, history, split, scores))
    print("finished", split, selected["epoch"], scores, flush=True)
