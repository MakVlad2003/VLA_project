"""Short disposable GPU probe. No metrics from this process enter the comparison."""
import os
from pathlib import Path
import sys
import tempfile
import time
from collections import Counter

import torch
from torch.utils.data import DataLoader

from blue_dataset import require
from blue_training import BlueWindows
from blue_protocol import PROTOCOL
from experiment import SEED, precision, predict
from fit import snapshot, restore
from train import build


def main():
    name, micro = sys.argv[1], int(sys.argv[2])
    require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"),
            "one GPU UUID required")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    storage = Path("storage").resolve()
    profile = "jepa-wm" if name == "vla-jepa" else name
    data = BlueWindows(storage / "data" / PROTOCOL, profile)
    print("pilot", name, micro, torch.cuda.get_device_name(), flush=True)
    raw = next(iter(DataLoader(data, sampler=[(data.ids[0], k) for k in range(micro)], batch_size=micro)))
    model, pre, post = build(storage, data.stats, "cuda")
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if name == "vla-jepa":
        import cProfile
        import pstats
        profiler = cProfile.Profile()
    for v in params.values():
        v.data = v.data.float()
    sizes = Counter()
    for v in params.values():
        sizes[str(v.dtype)] += v.numel()
    print("trainable", sizes, flush=True)
    opt = torch.optim.AdamW(params.values(), lr=1e-6, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    for it in range(3):
        model.train()
        torch.cuda.synchronize()
        start = time.monotonic()
        if it == 1 and name == "vla-jepa":
            profiler.enable()
        batch = pre(dict(raw))
        with precision("cuda"):
            loss, terms = model(batch)
        require(torch.isfinite(loss).item(), "non-finite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        require(grad.item() > 0, "zero gradient")
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if it == 1 and name == "vla-jepa":
            profiler.disable()
            pstats.Stats(profiler).strip_dirs().sort_stats("cumtime").print_stats(28)
            pstats.Stats(profiler).strip_dirs().sort_stats("time").print_stats(12)
        print("update", it, "loss", loss.item(), "grad", grad.item(), "seconds", time.monotonic()-start,
              "peak GiB", torch.cuda.max_memory_allocated()/2**30, "terms", list(terms), flush=True)
    model.eval()
    with torch.inference_mode(), precision("cuda"):
        val, _ = model(pre(dict(raw)))
        require(torch.isfinite(val).item(), "non-finite eval loss")
    for it in range(2):
        torch.cuda.synchronize()
        start = time.monotonic()
        out = predict((model, pre, post), raw, "cuda")
        print("inference", list(out.shape), "seconds", time.monotonic()-start,
              "peak GiB", torch.cuda.max_memory_allocated()/2**30, flush=True)
    # Exercise the actual serialization path with one optimized tensor, without duplicating
    # a full model on shared storage. Full run weights are always initialized separately.
    k = next(k for k, v in params.items() if v in opt.state and v.numel() < 1000000)
    with tempfile.TemporaryDirectory(dir=storage / "runs" / PROTOCOL) as folder:
        f = Path(folder) / "probe.pt"
        snapshot(f, {"weights": {k: params[k].detach()}, "optimizer_tensor": opt.state[params[k]]})
        state = torch.load(f, map_location="cpu", weights_only=True)
        copy = torch.empty_like(params[k])
        restore({k: copy}, state)
        torch.testing.assert_close(copy, params[k], rtol=0, atol=0)
        torch.testing.assert_close(state["optimizer_tensor"]["exp_avg"], opt.state[params[k]]["exp_avg"].cpu())
    print("PASS", name, micro)


if __name__ == "__main__":
    main()
