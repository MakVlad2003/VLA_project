"""Decode once per episode. Interleave time-stratified starts across trajectories."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import islice

import numpy as np
import torch
from torch.utils.data import default_collate

from blue_dataset import require
from blue_protocol import SPAN, WINDOWS
from experiment import SEED, precision

GROUP = 32


def prefetch(function, items, depth, workers=6):
    """Bound host memory, preserve order and propagate worker failures."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        source = iter(items)
        queue = deque(pool.submit(function, item) for item in islice(source, depth))
        while queue:
            yield queue.popleft().result()
            for item in islice(source, 1):
                queue.append(pool.submit(function, item))


def packs(dataset, epoch):
    schedule = dataset.coverage(epoch, SEED)
    by_id = {}
    for i, t in schedule:
        by_id.setdefault(i, []).append(t)
    require(len(by_id) == len(dataset.ids) and len(by_id) % GROUP == 0
            and all(len(times) == WINDOWS for times in by_id.values()), "uneven coverage")
    ids = list(by_id)
    np.random.default_rng(SEED + epoch).shuffle(ids)
    return [[(i, t) for t in by_id[i]] for i in ids]


def training_batches(dataset, epoch, micro):
    def decode(indices):
        reader = copy(dataset)
        return [reader[index] for index in indices]

    decoded = prefetch(decode, packs(dataset, epoch), GROUP)
    # Each update covers 32 different trajectories, even with gradient accumulation.
    for _ in range(len(dataset.ids) // GROUP):
        group = list(islice(decoded, GROUP))
        rows = (sample for across_time in zip(*group, strict=True) for sample in across_time)
        for _ in range(GROUP * WINDOWS // micro):
            yield default_collate(list(islice(rows, micro)))
        del group, rows


def loss_indices(dataset):
    """Six uniform windows plus close and release on a fixed panel of 100 episodes."""
    ids = dataset.ids
    if dataset.partition == "train":
        ids = np.random.default_rng(SEED).choice(ids, 100, replace=False).tolist()
    require(len(ids) == 100, "loss panel needs 100 episodes")
    for i in ids:
        last = dataset.rows[i]["frames"] - SPAN
        times = np.rint(np.linspace(0, last, 6)).astype(int).tolist()
        times.extend(t-3 for t in dataset.switches[i])
        require(len(times) == 8 and min(times) >= 0 and max(times) <= last, "invalid panel")
        yield [(i, t) for t in times]


@torch.no_grad()
def panel_loss(bundle, dataset, micro):
    policy, pre, _ = bundle
    policy.eval()

    def decode(indices):
        reader = copy(dataset)
        return [reader[idx] for idx in indices]

    totals = {}
    samples = (x for pack in prefetch(decode, loss_indices(dataset), 8) for x in pack)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(SEED + 99)
        count = 0
        while rows := list(islice(samples, micro)):
            batch = pre(default_collate(rows))
            with precision("cuda"):
                loss, logs = policy(batch)
            values = {"loss": loss.item()}
            if dataset.profile == "jepa-wm":
                values.update(action_loss=logs["action_loss"], wm_loss=logs["wm_loss"])
            for name, value in values.items():
                require(np.isfinite(value), "nonfinite panel loss")
                totals[name] = totals.get(name, 0.) + float(value) * len(rows)
            count += len(rows)
    require(count == 800, "incomplete loss panel")
    return {k: v / count for k, v in totals.items()}
