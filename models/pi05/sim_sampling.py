"""Sample every episode while keeping reads of the same video export together."""

from collections import defaultdict

import numpy as np


def episode_balanced_windows(episodes, train_ids, horizon, seed, windows_per_episode=32):
    groups = defaultdict(list)
    for episode_id in train_ids:
        groups[episodes[episode_id]["source"]].append(episode_id)
    sources = sorted(groups)
    if not sources or windows_per_episode < 1:
        raise ValueError("Training episodes and a positive window count are required")
    rng = np.random.default_rng(seed)
    while True:
        for source in rng.permutation(sources):
            for episode_id in rng.permutation(groups[source]):
                available = episodes[episode_id]["frames"] - horizon + 1
                if available < 1:
                    raise ValueError(f"Episode {episode_id} is shorter than the action horizon")
                edges = np.linspace(0, available, min(windows_per_episode, available) + 1, dtype=int)
                starts = rng.integers(edges[:-1], edges[1:])
                rng.shuffle(starts)
                yield from ((int(episode_id), int(start)) for start in starts)
