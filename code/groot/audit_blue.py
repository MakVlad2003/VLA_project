"""Read-only audit of blue-so101-v1; write derived training metadata elsewhere."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def audit(root, out):
    manifest = json.loads((root / 'manifest.json').read_text())
    split = json.loads((root / 'split.json').read_text())
    index = json.loads((root / 'index.json').read_text())
    assert sha(root / 'manifest.json') == index['manifest_sha256']
    assert sha(root / 'split.json') == index['split_sha256'] == manifest['split_sha256']
    assert manifest['fps'] == 30 and manifest['cameras'] == ['front', 'wrist']
    assert manifest['visual_delay_frames'] == 1
    assert manifest['joints'] == ['shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos',
                                  'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos']
    rows = manifest['episodes']
    parts = ('train', 'val', 'test')
    groups = {p: {k: set() for k in ('id', 'run', 'seed', 'action_hash', 'state_hash')}
              for p in parts}
    for part in parts:
        assert manifest[part] == split[part]
        assert len(set(split[part])) == len(split[part])
        assert json.loads((root / 'lerobot' / part / 'source_ids.json').read_text())['source_ids'] == split[part]
        for i in split[part]:
            row = rows[i]
            assert row['i'] == i
            for key, value in [('id', i), ('run', row['run']), ('seed', row['seed']),
                               ('action_hash', row['source_hash']['action']),
                               ('state_hash', row['source_hash']['observation.state'])]:
                groups[part][key].add(value)
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        for key in groups[a]:
            assert not groups[a][key] & groups[b][key], (a, b, key)
    assert set.union(*(groups[p]['id'] for p in parts)) == set(range(len(rows)))
    stats = {k: {'min': np.full(6, np.inf), 'max': np.full(6, -np.inf)}
             for k in ('action', 'observation.state')}
    checked_videos = 0
    max_state_delta = np.zeros(6)
    prepared = dict(manifest)
    prepared['arrays_root'] = str(root / 'inputs' / 'sim')
    prepared['events_close_release'] = index['events_close_release']
    prepared['source_manifest_sha256'] = sha(root / 'manifest.json')
    prepared['source_split_sha256'] = sha(root / 'split.json')
    prepared['episodes'] = [dict(row) for row in rows]
    # Test content is not decoded, sampled, or used to compute normalization.
    for part in ('train', 'val'):
        for count, i in enumerate(split[part]):
            row = rows[i]
            for key in stats:
                path = root / 'inputs' / 'sim' / f'{i}_{key}.npy'
                assert sha(path) == row['source_hash'][key], (i, key, 'checksum')
                x = np.load(path, allow_pickle=False)
                assert x.shape == (row['frames'], 6) and x.dtype == np.float32
                assert np.isfinite(x).all()
                if part == 'train':
                    stats[key]['min'] = np.minimum(stats[key]['min'], x.min(0))
                    stats[key]['max'] = np.maximum(stats[key]['max'], x.max(0))
                if key == 'observation.state':
                    max_state_delta = np.maximum(max_state_delta, np.abs(np.diff(x, axis=0)).max(0))
            videos = {}
            for cam in manifest['cameras']:
                path = root / 'inputs' / row['videos'][cam]['path']
                assert sha(path) == row['videos'][cam]['sha256'], (i, cam, 'checksum')
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    stream.thread_count = 1
                    assert float(stream.average_rate) == 30 and stream.frames == row['frames']
                    assert (stream.width, stream.height) == ((768, 600) if cam == 'front' else (640, 480))
                    target = round((row['frames'] - 1) / (30 * stream.time_base))
                    container.seek(target, stream=stream, backward=True)
                    last = next((f for f in container.decode(stream) if f.pts >= target), None)
                    assert last is not None and last.pts == target, (i, cam, 'last frame')
                videos[cam] = [str(path), 0]
                checked_videos += 1
            prepared['episodes'][i]['videos'] = videos
            if count % 100 == 0:
                print('AUDIT', part, count, '/', len(split[part]), flush=True)
    for key in stats:
        for stat in ('min', 'max'):
            assert np.array_equal(stats[key][stat], np.asarray(manifest['stats'][key][stat])), (key, stat)
    prepared['stats'] = {k: {s: v.tolist() for s, v in vals.items()} for k, vals in stats.items()}
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'prepared_split.json'
    assert not target.exists(), 'Refusing to overwrite an existing prepared split'
    target.write_text(json.dumps(prepared, indent=2))
    report = dict(source=str(root), source_manifest_sha256=prepared['source_manifest_sha256'],
                  source_split_sha256=prepared['source_split_sha256'],
                  prepared_split_sha256=sha(target), videos_verified=checked_videos,
                  partitions={p: dict(episodes=len(split[p]), runs=len(groups[p]['run']),
                                      frames=sum(rows[i]['frames'] for i in split[p])) for p in parts},
                  overlap_by_id_run_seed_or_array_hash=False, train_only_normalization=True,
                  max_adjacent_state_difference=max_state_delta.tolist(),
                  test_content_used=False, visual_delay_frames=1,
                  synchronization='Preserve source pairing exactly; no extra one-frame shift applied.',
                  status='passed')
    (out / 'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit(args.data, args.out)
