"""Export only the verified contiguous prefix, keeping original simulator logs intact."""
import json
import os
from pathlib import Path
import sys
import tempfile

job = Path(sys.argv[1]).resolve()
storage = job.parents[1]
sys.path.insert(0, str(storage/'scripts/curobo_pick_place'))
from export_vla import export, require, DATA

def read(path):
    return json.loads(path.read_text())

def prepare(run):
    meta = read(run/'metadata.json')
    summary = read(run/'summary.json')
    home = read(run/'home_transitions.json')
    good = []
    for i, row in enumerate(summary['results']):
        if not row['success'] or row.get('video_error') or i+1 >= len(home):
            break
        require(row['episode']==i and row['run_id']==run.name and
                row['appearance']['wrist_mount']=='so101_hex_nut_v1' and
                row['randomized']==(i>0), 'Unexpected episode profile')
        good.append(row)
    if len(good)<2:
        return []
    parent = job/'verified_sources'
    parent.mkdir(exist_ok=True)
    view = parent/run.name
    if not view.exists():
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp)/run.name
            stage.mkdir()
            # Preserve the exact request separately. Audit the size of the selected prefix.
            meta['capture_request'] = meta['request']
            meta['request'] = dict(meta['request'], episodes=len(good))
            meta['source_raw'] = str(run)
            for name, obj in [('metadata',meta),('summary',dict(results=good,attempts=len(good),successes=len(good))),
                              ('home_transitions',home[:len(good)+1])]:
                (stage/(name+'.json')).write_text(json.dumps(obj,indent=2))
            for i in range(len(good)):
                for p in run.glob(f'episode_{i:04d}*'):
                    (stage/p.name).symlink_to(p)
            stage.rename(view)
    out = DATA.parent/'exports'/('so101_sim_'+run.name)
    if not out.exists():
        export(view)
    m = read(out/'provenance.json')
    require(Path(m['raw'])==view and m['metadata']['capture_request']==meta.get('capture_request',meta['request'])
            and m['checks']['home']['transitions']==len(good)+1 and
            m['randomized_episodes']==list(range(1,len(good))) and m['control_episode']==0, 'Manifest mismatch')
    return [dict(run=run.name, seed=meta['request']['seed'], dataset=str(out), episode=i,
                 frames=good[i]['video']['frames'], cube=r['cube_xy_mm'], target=r['napkin_xy_mm'])
            for i,r in enumerate(m['checks']['episodes']) if i>0]

if __name__=='__main__':
    rows=prepare(DATA/sys.argv[2])
    dest=job/(sys.argv[2]+'.rows')
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,indent=2))
    os.replace(tmp,dest)
