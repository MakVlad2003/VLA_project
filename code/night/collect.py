"""Resumable single-writer queue for an existing Isaac bridge. No hardware commands."""
import fcntl
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

job=Path(sys.argv[1]).resolve()
storage=job.parents[1]
sim=storage/'scripts/curobo_pick_place'
mail=sim/'runtime'
data=storage/'data/curobo_pick_place'
python=Path(__file__).resolve().parents[2]/'.venv/bin/python'
goal=1000

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    tmp=path.with_suffix('.partial')
    tmp.write_text(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)

def record(message):
    print(time.strftime('%F %T'),message,flush=True)

def check():
    if shutil.disk_usage(storage).free < 25*2**30:
        raise RuntimeError('Less than 25 GiB free')
    subprocess.run(['sha256sum','-c','--quiet',job/'sources.sha256'],cwd=sim,check=True)

def publish(status):
    status['time']=time.strftime('%F %T %Z')
    save(job/'status.json',status)
    n=status['verified']
    progress=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta http-equiv="refresh" content="20">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>SO-101 · Ночной сбор</title>
    <style>body{{background:#0d1924;color:#e3edf6;font:18px system-ui;max-width:740px;margin:9vh auto;padding:24px}}
    h1{{font-size:52px;margin:16px 0}}progress{{width:100%;height:24px;accent-color:#5eead4}}
    section{{padding:22px;background:#162a3a;border-radius:20px;margin-top:30px}}small{{color:#aec3d3}}p{{overflow-wrap:anywhere}}</style>
    <small>SO-101 · Isaac Sim · {status['time']}</small><h1>{n} / {goal}</h1>
    <progress max="{goal}" value="{n}"></progress><p>Уникальные сцены после проверки LeRobot</p>
    <section><b>{html.escape(status['state'])}</b><p>{html.escape(status.get('current',''))}</p>
    <p>Кадров с двух камер · {status.get('frames',0):,}</p>
    <p>Партий завершено · {status.get('batches',0)} &nbsp; С ошибками симуляции · {status.get('failures',0)}</p>
    <p>Сцен на экспорте · {status.get('pending',0)}</p>
    <p>Последняя ошибка · {html.escape(status.get('last_error') or 'нет')}</p></section>
    <p><small>Контрольные сцены, повторы и незавершённые попытки исключены. Обновление каждые 20 секунд.</small></p></html>"""
    save(job/'progress.html',progress)

def execute(status):
    path=job/'queue.json'
    queue=read(path)
    proc=None
    last=-1
    while True:
        active=None
        pending=[]
        rows={}
        failures=empty=bad_exports=0
        for item in queue:
            ident=item['id']
            if 'done' not in item:
                response=mail/f'response_{ident}.json'
                if not response.exists():
                    active=item
                    break
                msg=read(response)
                r=msg.get('result',{})
                item.update(done=True,error=r.get('failure') or msg.get('error'),
                            attempts=r.get('attempts',0),successes=r.get('successes',0))
                if r.get('output'):
                    item['run']=Path(r['output']).name
                else:
                    for m in sorted(data.glob('*/metadata.json'),reverse=True):
                        if read(m).get('request',{}).get('id')==ident:
                            item['run']=m.parent.name
                            item['successes']=read(m.parent/'summary.json')['successes']
                            break
                record(item)
                save(path,queue)
            if item['error']:
                failures+=1
                status['last_error']=item['error']
            run=item.get('run')
            if not run or item['successes']<2 or item.get('rejected'):
                empty+=1
                if item.get('rejected'):
                    bad_exports+=1
                    status['last_error']='Проверка экспорта · '+run
                continue
            result=job/(run+'.rows')
            if not result.exists():
                pending.append(item)
                continue
            before=len(rows)
            for row in read(result):
                key=tuple(round(x) for x in row['cube']+row['target'])
                if len(rows)<goal:
                    rows.setdefault(key,row)
            empty=empty+1 if len(rows)==before else 0
            bad_exports=0
        n=len(rows)
        if last!=n:
            save(job/'episodes.json',list(rows.values()))
            record(f'verified {n}/{goal}')
            last=n
        if proc and proc.poll() is not None:
            if proc.returncode:
                exporting['errors']=exporting.get('errors',0)+1
                if exporting['errors']>=2:
                    exporting['rejected']=True
                save(path,queue)
                record(f"Export failure: {exporting}")
                proc=None
                continue
            proc=None
        count=sum(x['successes']-1 for x in pending)
        status.update(verified=n,frames=sum(x['frames'] for x in rows.values()),failures=failures,
                      batches=len(queue)-int(bool(active)),pending=count,current='',state='Экспорт и проверка')
        if active:
            live=read(mail/'status.json')
            phase=live.get('phase','') if live.get('request_id')==active['id'] else 'Ожидание'
            status.update(state='Идёт запись', current=f"Партия {len(queue)} · seed {active['seed']} · {phase}")
            if time.time()-active['start']>2400:
                raise RuntimeError('Bridge timeout, check current request before resuming')
        elif not proc and not pending and n==goal:
            status.update(state='Сбор завершён')
            publish(status)
            save(job/'DONE',status)
            return
        publish(status)
        if pending and not proc:
            check()
            exporting=pending[0]
            run=exporting['run']
            with (job/(run+'.log')).open('a') as log:
                proc=subprocess.Popen(['nice','-n','6',python,'-B',Path(__file__).with_name('prefix.py'),job,run],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'),
                    stdout=log,stderr=subprocess.STDOUT)
        if not active and n+count<goal and len(pending)<3:
            if empty>=12 or bad_exports>=3:
                raise RuntimeError('Repeated empty runs or failed exports, inspect logs')
            check()
            h=read(mail/'heartbeat.json')
            if time.time()-h['wall_time']>30:
                raise RuntimeError('Isaac heartbeat stale')
            if not h['busy'] and not (job/'PAUSE').exists():
                seed=queue[-1]['seed']+1
                ident=uuid.uuid4().hex
                req=dict(id=ident,op='run',episodes=min(11,1+goal-n-count),seed=seed,
                         reset_scene=True,vla=True,record_video=True)
                queue.append(dict(id=ident,seed=seed,start=time.time()))
                save(path,queue)
                save(mail/f'request_{ident}.json',req)
                record(req)
        time.sleep(4)

if __name__=='__main__':
    lock=(job/'collection.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=dict(verified=0)
    try:
        execute(status)
    except Exception as exc:
        status.update(state='Сбор приостановлен',last_error=str(exc))
        publish(status)
        traceback.print_exc()
        sys.exit(1)
