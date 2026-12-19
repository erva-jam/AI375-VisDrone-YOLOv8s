"""AI375 | Erva Farooq F2023376176 | A-1 | paired VisDrone test evaluation.
Keep this script next to AI375_Phase3_Full.py. Run in the original Windows venv.
Only supply your own verified recovery archive. Model checkpoints must be trusted.
"""
import csv, json, hashlib, random, os, platform, shutil, zipfile, time
from pathlib import Path
from collections import Counter
import numpy as np
import AI375_Phase3_Full as scorer

ROOT=Path(__file__).resolve().parents[1]
NAMES=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
REQUIRED=['best.pt','last.pt','results.csv','args.yaml','checkpoint_comparison.csv']
def require(ok,reason):
    if not ok: raise SystemExit(reason)
def read(p): return json.loads(p.read_text(encoding='utf8'))
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(p,data):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def write(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def get_run():
    dest=ROOT/'runs/train/verified'
    if not all((dest/x).is_file() for x in REQUIRED):
        downloads=Path.home()/'Downloads'
        files=[p for base in [downloads,ROOT/'phase4'] for pattern in ['verified_model_cbhbl24o*.zip','AI375_verified*.zip'] for p in base.glob(pattern)]
        require(files,'Place the verified_model_cbhbl24o folder ZIP or AI375_verified.zip in Downloads.')
        source=max(files,key=lambda p:p.stat().st_mtime)
        print('Checking',source)
        with zipfile.ZipFile(source) as z:
            items={name:[p for p in z.namelist() if Path(p).name==name] for name in REQUIRED}
            require(all(len(x)==1 for x in items.values()),'Incomplete ZIP. Download all five files in one ZIP.')
            require(sum(z.getinfo(x[0]).file_size for x in items.values())<550_000_000,'Unexpected archive size')
            dest.mkdir(exist_ok=True,parents=True)
            for name,paths in items.items():
                tmp=dest/(name+'.tmp')
                with z.open(paths[0]) as src,tmp.open('wb') as f: shutil.copyfileobj(src,f)
                tmp.replace(dest/name)
    for n in ['best.pt','last.pt']:
        require(zipfile.is_zipfile(dest/n),'Invalid checkpoint '+n)
        with zipfile.ZipFile(dest/n) as z: require(z.testzip() is None,'Checkpoint CRC error '+n)
    history=table(dest/'results.csv')
    require([int(x['epoch']) for x in history]==list(range(1,31)),'Need the complete 30-epoch results.csv.')
    winner=max(table(dest/'checkpoint_comparison.csv'),key=lambda x:float(x['mAP50_95']))
    require(winner['checkpoint']=='recovered_memory.pt','Unexpected checkpoint selection. Check the recovery folder.')
    print('PASS - 30 logged epochs. Validation winner:',winner)
    return dest

def image(root,row):
    return root/'data/yolo/images/test-dev'/(row['id']+'.jpg')
def mapping(cfg):
    base={i:k for k,g in cfg['common_groups'].items() for i in g['coco']}
    tuned={i-1:k for k,g in cfg['common_groups'].items() for i in g['raw']}
    require(set(tuned)=={0,1,2,3,5,8,9} and tuned[0]==tuned[1]=='person','Mapping mismatch')
    return base,tuned

def predict(model,opts,labels,rows,out):
    start=time.perf_counter()
    new=0
    for i,row in enumerate(rows,1):
        uid=row['id']
        p=out/(uid+'.json')
        if p.exists() and read(p)['id']==uid: continue
        result=model.predict(source=str(image(ROOT,row)),**opts)[0]
        boxes=[dict(xyxy=[l,t,r,b],score=s,visdrone_yolo=int(k),category=labels[int(k)]) for l,t,r,b,s,k in result.boxes.data.cpu().tolist()]
        save(p,dict(id=uid,predictions=boxes))
        new+=1
        if i%25==0 or new==1:
            print(f'{i}/{len(rows)} | {(time.perf_counter()-start)*(len(rows)-i)/new/60:.1f} min remaining for prediction',flush=True)

def benchmark(models,options,rows,cfg,folder):
    import cv2
    e=cfg['evaluation']
    sample=random.Random(cfg['seed']).sample(rows,e['timed_images'])
    def decode(row):
        a=cv2.imdecode(np.fromfile(str(image(ROOT,row)),dtype=np.uint8),cv2.IMREAD_COLOR)
        require(a is not None,'Decode failure '+row['id'])
        return a
    print('CPU benchmark - close heavy applications. Warm-ups per model:',e['warmups'],flush=True)
    for k,model in models.items():
        for r in sample[:e['warmups']]: model.predict(source=decode(r),**options[k])
    records=[]
    for rep in range(e['repeats']):
        for offset,row in enumerate(sample):
            frame=decode(row)
            order=list(models)
            if (rep+offset+1)%2: order.reverse()
            for k in order:
                start=time.perf_counter_ns()
                result=models[k].predict(source=frame,**options[k])[0]
                ms=(time.perf_counter_ns()-start)/1e6
                records.append(dict(model=k,repeat=rep+1,image=row['id'],ms=ms,forward_ms=float(result.speed['inference'])))
            if (offset+1)%25==0: print('Repeat',rep+1,'paired images',offset+1,flush=True)
        write(folder/'timings.csv',records)
    return records

def timing_summary(records,key,e):
    selected=[r for r in records if r['model']==key]
    require(len(selected)==e['timed_images']*e['repeats'],'Incomplete timing results')
    ms=np.array([float(r['ms']) for r in selected])
    return dict(inference_ms=float(ms.mean()),fps=float(1000/ms.mean()),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),forward_ms=float(np.mean([float(r['forward_ms']) for r in selected])))
def crowded_counts(folder,cut):
    data=table(folder/'per_image_class.csv')
    counts=Counter()
    for r in data: counts[r['image']]+=int(r['targets'])
    subset={i for i,n in counts.items() if n>=cut}
    t=sum(counts[i] for i in subset)
    tp,fp=[sum(int(r[k]) for r in data if r['image'] in subset) for k in ('tp','fp')]
    require(t>0,'Empty crowded subset')
    return dict(crowded_images=len(subset),crowded_targets=t,crowded_recall=tp/t,crowded_fp_per_image=fp/len(subset))
def comparison(a,b):
    rows=[]
    for m in ['precision','recall','mAP50','mAP50_95','small_recall','crowded_recall','fp_per_image','crowded_fp_per_image','tp','fp','fn','inference_ms','fps','forward_ms','median_ms','p95_ms']:
        rate=m in ('precision','recall','mAP50','mAP50_95','small_recall','crowded_recall')
        f=100 if rate else 1
        x,y=a[m]*f,b[m]*f
        rows.append(dict(metric=m,baseline=x,fine_tuned=y,change=y-x,change_unit='percentage points' if rate else 'original units',relative_change_pct=100*(y-x)/x if x else None))
    return rows
def main():
    dest=get_run()
    require(scorer.digest(dest/'best.pt')==read(ROOT/'evidence/paired.json')['checkpoint_sha256'],'Use the original verified archive from the assignment release.')
    import torch, ultralytics, cv2
    from ultralytics import YOLO
    base=ROOT/'results/baseline/test_cache'/(ROOT/'results/baseline/test_cache'/'current.txt').read_text().strip()
    settings=read(base/'settings.json')
    cfg=read(ROOT/'configs/protocol.json')
    require(cfg==settings['protocol'],'Protocol changed')
    require(settings['ultralytics']==ultralytics.__version__ and settings['torch']==str(torch.__version__),'Use the same Phase 3 Python environment and library versions.')
    audit=ROOT/'data/audit'/settings['reviewed_audit']
    require(scorer.digest(audit/'manifest.csv')==settings['manifest'],'Manifest changed')
    all_rows=table(audit/'manifest.csv')
    rows=[r for r in all_rows if r['split']=='test-dev']
    require(len(rows)==1610,'Test count mismatch')
    baseline=ROOT/'weights/yolov8s.pt'
    require(scorer.digest(baseline)==settings['sha256'],'Wrong baseline checkpoint')
    for row in rows:
        require(scorer.digest(image(ROOT,row))==row['sha256'],'Changed image '+row['id'])
        require((base/(row['id']+'.json')).exists(),'Missing Phase 3 predictions')
    bmap,tmap=mapping(cfg)
    val_counts=[sum(int(line.split()[0]) in tmap for line in (ROOT/'data/yolo/labels/val'/(r['id']+'.txt')).read_text().splitlines()) for r in all_rows if r['split']=='val']
    require(len(val_counts)==548,'Validation count mismatch')
    cut=int(np.ceil(np.percentile(val_counts,75)))
    bopt=settings['options']
    require(bopt['device']=='cpu' and bopt['classes']==sorted(bmap) and bopt['imgsz']==960,'Unexpected baseline options')
    opts={'baseline':bopt,'tuned':dict(bopt,classes=sorted(tmap))}
    models={'baseline':YOLO(str(baseline)),'tuned':YOLO(str(dest/'best.pt'))}
    require(list(models['tuned'].names.values())==NAMES,'Wrong fine-tuned model classes')
    require(all(models['baseline'].names[i]==n for i,n in bmap.items()),'COCO index mismatch')
    key=scorer.digest(dest/'best.pt')
    out=ROOT/'results/tuned'/key[:12]/base.name
    folder=ROOT/'results/comparison'/key[:12]/base.name
    for p in [out,folder]: p.mkdir(exist_ok=True,parents=True)
    save(out/'settings.json',dict(sha256=key,source='recovered_memory.pt',manifest=settings['manifest'],options=opts,protocol=cfg,torch=str(torch.__version__),ultralytics=ultralytics.__version__,cpu=platform.processor(),opencv=cv2.__version__))
    print('PASS - models loaded. Reusing Phase 3 baseline. Starting tuned CPU inference.',flush=True)
    predict(models['tuned'],opts['tuned'],tmap,rows,out)
    if not (out/'metrics.json').exists(): scorer.evaluate(ROOT,audit,out,rows,cfg)
    metrics={'baseline':read(base/'metrics.json'),'tuned':read(out/'metrics.json')}
    for k,path in [('baseline',base),('tuned',out)]:
        m=metrics[k]
        require((m['images'],m['targets'],m['small_targets'])==(1610,68202,47373),'Ground truth mismatch')
        require(m['tp']+m['fn']==m['targets'],'TP/FN mismatch')
        m.update(crowded_counts(path,cut))
        m.pop('timing',None)
    require(metrics['baseline']['crowded_targets']==metrics['tuned']['crowded_targets'],'Crowd mismatch')
    e=cfg['evaluation']
    t=folder/'timings.csv'
    records=table(t) if t.exists() else []
    if len(records)!=2*e['timed_images']*e['repeats']: records=benchmark(models,opts,rows,cfg,folder)
    for k in metrics: metrics[k].update(timing_summary(records,k,e))
    save(folder/'paired.json',dict(baseline=metrics['baseline'],fine_tuned=metrics['tuned'],scope='Six common categories, CPU, batch 1, 960 square. ms includes predict call without image decoding or plotting. forward_ms is model-only.',crowd_threshold=cut,checkpoint_sha256=key))
    result=comparison(metrics['baseline'],metrics['tuned'])
    write(folder/'comparison.csv',result)
    per=[]
    for k,d in [('baseline',base),('tuned',out)]:
        per.extend(dict(model=k,**row) for row in table(d/'per_class.csv'))
    write(folder/'per_class.csv',per)
    print('Metric                    Baseline  Fine-tuned')
    for row in result: print(f"{row['metric']:24} {row['baseline']:9.3f} {row['fine_tuned']:10.3f}")
    (folder.parent/'current.txt').write_text(base.name)
    print('PASS - paired evaluation complete. Percentage metrics displayed on a 0-100 scale.')
    print(folder)
    if os.name=='nt': os.startfile(str(folder))

if __name__=='__main__': main()
