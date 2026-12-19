"""AI375 | Erva Farooq F2023376176 | A-1 | Phase 3 full CPU baseline.
Uses the reviewed Phase 2 dataset and frozen six-group protocol.
This is a course evaluation, not a VisDrone leaderboard score.
"""
import numpy as np
from time import perf_counter
import argparse, csv, hashlib, json, os, random, sys
from collections import Counter
from pathlib import Path

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit_check(root, cfg):
    candidates=sorted((root/'data/audit').glob('*/summary.json'))
    if not candidates:
        raise SystemExit('No completed Phase 2 audit in data/audit.')
    audit=candidates[-1].parent
    summary=json.loads((audit/'summary.json').read_text())
    if summary['blocked'] or any(summary['flagged_rows'].values()):
        raise SystemExit('Inspect overlap reports first: '+str(audit))
    with (audit/'manifest.csv').open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if Counter(r['split'] for r in rows)!=cfg['expected_images']:
        raise SystemExit('Split sizes differ from protocol.')
    for split in cfg['expected_images']:
        n=sum(int(r['objects']) for r in rows if r['split']==split)
        if n!=summary['counts'][split]['objects']:
            raise SystemExit('Object counts disagree for '+split)
    return audit,rows

def main():
    root=Path(__file__).resolve().parent.parent
    cfg=json.loads((root/'configs/protocol.json').read_text())
    audit,rows=audit_check(root,cfg)
    import torch, ultralytics
    from ultralytics import YOLO
    split='test-dev'
    selected=[r for r in rows if r['split']==split]

    device='cpu'
    out=root/'results/baseline'/'test_cache'
    out.mkdir(parents=True,exist_ok=True)
    weights=root/'weights'
    weights.mkdir(exist_ok=True)
    os.chdir(weights)
    if cfg['weights']!='yolov8s.pt': raise SystemExit('Review the planned model variant.')
    if not Path(cfg['weights']).is_file(): raise SystemExit('Missing original checkpoint in weights.')
    model=YOLO(cfg['weights'])
    checkpoint=Path(model.ckpt_path).resolve()
    mapping={i:k for k,g in cfg['common_groups'].items() for i in g['coco']}
    if len(model.names)!=80 or len(mapping)!=6 or any(model.names[i]!=name for i,name in mapping.items()):
        raise SystemExit('COCO names do not match the mapping.')
    e=cfg['evaluation']
    options={k:e[k] for k in ('rect','conf','iou','max_det','agnostic_nms','augment','batch')}
    options.update(device=device,imgsz=cfg['imgsz'],classes=sorted(mapping),verbose=False,save=False)
    info=dict(split=split,images=len(selected),weights=checkpoint.name,sha256=digest(checkpoint),
              manifest=digest(audit/'manifest.csv'),options=options,torch=str(torch.__version__),
              ultralytics=ultralytics.__version__,python=sys.version,reviewed_audit=audit.name)
    prior=list((out.parent/'validation_check').glob('*/settings.json'))
    if prior and not any(json.loads(p.read_text())['sha256']==info['sha256'] for p in prior):
        raise SystemExit('Checkpoint differs from the validation check.')
    info['precision']='default FP32'
    info['protocol']=cfg
    run=out/hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:12]
    run.mkdir(exist_ok=True)
    (run/'settings.json').write_text(json.dumps(info,indent=2))
    print('Original COCO YOLOv8s |',split,'|',device,'|',len(selected),'images')
    start=perf_counter()
    fresh=0
    for j,row in enumerate(selected,1):
        uid=row['id']
        path=root/'data/yolo/images'/split/(uid+'.jpg')
        if digest(path)!=row['sha256']: raise SystemExit('Image changed: '+uid)
        target=run/(uid+'.json')
        if target.exists(): continue
        result=model.predict(source=str(path),**options)[0]
        boxes=[]
        for x1,y1,x2,y2,score,k in result.boxes.data.cpu().tolist():
            boxes.append(dict(xyxy=[x1,y1,x2,y2],score=score,coco=int(k),category=mapping[int(k)]))
        temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(id=uid,predictions=boxes),allow_nan=False))
        temp.replace(target)
        fresh+=1
        if fresh==1 or j%25==0:
            mins=(perf_counter()-start)/fresh*(len(selected)-j)/60
            print(f'{j}/{len(selected)} cached | estimated {mins:.1f} minutes remaining',flush=True)
    print('Predictions complete. Scoring all images...',flush=True)
    evaluate(root,audit,run,selected,cfg)
    (out/'current.txt').write_text(run.name)
    print('PASS - baseline accuracy evaluation complete')
    print('Results:',run)

def ignored_fraction(box,regions):
    # Exact union area of ignore rectangles clipped to the prediction.
    x,y,r,b=box
    clips=[]
    for l,t,u,v,*_ in regions:
        a,c,d,e=max(x,l),max(y,t),min(r,u),min(b,v)
        if a<d and c<e: clips.append((a,c,d,e))
    if not clips: return 0.
    edges=sorted({v for k in clips for v in (k[0],k[2])})
    area=0.
    for left,right in zip(edges,edges[1:]):
        end=-float('inf')
        for top,bot in sorted((t,v) for l,t,u,v in clips if l<right and u>left):
            area+=(right-left)*max(0,bot-max(top,end))
            end=max(end,bot)
    return area/((r-x)*(b-y))

def match(pred,gt,regions):
    # 1 true positive, 0 false positive, -1 ignored. Each threshold rematches.
    pred=sorted(pred,key=lambda x:-x['score'])
    scores=np.array([p['score'] for p in pred])
    boxes=np.array([p['xyxy'] for p in pred],float).reshape(-1,4)
    gt=np.array(gt,float).reshape(-1,4)
    area=lambda x:np.prod(np.maximum(0,x[:,2:]-x[:,:2]),axis=1)
    overlap=np.maximum(0,np.minimum(boxes[:,None,2:],gt[:,2:])-np.maximum(boxes[:,None,:2],gt[:,:2])).prod(2)
    iou=overlap/np.maximum(1e-12,area(boxes)[:,None]+area(gt)-overlap)
    ignore=np.array([ignored_fraction(p,regions)>=.5 for p in boxes],bool)
    flags=np.zeros((len(pred),10),np.int8)
    flags[ignore,:]=-1
    small=area(gt)<1024
    small_hits=0
    for k,threshold in enumerate(range(50,100,5)):
        taken=np.zeros(len(gt),bool)
        for i in np.flatnonzero((iou>=threshold/100).any(axis=1)):
            candidates=np.where(taken,-1,iou[i])
            j=int(candidates.argmax())
            if candidates[j]>=threshold/100:
                taken[j]=True
                flags[i,k]=1
                if k==0 and scores[i]>=.25 and small[j]: small_hits+=1
    return scores,flags,int(small.sum()),small_hits

def average_precision(flags,n):
    if not n: return None
    a=flags[flags>=0]
    if not len(a): return 0.
    tp=(a==1).cumsum()
    precision=tp/np.arange(1,len(a)+1)
    envelope=np.r_[np.maximum.accumulate(precision[::-1])[::-1],0.]
    return float(envelope[np.searchsorted(tp*100,np.arange(101)*n)].mean())

def evaluate(root,audit,run,rows,cfg):
    groups=cfg['common_groups']
    ids={i-1:g for g,m in groups.items() for i in m['raw']}
    with (audit/'test-dev_ignore.jsonl').open() as f:
        regions={r['id']:r['xyxy_rawclass'] for r in map(json.loads,f)}
    records={g:[] for g in groups}
    totals=Counter()
    small=Counter()
    hits=Counter()
    details=[]
    for row in rows:
        uid=row['id']
        w,h=int(row['width']),int(row['height'])
        raw=(root/'data/yolo/labels/test-dev'/(uid+'.txt')).read_text().splitlines()
        if len(raw)!=int(row['objects']): raise ValueError('Changed label count '+uid)
        gt={g:[] for g in groups}
        for line in raw:
            c,x,y,bw,bh=map(float,line.split())
            if int(c) in ids:
                gt[ids[int(c)]].append([round((x-bw/2)*w),round((y-bh/2)*h),round((x+bw/2)*w),round((y+bh/2)*h)])
        entry=json.loads((run/(uid+'.json')).read_text())
        assert entry['id']==uid
        pred=entry['predictions']
        for g in groups:
            p=[v for v in pred if v['category']==g]
            scores,flags,n,m=match(p,gt[g],regions[uid])
            totals[g]+=len(gt[g])
            small[g]+=n
            hits[g]+=m
            records[g].append((scores,flags))
            f=flags[scores>=.25,0]
            details.append(dict(image=uid,category=g,targets=len(gt[g]),tp=int((f==1).sum()),fp=int((f==0).sum()),ignored=int((f==-1).sum()),small=n,small_tp=m))
    def ratio(a,b): return a/b if b else None
    def write(name,items):
        with (run/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=items[0])
            writer.writeheader()
            writer.writerows(items)
    write('per_image_class.csv',details)
    table=[]
    for g in groups:
        scores,flags=[np.concatenate(v) for v in zip(*records[g])]
        order=np.argsort(-scores,kind='stable')
        flags=flags[order]
        aps=[average_precision(a,totals[g]) for a in flags.T]
        f=flags[scores[order]>=.25,0]
        tp,fp=int((f==1).sum()),int((f==0).sum())
        table.append(dict(category=g,targets=totals[g],tp=tp,fp=fp,fn=totals[g]-tp,
            precision=ratio(tp,tp+fp),recall=ratio(tp,totals[g]),ap50=aps[0],
            ap50_95=float(np.mean(aps)) if totals[g] else None,small_recall=ratio(hits[g],small[g])))
    write('per_class.csv',table)
    tp,fp,fn=[sum(v[k] for v in table) for k in ['tp','fp','fn']]
    avg=lambda key:float(np.mean([v[key] for v in table if v[key] is not None]))
    summary=dict(images=len(rows),targets=tp+fn,tp=tp,fp=fp,fn=fn,precision=ratio(tp,tp+fp),
        recall=ratio(tp,tp+fn),mAP50=avg('ap50'),mAP50_95=avg('ap50_95'),fp_per_image=fp/len(rows),
        small_targets=sum(small.values()),small_recall=ratio(sum(hits.values()),sum(small.values())),
        operating_confidence=.25,matching_iou=.5,scope='six shared groups',timing='Deferred to paired benchmark')
    (run/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
