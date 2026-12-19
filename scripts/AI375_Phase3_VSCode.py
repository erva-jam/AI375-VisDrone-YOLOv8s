"""AI375 | Erva Farooq F2023376176 | A-1 | COCO YOLOv8s baseline.
Default checks three validation examples. Use --test only with frozen settings.
Raw predictions are retained for paired scoring in Phase 5.
"""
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
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test',action='store_true',help='Cache full test predictions after protocol is frozen')
    args=ap.parse_args()
    root=Path(__file__).resolve().parent.parent
    cfg=json.loads((root/'configs/protocol.json').read_text())
    audit,rows=audit_check(root,cfg)
    previews=sorted(audit.glob('*.jpg'))
    if not previews: raise SystemExit('No previews found at '+str(audit))
    print('Audit verified. Review',len(previews),'JPG previews in',audit)
    if os.name=='nt': os.startfile(str(audit))
    if input('Check boxes line up with objects and class labels look correct. Type YES if confirmed: ').strip().upper()!='YES':
        raise SystemExit('Stopped before inference. Inspect the previews.')
    import torch, ultralytics
    from ultralytics import YOLO
    split='test-dev' if args.test else 'val'
    selected=[r for r in rows if r['split']==split]
    if not args.test: selected=random.Random(cfg['seed']).sample(selected,3)
    device='0' if torch.cuda.is_available() else 'cpu'
    out=root/'results/baseline'/('test_cache' if args.test else 'validation_check')
    out.mkdir(parents=True,exist_ok=True)
    weights=root/'weights'
    weights.mkdir(exist_ok=True)
    os.chdir(weights)
    if cfg['weights']!='yolov8s.pt': raise SystemExit('Review the planned model variant.')
    model=YOLO(cfg['weights'])
    checkpoint=Path(model.ckpt_path).resolve()
    mapping={i:k for k,g in cfg['common_groups'].items() for i in g['coco']}
    if len(model.names)!=80 or len(mapping)!=6 or any(model.names[i]!=name for i,name in mapping.items()):
        raise SystemExit('COCO names do not match the mapping.')
    e=cfg['evaluation']
    options={k:e[k] for k in ('half','rect','conf','iou','max_det','agnostic_nms','augment','batch')}
    options.update(device=device,imgsz=cfg['imgsz'],classes=sorted(mapping),verbose=False,save=False)
    info=dict(split=split,images=len(selected),weights=checkpoint.name,sha256=digest(checkpoint),
              manifest=digest(audit/'manifest.csv'),options=options,torch=str(torch.__version__),
              ultralytics=ultralytics.__version__,python=sys.version,reviewed_audit=audit.name)
    run=out/hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:12]
    run.mkdir(exist_ok=True)
    (run/'settings.json').write_text(json.dumps(info,indent=2))
    print('Original COCO YOLOv8s |',split,'|',device,'|',len(selected),'images')
    for j,row in enumerate(selected,1):
        uid=row['id']
        path=root/'data/yolo/images'/split/(uid+'.jpg')
        if digest(path)!=row['sha256']: raise SystemExit('Image changed: '+uid)
        target=run/(uid+'.json')
        if args.test and target.exists(): continue
        result=model.predict(source=str(path),**options)[0]
        boxes=[]
        for x1,y1,x2,y2,score,k in result.boxes.data.cpu().tolist():
            boxes.append(dict(xyxy=[x1,y1,x2,y2],score=score,coco=int(k),category=mapping[int(k)]))
        temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(id=uid,predictions=boxes),allow_nan=False))
        temp.replace(target)
        if not args.test:
            shown=result[result.boxes.conf>=e['operating_conf']]
            shown.save(filename=str(run/(uid+'.jpg')))
            print(uid,len(shown.boxes),'detections at confidence >=',e['operating_conf'])
        elif j%50==0: print(j,'/',len(selected),flush=True)
    print('Saved',run)
    print('PASS - test predictions cached for paired scoring' if args.test else 'PASS - validation check only. Test set untouched.')
    if os.name=='nt' and not args.test: os.startfile(str(run))

if __name__=='__main__': main()
