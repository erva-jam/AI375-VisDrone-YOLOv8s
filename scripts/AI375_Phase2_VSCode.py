"""AI375 | Erva Farooq F2023376176 | A-1 |
Run from AI375-A2 using the project Python interpreter.
Folder data/raw caches original VisDrone2019 DET archives.
Source https://github.com/VisDrone/VisDrone-Dataset
"""
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import random, json, hashlib, zipfile, shutil, tempfile, io, sys, platform
from collections import Counter
import requests, numpy as np, pandas as pd, matplotlib.pyplot as plt, yaml
from PIL import Image, ImageDraw, ImageFont
def tqdm(items=None, **kwargs):
    if items is None:
        class Progress:
            n=0
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def update(self,k):
                self.n+=k
                if self.n%(32*1024**2)<k: print('Downloaded',self.n//1024**2,'MiB',flush=True)
        return Progress()
    def progress():
        for i,item in enumerate(items,1):
            if i==1 or i%250==0: print(kwargs.get('desc',''),i,'/',len(items),flush=True)
            yield item
    return progress()
def display(x): print(x.to_string() if hasattr(x,"to_string") else x)
from datetime import datetime, timezone
seed=42
random.seed(seed)
np.random.seed(seed)
base=Path.cwd()/'data'
cache=base/'raw'
cache.mkdir(parents=True,exist_ok=True)
work=base
data=work/'yolo'
audit=work/'audit'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
audit.mkdir(parents=True)
expected={'train':6471,'val':548,'test-dev':1610}
names=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
print('Free GB on local disk',round(shutil.disk_usage(work).free/1e9,1))
print('Cache',cache)

def valid(p):
    try:
        with zipfile.ZipFile(p) as z:
            return any('/annotations/' in '/'+n for n in z.namelist()) and z.testzip() is None
    except (OSError,zipfile.BadZipFile,RuntimeError):
        return False

def checksum(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def acquire(split):
    name=f'VisDrone2019-DET-{split}.zip'
    print(name,flush=True)
    local=cache/name
    saved=cache/name
    part=cache/(name+'.part')
    if not valid(local):
        for tag in ['v0.0.0','v8.3.0','v8.4.0']:
            url=f'https://github.com/ultralytics/assets/releases/download/{tag}/{name}'
            try:
                with requests.get(url,stream=True,timeout=(20,120)) as r:
                    r.raise_for_status()
                    with part.open('wb') as f, tqdm(total=int(r.headers.get('Content-Length',0)),unit='B',unit_scale=True) as bar:
                        for block in r.iter_content(2**20):
                            f.write(block)
                            bar.update(len(block))
                if valid(part):
                    part.replace(saved)
                    (cache/(name+'.source')).write_text(url)
                    break
            except requests.RequestException as e: print(tag,type(e).__name__)
        else: raise RuntimeError(f'No valid archive. Place {name} in {cache} and rerun the script.')
    return local

archives={s:acquire(s) for s in expected}
for path in archives.values():
    print('Verified',path.name)
(audit/'sources.json').write_text(json.dumps({s:dict(filename=p.name,sha256=checksum(p),
    source=(cache/(p.name+'.source')).read_text() if (cache/(p.name+'.source')).exists() else 'user cache') for s,p in archives.items()},indent=2))
print('Source archive checks passed')

def convert(text,w,h,stats):
    labels,regions,meta=[],[],[]
    seen=set()
    for row in text.splitlines():
        if not row.strip(): continue
        stats['rows']+=1
        fields=row.strip().rstrip(',').split(',')
        if len(fields)!=8: raise ValueError('Expected eight fields '+row)
        x,y,bw,bh,score,c,tr,occ=map(float,fields)
        if c not in range(12) or score not in (0,1): raise ValueError('Unknown annotation '+row)
        c=int(c)
        if not all(map(np.isfinite,(x,y,bw,bh))) or min(bw,bh)<=0:
            stats['invalid']+=1
            continue
        l,t,r,b=max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
        if r<=l or b<=t:
            stats['outside']+=1
            continue
        if (l,t,r,b)!=(x,y,x+bw,y+bh): stats['clipped']+=1
        if c==0 or score==0:
            regions.append([l,t,r,b,c])
            stats['ignored']+=1
            continue
        if c==11:
            stats['others']+=1
            continue
        key=(c,l,t,r,b)
        if key in seen:
            stats['duplicates']+=1
            continue
        seen.add(key)
        coords=[(l+r)/(2*w),(t+b)/(2*h),(r-l)/w,(b-t)/h]
        line=str(c-1)+' '+' '.join(f'{v:.8f}' for v in coords)
        X,Y,W,H=map(float,line.split()[1:])
        assert all(0<=v<=1 for v in (X,Y,W,H)) and min(W,H)>0
        back=((X-W/2)*w,(Y-H/2)*h,(X+W/2)*w,(Y+H/2)*h)
        assert max(abs(a-bb) for a,bb in zip(back,(l,t,r,b)))<1
        labels.append(line)
        meta.append((c-1,(r-l)*(b-t),occ))
        stats['kept']+=1
    return labels,regions,meta

check=Counter()
sample='-5,0,15,10,1,10,0,1\n0,0,3,3,0,0,0,0\n0,0,0,1,1,2,0,0\n0,0,3,3,1,11,0,0'
labels,regions,_=convert(sample,100,50,check)
assert labels==['9 0.05000000 0.10000000 0.10000000 0.20000000']
assert len(regions)==check['clipped']==check['invalid']==check['others']==1
print('PASS — coordinate, class and ignore checks')

def index_files(z,folder,suffix):
    out={}
    for n in z.namelist():
        p=Path(n)
        if p.parent.name!=folder or p.suffix.lower()!=suffix or p.name.startswith('.') or '__MACOSX' in p.parts: continue
        if p.stem in out: raise ValueError('Duplicate file ID '+n)
        out[p.stem]=n
    return out

rows=[]
counts={}
stats_all={}
for split,path in archives.items():
    imdir=data/'images'/split
    lbdir=data/'labels'/split
    for d in (imdir,lbdir): d.mkdir(parents=True,exist_ok=True)
    stats=Counter()
    tally=Counter()
    with zipfile.ZipFile(path) as z, (audit/(split+'_ignore.jsonl')).open('w') as out:
        imgs=index_files(z,'images','.jpg')
        anns=index_files(z,'annotations','.txt')
        print(split,'images',len(imgs),'annotations',len(anns))
        assert len(imgs)==expected[split] and imgs.keys()==anns.keys(), (split,list(imgs.keys()^anns.keys())[:10])
        for uid in tqdm(sorted(imgs),desc=split):
            raw=z.read(imgs[uid])
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                w,h=im.size
                assert im.getexif().get(274,1)==1,uid
                thumb=np.asarray(im.convert('L').resize((9,8)),dtype=int)
            dh=np.packbits(thumb[:,1:]>thumb[:,:-1]).tobytes().hex()
            lines,ign,meta=convert(z.read(anns[uid]).decode('utf-8-sig'),w,h,stats)
            (imdir/(uid+'.jpg')).write_bytes(raw)
            (lbdir/(uid+'.txt')).write_text('\n'.join(lines))
            out.write(json.dumps(dict(id=uid,xyxy_rawclass=ign))+'\n')
            tally.update(names[c] for c,a,o in meta)
            rows.append(dict(split=split,id=uid,width=w,height=h,sha256=hashlib.sha256(raw).hexdigest(),
                dhash=dh,objects=len(lines),small=sum(a<1024 for c,a,o in meta),
                occluded=sum(o>0 for c,a,o in meta),ignored=len(ign)))
    assert stats['rows']==sum(stats[k] for k in ('kept','invalid','outside','ignored','others','duplicates'))
    assert sum(tally.values())==stats['kept']>0
    counts[split]=[tally[n] for n in names]
    stats_all[split]=dict(stats)
manifest=pd.DataFrame(rows)
manifest.to_csv(audit/'manifest.csv',index=False)
classes=pd.DataFrame(counts,index=names)
classes.to_csv(audit/'class_counts.csv')
display(classes)
display(pd.DataFrame(stats_all).fillna(0).astype(int))
ax=classes.plot.bar(figsize=(12,4),color=['#174869','#de8b35','#248375'],rot=25)
ax.set_ylabel('Valid objects')
plt.tight_layout()
plt.savefig(audit/'distribution.png',dpi=300)
plt.close()

flags={}
for key in ['id','sha256','dhash']:
    candidates=manifest[manifest.groupby(key)['split'].transform('nunique')>1].sort_values(key)
    flags[key]=len(candidates)
    candidates.to_csv(audit/('overlap_'+key+'.csv'),index=False)
    if len(candidates): display(candidates.head(10))
print('Flagged image counts',flags)
summary=manifest.groupby('split').agg(images=('id','size'),objects=('objects','sum'),small=('small','sum'),occluded=('occluded','sum'),empty=('objects',lambda x:int((x==0).sum())))
display(summary)
summary.to_csv(audit/'split_counts.csv')
assert summary.images.to_dict()==expected
palette=['#fa5252','#d63384','#9775fa','#00b5ff','#00e4b5','#f59f00','#a9e34b','#ffc9c9','#ffe066','#ffffff']
def preview(split,uid):
    image=Image.open(data/'images'/split/(uid+'.jpg')).convert('RGB')
    draw=ImageDraw.Draw(image)
    w,h=image.size
    try: font=ImageFont.truetype('arial.ttf',max(13,w//110))
    except OSError: font=ImageFont.load_default()
    boxes=[]
    for line in (data/'labels'/split/(uid+'.txt')).read_text().splitlines():
        k,x,y,bw,bh=map(float,line.split())
        k=int(k)
        l,t=max(0,(x-bw/2)*w),max(0,(y-bh/2)*h)
        draw.rectangle((l,t,(x+bw/2)*w,(y+bh/2)*h),outline=palette[k],width=max(2,w//850))
        boxes.append((k,l,t))
    used=[]
    for k,l,t in boxes:
        pos=(min(l,max(0,w-155)),max(0,t-20))
        box=draw.textbbox(pos,names[k],font=font)
        if any(box[0]<r and box[2]>a and box[1]<b and box[3]>u for a,u,r,b in used): continue
        draw.rectangle(box,fill='black')
        draw.text(pos,names[k],fill=palette[k],font=font)
        used.append(box)
    image.save(audit/f'{split}_{uid}.jpg',quality=95)
    image.thumbnail((1000,700))
    print(split,uid,len(boxes),'boxes')
    print("Preview saved in",audit)

for s in expected:
    pool=manifest[(manifest.split==s)&(manifest.objects>0)].copy()
    for field in ['objects','small','occluded']:
        if pool.empty: break
        subset=pool[pool[field]>=pool[field].quantile(.75)] if field!='objects' else pool
        item=subset.sample(1,random_state=seed).iloc[0]
        preview(s,item.id)
        pool=pool[pool.id!=item.id]

cfg={'path':str(data),'train':'images/train','val':'images/val','test':'images/test-dev','names':names}
(audit/'visdrone.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
(audit/'README.txt').write_text('Rebuild using the Phase 2 script and three raw ZIPs. Change YAML root if moving the dataset. Small means area below 1024 original pixels. Review dHash matches and the previews manually. Ignored boxes are stored as x1,y1,x2,y2,raw class.')
blocked=bool(flags['id'] or flags['sha256'])
record=dict(seed=seed,student='Mansoor Ali',student_id='F2023376161',section='A-3',counts=summary.to_dict('index'),
    corrections=stats_all,flagged_rows=flags,blocked=blocked,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__)
(audit/'summary.json').write_text(json.dumps(record,indent=2))
print('Audit folder',audit)
print('Local YAML',audit/'visdrone.yaml')
if blocked: raise RuntimeError('STOP — check overlap_id.csv and overlap_sha256.csv before training.')
print('PASS — automated Phase 2 checks')
print('Review ground truth and overlap_dhash.csv before moving to Phase 3.')