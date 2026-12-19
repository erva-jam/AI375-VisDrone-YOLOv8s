"""AI375 | Erva Farooq F2023376176 | A-1 |Prepare a GPU notebook and training-only archive."""
import csv, hashlib, json, sys, zipfile
from pathlib import Path
from collections import Counter

def check(ok, msg):
    if not ok: raise ValueError(msg)

def build(root):
    run=root/'results/baseline/test_cache'/(root/'results/baseline/test_cache'/'current.txt').read_text().strip()
    settings=json.loads((run/'settings.json').read_text())
    cfg=json.loads((root/'configs/protocol.json').read_text())
    check(cfg==settings['protocol'] and cfg['imgsz']==960 and cfg['weights']=='yolov8s.pt','Protocol mismatch')
    weights=root/'weights/yolov8s.pt'
    check(hashlib.sha256(weights.read_bytes()).hexdigest()==settings['sha256'],'Checkpoint differs from baseline')
    manifest=root/'data/audit'/settings['reviewed_audit']/'manifest.csv'
    check(hashlib.sha256(manifest.read_bytes()).hexdigest()==settings['manifest'],'Manifest changed')
    with manifest.open(newline='',encoding='utf-8-sig') as f:
        rows=[x for x in csv.DictReader(f) if x['split'] in ('train','val')]
    check(Counter(x['split'] for x in rows)=={'train':6471,'val':548},'Wrong splits')
    check({x['sha256'] for x in rows if x['split']=='train'}.isdisjoint({x['sha256'] for x in rows if x['split']=='val'}),'Cross-split duplicate')
    out=root/'phase4'
    out.mkdir(exist_ok=True)
    archive=out/'AI375_train_val.zip'
    tmp=archive.with_suffix('.part')
    counts=Counter()
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
        for i,row in enumerate(rows,1):
            s,u=row['split'],row['id']
            check(Path(u).name==u and u not in ('.','..'),'Invalid ID')
            image=f'images/{s}/{u}.jpg'
            label=f'labels/{s}/{u}.txt'
            raw=(root/'data/yolo'/image).read_bytes()
            check(hashlib.sha256(raw).hexdigest()==row['sha256'],'Image changed '+u)
            lines=(root/'data/yolo'/label).read_text().splitlines()
            check(len(lines)==int(row['objects']),'Label count changed '+u)
            counts[s]+=len(lines)
            for line in lines:
                k,x,y,w,h=line.split()
                check(int(k) in range(10) and all(0<float(v)<=1 for v in [x,y,w,h]),'Invalid YOLO label '+u)
            z.writestr(image,raw)
            z.writestr(label,'\n'.join(lines))
            if i%500==0: print(i,'/',len(rows),flush=True)
        check(counts=={'train':343200,'val':38759},'Target totals differ')
        z.write(weights,'yolov8s.pt')
        z.writestr('protocol.json',json.dumps(cfg))
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None and len(z.namelist())==14040,'Archive integrity error')
    tmp.replace(archive)
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    nb=notebook(h.hexdigest(),settings['sha256'])
    path=out/'AI375_Train.ipynb'
    path.write_text(json.dumps(nb,indent=1),encoding='utf8')
    print('PASS - 6471 train, 548 validation, zero test images')
    print('Upload to My Drive root:',archive)
    print('Open with a Colab GPU:',path)
    print('Keep the ZIP out of GitHub. Training has not started.')

def notebook(archive_sha,weight_sha):
    cells=[]
    def add(source,kind='code'):
        entry=dict(cell_type=kind,metadata={},source=source.strip().splitlines(True))
        if kind=='code':
            compile(source,'cell','exec')
            entry.update(execution_count=None,outputs=[])
        cells.append(entry)
    add("""# AI 375 · Fine-tuning YOLOv8s on VisDrone
Mansoor Ali · F2023376161 · A-3

Upload AI375_train_val.zip to the top level of My Drive. Connect a Colab GPU and run all. Allow Drive access. If Drive authorization is unavailable in VS Code, upload this notebook at colab.research.google.com. Use only your own generated archive and checkpoints.

The brief pilot trains a disposable model on 16 training images and validates on 8. The main run starts fresh from the baseline checkpoint, uses all ten classes, and selects weights on validation only. Rerun all after interruption. Save the notebook with its outputs. Keep checkpoints private until submission.""",'markdown')
    add("""
from google.colab import drive
from pathlib import Path
import torch, subprocess, sys, json, hashlib, zipfile, shutil, os
assert torch.cuda.is_available(), 'Select a GPU runtime before running this notebook'
print(torch.cuda.get_device_name(0))
drive.mount('/content/drive')
home=Path('/content/drive/MyDrive')
source=home/'AI375_train_val.zip'
assert source.exists(), 'Place AI375_train_val.zip directly in My Drive'
work=Path('/content/AI375_data')
work.mkdir(exist_ok=True)
local=work/'input.zip'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()
archive_sha='ARCHIVE_HASH'
if not local.exists() or sha(local)!=archive_sha:
    shutil.copyfile(source,local)
assert sha(local)==archive_sha, 'Check that the uploaded ZIP matches this notebook'
with zipfile.ZipFile(local) as z: z.extractall(work)
initial=work/'yolov8s.pt'
assert sha(initial)=='WEIGHT_HASH'
cfg=json.loads((work/'protocol.json').read_text())
store=home/'AI375-A2'/'phase4'/archive_sha[:12]
store.mkdir(exist_ok=True,parents=True)
run=store/'main'
pin=store/'version.txt'
package='ultralytics=='+pin.read_text().strip() if pin.exists() else 'ultralytics==8.4.243'
subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
""".replace('ARCHIVE_HASH',archive_sha).replace('WEIGHT_HASH',weight_sha))
    add("""
import ultralytics, yaml, random, numpy as np, gc, csv
from ultralytics import YOLO
if pin.exists(): assert pin.read_text().strip()==ultralytics.__version__
pin.write_text(ultralytics.__version__)
seed=cfg['seed']
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
names=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
for s,n in [('train',6471),('val',548)]:
    assert len(list((work/'images'/s).glob('*.jpg')))==n
    assert len(list((work/'labels'/s).glob('*.txt')))==n
def config(root):
    p=root/'visdrone.yaml'
    p.write_text(yaml.safe_dump(dict(path=str(root),train='images/train',val='images/val',names=names)))
    return str(p)
data=config(work)
params=dict(cfg['train'],imgsz=cfg['imgsz'],seed=seed,device=0,workers=2,cache=False,exist_ok=True)
(store/'protocol.json').write_text(json.dumps(cfg,indent=2))
shutil.copyfile(data,store/'visdrone.yaml')
import time
stamp=str(time.time_ns())
(store/('environment_'+stamp+'.txt')).write_text(str((sys.version,torch.__version__,torch.cuda.get_device_name(0),torch.version.cuda))+'\\n'+subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
pilot=work/'pilot'
if not (store/'pilot_passed.json').exists() and not (run/'weights/last.pt').exists():
    for s,n in [('train',16),('val',8)]:
        for image in random.Random(seed).sample(sorted((work/'images'/s).glob('*.jpg')),n):
            for kind,ext in [('images','.jpg'),('labels','.txt')]:
                dest=pilot/kind/s
                dest.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(work/kind/s/(image.stem+ext),dest/(image.stem+ext))
    trial=dict(params,epochs=1,close_mosaic=0,plots=False,save_period=-1)
    probe=YOLO(str(initial))
    probe.train(data=config(pilot),project=str(work/'smoke'),name='trial',**trial)
    trial_best=Path(probe.trainer.best)
    assert list(YOLO(str(trial_best)).names.values())==names
    (store/'pilot_passed.json').write_text(json.dumps(trial))
    del probe
    gc.collect()
    torch.cuda.empty_cache()
print('Pilot check complete. Main training directory',run)
""")
    add("""
last=run/'weights/last.pt'
best=run/'weights/best.pt'
log=run/'results.csv'
def train_or_resume():
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        epoch=state.get('epoch',-1)
        resumable=epoch>=0 and state.get('optimizer') is not None
        del state
        if not resumable:
            assert best.exists() and log.exists(), 'Incomplete artifacts. Check Drive snapshots.'
            print('Checkpoint is finalized. Skipping training and checking saved outputs.')
            return
        if epoch+1>=params['epochs']:
            print('Reached planned epochs. Checking files.')
            return
        print('Resuming after epoch',epoch+1)
        YOLO(str(last)).train(resume=True,device=0)
    else:
        if best.exists() or log.exists():
            raise RuntimeError('Training files present without last.pt. Inspect Drive before starting again.')
        assert sha(initial)=='WEIGHT_HASH'
        YOLO(str(initial)).train(data=data,project=str(store),name='main',**params)
train_or_resume()
for p in [last,best,log,run/'args.yaml']:
    assert p.is_file() and p.stat().st_size>0,p
assert list(YOLO(str(best)).names.values())==names
with log.open() as f: history=list(csv.DictReader(f))
assert history
summary=dict(logged_epochs=len(history),last_epoch=next(iter(history[-1].values())),best_sha256=sha(best),initial_sha256=sha(initial),archive_sha256=archive_sha)
(store/'training_summary.json').write_text(json.dumps(summary,indent=2))
print(summary)
print('PASS - saved training artifacts verified',run)
print('Download best.pt, results.csv and args.yaml for the next phase.')
""".replace('WEIGHT_HASH',weight_sha))
    return dict(nbformat=4,nbformat_minor=4,cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'accelerator':'GPU'})

if __name__=='__main__': build(Path(__file__).resolve().parent.parent)
