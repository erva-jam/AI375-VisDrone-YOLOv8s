"""Run from any directory. No dataset access or downloads."""
import json, platform, sys, subprocess
from pathlib import Path
root = Path(__file__).resolve().parents[1]
c = json.loads((root/'configs/protocol.json').read_text())
raw = [i for g in c['common_groups'].values() for i in g['raw']] + c['unsupported_raw']
assert sorted(raw)==list(range(1,11))
assert len(set(i for g in c['common_groups'].values() for i in g['coco']))==6
assert c['imgsz']%32==0 and c['weights'] in ('yolov8n.pt','yolov8s.pt')
for name in ['data/raw','data/yolo','data/audit','runs/train','results/baseline','results/tuned','results/comparison','figures','demo','report','environment']:
    (root/name).mkdir(exist_ok=True,parents=True)
print('PASS — layout and protocol')
if '--layout-only' in sys.argv:
    sys.exit(0)
import torch, torchvision, cv2, yaml, numpy, pandas, matplotlib, ultralytics
from pycocotools.cocoeval import COCOeval
assert len(yaml.safe_load((root/'configs/visdrone.yaml').read_text())['names'])==10
device='cuda' if torch.cuda.is_available() else 'cpu'
assert (torch.tensor([2], device=device)*3).cpu().item()==6
assert torchvision.ops.nms(torch.tensor([[0.,0.,2.,2.]]),torch.tensor([.8]),.5).tolist()==[0]
subprocess.run([sys.executable,'-m','pip','check'],check=True)
info=dict(device=device,python=sys.version,os=platform.platform(),machine=platform.machine(),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,cuda=torch.version.cuda)
base=root/'environment'/device
base.with_suffix('.json').write_text(json.dumps(info,indent=2))
base.with_suffix('.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
print('PASS — dependencies, tensor and CPU NMS',info)
if device=='cpu': print('CPU mode is OK for local checks. Use Colab GPU for training.')
