"""AI375 | Erva Farooq F2023376176 | A-1 |
Live camera only. R starts the 18 s take. Q cancels. No external upload.
Run from the project scripts directory or its parent using the Phase 5 venv.
"""
import argparse, bisect, csv, hashlib, json, os, threading, time
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
SIZE=(1280,720)
DURATION=18
RATE=25
TITLE='AI375 - Live VisDrone - R record / Q quit'
NAMES=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
COLORS=[(245,225,20),(230,151,248),(45,185,255),(85,238,145),(225,190,85),(68,118,255),(249,169,195),(87,237,233),(180,132,255),(185,235,78)]
FONT=cv2.FONT_HERSHEY_SIMPLEX
def check(ok,message):
    if not ok: raise RuntimeError(message)
def label(a,s,x,y,size=.62,color=(244,248,250)):
    cv2.putText(a,s,(x,y),FONT,size,color,2,cv2.LINE_AA)
def compose(frame,boxes,fps,imgsz,elapsed=None):
    w,h=SIZE
    ih,iw=frame.shape[:2]
    k=min(w/iw,(h-90)/ih)
    dw,dh=round(iw*k),round(ih*k)
    xo,yo=(w-dw)//2,54+(h-90-dh)//2
    a=np.full((h,w,3),(29,22,13),np.uint8)
    a[yo:yo+dh,xo:xo+dw]=cv2.resize(frame,(dw,dh))
    used=[]
    for l,t,r,b,score,c in sorted(boxes,key=lambda v:-v[4]):
        c=int(c)
        col=COLORS[c]
        x,y=xo+round(l*k),yo+round(t*k)
        x2,y2=xo+round(r*k),yo+round(b*k)
        cv2.rectangle(a,(x,y),(x2,y2),col,2,cv2.LINE_AA)
        s=f'{NAMES[c]} {score:.2f}'
        tw=cv2.getTextSize(s,FONT,.55,2)[0][0]+10
        tx=max(0,min(w-tw,x))
        options=[max(54,min(h-62,p)) for p in (y-26,y2+1,y)]
        def overlap(p):
            return sum(max(0,min(tx+tw,R)-max(tx,L))*max(0,min(p+25,B)-max(p,T)) for L,T,R,B in used)
        p=min(options,key=overlap)
        used.append((tx,p,tx+tw,p+25))
        cv2.rectangle(a,(tx,p),(tx+tw,p+25),col,-1)
        label(a,s,tx+5,p+18,.55,(24,18,10))
    label(a,'YOLOv8s   /   VisDrone',18,35,.78)
    label(a,'LIVE CAMERA',380,34,.6,(145,235,95))
    label(a,f'{len(boxes)} detections',588,34)
    label(a,f'{fps:.2f} detection FPS',829,34,.68,(90,222,255))
    if elapsed is None: label(a,'PREVIEW',1139,34)
    else: label(a,f'REC {elapsed:04.1f}s',1120,34,.61,(105,113,255))
    label(a,f'AI 375    |    Fine-tuned    |    CPU    |    Input {imgsz} px',18,h-11,.52)
    if elapsed is None: label(a,'R  Record 18 seconds     Q  Quit',918,h-11,.52)
    else: cv2.rectangle(a,(702,h-21),(702+round(555*elapsed/DURATION),h-16),(145,235,95),-1)
    return a

def export(folder,samples,details):
    stamps=[s[0] for s in samples]
    check(len(stamps)>=2 and stamps[0]==0 and stamps[-1]<DURATION and all(b>a for a,b in zip(stamps,stamps[1:])),'Invalid capture timestamps')
    path=folder/'AI375_Live_Demo.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),RATE,SIZE)
    check(writer.isOpened(),'MP4 writer unavailable. Check OpenCV video support.')
    prev=-1
    try:
        for i in range(DURATION*RATE):
            idx=bisect.bisect_right(stamps,i/RATE)-1
            if idx!=prev:
                frame=cv2.imread(str(samples[idx][1]))
                check(frame is not None,'Missing buffered frame')
                prev=idx
            writer.write(frame)
    finally: writer.release()
    cap=cv2.VideoCapture(str(path))
    n=0
    rate=cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok,f=cap.read()
        if not ok: break
        check((f.shape[1],f.shape[0])==SIZE,'Unexpected output dimensions')
        n+=1
    cap.release()
    check(n==DURATION*RATE and rate>0 and abs(n/rate-DURATION)<.05,'Video playback verification failed. Keep the buffered frames.')
    with (folder/'frame_log.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['capture_seconds','capture_index','rolling_detection_fps','boxes','inference_call_ms'])
        w.writerows([t,j,fps,count,ms] for t,_,j,fps,count,ms in samples)
    report=dict(details,playback_seconds=n/rate,encoded_frames=n,encoded_fps=rate,
        processed_frames=len(samples),processed_per_second=len(samples)/DURATION,
        skipped_between_first_and_last=samples[-1][2]-samples[0][2]+1-len(samples),
        largest_hold_seconds=max(b-a for a,b in zip(stamps,stamps[1:]+[DURATION])),
        frames_with_detections=sum(x[4]>0 for x in samples),
        timing='Rolling FPS uses the last 10 processing intervals. Playback holds the last annotated frame until the next capture timestamp. No interpolated detections.')
    (folder/'demo_info.json').write_text(json.dumps(report,indent=2))
    print('PASS - decoded',n,'frames | duration',n/rate,'s | processed FPS',round(len(samples)/DURATION,2))
    print('Frames with any detections:',report['frames_with_detections'],'of',len(samples))
    if not report['frames_with_detections']: print('No detections. Choose a relevant scene and record again.')
    print('Check the video visually before submission:',path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0,help='Live webcam index, usually 0 or 1')
    parser.add_argument('--imgsz',type=int,default=960,choices=[960,640,512])
    parser.add_argument('--conf',type=float,default=.25)
    args=parser.parse_args()
    check(0<args.conf<1,'Confidence must be between zero and one')
    from ultralytics import YOLO
    weights=ROOT/'runs/train/verified/best.pt'
    info=json.loads((ROOT/'results/comparison/f9bef3d3a024/paired.json').read_text())
    sha=hashlib.sha256(weights.read_bytes()).hexdigest()
    check(sha==info['checkpoint_sha256'],'Weights differ from the Phase 5 model.')
    model=YOLO(str(weights))
    check(list(model.names.values())==NAMES,'Unexpected model class order')
    print('PASS - recovered weights match Phase 5. Warming up CPU...',flush=True)
    def predict(frame):
        return model.predict(source=frame,imgsz=args.imgsz,device='cpu',rect=False,conf=args.conf,
            iou=.70,max_det=500,agnostic_nms=True,verbose=False,save=False)[0].boxes.data.cpu().tolist()
    predict(np.zeros((720,1280,3),np.uint8))
    cap=cv2.VideoCapture(args.camera)
    check(cap.isOpened(),'Camera unavailable. Close other camera apps, allow camera access or use --camera 1.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    latest=deque(maxlen=1)
    stop=threading.Event()
    def acquire():
        j=0
        while not stop.is_set():
            ok,f=cap.read()
            if not ok: break
            j+=1
            latest.append((time.perf_counter(),j,f))
    thread=threading.Thread(target=acquire,daemon=True)
    thread.start()
    times=deque(maxlen=11)
    recording=False
    first=None
    last=-1
    samples=[]
    done=False
    print('Click the preview. Wait for the FPS display, then press R to record. Q cancels.',flush=True)
    try:
        while True:
            wait=time.perf_counter()
            while not latest or latest[0][1]==last:
                check(thread.is_alive() and time.perf_counter()-wait<8,'Live camera stalled. Capture stopped.')
                time.sleep(.005)
            stamp,last,frame=latest[0]
            if recording and first is None:
                if stamp<requested: continue
                first=stamp
            elapsed=stamp-first if first is not None else None
            if elapsed is not None and elapsed>=DURATION:
                done=True
                break
            start=time.perf_counter()
            boxes=predict(frame)
            end=time.perf_counter()
            times.append(end)
            fps=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0.
            img=compose(frame,boxes,fps,args.imgsz,elapsed)
            if recording:
                path=folder/f'buffer_{len(samples):05}.jpg'
                check(cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,96]),'Could not save frame')
                samples.append((elapsed,path,last,fps,len(boxes),(end-start)*1000))
            cv2.imshow(TITLE,img)
            key=cv2.waitKey(5)&255
            if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                print('Cancelled. No final video exported.')
                break
            if key in (ord('r'),ord('R')) and not recording:
                if len(times)<3:
                    print('Wait for preview warm-up and press R again.')
                    continue
                folder=ROOT/'demo'/datetime.now().strftime('take_%Y%m%d_%H%M%S_%f')
                folder.mkdir(parents=True)
                recording=True
                requested=time.perf_counter()
                print('Recording 18 seconds...',flush=True)
    finally:
        stop.set()
        thread.join(2)
        cap.release()
        cv2.destroyAllWindows()
    if done:
        print('Encoding and verifying MP4...',flush=True)
        export(folder,samples,dict(source='Live webcam',camera=args.camera,device='CPU',imgsz=args.imgsz,confidence=args.conf,
            nms_iou=.70,classes=NAMES,weights_sha256=sha))
        for _,p,*_ in samples: p.unlink()
        if os.name=='nt': os.startfile(str(folder))

if __name__=='__main__': main()
