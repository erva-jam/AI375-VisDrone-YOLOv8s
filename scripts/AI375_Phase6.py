"""AI375 | Erva Farooq F2023376176 | A-1 | Run from project scripts/.
Offline analysis of cached detections. No training, network calls or weight loading.
"""
import csv,json,os,shutil,random,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from AI375_Phase3_Full import ignored_fraction

root=Path(__file__).resolve().parents[1]
R=root/'results'
base=R/'baseline/test_cache'/(R/'baseline/test_cache'/'current.txt').read_text().strip()
key='f9bef3d3a024'
tuned=R/'tuned'/key/base.name
cmp=R/'comparison'/key/base.name
train=root/'runs/train/verified'
out=root/'figures'/('phase6_'+key)
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def check(test,msg):
    if not test: raise ValueError(msg)
colors=['#315985','#00796c']
models=['Baseline','Fine-tuned']
classes=['person','bicycle','car','motorcycle','bus','truck']
palette=['#00e6ef','#ffb733','#8eef6e','#f795de','#ffd95b','#aabaff']
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#c4ced7','axes.titleweight':'bold','text.color':'#162c42','axes.labelcolor':'#162c42','font.family':'DejaVu Sans'})
def save(fig,name):
    fig.tight_layout(pad=1.5)
    fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def bars(ax,labels,x,y,title):
    yy=np.arange(len(labels))
    for j,v in enumerate([x,y]):
        b=ax.barh(yy+(j-.5)*.34,v,height=.31,color=colors[j],label=models[j])
        ax.bar_label(b,fmt='%.2f',padding=3,fontsize=8)
    ax.set_yticks(yy,labels)
    ax.invert_yaxis()
    ax.set_xlim(0,max(max(x),max(y),1)*1.28)
    ax.set_title(title,loc='left',pad=10)
    ax.grid(axis='x',alpha=.16)
    ax.set_axisbelow(True)

def charts(paired):
    metrics=[paired['baseline'],paired['fine_tuned']]
    fig,aa=plt.subplots(1,2,figsize=(13,5),width_ratios=[1.3,1])
    keys=['precision','recall','mAP50','mAP50_95','small_recall','crowded_recall']
    bars(aa[0],['Precision','Recall','mAP50','mAP50–95','Small recall','Crowded recall'],*[[100*m[k] for k in keys] for m in metrics],'Detection performance (%)')
    bars(aa[1],['All scenes','Crowded'],*[[m['fp_per_image'],m['crowded_fp_per_image']] for m in metrics],'False positives per image')
    aa[0].legend(loc='lower right',frameon=False)
    save(fig,'01_detection')
    fig,aa=plt.subplots(1,2,figsize=(11,3.5))
    bars(aa[0],['Mean','Median','95th percentile'],*[[m[k] for k in ['inference_ms','median_ms','p95_ms']] for m in metrics],'CPU prediction time (ms)')
    bars(aa[1],['FPS'],*[[m['fps']] for m in metrics],'Throughput (frames per second)')
    aa[1].legend(loc='lower center',bbox_to_anchor=(.5,-.42),ncol=2,frameon=False)
    save(fig,'02_speed')
    hist=pd.read_csv(train/'results.csv')
    hist.columns=hist.columns.str.strip()
    check(len(hist)==30,'Expected 30 logged epochs')
    fig,axes=plt.subplots(1,3,figsize=(13,3.6))
    for ax,k,title in zip(axes,['box','cls','dfl'],['Bounding box','Classification','Distribution focal']):
        for j,split in enumerate(['train','val']):
            ax.plot(hist.epoch,hist[split+'/'+k+'_loss'],color=colors[j],lw=2,label=['Training','Validation'][j])
        ax.set(title=title+' loss',xlabel='Epoch')
        ax.grid(alpha=.16)
    axes[0].legend(frameon=False)
    save(fig,'03_loss')
    pcs=[pd.read_csv(d/'per_class.csv').set_index('category').loc[classes] for d in [base,tuned]]
    pd.concat(pcs,keys=models,names=['model','category']).to_csv(out/'per_class.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,k,title in zip(axes,['ap50','ap50_95'],['AP50 (%)','AP50–95 (%)']):
        bars(ax,classes,*[100*v[k].values for v in pcs],title)
    axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.24),ncol=2,frameon=False)
    save(fig,'04_classes')
    return pcs

def truth(uid,w,h,mapping):
    gt=[]
    for line in (root/'data/yolo/labels/test-dev'/(uid+'.txt')).read_text().splitlines():
        c,x,y,bw,bh=map(float,line.split())
        if int(c) in mapping:
            gt.append((mapping[int(c)],[round((x-bw/2)*w),round((y-bh/2)*h),round((x+bw/2)*w),round((y+bh/2)*h)]))
    return gt

def analyze(gt,preds,regions):
    boxes=np.array([p['xyxy'] for p in preds],float).reshape(-1,4)
    actual=np.array([b for c,b in gt],float).reshape(-1,4)
    area=lambda b:np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
    inter=np.maximum(0,np.minimum(boxes[:,None,2:],actual[:,2:])-np.maximum(boxes[:,None,:2],actual[:,:2])).prod(2)
    iou=inter/np.maximum(area(boxes)[:,None]+area(actual)-inter,1e-12)
    used=set()
    matches={}
    fp=[]
    events=[]
    labels=np.array([c for c,b in gt],dtype=str)
    for i,p in enumerate(preds):
        eligible=np.where((labels==p['category'])&(iou[i]>=.5))[0]
        candidates=[j for j in eligible if j not in used]
        if candidates:
            j=max(candidates,key=lambda j:iou[i,j])
            used.add(j)
            flag=1
            if p['score']>=.25: matches[j]=p
        elif ignored_fraction(boxes[i],regions)>=.5: continue
        else:
            flag=0
            if p['score']>=.25: fp.append((i,p))
        events.append((p['score'],flag,p['category']))
    missing=set(range(len(gt)))-set(matches)
    # Secondary diagnostic: pair residual wrong-class overlaps only. Official FP/FN stay unchanged.
    cm=np.zeros((7,7),int)
    for j in matches:
        k=classes.index(gt[j][0])
        cm[k,k]+=1
    for i,p in fp:
        options=[j for j in sorted(missing) if gt[j][0]!=p['category'] and iou[i,j]>=.5]
        k=classes.index(p['category'])
        if options:
            j=max(options,key=lambda j:iou[i,j])
            missing.remove(j)
            cm[classes.index(gt[j][0]),k]+=1
        else: cm[6,k]+=1
    for j in missing: cm[classes.index(gt[j][0]),6]+=1
    return matches,[p for i,p in fp],events,cm

def panel(im,items,title):
    scale=max(1,1600/im.width)
    w,h=round(im.width*scale),round(im.height*scale)
    canvas=Image.new('RGB',(w,h+74),'#10273c')
    canvas.paste(im.resize((w,h),Image.Resampling.LANCZOS),(0,74))
    draw=ImageDraw.Draw(canvas)
    font=lambda size:ImageFont.truetype(font_manager.findfont('DejaVu Sans'),size)
    draw.text((20,14),title,font=font(33),fill='white')
    f=font(19)
    occupied=[]
    for c,box,score in items:
        color=palette[classes.index(c)]
        x,y,r,b=[int(v*scale) for v in box]
        y+=74
        b+=74
        draw.rectangle([x,y,r,b],outline=color,width=3)
        text=c if score is None else f'{c} {score:.2f}'
        tw=int(draw.textlength(text,font=f))+10
        x=max(0,min(x,w-tw))
        for pos in [y-27,b+1,y]:
            if pos<74 or pos+26>h+74: continue
            if any(x<rr and x+tw>xx and pos<bb and pos+26>yy for xx,yy,rr,bb in occupied):continue
            occupied.append((x,pos,x+tw,pos+26))
            draw.rectangle(occupied[-1],fill='#0c1b2b')
            draw.text((x+4,pos),text,font=f,fill=color)
            break
    return canvas

def pictures(uid,gt,results,idx,desc):
    im=Image.open(root/'data/yolo/images/test-dev'/(uid+'.jpg')).convert('RGB')
    specs=[[(c,b,None) for c,b in gt]]+[
        [(p['category'],p['xyxy'],p['score']) for p in list(m.values())+fp] for m,fp in results]
    frames=[]
    for k,(data,label) in enumerate(zip(specs,['Ground truth']+models)):
        img=panel(im,data,f'{label}   |   {len(data)} boxes')
        img.save(out/f'{idx:02}_{desc}_{k}.jpg',quality=95,dpi=(300,300))
        frames.append(img)
    w,h=frames[0].size
    trip=Image.new('RGB',(3*w+16,h),'white')
    for i,img in enumerate(frames): trip.paste(img,(i*(w+8),0))
    trip.save(out/f'{idx:02}_{desc}_paired.jpg',quality=95,dpi=(300,300))

def main():
    out.mkdir(parents=True,exist_ok=True)
    paired=load(cmp/'paired.json')
    check(paired['checkpoint_sha256'][:12]==key,'Unexpected comparison')
    settings=load(base/'settings.json')
    audit=root/'data/audit'/settings['reviewed_audit']
    check(hashlib.sha256((audit/'manifest.csv').read_bytes()).hexdigest()==settings['manifest'],'Manifest mismatch')
    mapping={i-1:c for c,group in settings['protocol']['common_groups'].items() for i in group['raw']}
    manifest=pd.read_csv(audit/'manifest.csv',dtype={'id':str})
    test=manifest[manifest.split=='test-dev'].copy()
    check(len(test)==1610,'Test split mismatch')
    for p in [cmp/'comparison.csv',cmp/'paired.json',cmp/'timings.csv',train/'results.csv',train/'args.yaml',train/'checkpoint_comparison.csv']:
        shutil.copy2(p,out/p.name)
    pcs=charts(paired)
    counts=pd.read_csv(base/'per_image_class.csv').groupby('image')[['targets','small']].sum()
    test['targets']=test.id.map(counts.targets)
    test['fraction']=test.id.map(counts.small)/test.targets.clip(lower=1)
    pool=test[test.targets>0].copy()
    chosen={}
    for name in ['small','crowded','occlusion','typical','sparse']:
        if name=='small': subset=pool[pool.targets>=10].nlargest(80,'fraction')
        if name=='crowded': subset=pool[pool.targets>=paired['crowd_threshold']].nlargest(100,'targets')
        if name=='occlusion': subset=pool.nlargest(80,'occluded')
        if name=='typical': subset=pool.loc[(pool.targets-pool.targets.median()).abs().nsmallest(80).index]
        if name=='sparse': subset=pool.nsmallest(80,'targets')
        if subset.empty: subset=pool.nlargest(20,'targets')
        uid=subset.sample(1,random_state=42).iloc[0].id
        chosen[uid]=(len(chosen)+1,name)
        pool=pool[pool.id!=uid]
    with (audit/'test-dev_ignore.jsonl').open() as f:
        ignores={r['id']:r['xyxy_rawclass'] for r in map(json.loads,f)}
    events=[[],[]]
    mats=np.zeros((2,7,7),int)
    pairs=[]
    examples=[]
    for i,row in enumerate(test.itertuples(),1):
        uid=row.id
        gt=truth(uid,row.width,row.height,mapping)
        results=[]
        for k,d in enumerate([base,tuned]):
            entry=load(d/(uid+'.json'))
            check(entry['id']==uid,'Prediction mismatch')
            pred=sorted(entry['predictions'],key=lambda p:-p['score'])
            m,fp,ev,cm=analyze(gt,pred,ignores[uid])
            events[k].extend(ev)
            mats[k]+=cm
            results.append((m,fp))
        a,b=[r[0] for r in results]
        for j in sorted(a.keys()&b.keys()):
            pairs.append([uid,j,gt[j][0],a[j]['score'],b[j]['score']])
        if uid in chosen:
            idx,name=chosen[uid]
            pictures(uid,gt,results,idx,name)
            for k,(m,fp) in enumerate(results):
                for j,(cls,box) in enumerate(gt):
                    p=m.get(j)
                    examples.append([name,uid,models[k],'TP' if p else 'FN',cls,p['score'] if p else None,box,p['xyxy'] if p else None])
                for p in fp: examples.append([name,uid,models[k],'FP',p['category'],p['score'],None,p['xyxy']])
        if i%100==0: print('Verified',i,'of',len(test),flush=True)
    pd.DataFrame(examples,columns=['scene','image','model','status','category','score','truth_xyxy','prediction_xyxy']).to_csv(out/'examples.csv',index=False)
    # Fixed diagnostic rule: first selected scene containing the event and first box.
    examples_out=[]
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for k,model in enumerate(models):
        for col,status in enumerate(['TP','FN','FP']):
            ax=axes[k,col]
            ax.set_axis_off()
            candidates=[x for x in examples if x[2]==model and x[3]==status]
            if not candidates:
                ax.set_title(model+' / '+status+' unavailable')
                continue
            scene,uid,_,_,cls,score,truthbox,box=candidates[0]
            im=Image.open(root/'data/yolo/images/test-dev'/(uid+'.jpg')).convert('RGB')
            l,t,r,b=truthbox or box
            pad=max(55,int(max(r-l,b-t)*.85))
            left,top=max(0,int(l-pad)),max(0,int(t-pad))
            im=im.crop((left,top,min(im.width,int(r+pad)),min(im.height,int(b+pad))))
            ax.imshow(im)
            for coords,c in [(truthbox,'#66ff94'),(box,'#ffc642')]:
                if coords:
                    x,y,u,v=coords
                    ax.add_patch(plt.Rectangle((x-left,y-top),u-x,v-y,fill=False,ec=c,lw=2))
            ax.set_title(f'{model} / {status} / {cls}'+(f' {score:.2f}' if score is not None else ''),fontsize=10)
            examples_out.append([model,status,uid,cls,score])
    fig.suptitle('Green = reference box     |     Amber = prediction',fontsize=12)
    save(fig,'07_error_examples')
    pd.DataFrame(examples_out,columns=['model','status','image','category','confidence']).to_csv(out/'error_crops.csv',index=False)
    pair=pd.DataFrame(pairs,columns=['image','target_index','category']+models)
    pair.to_csv(out/'paired_confidence.csv',index=False)
    fig,aa=plt.subplots(1,2,figsize=(12,4.5))
    curves=[]
    for k,name in enumerate(models):
        scores,flags,cats=zip(*events[k])
        s=np.array(scores)
        f=np.array(flags)
        cat=np.array(cats)
        M=paired[['baseline','fine_tuned'][k]]
        check(int(f[s>=.25].sum())==M['tp'] and int((f[s>=.25]==0).sum())==M['fp'],'TP/FP mismatch')
        check(mats[k][:6].sum()==M['targets'],'Target mismatch')
        order=np.argsort(-s,kind='stable')
        tp=f[order].cumsum()
        rec=tp/M['targets']
        prec=tp/np.arange(1,len(tp)+1)
        ix=np.r_[np.flatnonzero(np.diff(s[order])),len(s)-1]
        aa[0].plot(rec[ix],prec[ix],lw=1.8,color=colors[k],label=name)
        aa[0].scatter(M['recall'],M['precision'],color=colors[k],s=44,zorder=5)
        ix=ix[::max(1,len(ix)//2000)]
        curves.extend(zip([name]*len(ix),s[order[ix]],rec[ix],prec[ix]))
        aa[1].hist(pair[name],bins=np.linspace(.25,1,26),histtype='step',linewidth=2,color=colors[k],label=f'{name}   mean {pair[name].mean():.3f}')
        pd.DataFrame(mats[k],index=classes+['background'],columns=classes+['background']).to_csv(out/f'matrix_{k}.csv')
    aa[0].set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision',title='Pooled PR at IoU 0.50  |  dots at score 0.25')
    aa[1].set(title=f'Confidence on {len(pair):,} shared true positives',xlabel='Detection confidence',ylabel='Objects')
    for ax in aa: ax.legend(frameon=False); ax.grid(alpha=.15)
    save(fig,'05_precision_confidence')
    pd.DataFrame(curves,columns=['model','score','recall','precision']).to_csv(out/'pr_curve.csv',index=False)
    fig,aa=plt.subplots(1,2,figsize=(13,6))
    for k,ax in enumerate(aa):
        pct=mats[k]/mats[k].sum(1,keepdims=True).clip(min=1)*100
        ax.imshow(pct,cmap='Blues',vmin=0,vmax=100)
        ax.set(xticks=range(7),yticks=range(7),xlabel='Predicted',ylabel='Actual',title=models[k]+'   |   Row share (%)')
        ax.set_xticklabels(classes+['background'],rotation=45,ha='right')
        ax.set_yticklabels(classes+['background'])
        for i,j in np.ndindex(7,7):
            ax.text(j,i,f'{pct[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if pct[i,j]>55 else '#10273c')
    save(fig,'06_confusion')
    (out/'selection.json').write_text(json.dumps(chosen,indent=2))
    (out/'notes.txt').write_text("""Mansoor Ali / AI 375 / F2023376161 / A-3
VisDrone test-dev. Six mapped classes. Score >= 0.25, matching IoU >= 0.50.
The paired JPGs are ordered ground truth, baseline, fine-tuned. Ignored detections are excluded. Box labels are suppressed where text would overlap. examples.csv retains all coordinates and scores.
Seed 42 sampled distinct images using ground truth only: top 80 small shares with >=10 common targets, top 100 crowded above the cutoff, top 80 occlusion counts (all native categories), 80 nearest the median and 80 sparsest positive scenes. Inspect occlusion manually. Small means area below 1024 original pixels squared.
PR is pooled. AP is computed per class then averaged. Paired confidence only covers targets both models detected. A higher score is not proof of better calibration.
Confusion matrices pair remaining wrong-class overlaps after correct matches. Each misclassification counts as an FP and FN in scoring. Background represents residual misses and extra detections.
Original best.pt failed to load. The highest validation mAP50-95 among recoverable candidates selected recovered_memory.pt. The saved best.pt is this recovery copy.
CPU timing excludes decoding and rendering. Use timings.csv for repeat-level results.
""",encoding='utf8')
    archive=shutil.make_archive(str(out),'zip',out)
    print('PASS - Phase 6 completed. Paired true positives:',len(pair))
    print('Evidence ZIP:',archive)
    if os.name=='nt': os.startfile(str(out.parent))
if __name__=='__main__': main()
