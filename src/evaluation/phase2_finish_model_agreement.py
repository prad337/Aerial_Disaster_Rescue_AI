from pathlib import Path
import csv, gc, json, math
from ultralytics import YOLO
import torch
import cv2

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"pdd_yolo"
MODEL=ROOT/"training"/"disaster_rescue_v2-4"/"weights"/"best.pt"
OUT=ROOT/"audit_outputs"/"phase2_model_agreement"
IMGSZ=1280; CONF=0.25; NMS_IOU=0.50; MATCH_IOU=0.50; SMALL_SIDE=32.0

def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); bb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(aa+bb-inter) if aa+bb-inter>0 else 0.0

def main():
    if not MODEL.exists(): raise FileNotFoundError(f"Checkpoint not found: {MODEL}")
    images=[]
    for split in ("train","val"):
        folder=DATA/"images"/split
        images += sorted(x for x in folder.rglob("*") if x.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"})
    if not images: raise RuntimeError("No images found in pdd_yolo/images/train or val")
    OUT.mkdir(parents=True,exist_ok=True); model=YOLO(str(MODEL)); rows=[]
    totals={k:0 for k in ("gt","small","tp","fp","fn","small_tp","missing","empty")}
    print(f"Images={len(images)} | imgsz={IMGSZ} conf={CONF} NMS IoU={NMS_IOU}; one image per inference")
    for idx,image in enumerate(images,1):
        rel=image.relative_to(DATA/"images"); label=DATA/"labels"/rel.parent/(image.stem+".txt")
        im=cv2.imread(str(image))
        if im is None: print("SKIP unreadable",image); continue
        h,w=im.shape[:2]; gt=[]; status="ok"
        if not label.exists(): status="missing"; totals["missing"]+=1
        else:
            lines=label.read_text(encoding="utf-8").splitlines()
            if not lines: status="empty"; totals["empty"]+=1
            for line in lines:
                q=line.split()
                if len(q)<5: continue
                cls,xc,yc,bw,bh=map(float,q[:5])
                if int(cls)!=0: continue
                gt.append(((xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h))
        small={i for i,b in enumerate(gt) if math.sqrt(max(0,(b[2]-b[0])*(b[3]-b[1])))<SMALL_SIDE}
        result=model.predict(source=str(image),imgsz=IMGSZ,conf=CONF,iou=NMS_IOU,device=0,verbose=False)[0]
        pred=[]
        if result.boxes is not None:
            for b in result.boxes:
                pred.append((b.xyxy[0].detach().cpu().tolist(),float(b.conf[0].detach().cpu())))
        pred.sort(key=lambda z:z[1],reverse=True); used=set(); matches=[]
        for pb,score in pred:
            best_i=-1; best_v=0.0
            for gi,gb in enumerate(gt):
                if gi in used: continue
                v=iou(pb,gb)
                if v>best_v: best_i,best_v=gi,v
            if best_i>=0 and best_v>=MATCH_IOU: used.add(best_i); matches.append(best_i)
        tp=len(matches); fp=len(pred)-tp; fn=len(gt)-tp; stp=sum(i in small for i in matches)
        totals["gt"]+=len(gt); totals["small"]+=len(small); totals["tp"]+=tp; totals["fp"]+=fp; totals["fn"]+=fn; totals["small_tp"]+=stp
        rows.append({"split":rel.parent.as_posix(),"image":image.name,"gt":len(gt),"gt_small":len(small),"pred":len(pred),"tp":tp,"fp":fp,"fn":fn,"small_tp":stp,"small_fn":len(small)-stp,"label_status":status})
        del result,pred,im
        if idx%20==0 or idx==len(images):
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            gc.collect(); print(f"{idx}/{len(images)}")
    precision=totals["tp"]/(totals["tp"]+totals["fp"]) if totals["tp"]+totals["fp"] else 0
    recall=totals["tp"]/(totals["tp"]+totals["fn"]) if totals["tp"]+totals["fn"] else 0
    sr=totals["small_tp"]/totals["small"] if totals["small"] else 0
    report={**totals,"images_processed":len(rows),"imgsz":IMGSZ,"conf":CONF,"nms_iou":NMS_IOU,"match_iou":MATCH_IOU,"precision":precision,"recall":recall,"small_recall":sr,"warning":"Unmatched predictions are candidate missing labels, not proof."}
    with (OUT/"per_image_model_agreement.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    (OUT/"model_agreement_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (OUT/"model_agreement_report.txt").write_text("\n".join(f"{k}: {v}" for k,v in report.items()),encoding="utf-8")
    print(json.dumps(report,indent=2)); print("Saved to",OUT)

if __name__=="__main__": main()
