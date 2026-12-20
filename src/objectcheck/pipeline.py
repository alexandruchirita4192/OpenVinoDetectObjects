import hashlib
import json
import uuid
from pathlib import Path
import cv2
import numpy as np
from .alignment import align
from .database import Database
from .detection import crop
from .matching import Item, assign, displacement, iou, similarity
from .reporting import evidence, write_json
from .state import State
from .templates import locate
from .video import samples


def signature(cfg):
    keys = ("model","labels","embedding_model","embedding_rgb","embedding_scale","embedding_mean","embedding_std")
    h = hashlib.sha256(json.dumps({k:cfg.get(k) for k in keys},sort_keys=True).encode())
    for key in ("model","labels","embedding_model"):
        if cfg.get(key):
            path = Path(cfg[key])
            for file in ([path,path.with_suffix(".bin")] if path.suffix==".xml" else [path]):
                with file.open("rb") as stream:
                    for chunk in iter(lambda:stream.read(1024*1024),b""):
                        h.update(chunk)
    return h.hexdigest()


def build_baseline(cfg,db,detector,camera,paths,manual=None):
    reference, items, hits, total = None, [], [], 0
    for path in paths:
        for seconds,frame in samples(path,cfg["sample_seconds"]):
            if reference is None:
                reference = frame.copy()
                items = [Item(f"obj-{i+1:04d}",d.label,d.box,d.feature) for i,d in enumerate(detector(frame))]
                hits = [1]*len(items)
                total = 1
                continue
            aligned = align(reference,frame,cfg,[i.box for i in items])
            if aligned is None:
                continue
            total += 1
            detections = detector(aligned)
            matches,_ = assign(items,detections,aligned.shape,cfg["similarity"],cfg["ambiguity_margin"])
            for i,j in matches.items():
                if displacement(items[i].box,detections[j].box,aligned.shape)<cfg["movement_fraction"]:
                    hits[i] += 1
    if reference is None or total < cfg["baseline_min_hits"]:
        raise ValueError("Insufficient aligned baseline samples.")
    items = [item for item,count in zip(items,hits) if count>=cfg["baseline_min_hits"] and count/total>=cfg["baseline_min_fraction"]]
    if manual:
        for entry in json.loads(Path(manual).read_text(encoding="utf-8")):
            box = tuple(map(int,entry["box"]))
            x1,y1,x2,y2 = box
            if not (0<=x1<x2<=reference.shape[1] and 0<=y1<y2<=reference.shape[0] and x2-x1>=8 and y2-y1>=8):
                raise ValueError(f"Invalid manual ROI: {box}")
            label = str(entry["label"])
            if any(i.manual and i.label==label for i in items):
                raise ValueError("Manual labels must be unique.")
            items = [i for i in items if i.manual or iou(i.box,box)<0.5]
            items.append(Item("manual-"+uuid.uuid4().hex[:8],label,box,detector.feature(crop(reference,box)),True))
    if not items:
        raise ValueError("No stable inventory items; choose a clearer baseline or register manual ROIs.")
    ok, encoded = cv2.imencode(".png",reference)
    if not ok:
        raise OSError("Could not encode baseline")
    db.save_baseline(camera,encoded.tobytes(),items,signature(cfg))
    return [{"id":i.id,"label":i.label,"box":i.box,"manual":i.manual} for i in items]


def check_video(cfg,db,detector,camera,path):
    sig = signature(cfg)
    blob,items = db.baseline(camera,sig)
    reference = cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
    states = [State() for _ in items]
    run_id = uuid.uuid4().hex
    directory = Path(cfg["workspace"])/"reports"/run_id
    directory.mkdir(parents=True)
    events, final, count, invalid = [],[],0,0
    with db.con:
        for seconds,frame in samples(path,cfg["sample_seconds"]):
            count += 1
            aligned = align(reference,frame,cfg,[i.box for i in items])
            detections = [] if aligned is None else detector(aligned)
            if aligned is None:
                invalid += 1
            for d in detections:
                db.sighting(run_id,seconds,d,sig)
            auto = [i for i,item in enumerate(items) if not item.manual]
            matches,ambiguous = assign([items[i] for i in auto],detections,reference.shape,cfg["similarity"],cfg["ambiguity_margin"])
            matches = {auto[i]:detections[j] for i,j in matches.items()}
            ambiguous = {auto[i] for i in ambiguous}
            if aligned is not None:
                for i,item in enumerate(items):
                    if item.manual:
                        d,uncertain = locate(item,reference,aligned,detector.feature,cfg)
                        if d is not None:
                            matches[i] = d
                            db.sighting(run_id,seconds,d,sig)
                        if uncertain:
                            ambiguous.add(i)
            # Duplicate manual/automatic or overlapping manual candidates are uncertain.
            duplicates = set()
            for i,d in matches.items():
                for j,e in matches.items():
                    if i<j and (items[i].manual or items[j].manual) and iou(d.box,e.box)>0.6:
                        duplicates.update((i,j))
            for i in duplicates:
                matches.pop(i,None)
                ambiguous.add(i)
            final, changed = [],False
            for i,item in enumerate(items):
                d = matches.get(i)
                delta = None
                if aligned is None:
                    observation = "CAMERA_CHANGED"
                elif i in ambiguous:
                    observation = "UNCERTAIN"
                elif d is not None:
                    delta = displacement(item.box,d.box,reference.shape)
                    observation = "MOVED" if delta>=cfg["movement_fraction"] else "UNCHANGED"
                elif any(iou(item.box,x.box)>0.20 for x in detections):
                    observation = "OCCLUDED"
                else:
                    before,after = crop(reference,item.box),crop(aligned,item.box)
                    diff = np.mean(cv2.absdiff(before,after))/255
                    observation = "MISSING" if diff>=cfg["region_change"] else "UNCERTAIN"
                status,event = states[i].observe(observation,cfg["confirmation_samples"],cfg["missing_samples"])
                record = dict(id=item.id,label=item.label,status=status,observation=observation,
                              confirmed=states[i].confirmed,box=d.box if d else None,
                              displacement=delta,similarity=similarity(item.feature,d.feature) if d else None)
                final.append(record)
                if event:
                    changed = True
                    events.append(dict(record,event=event,seconds=seconds))
            if changed and cfg["save_evidence"] and aligned is not None:
                filename=f"sample-{count:07d}.jpg"
                evidence(directory/filename,aligned,items,final)
                for event in reversed(events):
                    if event["seconds"]!=seconds:
                        break
                    event["evidence"]=filename
        report = dict(run_id=run_id,camera=camera,video=str(path),sample_count=count,
                      rejected_alignment_samples=invalid,final=final,events=events,
                      warning="Missing means not reliably visible, not proof of removal. Times are offsets from clip start.")
        write_json(directory/"report.json",report)
        db.save_run(run_id,camera,path,report)
    return directory/"report.json"
