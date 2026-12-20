import json
from pathlib import Path
import cv2


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2),encoding="utf-8")
    tmp.replace(path)


def evidence(path,frame,items,observations):
    image = frame.copy()
    for item,record in zip(items,observations):
        color = (0,180,0) if record["status"]=="UNCHANGED" else (0,130,255)
        x1,y1,x2,y2 = item.box
        cv2.rectangle(image,(x1,y1),(x2,y2),(255,160,0),1)
        box = record.get("box")
        if box:
            x1,y1,x2,y2 = box
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
        cv2.putText(image,f"{item.id} {record['status']}",(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1)
    if not cv2.imwrite(str(path),image):
        raise OSError(f"Could not write evidence: {path}")
