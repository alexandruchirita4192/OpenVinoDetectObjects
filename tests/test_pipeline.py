import json
import cv2
import numpy as np
from objectcheck import pipeline
from objectcheck.cli import load_config
from objectcheck.database import Database
from objectcheck.detection import Detection


def test_synthetic_movement_and_missing(tmp_path,monkeypatch):
    cfg=load_config("configs/config.yaml")
    cfg.update(workspace=str(tmp_path),align=False,save_evidence=False,
               baseline_min_hits=3,confirmation_samples=2,missing_samples=2)
    monkeypatch.setattr(pipeline,"signature",lambda cfg:"fake")
    f=np.array([1.,0.],np.float32)
    baseline=np.zeros((100,100,3),np.uint8)
    baseline[10:30,10:30]=255
    moved=np.zeros_like(baseline)
    moved[60:80,60:80]=255
    missing=np.zeros_like(baseline)
    def detector(frame):
        ys,xs=np.where(frame[:,:,0]>200)
        return [] if not len(xs) else [Detection("cup",(xs.min().item(),ys.min().item(),xs.max().item()+1,ys.max().item()+1),f,0.99)]
    monkeypatch.setattr(pipeline,"samples",lambda path,interval:iter(enumerate([baseline]*4 if path=="base" else [moved]*2+[missing]*2)))
    db=Database(tmp_path)
    try:
        pipeline.build_baseline(cfg,db,detector,"A",["base"])
        report=json.loads(pipeline.check_video(cfg,db,detector,"A","later").read_text())
        assert [x["event"] for x in report["events"]]==["MOVED","MISSING"]
    finally:
        db.close()
