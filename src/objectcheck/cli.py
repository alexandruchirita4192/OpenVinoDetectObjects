import argparse
import json
from pathlib import Path
import yaml
from .database import Database
from .pipeline import build_baseline, check_video, signature
from .video import videos


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for name in ("confidence","similarity","ambiguity_margin","movement_fraction","region_change","baseline_min_fraction","template_threshold","template_margin"):
        if not 0<=cfg[name]<=1:
            raise ValueError(f"{name} must be between 0 and 1")
    if cfg["sample_seconds"]<=0 or any(cfg[k]<1 for k in ("baseline_min_hits","confirmation_samples","missing_samples","min_alignment_inliers")):
        raise ValueError("Sampling and confirmation counts must be positive")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Offline object inventory change detection")
    parser.add_argument("--config",default="configs/config.yaml")
    parser.add_argument("--device",choices=["MYRIAD","CPU"])
    sub = parser.add_subparsers(dest="command",required=True)
    for cmd in ("baseline","check","auto"):
        p = sub.add_parser(cmd)
        p.add_argument("--camera",required=True)
        p.add_argument("videos",nargs="+")
        if cmd in ("baseline","auto"):
            p.add_argument("--manual",help="JSON list of first-frame ROIs")
    p = sub.add_parser("search")
    p.add_argument("--camera",required=True)
    p.add_argument("--item",required=True)
    p.add_argument("--limit",type=int,default=20)
    sub.add_parser("devices")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg["device"]=args.device
    if args.command=="devices":
        from openvino.runtime import Core,get_version
        print(get_version(),Core().available_devices)
        return
    db = Database(cfg["workspace"])
    try:
        if args.command=="search":
            sig=signature(cfg)
            _,items=db.baseline(args.camera,sig)
            item=next((i for i in items if i.id==args.item),None)
            if item is None or args.limit<1:
                parser.error("Unknown item or invalid limit")
            print(json.dumps(db.search(item,sig,cfg["similarity"],args.limit),indent=2))
            return
        from .detection import Detector
        detector=Detector(cfg)
        paths=list(videos(args.videos))
        if not paths or (args.command=="auto" and len(paths)<2):
            parser.error("Provide video files; auto needs at least two")
        if args.command in ("baseline","auto"):
            print(json.dumps(build_baseline(cfg,db,detector,args.camera,paths if args.command=="baseline" else paths[:1],args.manual),indent=2))
        if args.command in ("check","auto"):
            for path in paths if args.command=="check" else paths[1:]:
                print(check_video(cfg,db,detector,args.camera,path))
    finally:
        db.close()


if __name__=="__main__":
    main()
