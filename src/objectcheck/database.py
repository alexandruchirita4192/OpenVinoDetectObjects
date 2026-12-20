import json
import sqlite3
from pathlib import Path
import numpy as np
from .matching import Item, similarity


class Database:
    def __init__(self, workspace):
        root = Path(workspace)
        root.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(root / "inventory.sqlite3")
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS baseline(
            camera TEXT PRIMARY KEY, reference BLOB NOT NULL, items TEXT NOT NULL, signature TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS run(
            id TEXT PRIMARY KEY, camera TEXT, video TEXT, report TEXT);
        CREATE TABLE IF NOT EXISTS sighting(
            run_id TEXT, seconds REAL, label TEXT, box TEXT, feature BLOB, signature TEXT);
        CREATE INDEX IF NOT EXISTS sighting_label ON sighting(label, signature);
        """)

    def close(self):
        self.con.close()

    def save_baseline(self,camera,reference,items,signature):
        payload = [dict(id=i.id,label=i.label,box=i.box,feature=i.feature.tolist(),manual=i.manual) for i in items]
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO baseline VALUES (?,?,?,?)",(camera,reference,json.dumps(payload),signature))

    def baseline(self,camera,signature):
        row = self.con.execute("SELECT reference,items,signature FROM baseline WHERE camera=?",(camera,)).fetchone()
        if not row:
            raise ValueError(f"No baseline for {camera}")
        if row[2] != signature:
            raise ValueError("Detector/feature settings changed; rebuild baseline.")
        items = [Item(i["id"],i["label"],tuple(i["box"]),np.array(i["feature"],np.float32),i["manual"]) for i in json.loads(row[1])]
        return row[0],items

    def sighting(self,run_id,seconds,det,signature):
        self.con.execute("INSERT INTO sighting VALUES (?,?,?,?,?,?)",(run_id,seconds,det.label,json.dumps(det.box),det.feature.astype(np.float32).tobytes(),signature))

    def save_run(self,run_id,camera,video,report):
        self.con.execute("INSERT INTO run VALUES (?,?,?,?)",(run_id,camera,str(video),json.dumps(report)))

    def search(self,item,signature,threshold,limit=20):
        results = []
        rows = self.con.execute("""SELECT r.camera,r.video,s.seconds,s.box,s.feature
          FROM sighting s JOIN run r ON r.id=s.run_id WHERE s.label=? AND s.signature=?""",(item.label,signature))
        for cam,video,seconds,box,feature in rows:
            score = similarity(item.feature,np.frombuffer(feature,np.float32))
            if score >= threshold:
                results.append(dict(camera=cam,video=video,seconds=seconds,box=json.loads(box),similarity=score))
                results.sort(key=lambda r:r["similarity"],reverse=True)
                del results[limit:]
        return results
