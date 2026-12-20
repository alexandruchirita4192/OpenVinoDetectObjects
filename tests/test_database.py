import numpy as np
import pytest
from objectcheck.database import Database
from objectcheck.matching import Item
from objectcheck.detection import Detection


def test_baseline_and_search(tmp_path):
    db=Database(tmp_path)
    try:
        f=np.array([1.,0.],np.float32)
        item=Item("a","cup",(0,0,10,10),f)
        db.save_baseline("A",b"reference",[item],"sig")
        assert db.baseline("A","sig")[1][0].id=="a"
        with pytest.raises(ValueError):
            db.baseline("A","different")
        with db.con:
            db.sighting("r",2,Detection("cup",item.box,f,0.9),"sig")
            db.save_run("r","B","clip.mp4",{})
        assert db.search(item,"sig",0.9)[0]["camera"]=="B"
    finally:
        db.close()
