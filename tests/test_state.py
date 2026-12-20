from objectcheck.state import State


def test_missing_requires_consecutive_observations_and_reappearance():
    s=State()
    assert s.observe("MISSING",2,3)==("UNCERTAIN",None)
    assert s.observe("OCCLUDED",2,3)==("OCCLUDED",None)
    assert s.observe("MISSING",2,3)==("UNCERTAIN",None)
    assert s.observe("MISSING",2,3)==("UNCERTAIN",None)
    assert s.observe("MISSING",2,3)==("MISSING","MISSING")
    assert s.observe("MOVED",2,3)==("UNCERTAIN",None)
    assert s.observe("MOVED",2,3)==("MOVED","REAPPEARED")


def test_camera_change_does_not_confirm_missing():
    s=State()
    for _ in range(20):
        assert s.observe("CAMERA_CHANGED",2,3)==("CAMERA_CHANGED",None)
    assert s.confirmed=="UNCHANGED"
