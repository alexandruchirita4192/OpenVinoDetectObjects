import numpy as np
from objectcheck.detection import Detection
from objectcheck.matching import Item, assign, displacement


def test_one_detection_cannot_match_two_items():
    f=np.array([1.,0.])
    items=[Item("a","cup",(0,0,20,20),f),Item("b","cup",(80,80,100,100),f)]
    detections=[Detection("cup",(0,0,20,20),f,0.9)]
    matches,ambiguous=assign(items,detections,(100,100,3),0.8,0.04)
    assert matches=={0:0}
    assert 1 in ambiguous


def test_indistinguishable_objects_are_ambiguous():
    f=np.array([1.,0.])
    items=[Item("a","cup",(0,0,20,20),f),Item("b","cup",(0,0,20,20),f)]
    matches,ambiguous=assign(items,[Detection("cup",(0,0,20,20),f,0.9)],(100,100,3),0.8,0.04)
    assert not matches
    assert ambiguous=={0,1}


def test_movement_normalized():
    assert displacement((0,0,10,10),(10,0,20,10),(60,80,3))==0.1
