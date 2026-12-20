"""Verify actual MYRIAD compilation and inference, not just USB enumeration."""
import argparse
import numpy as np
from openvino.runtime import Core,get_version

p=argparse.ArgumentParser()
p.add_argument("model")
args=p.parse_args()
core=Core()
print("OpenVINO:",get_version(),"Devices:",core.available_devices)
if not get_version().startswith("2022.3") or not any(d=="MYRIAD" or d.startswith("MYRIAD.") for d in core.available_devices):
    raise SystemExit("Install OpenVINO 2022.3.x with MYRIAD and configure NCS2 USB access.")
model=core.compile_model(core.read_model(args.model),"MYRIAD")
result=model([np.zeros(list(model.input(0).shape),dtype=np.float32)])
print("MYRIAD inference successful:",[v.shape for v in result.values()])
