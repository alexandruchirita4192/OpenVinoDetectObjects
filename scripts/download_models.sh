#!/usr/bin/env bash
set -euo pipefail
# Run in a separate Python 3.10 model-conversion environment with OMZ 2022.3 tools.
mkdir -p models
omz_downloader --name ssd_mobilenet_v1_coco --precisions FP16 --output_dir models
omz_converter --name ssd_mobilenet_v1_coco --precisions FP16 --download_dir models --output_dir models
# The label file preserves sparse COCO category IDs including background.
curl --fail --location https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/2022.3.0/data/dataset_classes/coco_91cl_bkgr.txt -o models/coco_91cl_bkgr.txt
test -s models/coco_91cl_bkgr.txt
test -s models/public/ssd_mobilenet_v1_coco/FP16/ssd_mobilenet_v1_coco.xml
test -s models/public/ssd_mobilenet_v1_coco/FP16/ssd_mobilenet_v1_coco.bin
