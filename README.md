# OpenVinoDetectObjects

Offline Python prototype for detecting objects that move or are no longer reliably visible
in recorded camera videos. Targets Intel Movidius Neural Compute Stick 2 (MYRIAD)
with legacy OpenVINO 2022.3.x and FP16 SSD MobileNet v1 COCO.

**Status:** v0.1.0 prototype, not a validated security system. Actual NCS2 and recorded
video tests are still required. Missing does not prove that an object was removed,
stolen or handled by anyone. Occlusion, illumination and camera changes can cause errors.

## Quick start

1. Follow [installation](docs/Installation.md) for a MYRIAD-enabled legacy runtime.
2. Download or convert the compatible FP16 detector and model-specific label file.
3. From the repository root, install project dependencies with `python -m pip install -e .`.
4. Verify devices and actual inference:

       object-check devices
       python scripts/verify_ncs2.py models/public/ssd_mobilenet_v1_coco/FP16/ssd_mobilenet_v1_coco.xml

5. Put recordings in the ignored local data directory. Build a baseline with known
   stationary objects; then check later recordings in the same camera view:

       object-check baseline --camera room data/baseline/first.mp4
       object-check check --camera room data/videos/

   Multiple baseline videos can be supplied. The first sampled frame anchors the inventory.
   Batch mode uses the first supplied or lexically sorted video as baseline:

       object-check auto --camera room data/ordered/

   Explicit CPU mode (requires compatible runtime):

       object-check --device CPU check --camera room data/videos/

   Register arbitrary textured objects using a local JSON file containing labels and
   first-frame pixel rectangles, as described in [configuration](docs/Configuration.md):

       object-check baseline --camera room --manual data/rois.json data/baseline/first.mp4

   Search previously processed videos for candidate sightings of an inventory ID:

       object-check search --camera room --item obj-0001

## Outputs

Baseline inventory and sightings are stored in .work/inventory.sqlite3.
Each checked video creates .work/reports/<run-id>/report.json with per-item final
status, confirmed transitions, video-relative timestamps and optional evidence JPEGs.
The report includes the number of rejected alignment samples. Inspect all events,
not only the final state. A later reappearance does not erase the earlier event.

All processing is local after dependencies and models are installed. Never upload
private recordings, crops, references, databases or evidence to this public repository.
Review ignore rules before committing any local files.

## Implementation and tests

- [Architecture](docs/Architecture.md)
- [Configuration and limitations](docs/Configuration.md)
- [Installation](docs/Installation.md)
- [Changelog](CHANGELOG.md)

Run hardware-independent tests using Python 3.10:

    python -m pip install -r requirements-dev.txt
    python -m pytest -q

The synthetic integration test injects a fake detector; it does not validate real inference.
OpenVINO is intentionally not a pip project dependency because the NCS2 plugin requires
a suitable archived runtime distribution. No model weights or videos are bundled.
The existing repository LICENSE applies to project source; third-party models have
their own terms.
