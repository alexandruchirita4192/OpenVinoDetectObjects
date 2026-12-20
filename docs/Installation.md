# Installation

Use an isolated x86-64 Linux system supported by the archived OpenVINO 2022.3.x release
(e.g. Ubuntu 20.04) and Python 3.10. NCS2 support was dropped from newer releases.
The pip runtime alone may omit MYRIAD. Download the matching official runtime archive,
extract it, install documented system dependencies, source setupvars.sh in the current
shell, and follow its NCS2 USB/udev instructions. Use the Python bindings from that archive,
not a newer pip OpenVINO installation. Verify the archive's origin and checksum where available.
Older runtime/OS releases have security and maintenance limitations; use an isolated,
least-privilege environment and trusted local inputs.

Official references:
- https://www.intel.com/content/www/us/en/developer/articles/release-notes/openvino/2022-3.html
- https://storage.openvinotoolkit.org/
- https://community.intel.com/t/ncs2-not-detected-when-running-python-samples/124314
- https://github.com/openvinotoolkit/open_model_zoo
- https://docs.openvino.ai/2023.3/omz_models_model_ssd_mobilenet_v1_coco.html

Create a separate Python 3.10 environment for model conversion, install
openvino-dev==2022.3.1 with the TensorFlow conversion extra if required
(e.g. pip install "openvino-dev[tensorflow2]==2022.3.1"), and run
bash scripts/download_models.sh from the repository root. If old downloads or dependencies
are no longer available, obtain the compatible FP16 XML/BIN and COCO label file from an
authenticated archived Open Model Zoo distribution. The script's URLs are not an
availability guarantee.

For inference, activate an environment compatible with the runtime archive, source its
setupvars.sh and run bash scripts/install_dependencies.sh. If using a venv, check that
the sourced archive's Python bindings are visible. Do not mix runtime generations.
Then run object-check devices and python scripts/verify_ncs2.py with the model XML path.
CPU is an explicit alternative via --device CPU, not automatic fallback.

Windows and Raspberry Pi are not validated. In particular, legacy ARM builds may lack
MYRIAD; verify the platform-specific archive rather than assuming Pi 5 compatibility.
