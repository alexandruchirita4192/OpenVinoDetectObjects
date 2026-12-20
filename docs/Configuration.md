# Configuration

Paths are relative to the working directory. Run from repository root.
Use configs/local.yaml for private overrides and --config configs/local.yaml.

- sample_seconds: approximate sampling interval; timestamps are frame index / reported FPS,
  so variable-frame-rate clips may have inaccurate offsets.
- confidence: detector confidence threshold, not calibrated identity probability.
- classes / ignored_classes: exact label names from the model's label file.
- baseline_min_hits / baseline_min_fraction: stable first-frame objects only.
- similarity / ambiguity_margin: appearance gates; tune with representative recordings.
- movement_fraction: centroid movement divided by baseline image diagonal.
- confirmation_samples / missing_samples: consecutive samples; at one sample/second,
  five observations span approximately four seconds. No continuity is assumed between files.
- region_change: normalized mean absolute BGR pixel difference in the original ROI;
  lighting changes can trigger it. Unchanged regions with no detection remain uncertain.
- align: reject weak registration or significant camera changes. Disable only for fixed cameras.
- template_threshold / template_margin: confidence/uniqueness for manually selected ROIs.
- embedding_model: optional local OpenVINO IR with a single static 3-channel image input
  and a vector-like output; choose preprocessing settings according to its documentation.
  Default descriptor is CPU HSV/luminance; no learned instance re-ID is guaranteed.
- save_evidence: write annotated transition frames locally.

Manual ROI JSON example (pixel coordinates on first baseline frame):

    [{"label":"my-tool-case","box":[100,120,240,280]}]

Use a unique label per manual object. Manual labels are searchable only when that same label
is registered for another camera; generic detections use COCO class names.

Status meanings:
UNCHANGED / MOVED: matched to expected or displaced position after confirmation.
MISSING: repeated non-match plus changed baseline region; not proof of physical removal.
OCCLUDED: unmatched with a potentially overlapping detected object (heuristic).
UNCERTAIN: insufficient or ambiguous evidence, including pending confirmation.
CAMERA_CHANGED: rejected scene alignment.
REAPPEARED: transition event after confirmed missing.
NEW_OBJECT: not implemented as an alert in v0.1; unmatched detections are indexed for search.
