# Architecture

Video files -> sampled decoded frames -> scene registration -> SSD detection (MYRIAD)
-> CPU appearance descriptors (optional OpenVINO feature model) -> one-to-one Hungarian
assignment -> per-item temporal state -> SQLite and evidence reports.

Baseline items are anchored to the first frame and retained only if detected repeatedly at
approximately the original position. Manual ROI registrations can supplement unsupported
COCO objects. The baseline image and descriptors are stored in SQLite. No automatic baseline
replacement occurs during check operations; an explicit baseline/auto command replaces it.

The alignment module uses ORB features outside known inventory regions and a robust affine
fit. It rejects large shifts or weak evidence. Disabling alignment assumes a truly fixed
camera. Motion is measured as a fraction of image diagonal, not centimeters.

The detector uses the SSD output label index directly against the background-inclusive COCO
label file, avoiding the erroneous contiguous 80-label mapping. The optional feature model
is deliberately user-supplied; its input preprocessing must match the model.

Matching is per sampled frame and uses persistent baseline IDs, not a general-purpose
multi-object tracker. Appearance similarity is a heuristic; identical objects cannot always
be distinguished. The ambiguity margin and one-to-one assignment avoid forcing many matches.
Manual ROI matching is limited to approximately frontal, textured objects; it is not a
general rotation-invariant instance detector.

The state machine requires consecutive valid samples for movement/missing and records
transitions, including reappearance. Invalid frames interrupt confirmation. Each clip starts
a fresh state to avoid assuming continuity across recording gaps. The search command returns
candidate sightings across previously checked videos/cameras, not verified identities.
