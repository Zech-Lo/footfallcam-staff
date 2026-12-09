# Staff finder (FootfallCam AI evaluation)

Finds the staff member (the person wearing the staff name tag) in an overhead fisheye video,
and gives their x,y position in every frame they are in view.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python find_staff.py VIDEO.mp4 --out output
```

The first run downloads the YOLO weights (`yolo11m.pt`, 40 MB). After that, no internet is needed.
The write-up is in [`docs/writeup.pdf`](docs/writeup.pdf).

Outputs in `output/`:

| file | what |
|---|---|
| `staff.csv` | one row per frame: `frame, time_s, staff_present, x, y, x1..y2 (box), source` |
| `timeline.png` | when the staff is in view, and why (tag seen / linked track / gap filled) |
| `annotated.mp4` | the video with the staff box (green) and the tag (red circle) |
| `tracks.csv` | every tracked person box with its tag score (for debugging) |
| `summary.json` | frame ranges, settings used, frames with a clear tag, and **doubts**: moments worth a human look |

`source` says how we know: `tag` = tag seen on this person's track, `link` = same person as a
tagged track (track joined end-to-start), `gap` = detector missed them for < 2 s, position interpolated.

## How it works

1. **Find people**: YOLO11m (COCO person) on the frame turned 0/90/180/270 deg, boxes merged with NMS.
   A ceiling fisheye shows people "upside down" in half the image; plain YOLO misses them.
2. **Track people**: ByteTrack gives each person an ID. Tracks are cut where the box jumps (ID swaps).
3. **Find the tag**: `TagNet`, a tiny fully-convolutional net (~70k weights), gives a tag heatmap for
   the whole frame. Each person's tag score = the peak in the middle of their box.
4. **Vote per track**: a track is staff if the tag is clearly seen (score >= 0.98) once and backed up
   (>= 0.9) at least twice. Then join tracks end-to-start (using walking direction) to cover the
   time the tag is hidden, and fill short gaps.
5. **Flag doubts**: the tag not seen for > 5 s, a position jump faster than walking, or a clear tag on
   someone else at the same time. If nothing is found at all, the tag threshold steps down to 0.95, then
   0.90, and every result is flagged.

**Any video size or frame rate.** Frames are scaled so the short side is 720 px (the sample's size: the
fisheye circle fills it), so the tag and pixel distances look as they did in training. Frame counts are
scaled by fps / 25. CSV positions are in the original video's pixels.

**Speed.** About 2.3x the video length with a GPU (fp16). `--stride 0` (Fast mode in the app)
finds people on every 2nd frame only: ~2x faster, but tracks break more often and the seated start can be lost.

## Train the tag model again

```bash
.venv/bin/python train_tag.py VIDEO.mp4 labels/train_boxes.csv --out tag_net.pt
```

`labels/train_boxes.csv`: person boxes with the hand-marked tag point (49 tag boxes), or -1,-1 for
people without a tag (~4,300 boxes, including mined hard negatives).

## Check accuracy

```bash
.venv/bin/python evaluate.py output/staff.csv labels/ground_truth.csv
```

`labels/ground_truth.csv`: staff position marked by hand in 51 frames (every 25th frame, 0-1250).
On `sample.mp4`: 50/51 frames correct (present and within 60 px). This is the same video the tag model
learned from, so it is optimistic. With 5 staff tracks held out of training, those tracks are still
found (8/8 frames), but overall accuracy drops to 67% (34/51).

Stress test: changed copies of `sample.mp4` (present and within the radius, scaled with the video size):

| copy | before resize/fps scaling | now |
|---|---|---|
| sample 960x720 | 50/51 | 50/51 |
| 4K 2880x2160 | 1/51 | 37/51 |
| 16:9 1920x1080 | 23/51 | 31/51 |
| 640x480 | - | 41/51 |
| turned 90 deg | - | 37/51 |
| dark + noise | - | 25/51 |
| 30 fps | - | 33/51 |
| 12.5 fps | - | 25/51 |

Most of the misses are the seated start (frames 0-325): the tag is hidden there, and linking the seated track
to the walking one depends on exactly how the tracker splits its IDs. The walking part is found in almost all
copies. Tried and dropped (each made the scores worse or gave no gain): CoreML, a hand-made tag shape check,
retraining with pasted tags, and two other linking rules.

## Tuning on a new video

`--hit` (0.98): lower it (e.g. 0.95) if the staff is missed; raise it if other people are picked.
See `python find_staff.py --help` for the rest, or use the app's Settings panel.

## Mac app

`app/` holds **Staff Finder**, a native Mac app for this pipeline. Drop in a video and see the results: a video with the staff member marked, a timeline, and a CSV file.

```bash
app/build.sh
```

- The script builds `~/Applications/Staff Finder.app`. It needs only the Xcode Command Line Tools.
- The app runs this folder's `.venv` and `find_staff.py`. Do not move the project folder. If you move it, run the build script again.
- Each run is saved in `~/Library/Application Support/Staff Finder/Runs/`.
- Click **Settings** (the sliders icon) to change the tag and tracking settings. The open video updates in about 3 seconds, because `find_staff.py --redo` reuses the saved `tracks.csv`. Detector confidence and Fast mode need a full run.
- **Check these moments** lists the doubts from `summary.json`; they are also yellow on the timeline.
