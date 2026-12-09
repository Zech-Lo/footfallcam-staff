"""Find the staff member (person wearing the staff name tag) in an overhead fisheye video.

Usage:  python find_staff.py VIDEO.mp4 [--out OUT_DIR] [--hit 0.98 ...]
        python find_staff.py VIDEO.mp4 --out OUT_DIR --redo   (new settings, reuse OUT_DIR/tracks.csv: fast)

Pipeline:
  1. Detect people with YOLO on the frame turned 0/90/180/270 degrees
     (people in a ceiling fisheye are "upside down" in half the image).
  2. Track them with ByteTrack so each person keeps one ID.
  3. Score every person box for the tag.
  4. Vote per track: a track with enough tag hits is the staff member, in every frame of the track.
  5. Write staff.csv (frame, present, x, y), tracks.csv, timeline.png and an annotated video.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
# Everything was tuned on a 960x720, 25 fps fisheye. Frames are scaled so the short side is WORK_H (the fisheye
# circle fills it), so tag size and pixel distances match; frame counts are scaled by fps / BASE_FPS.
WORK_H = 720
BASE_FPS = 25.0
DETECT_RATE = 12.5  # person detections per second in fast mode; tracks are interpolated in between
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class TagNet(torch.nn.Module):
    """Tiny fully-convolutional net: image -> tag heatmap at 1/4 size. Receptive field ~24 px (one tag)."""

    def __init__(self):
        super().__init__()
        def blk(i, o):
            return [torch.nn.Conv2d(i, o, 3, padding=1), torch.nn.BatchNorm2d(o), torch.nn.ReLU()]
        self.net = torch.nn.Sequential(
            *blk(3, 16), *blk(16, 32), torch.nn.MaxPool2d(2),
            *blk(32, 32), *blk(32, 64), torch.nn.MaxPool2d(2),
            *blk(64, 64), torch.nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):  # x: (B,3,H,W) float in [0,1], BGR
        return self.net(x)[:, 0]


def to_tensor(imgs):
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255)


def inner(box, k=0.15):
    """Middle of a person box: the tag is on the chest, and box edges touch chairs/desks with tag-like slats."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * k, (y2 - y1) * k
    return x1 + dx, y1 + dy, x2 - dx, y2 - dy


@torch.no_grad()
def tag_scores(net, frame, boxes):
    """For each xyxy box: (tag probability, tag x, tag y) = strongest heatmap point in the middle of the box."""
    heat = torch.sigmoid(net(to_tensor([frame]).to(DEVICE)))[0].cpu().numpy()
    s = frame.shape[0] / heat.shape[0]  # heatmap is 1/4 size
    out = []
    for box in boxes:
        x1, y1, x2, y2 = inner(box)
        a, b = int(max(y1, 0) / s), int(np.ceil(y2 / s))
        c, d = int(max(x1, 0) / s), int(np.ceil(x2 / s))
        h = heat[a:b, c:d]
        if h.size == 0:
            out.append((0.0, -1, -1))
            continue
        iy, ix = np.unravel_index(h.argmax(), h.shape)
        out.append((float(h[iy, ix]), (c + ix + 0.5) * s, (a + iy + 0.5) * s))
    return out


def unrotate(b, k, W, H):
    """Map xyxy boxes found in rotation k back to the original W x H frame."""
    x1, y1, x2, y2 = b.T
    if k == 1:
        return np.stack([y1, H - x2, y2, H - x1], 1)
    if k == 2:
        return np.stack([W - x2, H - y2, W - x1, H - y1], 1)
    if k == 3:
        return np.stack([W - y2, x1, W - y1, x2], 1)
    return b


def read_frames(video_path, scale=1.0):
    """Yield (index, frame) with each frame resized by scale."""
    cap = cv2.VideoCapture(str(video_path))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        yield i, frame
        i += 1
    cap.release()


def detect_people(model, frame, conf=0.15):
    """Return (N,5) array [x1,y1,x2,y2,conf] of people, merged over the 4 rotations."""
    H, W = frame.shape[:2]
    imgs = [frame if r is None else cv2.rotate(frame, r) for r in ROTATIONS]
    res = model.predict(imgs, classes=[0], conf=conf, imgsz=960, verbose=False, device=DEVICE,
                        half=DEVICE != "cpu")  # fp16: ~16% faster on Apple GPUs, same boxes
    boxes = np.concatenate([unrotate(r.boxes.xyxy.cpu().numpy(), k, W, H) for k, r in enumerate(res)])
    scores = np.concatenate([r.boxes.conf.cpu().numpy() for r in res])
    if len(boxes) == 0:
        return np.zeros((0, 5), np.float32)
    keep = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores), 0.4).numpy()
    return np.hstack([boxes[keep], scores[keep, None]]).astype(np.float32)


def detect_and_track(video_path, weights="yolo11m.pt", conf=0.15, scale=1.0, fps=BASE_FPS, stride=1):
    """Yield (frame_idx, frame, tracks) with tracks as (N,6) [x1,y1,x2,y2,track_id,conf], for every frame.
    People are detected on every stride-th frame only; boxes in between are interpolated per track."""
    model = YOLO(weights)
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    cfg.track_buffer = max(1, round(2 * fps / stride))  # 2 s: people vanish behind desks/each other
    tracker = BYTETracker(cfg)
    held, prev = [], None  # frames waiting for the next detection; (index, tracks) of the last detection
    for i, frame in read_frames(video_path, scale):
        if i % stride:
            held.append((i, frame))
            continue
        det = detect_people(model, frame, conf)
        H, W = frame.shape[:2]
        data = np.hstack([det, np.zeros((len(det), 1), np.float32)])  # cls = 0 (person)
        out = tracker.update(Boxes(data, (H, W)).cpu().numpy(), frame)
        tracks = out[:, [0, 1, 2, 3, 4, 5]] if len(out) else np.zeros((0, 6), np.float32)
        if prev is not None:
            for j, fr in held:
                yield j, fr, interpolate(prev[1], tracks, (j - prev[0]) / (i - prev[0]))
        held, prev = [], (i, tracks)
        yield i, frame, tracks
    for j, fr in held:  # frames after the last detection: keep the last boxes
        yield j, fr, prev[1] if prev is not None else np.zeros((0, 6), np.float32)


def interpolate(a, b, w):
    """Tracks between two detected frames: boxes of IDs seen in both, moved w (0..1) of the way from a to b."""
    ids = np.intersect1d(a[:, 4], b[:, 4])
    if len(ids) == 0:
        return np.zeros((0, 6), np.float32)
    A = a[np.isin(a[:, 4], ids)][np.argsort(a[np.isin(a[:, 4], ids), 4])]
    B = b[np.isin(b[:, 4], ids)][np.argsort(b[np.isin(b[:, 4], ids), 4])]
    out = A.copy()
    out[:, :4] = A[:, :4] + w * (B[:, :4] - A[:, :4])
    out[:, 5] = np.minimum(A[:, 5], B[:, 5])
    return out


# ---------------------------------------------------------------- deciding who is staff
# D columns: frame, x1, y1, x2, y2, track_id, conf, tag_score, tag_x, tag_y
F, X1, Y1, X2, Y2, TID, CONF, TAG, TX, TY = range(10)
SOURCES = ["", "tag", "link", "gap"]
HIT = 0.98    # "tag clearly seen": held-out staff tracks reach it, 3 of 16k other person boxes do
LIKELY = 0.9  # "probably the tag": a second sighting must back up the clear one
SEEN = 0.5    # "looks a bit like the tag": used for the share of a tracklet's frames


def centers(D):
    return np.c_[(D[:, X1] + D[:, X2]) / 2, (D[:, Y1] + D[:, Y2]) / 2]


def split_tracklets(D, max_jump=80, max_gap=25):
    """Cut tracks where the box jumps or the track goes quiet: the tracker sometimes swaps IDs between people."""
    order = np.lexsort((D[:, F], D[:, TID]))
    c = centers(D)[order]
    d = D[order]
    new = np.r_[True, (np.diff(d[:, TID]) != 0) | (np.diff(d[:, F]) > max_gap)
                | (np.hypot(*np.diff(c, axis=0).T) > max_jump)]
    tl = np.empty(len(D), int)
    tl[order] = np.cumsum(new) - 1
    return tl


def decide(D, n_frames, hit=HIT, likely=LIKELY, seen=SEEN, min_hits=2, min_ratio=0.1,
           link_gap=15, link_dist=80, speed=25, fill_gap=50, fps=BASE_FPS):
    """Return (n_frames, 5) array per frame: present, x, y, box_index (into D, -1 if none), source.
    1. A tracklet is staff if the tag is clearly seen (>= hit) at least once, backed up (>= likely) in
       >= min_hits frames, and looks like the tag (>= seen) in >= min_ratio of its frames
       (stops long tracks that swallow the staff for a moment).
    2. Link: a tracklet that ends (starts) right where a staff tracklet starts (ends) is the same person,
       e.g. the staff sitting with the tag hidden before getting up. Allowed distance grows with the
       gap at walking speed (px/frame).
    3. Fill short gaps (detector misses a fast walker) by straight-line interpolation.
    Frame counts and speeds are given for 25 fps and scaled to the video's fps."""
    k = fps / BASE_FPS
    link_gap, fill_gap, speed = link_gap * k, fill_gap * k, speed / k
    out = np.zeros((n_frames, 5))
    out[:, 3] = -1
    if len(D) == 0:
        return out
    tl = split_tracklets(D, max_jump=80 * max(1.0, 1 / k), max_gap=25 * k)
    c = centers(D)
    ids = np.unique(tl)
    first = {t: np.flatnonzero(tl == t)[np.argmin(D[tl == t, F])] for t in ids}
    last = {t: np.flatnonzero(tl == t)[np.argmax(D[tl == t, F])] for t in ids}
    best = {t: D[tl == t, TAG].max() for t in ids}
    hits = {t: int((D[tl == t, TAG] >= likely).sum()) for t in ids}
    ratio = {t: (D[tl == t, TAG] >= seen).mean() for t in ids}
    staff = {t: 1 for t in ids if best[t] >= hit and hits[t] >= min_hits and ratio[t] >= min_ratio}
    # one person is in one place: a tracklet that runs at the same time as a staff one is someone else
    frames_of = {t: set(D[tl == t, F].astype(int)) for t in ids}
    taken = set().union(*(frames_of[t] for t in staff))

    def velocity(t, at_end):
        k = np.flatnonzero(tl == t)
        k = k[np.argsort(D[k, F])]
        k = k[-6:] if at_end else k[:6]
        return (c[k[-1]] - c[k[0]]) / max(D[k[-1], F] - D[k[0], F], 1)

    changed = True
    while changed:
        changed = False
        for s in list(staff):
            for mine, theirs, sign in ((first[s], last, 1), (last[s], first, -1)):
                # tracklets whose end (start) is just before (after) this staff tracklet's start (end)
                gap = {t: sign * (D[mine, F] - D[theirs[t], F]) for t in ids}
                cand = [t for t in ids if t not in staff and len(frames_of[t] & taken) <= 3
                        and 0 <= gap[t] <= link_gap
                        and np.hypot(*(c[mine] - c[theirs[t]])) <= link_dist + speed * gap[t]]
                if not cand:
                    continue
                # people crowd together, so several can be close: move the earlier tracklet on at its
                # own speed across the gap and take the clear best match only
                errs = []
                for t in cand:
                    early, late = (theirs[t], mine) if sign == 1 else (mine, theirs[t])
                    v = velocity(tl[early], at_end=True)
                    errs.append(np.hypot(*(c[early] + v * (D[late, F] - D[early, F]) - c[late])))
                order = np.argsort(errs)
                if len(cand) == 1 or errs[order[1]] >= 1.5 * errs[order[0]]:
                    staff[cand[order[0]]] = 2
                    taken |= frames_of[cand[order[0]]]
                    changed = True

    for t in staff:
        for k in np.flatnonzero(tl == t):
            f = int(D[k, F])
            prev = int(out[f, 3])
            # several staff candidates in one frame: prefer tag seen now, then tag-voted tracklet, then ratio
            key = (D[k, TAG] >= hit, staff[t] == 1, ratio[t])
            if prev < 0 or key > (D[prev, TAG] >= hit, staff[tl[prev]] == 1, ratio[tl[prev]]):
                out[f] = (1, c[k, 0], c[k, 1], k, staff[t])

    seen = np.flatnonzero(out[:, 0])
    for p, q in zip(seen[:-1], seen[1:]):
        if 1 < q - p <= fill_gap:
            w = (np.arange(p + 1, q) - p) / (q - p)
            out[p + 1:q, 0] = 1
            out[p + 1:q, 1:3] = out[p, 1:3] + w[:, None] * (out[q, 1:3] - out[p, 1:3])
            out[p + 1:q, 3] = -1
            out[p + 1:q, 4] = 3
    return out


def doubts(D, res, hit=HIT, fps=BASE_FPS, unseen_s=5.0, speed=25, far=150):
    """Moments worth a human look, as [(start, end, reason)]:
    - the tag was not seen for more than unseen_s seconds (only tracking says it is the staff member);
    - the position jumps faster than 3x walking speed between frames (the box may have moved to someone else);
    - a clear tag is seen on another person far from the staff position (a false tag, or a second staff member)."""
    k = fps / BASE_FPS
    out = []
    present = res[:, 0] > 0
    tagged = present & (res[:, 4] == 1)
    for s0, e0 in ranges(present & ~tagged):
        if (e0 - s0 + 1) / fps > unseen_s:
            out.append((int(s0), int(e0), f"tag not seen for {(e0 - s0 + 1) / fps:.0f} s"))
    idx = np.flatnonzero(present)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a == 1 and np.hypot(*(res[b, 1:3] - res[a, 1:3])) > 3 * speed / k:
            out.append((int(a), int(b), "position jumps"))
    hits = D[D[:, TAG] >= hit]
    bad = set()
    for row in hits:
        f = int(row[F])
        if f < len(res) and present[f]:
            cx, cy = (row[X1] + row[X2]) / 2, (row[Y1] + row[Y2]) / 2
            if np.hypot(cx - res[f, 1], cy - res[f, 2]) > far:
                bad.add(f)
    for s0, e0 in ranges(np.isin(np.arange(len(res)), sorted(bad))):
        out.append((int(s0), int(e0), "tag also seen on someone else"))
    return sorted(out)


def _self_check():
    """Tiny synthetic test of decide(): a seated (no tag) tracklet then a walking one with the tag."""
    rows = []
    for f in range(0, 10):   # id 1 sits at (100,100), tag never seen
        rows.append([f, 80, 60, 120, 140, 1, 0.9, 0.1, -1, -1])
    for f in range(11, 20):  # id 2 starts right next to it and shows the tag, with a 3-frame miss
        if f in (15, 16, 17):
            continue
        x = 100 + (f - 11) * 5
        rows.append([f, x - 20, 60, x + 20, 140, 2, 0.9, 0.99, x, 100])
    for f in range(0, 20):   # id 3 is someone else far away with one false tag hit
        rows.append([f, 400, 400, 440, 480, 3, 0.9, 0.99 if f == 5 else 0.1, 420, 440])
    out = decide(np.array(rows, float), 25)
    assert out[:20, 0].all(), "staff should be present in frames 0-19"
    assert not out[20:, 0].any()
    assert (out[:10, 4] == 2).all() and out[16, 4] == 3 and out[12, 4] == 1
    assert abs(out[16, 1] - 125) < 1e-6  # interpolated x
    assert all(out[f, 1] < 300 for f in range(20)), "never jumps to id 3"
    why = [d[2] for d in doubts(np.array(rows, float), out)]
    assert "tag also seen on someone else" in why, why  # id 3's one false hit at frame 5


# ---------------------------------------------------------------- outputs
XY_COLS = [X1, Y1, X2, Y2, TX, TY]


def rescale(D, k):
    """D with box and tag coordinates multiplied by k (work <-> original video pixels)."""
    D = D.copy()
    D[:, XY_COLS] *= k
    return D


def write_outputs(video, D, res, out_dir, fps, hit=HIT, scale=1.0):
    """D and res are in work coordinates (video scaled by `scale`). CSVs are written in original video pixels;
    the annotated video is drawn at work size."""
    out_dir.mkdir(parents=True, exist_ok=True)
    Do = rescale(D, 1 / scale)
    with open(out_dir / "tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "x1", "y1", "x2", "y2", "track_id", "person_conf", "tag_score", "tag_x", "tag_y"])
        w.writerows(np.round(Do, 3).tolist())
    with open(out_dir / "staff.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "staff_present", "x", "y", "x1", "y1", "x2", "y2", "source"])
        for f, (p, x, y, k, src) in enumerate(res):
            box = Do[int(k), X1:Y2 + 1].round(1).tolist() if k >= 0 else ["", "", "", ""]
            w.writerow([f, round(f / fps, 2), int(p), round(x / scale, 1) if p else "", round(y / scale, 1) if p else "",
                        *box, SOURCES[int(src)]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 2.4))
    t = np.arange(len(res)) / fps
    colors = {1: "#1a7f37", 2: "#4c8bf5", 3: "#f2a93b"}
    for src, name in ((1, "tag seen on track"), (2, "linked track (tag hidden)"), (3, "gap filled")):
        m = res[:, 4] == src
        ax.bar(t[m], 1, width=1 / fps, color=colors[src], label=name, linewidth=0)
    tagged = D[D[:, TAG] >= hit, F]
    ax.plot(tagged / fps, np.full(len(tagged), 1.08), "|", color="#d1242f", ms=6, label="tag detected")
    ax.set(xlim=(0, len(res) / fps), ylim=(0, 1.2), yticks=[], xlabel="time (s)",
           title=f"Staff present in {int(res[:, 0].sum())} of {len(res)} frames")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "timeline.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    W, H = round(W * scale), round(H * scale)
    vw = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    if not vw.isOpened():  # H.264 plays everywhere on a Mac; fall back to MPEG-4 if this OpenCV lacks it
        vw = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    by_frame = {}
    for k, f in enumerate(D[:, F].astype(int)):
        by_frame.setdefault(f, []).append(k)
    for f, img in read_frames(video, scale):
        if img.shape[1] != W or img.shape[0] != H:
            img = cv2.resize(img, (W, H))
        for k in by_frame.get(f, []):
            x1, y1, x2, y2 = D[k, X1:Y2 + 1].astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (160, 160, 160), 1)
        if f < len(res) and res[f, 0]:
            p, x, y, k, src = res[f]
            if k >= 0:
                x1, y1, x2, y2 = D[int(k), X1:Y2 + 1].astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 3)
                if D[int(k), TAG] >= hit:
                    cv2.circle(img, (int(D[int(k), TX]), int(D[int(k), TY])), 6, (0, 0, 255), 2)
            cv2.drawMarker(img, (int(x), int(y)), (0, 200, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, f"STAFF ({SOURCES[int(src)]})", (int(x) - 40, int(y) - 12), 0, 0.6, (0, 255, 0), 2)
        cv2.putText(img, f"frame {f}", (10, 30), 0, 0.8, (255, 255, 255), 2)
        vw.write(img)
    vw.release()


def ranges(mask):
    """[(start, end), ...] runs of True."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    return list(zip(idx[np.r_[0, cut + 1]], idx[np.r_[cut, len(idx) - 1]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="output")
    ap.add_argument("--tag-model", default=str(Path(__file__).with_name("tag_net.pt")))
    ap.add_argument("--redo", action="store_true", help="skip detection: re-decide from OUT/tracks.csv")
    g = ap.add_argument_group("detection (needs a full run)")
    g.add_argument("--conf", type=float, default=0.15, help="person detector confidence")
    g.add_argument("--stride", type=int, default=1,
                   help=f"detect people on every Nth frame (1 = every frame; 0 = fast mode, about {DETECT_RATE:g} times a "
                        "second: ~2x faster but tracks break more, so the seated start can be lost)")
    g = ap.add_argument_group("deciding who is staff (fast with --redo)")
    g.add_argument("--hit", type=float, default=HIT, help="tag score that counts as 'clearly seen'")
    g.add_argument("--likely", type=float, default=LIKELY, help="tag score that counts as a backup sighting")
    g.add_argument("--min-hits", type=int, default=2, help="backup sightings a track needs")
    g.add_argument("--min-ratio", type=float, default=0.1, help="share of a track's frames that must look like the tag")
    g.add_argument("--link-gap", type=int, default=15, help="max frames (at 25 fps) between linked tracks (-1 = no linking)")
    g.add_argument("--fill-gap", type=int, default=50, help="max frames (at 25 fps) of gap to fill (0 = no filling)")
    a = ap.parse_args()
    out = Path(a.out)

    _self_check()
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened() or not cap.read()[0]:
        raise SystemExit(f"Cannot read video: {a.video}")
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or BASE_FPS
    scale = WORK_H / min(cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()

    if a.redo:
        old = json.loads((out / "summary.json").read_text())
        D = rescale(np.loadtxt(out / "tracks.csv", delimiter=",", skiprows=1, ndmin=2).reshape(-1, 10), scale)
        frames_read = old["frames"]
        conf, stride = (old.get("settings", {}).get(key, default) for key, default in (("conf", a.conf), ("stride", 1)))
    else:
        net = TagNet().to(DEVICE)
        net.load_state_dict(torch.load(a.tag_model, map_location=DEVICE))
        net.eval()
        rows, frames_read, conf = [], 0, a.conf
        stride = a.stride or max(1, round(fps / DETECT_RATE))
        for i, frame, tr in detect_and_track(a.video, conf=a.conf, scale=scale, fps=fps, stride=stride):
            for (x1, y1, x2, y2, tid, pc), (s, tx, ty) in zip(tr, tag_scores(net, frame, tr[:, :4])):
                rows.append([i, x1, y1, x2, y2, tid, pc, s, tx, ty])
            frames_read = i + 1
            if i % 10 == 0:
                print(f"frame {i}/{n}", flush=True)
        D = np.array(rows, float).reshape(-1, 10)
    print("writing outputs", flush=True)
    hit, likely = a.hit, a.likely
    res = decide(D, frames_read, hit=hit, likely=likely, min_hits=a.min_hits, min_ratio=a.min_ratio,
                 link_gap=a.link_gap, fill_gap=a.fill_gap, fps=fps)
    # Nothing found: a new camera can make every tag score lower. Step the certainty down, and flag it.
    for h, l in ((0.95, 0.8), (0.9, 0.7)):
        if res[:, 0].any() or h >= hit:
            break
        trial = decide(D, frames_read, hit=h, likely=min(l, likely), min_hits=a.min_hits, min_ratio=a.min_ratio,
                       link_gap=a.link_gap, fill_gap=a.fill_gap, fps=fps)
        if trial[:, 0].any():
            res, hit, likely = trial, h, min(l, likely)
            print(f"nothing found at tag certainty {a.hit}; found at {h}", flush=True)
    write_outputs(a.video, D, res, out, fps, hit=hit, scale=scale)

    present = res[:, 0] > 0
    spans = [(int(s), int(e)) for s, e in ranges(present)]
    (out / "summary.json").write_text(json.dumps({
        "video": str(Path(a.video).resolve()), "frames": frames_read, "fps": fps,
        "present_frames": int(present.sum()), "ranges": spans,
        "sources": {name: int((res[:, 4] == i).sum()) for i, name in enumerate(SOURCES) if name},
        "tag_frames": sorted({int(f) for f in D[D[:, TAG] >= hit, F]}),
        "doubts": [{"start": s0, "end": e0, "why": why} for s0, e0, why in doubts(D, res, hit, fps)]
                  + [{"start": int(s0), "end": int(e0), "why": f"found only with tag certainty lowered to {hit}"}
                     for s0, e0 in (ranges(present) if hit < a.hit else [])],
        "used_hit": hit,
        "scale": scale,
        "settings": {"conf": conf, "stride": stride, "hit": a.hit, "likely": a.likely, "min_hits": a.min_hits,
                     "min_ratio": a.min_ratio, "link_gap": a.link_gap, "fill_gap": a.fill_gap},
    }, indent=1))
    print(f"\nStaff present in {present.sum()} of {frames_read} frames")
    print("Frame ranges:", ", ".join(f"{s}-{e}" for s, e in spans))
    print(f"Outputs in {a.out}/: staff.csv, tracks.csv, timeline.png, annotated.mp4, summary.json")


if __name__ == "__main__":
    main()
