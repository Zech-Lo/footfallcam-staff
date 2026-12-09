"""Train the tag detector (TagNet) from hand-marked tag points.

Usage:  python train_tag.py VIDEO.mp4 labels/train_boxes.csv [--out tag_net.pt]

labels/train_boxes.csv has one person box per row: frame,x1,y1,x2,y2,tag_x,tag_y
  tag_x,tag_y = the tag centre on that person, or -1,-1 for a person with no tag.
The net makes a heatmap (1/4 size). Target: 1 on the tag point, 0 everywhere else.
"""
import argparse
import csv

import cv2
import numpy as np
import torch

from find_staff import DEVICE, TagNet, inner, to_tensor

CROP = 160  # people are at most ~160 px here; the tag is ~18 px
POS_R, IGNORE_R = 6, 14  # px: inside POS_R of the tag = 1, ring up to IGNORE_R = not scored


def load_crops(video, rows):
    """Return list of (crop CROPxCROP, tag point in crop or None, loss mask).
    Tag crops: every pixel is scored (the only tag in view is this one).
    No-tag crops: only the middle of the person box is scored (a staff member may stand next to them)."""
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r[0], []).append(r)
    cap = cv2.VideoCapture(video)
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in by_frame:
            pad = cv2.copyMakeBorder(f, CROP, CROP, CROP, CROP, cv2.BORDER_CONSTANT)
        for _, x1, y1, x2, y2, tx, ty in by_frame.get(i, []):
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            ox, oy = cx - CROP // 2, cy - CROP // 2  # crop origin in frame coords
            crop = pad[oy + CROP:oy + 2 * CROP, ox + CROP:ox + 2 * CROP]
            m = np.zeros((CROP, CROP), np.uint8)
            if tx >= 0:
                m[:] = 1
                pt = (tx - ox, ty - oy)
            else:
                a, b, c, d = (int(v) for v in inner((x1 - ox, y1 - oy, x2 - ox, y2 - oy)))
                m[max(b, 0):d, max(a, 0):c] = 1
                pt = None
            out.append((crop, pt, m))
        i += 1
    return out


def augment(item, rng):
    """Any rotation (fisheye: people point every way), flip, scale, light and blur changes."""
    img, pt, mask = item
    M = cv2.getRotationMatrix2D((CROP / 2, CROP / 2), rng.uniform(0, 360), rng.uniform(0.85, 1.2))
    img = cv2.warpAffine(img, M, (CROP, CROP), borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(mask, M, (CROP, CROP), flags=cv2.INTER_NEAREST)
    if pt is not None:
        pt = M @ np.array([pt[0], pt[1], 1.0])
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
        if pt is not None:
            pt = (CROP - 1 - pt[0], pt[1])
    img = np.clip(img * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return np.ascontiguousarray(img), pt, np.ascontiguousarray(mask)


def targets(pt, mask, hs=CROP // 4):
    """Heatmap target and weight (0 = not scored) at 1/4 size."""
    yy, xx = (np.mgrid[0:hs, 0:hs] + 0.5) * 4
    w = cv2.resize(mask, (hs, hs), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    t = np.zeros((hs, hs), np.float32)
    if pt is not None:
        d = np.hypot(xx - pt[0], yy - pt[1])
        t[d <= POS_R] = 1
        w[(d > POS_R) & (d <= IGNORE_R)] = 0
        w[d <= POS_R] = 20  # few tag cells vs many background cells
    return t, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("labels")
    ap.add_argument("--out", default="tag_net.pt")
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()

    rows = [[int(v) for v in r] for r in list(csv.reader(open(a.labels)))[1:]]
    data = load_crops(a.video, rows)
    pos = [d for d in data if d[1] is not None]
    neg = [d for d in data if d[1] is None]
    print(f"{len(pos)} tag crops, {len(neg)} no-tag crops")

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    net = TagNet().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps)
    for step in range(a.steps):
        batch = [augment(pos[i], rng) for i in rng.integers(len(pos), size=16)]
        batch += [augment(neg[i], rng) for i in rng.integers(len(neg), size=48)]
        tw = [targets(pt, m) for _, pt, m in batch]
        t = torch.from_numpy(np.stack([x[0] for x in tw])).to(DEVICE)
        w = torch.from_numpy(np.stack([x[1] for x in tw])).to(DEVICE)
        heat = net(to_tensor([b[0] for b in batch]).to(DEVICE))
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(heat, t, reduction="none") * w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 300 == 0 or step == a.steps - 1:
            print(f"step {step:5d}  loss {loss.item():.4f}")
    torch.save(net.state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
