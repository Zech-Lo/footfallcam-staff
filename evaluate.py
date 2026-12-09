"""Compare staff.csv with hand-labelled frames.

Usage:  python evaluate.py output/staff.csv labels/ground_truth.csv [--radius 60]

A frame is correct when the staff is reported present and the reported x,y is within
--radius px of the labelled x,y (so picking the wrong person counts as an error).
"""
import argparse
import csv

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("truth")
    ap.add_argument("--radius", type=float, default=60)
    a = ap.parse_args()

    pred = {int(r["frame"]): r for r in csv.DictReader(open(a.pred))}
    rows = list(csv.DictReader(open(a.truth)))
    ok = found = 0
    errs = []
    for r in rows:
        p = pred.get(int(r["frame"]))
        if p is None or p["staff_present"] != "1":
            print(f"frame {r['frame']:>5}: MISSED")
            continue
        found += 1
        d = np.hypot(float(p["x"]) - float(r["x"]), float(p["y"]) - float(r["y"]))
        errs.append(d)
        if d <= a.radius:
            ok += 1
        else:
            print(f"frame {r['frame']:>5}: WRONG PLACE ({d:.0f} px off, source={p['source']})")
    n = len(rows)
    print(f"\nlabelled frames: {n}")
    print(f"staff reported present: {found}/{n} ({found / n:.0%})")
    print(f"present AND right place (<= {a.radius:.0f} px): {ok}/{n} ({ok / n:.0%})")
    if errs:
        print(f"median position error: {np.median(errs):.0f} px")


if __name__ == "__main__":
    main()
