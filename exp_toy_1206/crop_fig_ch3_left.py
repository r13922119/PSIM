#!/usr/bin/env python3
"""Left panel only of the Ch 3 figure (2026-12-22): crops the left panel out of figs/fig_ch3_psi75.png, no re-plotting,
so the pixels are the same as in the two-panel figure.
The panel boundary is found from the image itself: the widest all-white column band in the middle of the figure separates
the two panels; the crop is the non-white content left of it, plus a 24-pixel white margin.
Usage: python3 crop_fig_ch3_left.py figs/fig_ch3_psi75.png figs/fig_ch3_psi75_left.png"""
import sys, numpy as np
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGB"); a = np.asarray(im)
ink = (a < 250).any(2)                                   # non-white pixels
W = a.shape[1]; blank = ~ink.any(0)
runs, s = [], None                                       # all-white column bands
for x in range(W + 1):
    if x < W and blank[x]:
        s = x if s is None else s
    elif s is not None:
        runs.append((s, x - 1)); s = None
mid = [r for r in runs if 0.3 * W < r[0] and r[1] < 0.7 * W]
gap = max(mid, key=lambda r: r[1] - r[0])
left = ink[:, :gap[0]]
ys, xs = np.where(left.any(1))[0], np.where(left.any(0))[0]
PAD = 24
box = (max(xs.min() - PAD, 0), max(ys.min() - PAD, 0), min(xs.max() + 1 + PAD, gap[1]), min(ys.max() + 1 + PAD, a.shape[0]))
im.crop(box).save(dst)
print(f"panel gap at x {gap[0]}-{gap[1]}; crop box {box}; saved {dst} {im.crop(box).size}")
