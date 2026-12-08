"""Locate a card inside a PSA slab scan, flatten it, and cut out its four corners.

PSA slab scans are consistent: the card always sits in nearly the same spot. So per image:
  1. resize to a reference size and look for each card edge near its expected position
     (the edge is the dark gap -> card step, measured on several segments per side)
  2. fit one shared rotation angle for the four sides (the card is a rigid rectangle),
     intersect the four side lines -> 4 corners, sanity-check the 63:88 aspect ratio
  3. perspective-warp the card to a fixed 63:88 size, then crop the corners
"""

from pathlib import Path

import cv2
import numpy as np

CARD_W, CARD_H = 630, 880          # 63mm x 88mm card ratio
CARD_RATIO = CARD_W / CARD_H
RATIO_TOL = 0.08                   # accept quads within +-8% of the card ratio
CORNER_FRAC = 0.15                 # corner crop side = 15% of card width
CORNER_OUT = 224                   # corner crops are resized to this

# PSA scans are very consistent: on a slab image resized to REF_W x REF_H, the card's
# edges sit near these positions (measured from the average of 600 scans).
REF_W, REF_H = 950, 1600
CARD_PRIOR = {"left": 99, "right": 850, "top": 426, "bottom": 1473}
SEARCH = 22                        # px (at REF scale) to search around each prior edge
MAX_TILT = 0.03                    # reject fits rotated more than ~1.7 degrees
SIDES = ("front", "back")
CORNERS = ("tl", "tr", "br", "bl")


def order_points(pts):
    """Sort 4 points into TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]],
                    dtype=np.float32)


def _edge_position(grad, side, lo, hi):
    """Find one side's card edge in a strip of the image.

    grad is the signed Sobel gradient (gx for left/right, gy for top/bottom) of the slab
    at REF scale. The strip runs along the side between lo and hi (rows for left/right,
    cols for top/bottom). The gap between card and slab wall is near black, so going from
    outside to inside, the card edge is a dark -> bright step; the slab wall has the
    opposite sign, so it is skipped. Returns the position across the side."""
    p = CARD_PRIOR[side]
    a, b = p - SEARCH, p + SEARCH + 1
    if side in ("left", "right"):
        prof = grad[lo:hi, a:b].mean(axis=0)
    else:
        prof = grad[a:b, lo:hi].mean(axis=1)
    if side in ("right", "bottom"):   # inward = decreasing coordinate: flip the sign
        prof = -prof
    i = int(np.argmax(prof))
    if prof[i] <= 0:                  # no dark->bright step: take the strongest edge
        i = int(np.argmax(np.abs(prof)))
    # sub-pixel refinement with a parabola through the peak and its neighbours
    if 0 < i < len(prof) - 1:
        y0, y1, y2 = prof[i - 1], prof[i], prof[i + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            return a + i + 0.5 * (y0 - y2) / den
    return float(a + i)


def _intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def _side_measurements(grad, side, n_segs=4):
    """Card edge position on n_segs segments along one side.

    The segments cover the middle 60% of the side. The ends near the corners are skipped
    because the slab's plastic tabs sit there. Returns (along, across): segment midpoints
    along the side, and the edge position across it."""
    if side in ("left", "right"):
        t0, t1 = CARD_PRIOR["top"], CARD_PRIOR["bottom"]
    else:
        t0, t1 = CARD_PRIOR["left"], CARD_PRIOR["right"]
    L = t1 - t0
    cuts = np.linspace(t0 + 0.2 * L, t0 + 0.8 * L, n_segs + 1).astype(int)
    along = (cuts[:-1] + cuts[1:]) / 2
    across = np.array([_edge_position(grad, side, lo, hi) for lo, hi in zip(cuts[:-1], cuts[1:])])
    return along, across


def find_card_quad(img):
    """Return the card's 4 corners (TL, TR, BR, BL) in image coords, or None.

    None means some side has no card edge near where a standard 63x88 card sits in a
    PSA slab (e.g. odd-sized cards such as Topsun or Carddass), or the fit looks wrong."""
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ref = cv2.resize(gray, (REF_W, REF_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    ref = cv2.GaussianBlur(ref, (3, 3), 0)
    gx = cv2.Sobel(ref, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ref, cv2.CV_32F, 0, 1, ksize=3)

    meas = {s: _side_measurements(gx if s in ("left", "right") else gy, s)
            for s in ("top", "right", "bottom", "left")}

    # The card is a rigid rectangle, so all four sides share one small rotation angle.
    # For a clockwise rotation theta, top/bottom have dy/dx = tan(theta) and left/right
    # have dx/dy = -tan(theta). Take the median over the four sides for robustness.
    slopes = {s: np.polyfit(al, ac, 1)[0] for s, (al, ac) in meas.items()}
    t = float(np.median([slopes["top"], slopes["bottom"], -slopes["left"], -slopes["right"]]))
    if abs(t) > MAX_TILT:
        return None

    lines = {}
    for s, (al, ac) in meas.items():
        k = -t if s in ("left", "right") else t           # this side's slope across/along
        mid = al.mean()
        c = float(np.median(ac - k * (al - mid)))         # edge position at the side's middle
        if abs(c - CARD_PRIOR[s]) >= SEARCH - 1.5:        # edge stuck at the search limit
            return None
        if s in ("left", "right"):
            lines[s] = (np.array([c, mid]), np.array([k, 1.0]))
        else:
            lines[s] = (np.array([mid, c]), np.array([1.0, k]))

    corners = [_intersect(lines[a], lines[b]) for a, b in
               (("top", "left"), ("top", "right"), ("bottom", "right"), ("bottom", "left"))]
    if any(c is None for c in corners):
        return None
    quad = order_points(np.array(corners) * [W / REF_W, H / REF_H])

    tl, tr, br, bl = quad
    qw = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    qh = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    if qh == 0 or abs(qw / qh - CARD_RATIO) > RATIO_TOL * CARD_RATIO:
        return None
    return quad


def warp_card(img, quad):
    """Perspective-warp the card to a flat CARD_W x CARD_H image."""
    dst = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(order_points(quad), dst)
    return cv2.warpPerspective(img, M, (CARD_W, CARD_H), flags=cv2.INTER_CUBIC)


def corner_crops(card):
    """Square crops flush to each corner of a warped card, resized to CORNER_OUT."""
    h, w = card.shape[:2]
    s = round(CORNER_FRAC * w)
    boxes = {"tl": (0, 0), "tr": (0, w - s), "br": (h - s, w - s), "bl": (h - s, 0)}
    return {k: cv2.resize(card[r:r + s, c:c + s], (CORNER_OUT, CORNER_OUT),
                          interpolation=cv2.INTER_AREA)
            for k, (r, c) in boxes.items()}


def output_names():
    return [f"{side}_{part}.jpg" for side in SIDES for part in ("card", *CORNERS)]


def is_done(out_dir):
    out_dir = Path(out_dir)
    return all((out_dir / n).exists() for n in output_names())


def _debug_image(img):
    """Raw image with the expected card position (blue) drawn, for reviewing failures."""
    dbg = img.copy()
    H, W = img.shape[:2]
    sx, sy = W / REF_W, H / REF_H
    p = CARD_PRIOR
    cv2.rectangle(dbg, (int(p["left"] * sx), int(p["top"] * sy)),
                  (int(p["right"] * sx), int(p["bottom"] * sy)), (255, 0, 0), 2)
    return dbg


def process_listing(raw_dir, out_dir):
    """Crop card + 4 corners for front and back of one listing.
    Returns {"front": status, "back": status}, status in ok / no_card_found / missing_image."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for side in SIDES:
        img = cv2.imread(str(raw_dir / f"{side}.jpg"))
        if img is None:
            status[side] = "missing_image"
            continue
        quad = find_card_quad(img)
        if quad is None:
            cv2.imwrite(str(out_dir / f"{side}_debug.jpg"), _debug_image(img))
            status[side] = "no_card_found"
            continue
        card = warp_card(img, quad)
        cv2.imwrite(str(out_dir / f"{side}_card.jpg"), card)
        for k, crop in corner_crops(card).items():
            cv2.imwrite(str(out_dir / f"{side}_{k}.jpg"), crop)
        (out_dir / f"{side}_debug.jpg").unlink(missing_ok=True)
        status[side] = "ok"
    return status
