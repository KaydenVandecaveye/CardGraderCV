"""Find and flatten a card in an ordinary photo, so it looks like the training crops.

card_crops.py only works on PSA slab scans, where the card is always in the same place.
Here the card can be anywhere in the photo, tilted and on any background:
  1. propose four-sided outlines from edges and from "differs from the background" masks
  2. keep the outermost one that is card-shaped and has a real edge along all four sides
     (a card's own printed border is card-shaped too, so "outermost" matters)
  3. refine each side to the exact cut edge and warp the card flat to 630x880
     (trimming about 0.3 mm per side so no table shows along the edge)
  4. paint the area outside the rounded corners dark, like the slab gap the model saw
     there in training; otherwise a white table would look like corner whitening
Photos of a card inside a PSA slab also work: the slab is flattened first, then the card is
located with card_crops.find_card_quad. Plain PSA scans go straight to find_card_quad.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from card_crops import (CARD_H, CARD_RATIO, CARD_W, REF_H, REF_W, _intersect, corner_crops,
                        find_card_quad)

DETECT_SIZE = 1000          # longest side used to look for the outline
REFINE_SIZE = 2400          # longest side used to refine the edges
MIN_AREA = 0.06             # the card must fill at least this share of the photo
RATIO_RANGE = (0.86, 1.14)  # accepted width/height relative to a real card (allows tilt)
SLAB_RANGE = (0.55, 0.645)  # width/height of a PSA slab (a card is 0.716)
EDGE = 2.5                  # Lab change per px, averaged along the side, that counts as an edge
MIN_SUPPORT = 0.6           # share of each side that must lie on a real edge
REL_STRENGTH = 0.3          # outlines much weaker than the clearest one are ignored
INSET = 3                   # px (about 0.3 mm) trimmed per side of a loose card, see _inset
CORNER_RADIUS = 32          # px on the 630x880 card; measured from the training crops
GAP_COLOR = (24, 24, 24)    # median colour outside the corners in the training crops
MIN_CARD_PX = 600           # below this card width the photo has less detail than training
MIN_SHARPNESS = 200.0       # Laplacian variance; below this the model grades too low


class CardNotFound(ValueError):
    """No usable card in the photo. The message is written for the user."""


@dataclass
class FlatCard:
    card: np.ndarray        # 630x880 BGR, ready for corner_crops / the model
    quad: np.ndarray        # TL, TR, BR, BL of the card in the original photo
    source: str             # "card", "slab" or "scan"
    warnings: list


def _order_upright(quad):
    """TL, TR, BR, BL for a card lying at any angle, with a short side on top.
    Returns (quad, sideways): sideways if the long sides are closer to horizontal."""
    c = quad.mean(0)
    q = quad[np.argsort(np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0]))]   # clockwise
    side = np.roll(q, -1, 0) - q
    length = np.linalg.norm(side, axis=1)
    first = 0 if length[0] + length[2] < length[1] + length[3] else 1
    i = min((first, first + 2), key=lambda k: (q[k][1] + q[(k + 1) % 4][1]))
    q = np.roll(q, -i, 0).astype(np.float32)
    down = (q[3] - q[0]) + (q[2] - q[1])
    return q, abs(down[0]) > abs(down[1])


def _ratio(quad):
    tl, tr, br, bl = quad
    w = np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)
    h = np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)
    return w / max(h, 1e-6)


def _gradient(lab):
    """Strongest x / y gradient over the Lab channels (so equal-brightness edges count)."""
    blur = cv2.GaussianBlur(lab, (5, 5), 0)
    gx = [cv2.Scharr(blur[..., k], cv2.CV_32F, 1, 0) / 32 for k in range(3)]
    gy = [cv2.Scharr(blur[..., k], cv2.CV_32F, 0, 1) / 32 for k in range(3)]
    return np.stack(gx, -1), np.stack(gy, -1)


def _across(grad, p0, p1, reach, inset, segments=12, per_segment=16):
    """Edge strength across side p0->p1: ([segments, 2*reach+1], segment centres, normal).

    Column 0 is outside the card and the last column inside (for a clockwise quad). The
    signed gradient is averaged along each segment before taking its size: a card edge has
    the same direction all along, while table texture averages out."""
    gx, gy = grad
    d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
    normal = np.array([-d[1], d[0]])                      # points into a clockwise quad
    pts = p0 + np.linspace(inset, 1 - inset, segments * per_segment)[:, None] * (p1 - p0)
    xy = (pts[:, None] + np.arange(-reach, reach + 1)[None, :, None] * normal).astype(np.float32)

    def sample(g):
        return cv2.remap(g, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))

    signed = sample(gx) * normal[0] + sample(gy) * normal[1]
    signed = signed.reshape(segments, per_segment, 2 * reach + 1, 3).mean(1)
    centres = pts.reshape(segments, per_segment, 2).mean(1)
    return np.linalg.norm(signed, axis=-1), centres, normal


def _support(grad, quad):
    """(share, strength) of the weakest of the four sides: how much of the side lies on a
    visible edge, and how strong that edge typically is."""
    peaks = [_across(grad, quad[i], quad[(i + 1) % 4], 4, 0.1)[0].max(1) for i in range(4)]
    return min(float((p > EDGE).mean()) for p in peaks), min(float(np.median(p)) for p in peaks)


def _intersect_sides(lines):
    """Corners 0..3 from side lines 0..3 (side i runs from corner i to i+1), or None."""
    pts = [_intersect(lines[i - 1], lines[i]) for i in range(4)]
    return None if any(p is None for p in pts) else np.array(pts, np.float32)


def _fit_line(pts, dist):
    vx, vy, x, y = cv2.fitLine(np.asarray(pts, np.float32), dist, 0, 0.01, 0.01).ravel()
    return np.array([x, y]), np.array([vx, vy])


def _hull_quads(contour):
    """Four-sided fits to a contour. The corners are rounded, so each side is a line fitted
    to the middle of that side rather than a line between corner points."""
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)
    step = np.roll(hull, -1, 0) - hull                    # points every ~3 px along the hull
    dense = np.concatenate([h + np.linspace(0, 1, max(2, int(np.hypot(*d) / 3)), endpoint=False)[:, None] * d
                            for h, d in zip(hull, step)])
    starts = [cv2.boxPoints(cv2.minAreaRect(hull))]
    for eps in (0.02, 0.05, 0.08):
        q = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(q) == 4:
            starts.append(q.reshape(4, 2))
            break
    for quad in starts:
        quad = _order_upright(quad.astype(np.float32))[0]
        for _ in range(3):
            lines = []
            for i in range(4):
                p0, d = quad[i], quad[(i + 1) % 4] - quad[i]
                size = max(np.hypot(*d), 1e-6)
                t = (dense - p0) @ d / size ** 2
                off = np.abs((dense - p0) @ np.array([-d[1], d[0]])) / size ** 2
                pts = dense[(t > 0.15) & (t < 0.85) & (off < 0.15)]
                if len(pts) < 8:
                    break
                lines.append(_fit_line(pts, cv2.DIST_HUBER))
            new = _intersect_sides(lines) if len(lines) == 4 else None
            if new is None:
                break
            quad = new
        else:
            if cv2.isContourConvex(quad) and cv2.contourArea(hull) > 0.9 * cv2.contourArea(quad):
                yield quad


def _masks(lab):
    """Binary images whose contours may be the card outline."""
    k3, k7 = np.ones((3, 3), np.uint8), np.ones((7, 7), np.uint8)
    smooth = cv2.bilateralFilter(lab, 7, 40, 7)
    for lo, hi in ((15, 45), (40, 120), (80, 200)):
        edges = np.zeros(lab.shape[:2], np.uint8)
        for c in range(3):
            edges |= cv2.Canny(smooth[..., c], lo, hi)
        yield cv2.dilate(edges, k3)
        yield cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k7)
    soft = cv2.GaussianBlur(cv2.medianBlur(lab, 9), (0, 0), 3)       # wipes out table texture
    for lo, hi in ((8, 25), (20, 60)):
        edges = np.zeros(lab.shape[:2], np.uint8)
        for c in range(3):
            edges |= cv2.Canny(soft[..., c], lo, hi)
        yield cv2.dilate(edges, k3)
    h, w = lab.shape[:2]
    m = max(4, round(0.02 * min(h, w)))
    rim = np.concatenate([lab[:m].reshape(-1, 3), lab[-m:].reshape(-1, 3),
                          lab[:, :m].reshape(-1, 3), lab[:, -m:].reshape(-1, 3)])
    dist = np.linalg.norm(soft.astype(np.float32) - np.median(rim, axis=0), axis=2)
    dist = np.clip(dist, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(dist, 0, 255, cv2.THRESH_OTSU)
    for t in (12, 25, 0.6 * otsu, otsu):
        mask = (dist > t).astype(np.uint8) * 255
        yield cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k7), cv2.MORPH_CLOSE, k7)


def _refine(grad, quad):
    """Move each side onto the outermost clear edge near it and re-intersect the sides."""
    for frac in (0.02, 0.008, 0.005):
        lines = []
        for i in range(4):
            p0, p1 = quad[i], quad[(i + 1) % 4]
            reach = max(4, round(frac * np.linalg.norm(p1 - p0)))
            s, centres, normal = _across(grad, p0, p1, reach, 0.1, segments=24)
            peak = s.max(1)
            keep = peak > max(EDGE / 2, 0.3 * np.median(peak))
            if keep.sum() < 8:
                return quad
            # first local maximum from outside that is at least half as strong as the best
            hit = np.zeros_like(s, bool)
            hit[:, 1:-1] = (s[:, 1:-1] >= s[:, :-2]) & (s[:, 1:-1] >= s[:, 2:])
            hit &= s >= 0.5 * peak[:, None]
            hit[np.arange(len(s)), s.argmax(1)] = True
            off = hit.argmax(1) - reach
            lines.append(_fit_line((centres + off[:, None] * normal)[keep], cv2.DIST_WELSCH))
        new = _intersect_sides(lines)
        if new is None or np.linalg.norm(new - quad, axis=1).max() > 0.06 * np.linalg.norm(quad[2] - quad[0]):
            return quad
        quad = new
    return quad


def _shrink(img, size):
    s = min(1.0, size / max(img.shape[:2]))
    return (img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)), s


def _find_outline(img):
    """(quad in photo coordinates, "card" or "slab", sideways), or None."""
    small, s = _shrink(img, DETECT_SIZE)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    grad = _gradient(lab)
    h, w = small.shape[:2]
    found = []
    for mask in _masks(lab):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(cv2.convexHull(c)) < MIN_AREA * h * w:
                continue
            for q in _hull_quads(c):
                q, sideways = _order_upright(q)
                area = cv2.contourArea(q)
                if area < MIN_AREA * h * w or area > 0.985 * h * w:
                    continue
                r = _ratio(q)
                if RATIO_RANGE[0] <= r / CARD_RATIO <= RATIO_RANGE[1]:
                    kind = "card"
                elif SLAB_RANGE[0] <= r <= SLAB_RANGE[1]:
                    kind = "slab"
                else:
                    continue
                share, strength = _support(grad, q)
                if share >= MIN_SUPPORT:
                    found.append((area, strength, kind, q, sideways))
    if not found:
        return None
    # texture can fake a weak outline, so compare with the clearest one; then take the
    # outermost, and among near-identical sizes the one with the clearest edges
    clearest = max(f[1] for f in found)
    found = [f for f in found if f[1] >= REL_STRENGTH * clearest]
    biggest = max(f[0] for f in found)
    _, _, kind, quad, sideways = max((f for f in found if f[0] > 0.96 * biggest), key=lambda f: f[1])

    big, sb = _shrink(img, REFINE_SIZE)
    quad = _refine(_gradient(cv2.cvtColor(big, cv2.COLOR_BGR2LAB)), quad * (sb / s))
    return quad / sb, kind, sideways


def _warp(img, quad, w, h):
    """Flatten quad to w x h. Large photos are supersampled, so shrinking doesn't alias."""
    k = int(np.clip(np.ceil(np.linalg.norm(quad[1] - quad[0]) / w), 1, 5))
    dst = np.array([[0, 0], [w * k - 1, 0], [w * k - 1, h * k - 1], [0, h * k - 1]], np.float32)
    M = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)
    out = cv2.warpPerspective(img, M, (w * k, h * k), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return (out if k == 1 else cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)), M, k


def _inset(quad):
    """Move every side INSET flattened px into the card. A sliver of table left along the edge
    looks exactly like whitening to the model, which costs far more than the trimmed edge."""
    w, h, p = CARD_W - 1, CARD_H - 1, INSET
    M = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32),
                                    np.asarray(quad, np.float32))
    inner = np.array([[[p, p], [w - p, p], [w - p, h - p], [p, h - p]]], np.float32)
    return cv2.perspectiveTransform(inner, M)[0]


def mask_corners(card):
    """Paint the area outside the card's rounded corners the colour of the slab gap."""
    r, ss = CORNER_RADIUS, 4
    inside = np.zeros((CARD_H * ss, CARD_W * ss), np.uint8)
    R, W, H = r * ss, CARD_W * ss, CARD_H * ss
    cv2.rectangle(inside, (R, 0), (W - R, H), 255, -1)
    cv2.rectangle(inside, (0, R), (W, H - R), 255, -1)
    for x in (R, W - R - 1):
        for y in (R, H - R - 1):
            cv2.circle(inside, (x, y), R, 255, -1)
    a = cv2.resize(inside, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)[..., None] / 255.0
    return np.clip(card * a + np.array(GAP_COLOR) * (1 - a), 0, 255).astype(np.uint8)


def _slab_card(img, slab_quad):
    """The card's quad in photo coordinates, given the slab's, or None."""
    flat, M, k = _warp(img, slab_quad, REF_W, REF_H)
    quad = find_card_quad(flat)
    if quad is None:
        return None
    return cv2.perspectiveTransform((quad * k)[None].astype(np.float32), np.linalg.inv(M))[0]


def flatten_card(img, name="photo"):
    """Locate the card in a BGR photo and return a FlatCard. Raises CardNotFound."""
    h, w = img.shape[:2]
    quad, source = None, None
    if abs(w / h - REF_W / REF_H) < 0.015:                # already a PSA slab scan?
        quad = find_card_quad(img)
        source = "scan"
    if quad is None:
        hit = _find_outline(img)
        if hit is None:
            raise CardNotFound(
                f"Couldn't find the card in the {name} photo. Lay it flat on a plain surface that "
                "contrasts with its border, keep all four edges in frame, and shoot from above.")
        quad, source, sideways = hit
        if sideways:
            raise CardNotFound(f"The card in the {name} photo is sideways. Turn the photo so the "
                               "top of the card points up.")
        if source == "slab":
            quad = _slab_card(img, quad)
            if quad is None:
                raise CardNotFound(f"Found a slab-shaped outline in the {name} photo, but no card "
                                   "inside it. Shoot straight from above and avoid glare.")

    warnings = []
    width = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    if width < MIN_CARD_PX:
        warnings.append(f"The card is only {width:.0f} px wide in the {name} photo. Move closer: small "
                        "wear can't be seen at this size.")
    card, _, _ = _warp(img, _inset(quad) if source == "card" else quad, CARD_W, CARD_H)
    sharp = cv2.Laplacian(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    if sharp < MIN_SHARPNESS:
        warnings.append(f"The {name} photo looks blurry, and the model grades blurry "
                        "cards too low. Retake it in focus and closer.")
    if source == "card":                                  # slabs have the real dark gap already
        card = mask_corners(card)
    return FlatCard(card, np.asarray(quad, np.float32), source, warnings)


def draw_outline(img, quad):
    """The photo (shrunk) with the detected card outlined, to show the user."""
    small, s = _shrink(img, 900)
    out = small.copy()
    cv2.polylines(out, [np.round(quad * s).astype(np.int32)], True, (0, 220, 0), 3, cv2.LINE_AA)
    return out


__all__ = ["CardNotFound", "FlatCard", "corner_crops", "draw_outline", "flatten_card"]
