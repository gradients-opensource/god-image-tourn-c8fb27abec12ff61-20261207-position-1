#!/usr/bin/env python3
"""Paired views for edit tasks.

An edit pair is (source picture, target picture, instruction). A view applies the SAME geometric change to both pictures,
so the view still shows the same edit:

  mirror   both pictures flipped left-right. Not made when the instruction speaks of a side, a direction or lettering:
           a mirrored "on the left" or mirrored letters would teach something false.
  crop     one box, the same share of both pictures and the same shape as the picture, placed at random but always
           holding the whole changed area (found the way the evaluator finds it: g56_editmask.build_edit_mask). A pair
           whose changed area does not fit a box that is clearly smaller than the picture gets no crop.

The views are extra files next to the originals (targets/<k>.png + .txt, controls/0/<k>.png), numbered after them, so
the trainer, the latent cache and the edit mask treat them like any other pair. Everything is decided by one seed: the
same task gives the same views. Nothing here can lose a task: a view that fails is skipped.

Switch: G56NF_PAIR_AUG, e.g. "flip=1,crops=2,keep=0.75" (flip: 0/1; crops: views per pair; keep: the smallest side share
of a crop). Unset, "" or "0" = no views.
"""
from __future__ import annotations

import io
import random
import re
from pathlib import Path

NO_MIRROR = re.compile(
    r"\b(left|right|clockwise|anti-?clockwise|counter-?clockwise|west|east|text|texts|word|words|letter|letters|lettering|"
    r"caption|captions|sign|signage|label|labels|logo|logos|number|numbers|numeral|digit|digits|writing|written|write|"
    r"typography|font|title|headline|slogan|name|initials|monogram|watermark|barcode|qr|clock|watch|map|"
    r"read|reads|say|says|spell|spells)\b|[\"“”]", re.I)
CROP_MAX_SIDE = 0.95     # a crop keeping more than this of each side is not a different view
CROP_MARGIN = 0.03       # room kept around the changed area, as a share of the side


def parse(spec):
    """'flip=1,crops=2,keep=0.75' -> dict(flip, crops, keep) | None (off / unreadable)."""
    s = (spec or "").strip().lower()
    if s in ("", "0", "off", "false", "no"):
        return None
    out = dict(flip=0, crops=0, keep=0.75)
    try:
        for part in s.split(","):
            k, v = part.split("=")
            k = k.strip()
            if k == "flip":
                out["flip"] = 1 if int(v) else 0
            elif k == "crops":
                out["crops"] = max(0, min(8, int(v)))
            elif k == "keep":
                out["keep"] = max(0.5, min(0.95, float(v)))
            else:
                return None
    except Exception:  # noqa: BLE001
        return None
    return out if (out["flip"] or out["crops"]) else None


def can_mirror(instruction):
    return not NO_MIRROR.search(instruction or "")


def changed_box(source_bytes, target_bytes):
    """The changed area as a relative box (x0, y0, x1, y1) in [0, 1], or None (a global or an absent edit: no constraint)."""
    import numpy as np
    import g56_editmask as EM
    mask = EM.build_edit_mask(source_bytes, target_bytes)
    if mask is None:
        return None
    v = np.asarray(mask, dtype=np.float32) / 255.0 >= EM.MASK_REGION_THRESHOLD
    ys, xs = np.where(v)
    if len(xs) == 0:
        return None
    h, w = v.shape
    return float(xs.min()) / w, float(ys.min()) / h, float(xs.max() + 1) / w, float(ys.max() + 1) / h


def pick_box(box, keep, rng):
    """A crop box (x0, y0, x1, y1), relative, the picture's own shape (side share s in [keep, CROP_MAX_SIDE]) holding `box`
    plus the margin; None when the changed area needs more than CROP_MAX_SIDE of a side."""
    s = rng.uniform(keep, CROP_MAX_SIDE)
    if box is None:
        x0, y0 = rng.uniform(0.0, 1.0 - s), rng.uniform(0.0, 1.0 - s)
        return x0, y0, x0 + s, y0 + s
    bx0, by0 = max(0.0, box[0] - CROP_MARGIN), max(0.0, box[1] - CROP_MARGIN)
    bx1, by1 = min(1.0, box[2] + CROP_MARGIN), min(1.0, box[3] + CROP_MARGIN)
    need = max(bx1 - bx0, by1 - by0)
    if need > CROP_MAX_SIDE:
        return None
    s = max(s, need)
    x0 = rng.uniform(max(0.0, bx1 - s), min(bx0, 1.0 - s))
    y0 = rng.uniform(max(0.0, by1 - s), min(by0, 1.0 - s))
    return x0, y0, x0 + s, y0 + s


def _open(raw):
    from PIL import Image, ImageOps
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


def _crop(im, rel):
    w, h = im.size
    x0, y0, x1, y1 = int(round(rel[0] * w)), int(round(rel[1] * h)), int(round(rel[2] * w)), int(round(rel[3] * h))
    return im.crop((x0, y0, max(x0 + 8, x1), max(y0 + 8, y1)))


def _png(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def add_views(target_dir, control_dir, n, spec, seed=0, log=lambda *a: None):
    """Write the views of the n prepared pairs (stems 000000 .. n-1) after them. -> the views written (0 = nothing done)."""
    cfg = parse(spec)
    if not cfg:
        return 0
    from PIL import ImageOps
    target_dir, control_dir = Path(target_dir), Path(control_dir)
    k = n
    made = dict(mirror=0, crop=0, no_mirror=0, no_crop=0, failed=0)
    for i in range(n):
        stem = f"{i:06d}"
        try:
            traw, sraw = (target_dir / f"{stem}.png").read_bytes(), (control_dir / f"{stem}.png").read_bytes()
            text = (target_dir / f"{stem}.txt").read_text(encoding="utf-8")
            rng = random.Random(f"{seed}:{i}")
            mirror_ok = can_mirror(text)
            views = []     # (mirrored?, crop box | None)
            if cfg["flip"]:
                if mirror_ok:
                    views.append((True, None))
                else:
                    made["no_mirror"] += 1
            if cfg["crops"]:
                box = changed_box(sraw, traw)
                for _ in range(cfg["crops"]):
                    rel = pick_box(box, cfg["keep"], rng)
                    if rel is None:
                        made["no_crop"] += 1
                        continue
                    views.append((bool(cfg["flip"]) and mirror_ok and rng.random() < 0.5, rel))
            if not views:
                continue
            tim, sim = _open(traw), _open(sraw)
            for mirrored, rel in views:
                t, s = tim, sim
                if rel is not None:
                    t, s = _crop(t, rel), _crop(s, rel)
                if mirrored:
                    t, s = ImageOps.mirror(t), ImageOps.mirror(s)
                name = f"{k:06d}"
                (target_dir / f"{name}.png").write_bytes(_png(t))
                (target_dir / f"{name}.txt").write_text(text, encoding="utf-8")
                (control_dir / f"{name}.png").write_bytes(_png(s))
                k += 1
                made["crop" if rel is not None else "mirror"] += 1
        except Exception as e:  # noqa: BLE001  (a pair whose views fail trains on its original alone)
            made["failed"] += 1
            log(f"WARN pair views of {stem}: {type(e).__name__}: {str(e)[:100]}")
    log(f"pair views: {k - n} written for {n} pairs ({made['mirror']} mirrors, {made['crop']} crops; not mirrored "
        f"{made['no_mirror']}, no room to crop {made['no_crop']}, failed {made['failed']}); spec {cfg}")
    return k - n


def add_t2i_views(image_dir, n, spec, seed=0, log=lambda *a: None):
    """Text-to-image views: `crops` boxes of each of the n prepared pictures (stems 000000 .. n-1), the picture's own shape,
    side share in [keep, CROP_MAX_SIDE], placed at random, written after the originals with the picture's own caption. Never
    mirrored (logo, social and design pictures carry lettering; `flip` in the spec is not read here). Everything is decided
    by the seed. A picture whose views fail trains on its original alone. -> the views written (0 = nothing done)."""
    cfg = parse(spec)
    if not cfg or not cfg["crops"]:
        return 0
    image_dir = Path(image_dir)
    k, failed = n, 0
    for i in range(n):
        stem = f"{i:06d}"
        try:
            im = _open((image_dir / f"{stem}.png").read_bytes())
            text = (image_dir / f"{stem}.txt").read_text(encoding="utf-8")
            rng = random.Random(f"t2i:{seed}:{i}")
            for _ in range(cfg["crops"]):
                view = _png(_crop(im, pick_box(None, cfg["keep"], rng)))
                (image_dir / f"{k:06d}.png").write_bytes(view)
                (image_dir / f"{k:06d}.txt").write_text(text, encoding="utf-8")
                k += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            log(f"WARN t2i views of {stem}: {type(e).__name__}: {str(e)[:100]}")
    log(f"t2i views: {k - n} crops written for {n} images (failed {failed}); crops {cfg['crops']}, keep {cfg['keep']:g}")
    return k - n
