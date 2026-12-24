"""Grid edits and recorded appearance transforms adapted from cell_edit.py and nmix.py."""

import hashlib
import json
import re
from pathlib import Path

from PIL import Image, ImageFilter

STAMPS = json.loads(Path(__file__).with_name("stamp_hashes.json").read_text("utf-8"))


def grid_for(row, view):
    g = [list(r) for r in row["grid"]]
    if view in ("original", "nuisance_mix"):
        return g
    if view == "stop":
        edits = [{"cell_id": k, "new_text": ""} for k in dict.fromkeys(row["mask_cells"])]
    else:
        edits = [row[{"switch": "switch_edit", "distractor_near": "distractor_edit"}[view]]]
    if not edits:
        raise ValueError("Empty edit")
    for e in edits:
        cell = e["cell_id"]
        m = re.fullmatch(r"cell_r(\d+)_c(\d+)", cell)
        if not m:
            raise ValueError(cell)
        i, j = map(int, m.groups())
        if g[i][j] != e.get("old_text", g[i][j]) or g[i][j] == e["new_text"]:
            raise ValueError("Invalid source value at " + cell)
        g[i][j] = e["new_text"]
    return g


def appearance(row):
    p = row.get("nuisance_parameters") or row["views"]["nuisance_mix"]["edit"]["params"]
    return row.get("nuisance_op") or p["nuisance_op"], p


def nuisance(im, row, stamps):
    op, p = appearance(row)
    im = im.convert("RGB")
    cubic = Image.Resampling.BICUBIC
    if op == "rotation":
        return im.rotate(p["rotation_degrees"], expand=True, resample=cubic, fillcolor="white")
    if op == "tint":
        overlay = Image.new("RGB", im.size, tuple(p["tint_rgb"]))
        return Image.blend(im, overlay, p["tint_alpha"])
    if op == "gaussian_blur":
        return im.filter(ImageFilter.GaussianBlur(p["blur_radius"]))
    if op == "skew":
        x, y = p["skew_x"], p["skew_y"]
        d = 1 - x * y
        w, h = im.size
        size = int(w + abs(y) * h), int(h + abs(x) * w)
        return im.transform(
            size,
            Image.Transform.AFFINE,
            (1 / d, -x / d, 0, -y / d, 1 / d, 0),
            resample=cubic,
            fillcolor="white",
        )
    if op != "table_watermark":
        raise ValueError("Unknown operation " + op)
    name = p["watermark_file"]
    if name not in STAMPS:
        raise ValueError("Unregistered stamp " + name)
    if stamps is None or not (stamps / name).is_file():
        return None
    path = stamps / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != STAMPS[name]:
        raise ValueError("Incorrect stamp digest for " + name)
    stamp = _stamp_ink(path)
    x0, y0, x1, y1 = p["cell_box"]
    x1, y1 = min(x1, im.width), min(y1, im.height)
    scale = min((x1 - x0) / stamp.width, (y1 - y0) / stamp.height)
    w, h = max(1, int(stamp.width * scale)), max(1, int(stamp.height * scale))
    stamp = stamp.resize((w, h), Image.Resampling.LANCZOS)
    stamp.putalpha(stamp.getchannel("A").point(lambda v: int(v * p["watermark_opacity"])))
    overlay = Image.new("RGBA", im.size)
    overlay.paste(stamp, (x0 + (x1 - x0 - w) // 2, y0 + (y1 - y0 - h) // 2), stamp)
    return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")


def _stamp_ink(path: Path) -> Image.Image:
    stamp = Image.open(path).convert("RGBA")
    pixels = list(
        stamp.get_flattened_data() if hasattr(stamp, "get_flattened_data") else stamp.getdata()
    )
    transparent = sum(1 for pixel in pixels if pixel[3] < 250)
    if transparent <= len(pixels) * 0.05:
        cleared = []
        for red, green, blue, alpha in pixels:
            if red >= 245 and green >= 245 and blue >= 245:
                cleared.append((red, green, blue, 0))
            else:
                cleared.append((red, green, blue, alpha))
        stamp.putdata(cleared)
    cropped = stamp.crop(stamp.getbbox() or (0, 0, stamp.width, stamp.height))
    if cropped.getbbox() is None:
        raise RuntimeError(f"{path.name} has no visible watermark ink")
    return cropped
