"""Render EviTab grids to a fresh directory. This tool does not update any scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import browser
import images
import ood
from PIL import Image, ImageFont
from PIL import __version__ as pillow_version


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(args, out):
    seen = set()
    stats = Counter()
    page = fonts = None
    env = {"pillow": pillow_version}
    with ExitStack() as stack:
        src = stack.enter_context(args.input.open(encoding="utf-8-sig"))
        report = stack.enter_context((out / "manifest.jsonl").open("w", encoding="utf-8"))
        for line in src:
            if not line.strip():
                continue
            if args.limit and len(seen) >= args.limit:
                break
            row = json.loads(line)
            key = row["anchor_id"]
            if args.anchor and args.anchor != key:
                continue
            if key in seen or not re.fullmatch(r"[a-z]+__[a-zA-Z0-9_.-]{1,200}", key):
                raise ValueError("Duplicate or invalid ID " + key)
            seen.add(key)
            original = None
            for view in args.views or row["views"]:
                if view not in row["views"]:
                    raise ValueError(f"{key}: no {view} condition")
                ref = row["views"][view]["sha256"]
                record = {"anchor_id": key, "view": view, "reference_sha256": ref}
                if args.original_dir:
                    b = (args.original_dir / (key + ".png")).read_bytes()
                    if digest(b) != row["views"]["original"]["sha256"]:
                        raise ValueError("Unexpected original image digest " + key)
                    original = Image.open(BytesIO(b)).convert("RGB")
                if view == "nuisance_mix" and original is not None:
                    im = original
                else:
                    grid = images.grid_for(row, view)
                    if row["source_dataset"] in ("hitab", "tabularmath"):
                        if fonts is None:
                            fonts = [
                                ImageFont.truetype(str(args.fonts / f), ood.FONT_SIZE)
                                for f in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
                            ]
                            env["font_digests"] = {
                                Path(f.path).name: digest(Path(f.path).read_bytes()) for f in fonts
                            }
                        im, cells = ood.draw_grid(grid, fonts)
                    else:
                        if page is None:
                            page, env["chromium"] = stack.enter_context(
                                browser.browser(args.chrome)
                            )
                        width = None
                        if args.archive_width:
                            base_view = "original" if view == "nuisance_mix" else view
                            info = row["views"][base_view]
                            path = (args.input.parent / info["path"]).resolve()
                            if args.input.parent.resolve() not in path.parents:
                                raise ValueError("Image outside data tree")
                            b = path.read_bytes()
                            if digest(b) != info["sha256"]:
                                raise ValueError("Unexpected reference digest " + key)
                            with Image.open(BytesIO(b)) as old:
                                width = old.width
                        im, cells = browser.draw_grid(grid, page, width)
                    if view == "original":
                        original = im
                if view == "nuisance_mix":
                    im = images.nuisance(im, row, args.stamps)
                if im is None:
                    record.update(
                        status="skipped_stamp", asset=images.appearance(row)[1]["watermark_file"]
                    )
                else:
                    sub = out / view
                    sub.mkdir(exist_ok=True)
                    png = sub / (key + ".png")
                    im.save(png)
                    h = digest(png.read_bytes())
                    record.update(
                        status="byte_match" if h == ref else "different",
                        sha256=h,
                        file=png.relative_to(out).as_posix(),
                    )
                    if view != "nuisance_mix":
                        png.with_suffix(".json").write_text(
                            json.dumps(
                                [[c["cell_id"], c["x0"], c["y0"], c["x1"], c["y1"]] for c in cells],
                                separators=(",", ":"),
                            ),
                            encoding="utf-8",
                        )
                stats[record["status"]] += 1
                report.write(json.dumps(record) + "\n")
    if not seen:
        raise ValueError("No matching rows")
    env["counts"] = dict(stats)
    env["archive_width"] = args.archive_width
    env["from_archived_original"] = bool(args.original_dir)
    (out / "run.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    return dict(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", required=True, type=Path, help="a new directory")
    p.add_argument("--anchor", help="select one anchor ID")
    p.add_argument("--limit", type=int, help="number of groups")
    p.add_argument(
        "--views",
        nargs="+",
        choices=["original", "distractor_near", "switch", "stop", "nuisance_mix"],
    )
    p.add_argument(
        "--original-dir", type=Path, help="apply only the recorded nuisance to verified originals"
    )
    p.add_argument("--stamps", type=Path, help="directory containing authorized stamp assets")
    p.add_argument(
        "--fonts",
        type=Path,
        default=Path("."),
        help="directory containing DejaVu Sans regular/bold",
    )
    p.add_argument("--chrome", default=os.getenv("CHROMIUM"), help="local Chromium executable")
    p.add_argument(
        "--archive-width", action="store_true", help="use the archived width for HTML layout"
    )
    a = p.parse_args()
    if a.archive_width and a.original_dir:
        p.error("Supply either --archive-width or --original-dir")
    if a.original_dir:
        if a.views and a.views != ["nuisance_mix"]:
            p.error("--original-dir is for nuisance_mix only")
        a.views = ["nuisance_mix"]
    if a.views and len(a.views) != len(set(a.views)):
        p.error("Repeated view")
    if a.out.exists() or a.out.is_symlink():
        p.error("Will not overwrite")
    if a.limit is not None and a.limit < 1:
        p.error("Positive limit required")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as td:
        output = Path(td) / "new"
        output.mkdir()
        stats = run(a, output)
        output.rename(a.out)
    print(stats)
