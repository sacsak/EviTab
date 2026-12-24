"""Pillow drawing routine adapted from the authors' ood-est-pil-20261127 render_ood.py."""

from PIL import Image, ImageDraw, ImageFont

FONT_SIZE = 15
CELL_PAD_X = 8
CELL_PAD_Y = 6
MAX_COL_WIDTH = 260
GRID_LINE = (180, 180, 180)
HEADER_BG = (244, 246, 248)


def _wrap(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int
) -> list[str]:
    if text == "":
        return [""]
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if draw.textlength(trial, font=font) <= width or not current:
            if draw.textlength(word, font=font) > width and not current:
                chunk = ""
                for char in word:
                    if draw.textlength(chunk + char, font=font) <= width:
                        chunk += char
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = char
                current = chunk
            else:
                current = trial
        else:
            lines.append(current)
            current = word
    if current or not lines:
        lines.append(current)
    return lines


def draw_grid(grid, fonts):
    font, header_font = fonts
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8), "white"))
    cols = max(len(row) for row in grid)
    normalized = [list(row) + [""] * (cols - len(row)) for row in grid]
    natural = [CELL_PAD_X * 2 + 24 for _ in range(cols)]
    for row in normalized:
        for col, text in enumerate(row):
            used = header_font if row is normalized[0] else font
            text_px = int(probe.textlength(text, font=used)) + 8
            natural[col] = min(MAX_COL_WIDTH, max(natural[col], text_px + CELL_PAD_X * 2))
    wrapped = []
    row_heights = []
    line_height = FONT_SIZE + 4
    for r_index, row in enumerate(normalized):
        used = header_font if r_index == 0 else font
        lines_row = []
        tallest = 1
        for col, text in enumerate(row):
            lines = _wrap(probe, text, used, natural[col] - CELL_PAD_X * 2)
            lines_row.append(lines)
            tallest = max(tallest, len(lines))
        wrapped.append(lines_row)
        row_heights.append(tallest * line_height + CELL_PAD_Y * 2)
    width = 1 + sum(natural[col] + 1 for col in range(cols))
    height = 1 + sum(height_px + 1 for height_px in row_heights)
    if max(width, height) > 16000 or width * height > 50000000:
        raise ValueError("Oversized table")
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    cells = []
    y = 1
    for r_index, row in enumerate(normalized):
        x = 1
        used = header_font if r_index == 0 else font
        if r_index == 0:
            draw.rectangle((0, y, width, y + row_heights[r_index]), fill=HEADER_BG)
        for col, text in enumerate(row):
            box = (x, y, x + natural[col], y + row_heights[r_index])
            draw.rectangle(box, outline=GRID_LINE)
            lines = wrapped[r_index][col]
            text_y = y + CELL_PAD_Y
            for line in lines:
                draw.text((x + CELL_PAD_X, text_y), line, fill=(0, 0, 0), font=used)
                text_y += line_height
            cells.append(
                {
                    "cell_id": f"cell_r{r_index}_c{col}",
                    "row": r_index,
                    "col": col,
                    "text": text,
                    "x0": x,
                    "y0": y,
                    "x1": x + natural[col],
                    "y1": y + row_heights[r_index],
                    "rowspan": 1,
                    "colspan": 1,
                }
            )
            x += natural[col] + 1
        y += row_heights[r_index] + 1
    return canvas, cells
