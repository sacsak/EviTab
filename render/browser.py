"""Browser grid projection adapted from the authors' canonical_v1 and plain_sheet_v1."""

from contextlib import contextmanager
from io import BytesIO

from PIL import Image

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><style>
html, body {margin:0;padding:0;background:white;color:black}
table {border-collapse:collapse;table-layout:auto;font-family:Arial,sans-serif;
       font-weight:normal;font-style:normal}
table, th, td {background:white;color:black}
th, td {border:1px solid black;padding:8px;text-align:center}
th {font-weight:bold}
</style><body><table></table></body></html>"""
LAYOUT = """async grid => {
 const t = document.querySelector('table');
 t.replaceChildren();
 const head = t.createTHead(), body = t.createTBody();
 grid.forEach((row, i) => {
  const tr = (i ? body : head).insertRow();
  row.forEach((val, j) => {
   const el = document.createElement(i ? 'td' : 'th');
   el.id = 'cell_r' + i + '_c' + j;
   el.textContent = val;
   tr.appendChild(el);
  });
 });
 t.getBoundingClientRect(); await document.fonts.ready;
 return [t.scrollWidth, t.scrollHeight];
}"""
BOXES = """() => {
 const t = document.querySelector('table'), b = t.getBoundingClientRect();
 const cells = [...t.rows].flatMap((r, i)=>[...r.cells].map((el,j)=>{
   const q = el.getBoundingClientRect();
   return {cell_id:el.id,row:i,col:j,x0:q.left,y0:q.top,x1:q.right,y1:q.bottom};
 }));
 return [Math.ceil(b.width),Math.ceil(b.height),cells];
}"""


@contextmanager
def browser(executable):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        chrome = p.chromium.launch(executable_path=executable, headless=True)
        try:
            page = chrome.new_page(viewport={"width": 1720, "height": 1080}, device_scale_factor=1)
            page.route("**/*", lambda route: route.abort())
            page.set_content(PAGE)
            yield page, chrome.version
        finally:
            chrome.close()


def draw_grid(grid, page, width=None):
    cols = max(map(len, grid))
    grid = [r + [""] * (cols - len(r)) for r in grid]
    page.set_viewport_size({"width": 1720, "height": 1080})
    w, h = page.evaluate(LAYOUT, grid)
    page.set_viewport_size(
        {"width": width or max(320, min(8000, w + 32)), "height": max(200, min(8000, h + 32))}
    )
    w, h, cells = page.evaluate(BOXES)
    if max(w, h) > 16000 or w * h > 50000000 or len(cells) != cols * len(grid):
        raise ValueError("Invalid table size")
    b = page.screenshot(clip={"x": 0, "y": 0, "width": w, "height": h}, full_page=True)
    im = Image.open(BytesIO(b)).convert("RGBA")
    if im.size != (w, h):
        raise ValueError("Cropped table")
    return im, cells
