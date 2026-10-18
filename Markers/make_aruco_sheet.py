#!/usr/bin/env python3
"""
Print-ready ArUco sticker sheets (vector PDF) for the Jenga tower project.

Every marker gets its own cut cell the size of the block face (default 50 x 30 mm)
with the marker centred in it, a tiny ID label beside it, and four small dots at
the middle of the cell's edges.  Cut along the lines that join the dots (a paper
guillotine works because the dots of neighbouring cells line up) and each sticker
ends up exactly the size of the block face.

Marker ID numbering: markers 2k and 2k+1 belong to block k+1 ("A" and "B" ends),
so with --first-id 0:  block 1 -> IDs 0,1 ; block 2 -> IDs 2,3 ; ... block 54 -> 106,107.

Usage examples
    python make_aruco_sheet.py                          # 108 markers, 25 mm, A4
    python make_aruco_sheet.py --marker-size 26 --count 108
    python make_aruco_sheet.py --dict 4x4_250 --first-id 1 -o my_markers.pdf

Requires:  pip install opencv-contrib-python reportlab
Print at 100 % / "Actual size" (NOT "fit to page") and check the 50 mm scale bar
in the footer with a ruler.
"""
import argparse
import math
import sys

import cv2
from cv2 import aruco
from reportlab.lib import pagesizes
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

PAPERS = {"A4": pagesizes.A4, "A3": pagesizes.A3, "LETTER": pagesizes.letter}


# --------------------------------------------------------------------------- #
# ArUco helpers
# --------------------------------------------------------------------------- #
def get_dictionary(name):
    key = name.upper().replace("-", "_")
    if not key.startswith("DICT_"):
        key = "DICT_" + key
    if not hasattr(aruco, key):
        options = sorted(k for k in dir(aruco) if k.startswith("DICT_"))
        sys.exit(f"Unknown dictionary '{name}'. Options: {', '.join(options)}")
    return aruco.getPredefinedDictionary(getattr(aruco, key)), key


def marker_cells(dictionary, marker_id):
    """(n+2)x(n+2) boolean grid, True = black, including the 1-cell black border."""
    n = dictionary.markerSize
    side = n + 2
    if hasattr(aruco, "generateImageMarker"):          # OpenCV >= 4.7
        img = aruco.generateImageMarker(dictionary, marker_id, side, borderBits=1)
    else:                                              # older OpenCV
        img = aruco.drawMarker(dictionary, marker_id, side, borderBits=1)
    return img < 128


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def best_layout(page_w, page_h, margin, fw, fh):
    """Pick the cell orientation (as-is or rotated 90 deg) that fits more per page."""
    usable_w, usable_h = page_w - 2 * margin, page_h - 2 * margin
    best = None
    for rotated, (cw, ch) in ((False, (fw, fh)), (True, (fh, fw))):
        cols = int(usable_w / cw + 1e-6)
        rows = int(usable_h / ch + 1e-6)
        if best is None or cols * rows > best["cols"] * best["rows"]:
            best = dict(cols=cols, rows=rows, cell_w=cw, cell_h=ch, rotated=rotated)
    return best


# --------------------------------------------------------------------------- #
# Drawing (all geometry in millimetres; the canvas is scaled by mm per page)
# --------------------------------------------------------------------------- #
def draw_face(c, cells, fw, fh, msize, dot_d, label):
    """Draw one sticker centred on the origin, in the block-face frame (fw x fh)."""
    n = cells.shape[0]
    s = msize / n
    c.setFillGray(0)

    # marker: one path per marker, horizontal runs merged -> no hairline seams
    p = c.beginPath()
    for r in range(n):
        k = 0
        while k < n:
            if cells[r, k]:
                j = k
                while j < n and cells[r, j]:
                    j += 1
                p.rect(-msize / 2 + k * s, msize / 2 - (r + 1) * s, (j - k) * s, s)
                k = j
            else:
                k += 1
    c.drawPath(p, stroke=0, fill=1)

    # cut-guide dots at the middle of the four cell edges
    for dx, dy in ((fw / 2, 0), (-fw / 2, 0), (0, fh / 2), (0, -fh / 2)):
        c.circle(dx, dy, dot_d / 2, stroke=0, fill=1)

    # small label in the free band beside / below the marker
    if label:
        line1, line2 = label
        free_x, free_y = (fw - msize) / 2, (fh - msize) / 2
        c.setFont("Helvetica", 5.5 / mm)
        if free_x >= 8:                      # room on the right
            tx = (msize / 2 + fw / 2) / 2
            c.drawCentredString(tx, 0.9, line1)
            c.drawCentredString(tx, -2.1, line2)
        elif free_y >= 6:                    # room underneath
            ty = -(msize / 2 + fh / 2) / 2
            c.drawCentredString(0, ty + 0.4, f"{line1}  {line2}")


def draw_footer(c, page_w, margin, text):
    c.setFillGray(0)
    c.setFont("Helvetica", 6.5 / mm)
    c.drawString(margin, 5.5, text)
    # 50 mm scale bar to verify the printer did not rescale the page
    x1 = page_w - margin
    x0 = x1 - 50
    c.setLineWidth(0.25)
    c.line(x0, 6.5, x1, 6.5)
    c.line(x0, 5.5, x0, 7.5)
    c.line(x1, 5.5, x1, 7.5)
    c.drawCentredString((x0 + x1) / 2, 3.2, "this bar must measure 50 mm")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_face(text):
    try:
        w, h = (float(v) for v in text.lower().replace("×", "x").split("x"))
        return w, h
    except ValueError:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT in mm, e.g. 50x30")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=108, help="number of markers (default 108 = 54 blocks x 2)")
    ap.add_argument("--marker-size", type=float, default=25.0, help="outer size of the black marker square, mm (default 25)")
    ap.add_argument("--face", type=parse_face, default=(50.0, 30.0), help="block face / cut cell, WxH mm (default 50x30)")
    ap.add_argument("--dict", default="5X5_250", help="ArUco dictionary (default 5X5_250)")
    ap.add_argument("--first-id", type=int, default=0, help="ID of the first marker (default 0)")
    ap.add_argument("--paper", default="A4", choices=sorted(PAPERS), help="paper size (default A4)")
    ap.add_argument("--margin", type=float, default=10.0, help="page margin, mm (default 10)")
    ap.add_argument("--dot-diameter", type=float, default=1.0, help="cut-guide dot diameter, mm (default 1)")
    ap.add_argument("--no-labels", action="store_true", help="omit the small ID / block label")
    ap.add_argument("-o", "--output", default="aruco_markers.pdf")
    a = ap.parse_args()

    fw, fh = a.face
    if a.marker_size > min(fw, fh):
        sys.exit(f"Marker ({a.marker_size} mm) does not fit on a {fw:g} x {fh:g} mm face.")
    if (min(fw, fh) - a.marker_size) / 2 < a.dot_diameter:
        print("Warning: the white border around the marker is thinner than the dots; "
              "reduce --marker-size or --dot-diameter.", file=sys.stderr)

    dictionary, dict_name = get_dictionary(a.dict)
    capacity = dictionary.bytesList.shape[0]
    last_id = a.first_id + a.count - 1
    if a.first_id < 0 or last_id >= capacity:
        sys.exit(f"{dict_name} only has IDs 0..{capacity - 1}; you asked for {a.first_id}..{last_id}.")

    page_w, page_h = (v / mm for v in PAPERS[a.paper])
    lay = best_layout(page_w, page_h, a.margin, fw, fh)
    per_page = lay["cols"] * lay["rows"]
    if per_page == 0:
        sys.exit("The face does not fit on the page with this margin.")
    pages = math.ceil(a.count / per_page)

    c = canvas.Canvas(a.output, pagesize=PAPERS[a.paper])
    c.setTitle(f"ArUco markers {dict_name} ids {a.first_id}-{last_id}")

    ids = list(range(a.first_id, last_id + 1))
    x0 = (page_w - lay["cols"] * lay["cell_w"]) / 2
    y_top = (page_h + lay["rows"] * lay["cell_h"]) / 2

    for pg in range(pages):
        chunk = ids[pg * per_page:(pg + 1) * per_page]
        c.saveState()
        c.scale(mm, mm)
        for i, mid in enumerate(chunk):
            row, col = divmod(i, lay["cols"])
            cx = x0 + (col + 0.5) * lay["cell_w"]
            cy = y_top - (row + 0.5) * lay["cell_h"]
            rel = mid - a.first_id
            label = None if a.no_labels else (f"ID {mid}", f"B{rel // 2 + 1}-{'AB'[rel % 2]}")
            c.saveState()
            c.translate(cx, cy)
            if lay["rotated"]:
                c.rotate(90)          # keep the sticker upright relative to the block face
            draw_face(c, marker_cells(dictionary, mid), fw, fh, a.marker_size, a.dot_diameter, label)
            c.restoreState()
        draw_footer(c, page_w, a.margin,
                    f"{dict_name} | IDs {chunk[0]}-{chunk[-1]} | page {pg + 1}/{pages} | print at 100 %")
        c.restoreState()
        c.showPage()
    c.save()

    print(f"{a.count} markers ({dict_name}, IDs {a.first_id}-{last_id}), {a.marker_size:g} mm on a "
          f"{fw:g}x{fh:g} mm face")
    print(f"{a.paper}: {lay['cols']} x {lay['rows']} = {per_page} per page"
          f"{' (cells rotated 90 deg to fit more)' if lay['rotated'] else ''} -> {pages} page(s)")
    print(f"Wrote {a.output}")


if __name__ == "__main__":
    main()
