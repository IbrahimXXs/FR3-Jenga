#!/usr/bin/env python3
"""Print-ready ArUco stickers for the pushing tool (vector PDF).

Each sticker is a black ArUco square (default 30 mm) on a white square (default 35 mm, so a 2.5 mm white margin all
round). IDs 200-203 by default (the tower uses 0-107, the board 0-34 of another dictionary), one per tool face so the
tool's rotation about its axis is unambiguous. A short tick outside the top edge marks the marker's "up": stick the
sticker with that tick pointing toward the tool tip.

    python Markers/make_tool_markers.py
    python Markers/make_tool_markers.py --black-mm 30 --white-mm 35 --ids 200 201 202 203 --copies 2

PRINT AT 100 % / "Actual size" (never "fit to page"; both earlier prints came out at about 95 %) and measure the
100 mm bar under the stickers and one black square with a ruler or calipers. Tell the software the measured black size.
Dictionary DICT_5X5_250 (the same as the tower stickers).
"""

import argparse
from pathlib import Path

import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

BITS = 7  # 5 x 5 data bits plus a one-cell black border


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", type=int, nargs="+", default=[200, 201, 202, 203])
    parser.add_argument("--black-mm", type=float, default=30.0)
    parser.add_argument("--white-mm", type=float, default=35.0)
    parser.add_argument("--copies", type=int, default=2, help="rows of copies (spares for a mistake)")
    parser.add_argument("-o", "--output", default=str(Path(__file__).with_name("tool_markers_30mm.pdf")))
    args = parser.parse_args()
    if args.white_mm <= args.black_mm:
        parser.error("the white square must be larger than the black one")

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    cell = args.black_mm / BITS
    gap = 14.0  # mm between stickers
    cols = len(args.ids)
    width = cols * args.white_mm + (cols - 1) * gap
    page_w, page_h = A4[0] / mm, A4[1] / mm
    x0 = (page_w - width) / 2
    c = canvas.Canvas(args.output, pagesize=A4)
    c.setTitle("FR3-Jenga tool markers")
    c.scale(mm, mm)
    c.setFont("Helvetica", 3.4)
    c.drawString(x0, page_h - 18, f"Tool markers: black {args.black_mm:g} mm on white {args.white_mm:g} mm, DICT_5X5_250, IDs {args.ids}")
    c.drawString(x0, page_h - 23, "Print at 100 % (Actual size). Cut on the thin grey line, stick with the 'up' tick toward the tool tip.")
    for row in range(args.copies):
        top = page_h - 40 - row * (args.white_mm + gap + 6)
        for col, marker_id in enumerate(args.ids):
            left = x0 + col * (args.white_mm + gap)
            bottom = top - args.white_mm
            # cut line (thin grey) around the white square
            c.setStrokeGray(0.6)
            c.setLineWidth(0.12)
            c.rect(left, bottom, args.white_mm, args.white_mm, stroke=1, fill=0)
            img = cv2.aruco.generateImageMarker(dictionary, marker_id, BITS)
            ox = left + (args.white_mm - args.black_mm) / 2
            oy = bottom + (args.white_mm - args.black_mm) / 2
            c.setFillGray(0)
            for r in range(BITS):
                for k in range(BITS):
                    if img[r, k] == 0:
                        c.rect(ox + k * cell, oy + args.black_mm - (r + 1) * cell, cell, cell, stroke=0, fill=1)
            # "up" tick above the top edge, and the ID below
            c.setStrokeGray(0)
            c.setLineWidth(0.4)
            c.line(left + args.white_mm / 2, top + 0.8, left + args.white_mm / 2, top + 3.6)
            c.setFillGray(0)
            c.setFont("Helvetica", 3.4)
            c.drawCentredString(left + args.white_mm / 2, bottom - 4, f"ID {marker_id}")
    # 100 mm scale bar and a 30 mm check bar
    bar_y = 40
    c.setStrokeGray(0)
    c.setLineWidth(0.35)
    c.line(x0, bar_y, x0 + 100, bar_y)
    for t in range(0, 101, 10):
        c.line(x0 + t, bar_y - (1.6 if t % 50 == 0 else 1.0), x0 + t, bar_y + (1.6 if t % 50 == 0 else 1.0))
    c.setFont("Helvetica", 3.2)
    c.drawString(x0, bar_y - 6, "100 mm bar: measure it with a ruler. If it is not 100 mm, the printer scaled the page; print again at Actual size.")
    c.drawString(x0, bar_y - 11, f"Then measure one black square (should be {args.black_mm:g} mm) and tell me the number.")
    c.showPage()
    c.save()
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
