"""Write the printable A4 ChArUco calibration board (vector PDF + PNG preview).

    python camera/make_board.py            # -> camera/calibration_board_A4.pdf

Print at 100 % / "Actual size" (never "fit to page") on plain paper, glue it flat on something stiff
(foam board, a clipboard, a tile), then measure the 100 mm scale bar printed under the board with a
ruler. Anything outside 99.5-100.5 mm means the printer scaled it: print again.
"""

import argparse
from pathlib import Path

import cv2
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from board import MARKER_M, SQUARE_M, SQUARES_X, SQUARES_Y, make_board

PX_PER_SQUARE = 50  # 0.5 mm per pixel; marker cells land on whole pixels (6 px each)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", default=str(Path(__file__).with_name("calibration_board_A4.pdf")))
    out = Path(parser.parse_args().output)

    board = make_board(scale=1.0)
    img = board.generateImage((SQUARES_X * PX_PER_SQUARE, SQUARES_Y * PX_PER_SQUARE), marginSize=0, borderBits=1)
    cv2.imwrite(str(out.with_suffix(".png")), cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255))

    sq, mk = SQUARE_M * 1000, MARKER_M * 1000
    cell = mk / 6
    page_w, page_h = landscape(A4)
    board_w, board_h = SQUARES_X * sq, SQUARES_Y * sq
    x0, y0 = (page_w / mm - board_w) / 2, (page_h / mm - board_h) / 2 + 8  # board lower-left corner on the page [mm]

    c = canvas.Canvas(str(out), pagesize=landscape(A4))
    c.setTitle("FR3-Jenga ChArUco calibration board")
    c.scale(mm, mm)
    c.setFillGray(0)
    c.setStrokeGray(0)
    pad = (sq - mk) / 2
    for j in range(SQUARES_Y):
        for i in range(SQUARES_X):
            px, py = i * PX_PER_SQUARE, j * PX_PER_SQUARE
            left, bottom = x0 + i * sq, y0 + (SQUARES_Y - 1 - j) * sq
            if img[py + 1, px + 1] == 0:  # black chess square
                c.rect(left, bottom, sq, sq, stroke=0, fill=1)
                continue
            for r in range(6):  # marker cells, read straight from the OpenCV rendering
                for k in range(6):
                    sample = img[py + int(pad * 2) + r * 6 + 3, px + int(pad * 2) + k * 6 + 3]
                    if sample == 0:
                        c.rect(left + pad + k * cell, bottom + sq - pad - (r + 1) * cell, cell, cell, stroke=0, fill=1)
    c.setLineWidth(0.15)
    c.rect(x0, y0, board_w, board_h, stroke=1, fill=0)

    bar_y = y0 - 9  # 100 mm scale bar
    c.setLineWidth(0.35)
    c.line(x0, bar_y, x0 + 100, bar_y)
    for t in range(0, 101, 10):
        c.line(x0 + t, bar_y - (1.6 if t % 50 == 0 else 1.0), x0 + t, bar_y + (1.6 if t % 50 == 0 else 1.0))
    c.setFont("Helvetica", 3.2)
    c.drawString(x0, bar_y - 5, "100 mm - measure me; print at 100 % / Actual size (not fit-to-page)")
    c.drawRightString(x0 + board_w, bar_y - 5,
                      f"ChArUco {SQUARES_X}x{SQUARES_Y}, square {sq:g} mm, marker {mk:g} mm, DICT_4X4_50 - FR3-Jenga")
    c.drawString(x0, y0 + board_h + 3, "origin (0,0) = this corner; x right, y down; top edge of the page")
    c.showPage()
    c.save()
    print(f"wrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
