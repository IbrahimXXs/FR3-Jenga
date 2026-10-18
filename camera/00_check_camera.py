"""Check the D405 and the calibration board. Needs no robot.

    python camera/00_check_camera.py            # live window: board corners, distance, reprojection error; q quits
    python camera/00_check_camera.py --list     # just list connected RealSense devices

The board is found well when the reprojection error is under ~0.5 px with most of the 54 inner corners.
"""

import argparse

import cv2
import numpy as np

from board import BoardDetector
from hardware import D405


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    cam = D405(args.width, args.height)
    print(f"{cam.name} serial {cam.serial} firmware {cam.firmware} on USB {cam.usb}, {cam.fps} fps")
    if not cam.usb.startswith("3"):
        print("WARNING: not on USB 3; use the supplied USB-C cable in a blue USB 3 port")
    print(f"colour {cam.width}x{cam.height}  fx {cam.K[0, 0]:.1f} fy {cam.K[1, 1]:.1f} cx {cam.K[0, 2]:.1f} cy {cam.K[1, 2]:.1f}  dist {np.round(cam.dist, 4)}")
    if args.list:
        return
    detector = BoardDetector(cam.K, cam.dist)
    try:
        while True:
            frame = cam.read()
            result = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if result is None:
                text, color = "board not found", (0, 0, 255)
            else:
                T, rms, n, corners, ids = result
                cv2.aruco.drawDetectedCornersCharuco(frame, corners, None, (0, 255, 0))
                text, color = f"corners {n}/54  distance {T[2, 3] * 100:.1f} cm  reproj {rms:.2f} px", (0, 255, 0)
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.imshow("D405 board check (q quits)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cam.close()


if __name__ == "__main__":
    main()
