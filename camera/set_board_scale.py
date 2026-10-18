"""Record how big the printed board really is, from a ruler measurement.

    python camera/set_board_scale.py --bar-mm 94.6        # the 100 mm bar under the board
    python camera/set_board_scale.py --square-mm 23.65    # one square (better: 10 squares / 10)
    python camera/set_board_scale.py --scale 1.0          # printed correctly

Then re-solve the hand-eye samples with camera/01_handeye.py --resolve. Reprinting at "Actual size" is better.
"""

import argparse
import json

from board import SCALE_FILE, SQUARE_M


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bar-mm", type=float)
    group.add_argument("--square-mm", type=float)
    group.add_argument("--scale", type=float)
    args = parser.parse_args()
    scale = args.scale if args.scale else (args.bar_mm / 100.0 if args.bar_mm else args.square_mm / (SQUARE_M * 1000))
    if not 0.5 < scale < 1.5:
        parser.error(f"scale {scale:.3f} is implausible")
    SCALE_FILE.parent.mkdir(exist_ok=True)
    SCALE_FILE.write_text(json.dumps(dict(scale=scale, square_mm=scale * SQUARE_M * 1000), indent=1))
    print(f"board scale {scale:.4f} (square {scale * SQUARE_M * 1000:.2f} mm) saved to {SCALE_FILE}")


if __name__ == "__main__":
    main()
