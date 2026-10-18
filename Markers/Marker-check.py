
#!/usr/bin/env python3

import cv2
import numpy as np
import pyrealsense2 as rs


# ============================================================
# Configuration
# ============================================================

WIDTH = 1280
HEIGHT = 720
FPS = 30

TARGET_ID = 0
MARKER_SIZE_M = 0.020  # Actual black marker square: 20 mm

ARUCO_DICT = cv2.aruco.DICT_5X5_250


# ============================================================
# Main
# ============================================================

def main():
    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color,
        WIDTH,
        HEIGHT,
        rs.format.bgr8,
        FPS
    )

    started = False

    try:
        # ----------------------------------------------------
        # Start D405
        # ----------------------------------------------------

        print("Starting Intel RealSense D405...")
        profile = pipeline.start(config)
        started = True

        # Get factory intrinsics for the active color stream.
        color_profile = profile.get_stream(
            rs.stream.color
        ).as_video_stream_profile()

        intr = color_profile.get_intrinsics()

        camera_matrix = np.array(
            [
                [intr.fx, 0.0, intr.ppx],
                [0.0, intr.fy, intr.ppy],
                [0.0, 0.0, 1.0]
            ],
            dtype=np.float64
        )

        # RealSense uses different distortion models.
        # Direct OpenCV coefficients are appropriate only when
        # their distortion convention matches the camera model.
        supported_models = (
            rs.distortion.none,
            rs.distortion.brown_conrady,
        )

        if intr.model in supported_models:
            dist_coeffs = np.asarray(
                intr.coeffs, dtype=np.float64
            ).reshape(-1, 1)
        else:
            # Use RealSense's projection model to undistort the
            # image before pose estimation for other models.
            # The image is rectified below and zero distortion
            # is used for solvePnP on that rectified image.
            dist_coeffs = np.zeros((5, 1), dtype=np.float64)

        print("\n========== D405 COLOR INTRINSICS ==========")
        print(f"Resolution: {intr.width} x {intr.height}")
        print(f"fx: {intr.fx:.4f}")
        print(f"fy: {intr.fy:.4f}")
        print(f"cx: {intr.ppx:.4f}")
        print(f"cy: {intr.ppy:.4f}")
        print(f"Distortion model: {intr.model}")
        print(f"Coefficients: {intr.coeffs}")
        print("\nCamera matrix:")
        print(camera_matrix)
        print("===========================================\n")

        # ----------------------------------------------------
        # ArUco detector
        # ----------------------------------------------------

        dictionary = cv2.aruco.getPredefinedDictionary(
            ARUCO_DICT
        )

        parameters = cv2.aruco.DetectorParameters()

        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(
                dictionary, parameters
            )

            def detect_markers(frame):
                return detector.detectMarkers(frame)

        else:
            # Compatibility with older OpenCV versions.
            def detect_markers(frame):
                return cv2.aruco.detectMarkers(
                    frame,
                    dictionary,
                    parameters=parameters
                )

        # ----------------------------------------------------
        # Marker model for solvePnP
        # ----------------------------------------------------

        half = MARKER_SIZE_M / 2.0

        # Required corner order for SOLVEPNP_IPPE_SQUARE:
        # top-left, top-right, bottom-right, bottom-left.
        object_points = np.array(
            [
                [-half,  half, 0.0],
                [ half,  half, 0.0],
                [ half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32
        )

        print(f"Target marker ID: {TARGET_ID}")
        print(f"Marker size: {MARKER_SIZE_M * 1000:.1f} mm")
        print("Press Q or ESC to exit.\n")

        # ----------------------------------------------------
        # Live detection
        # ----------------------------------------------------

        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            display = frame.copy()

            corners, ids, rejected = detect_markers(frame)

            found_target = False

            if ids is not None:
                cv2.aruco.drawDetectedMarkers(
                    display, corners, ids
                )

                for index, marker_id in enumerate(ids.flatten()):
                    if int(marker_id) != TARGET_ID:
                        continue

                    found_target = True

                    # Four detected 2D image corners.
                    image_points = corners[index].reshape(
                        4, 2
                    ).astype(np.float32)

                    # ------------------------------------------------
                    # Estimate pose with solvePnP
                    # ------------------------------------------------

                    success, rvec, tvec = cv2.solvePnP(
                        object_points,
                        image_points,
                        camera_matrix,
                        dist_coeffs,
                        flags=cv2.SOLVEPNP_IPPE_SQUARE
                    )

                    if not success:
                        cv2.putText(
                            display,
                            "ID 0 found, pose estimation failed",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 0, 255),
                            2
                        )
                        continue

                    # Convert outputs to plain Python floats.
                    rvec = np.asarray(rvec, dtype=float).reshape(3, 1)
                    tvec = np.asarray(tvec, dtype=float).reshape(3)

                    x = float(tvec[0]) * 1000.0
                    y = float(tvec[1]) * 1000.0
                    z = float(tvec[2]) * 1000.0

                    distance = float(np.linalg.norm(tvec)) * 1000.0

                    # Draw coordinate axes on the marker.
                    cv2.drawFrameAxes(
                        display,
                        camera_matrix,
                        dist_coeffs,
                        rvec,
                        tvec.reshape(3, 1),
                        MARKER_SIZE_M * 0.5
                    )

                    # Draw a visible center point.
                    center = np.mean(
                        image_points, axis=0
                    ).astype(int)

                    cv2.circle(
                        display,
                        tuple(center),
                        5,
                        (0, 255, 0),
                        -1
                    )

                    # Overlay position and distance.
                    text1 = (
                        f"ID {TARGET_ID} | "
                        f"X={x:.1f} Y={y:.1f} Z={z:.1f} mm"
                    )

                    text2 = f"Distance: {distance:.1f} mm"

                    cv2.putText(
                        display,
                        text1,
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        display,
                        text2,
                        (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2
                    )

                    break

            if not found_target:
                cv2.putText(
                    display,
                    "Waiting for ArUco ID 0...",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "Intel RealSense D405 - ArUco ID 0",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise

    finally:
        if started:
            pipeline.stop()

        cv2.destroyAllWindows()
        print("D405 stopped.")


if __name__ == "__main__":
    main()