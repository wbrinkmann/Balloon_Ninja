# This file uses the code from visualize_detector.py but adapts it so that a video can be inputted
# This is used to test the Kalman filter


import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # this is to let me run the sibling folders within the main folder inside VSCode
from main.detect_balloon import detect_balloons
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # I was having issues
import matplotlib.pyplot as plt
from Kalman_Filter import (
    predict,
    update,
    get_F_3d,
    get_Q_3d,
    get_H_3d,
    get_R_3d,
    predict_intercept,
)

# AI
# Estimate pixel-to-meter conversion helpers for Kalman filter
FIXED_DEPTH_Z = 1.5
FOCAL_LENGTH_PX = 600.0
Y_STRIKE_M = -0.45


def pixels_to_meters(u, v, w, h):
    x_m = ((u - w / 2.0) * FIXED_DEPTH_Z) / FOCAL_LENGTH_PX
    y_m = ((h / 2.0 - v) * FIXED_DEPTH_Z) / FOCAL_LENGTH_PX
    return np.array([x_m, y_m, FIXED_DEPTH_Z])


def meters_to_pixels(x_m, y_m, z_m, w, h):
    u = int(round((x_m * FOCAL_LENGTH_PX / z_m) + w / 2.0))
    v = int(round(h / 2.0 - (y_m * FOCAL_LENGTH_PX / z_m)))
    return (u, v)


def draw_metric_ruler_overlay(display, w, h, y_strike):
    overlay = display.copy()

    max_x_m = ((w / 2.0) * FIXED_DEPTH_Z) / FOCAL_LENGTH_PX
    max_y_m = ((h / 2.0) * FIXED_DEPTH_Z) / FOCAL_LENGTH_PX

    x_ticks = np.arange(-np.floor(max_x_m * 10) / 10.0, max_x_m + 0.05, 0.1)
    y_ticks = np.arange(-np.floor(max_y_m * 10) / 10.0, max_y_m + 0.05, 0.1)

    for x_val in x_ticks:
        u_tick, _ = meters_to_pixels(float(x_val), 0.0, FIXED_DEPTH_Z, w, h)
        if 0 <= u_tick < w:
            is_origin = abs(x_val) < 1e-6
            cv2.line(
                overlay,
                (u_tick, 0),
                (u_tick, h),
                (255, 255, 255) if is_origin else (160, 160, 160),
                2 if is_origin else 1,
            )
            cv2.line(display, (u_tick, 0), (u_tick, 12), (255, 255, 255), 2)
            if round(x_val * 10) % 2 == 0:
                cv2.putText(
                    display,
                    f"{x_val:+.1f}m",
                    (u_tick - 22, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

    for y_val in y_ticks:
        _, v_tick = meters_to_pixels(0.0, float(y_val), FIXED_DEPTH_Z, w, h)
        if 0 <= v_tick < h:
            is_origin = abs(y_val) < 1e-6
            cv2.line(
                overlay,
                (0, v_tick),
                (w, v_tick),
                (255, 255, 255) if is_origin else (160, 160, 160),
                2 if is_origin else 1,
            )
            cv2.line(display, (0, v_tick), (12, v_tick), (255, 255, 255), 2)
            if round(y_val * 10) % 2 == 0:
                cv2.putText(
                    display,
                    f"{y_val:+.1f}m",
                    (16, v_tick + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

    cv2.addWeighted(overlay, 0.30, display, 0.70, 0, display)

    _, strike_v = meters_to_pixels(0.0, y_strike, FIXED_DEPTH_Z, w, h)
    if 0 <= strike_v < h:
        cv2.line(display, (0, strike_v), (w, strike_v), (0, 255, 0), 2)
        cv2.putText(
            display,
            f"STRIKE PLANE (Y = {y_strike:+.2f}m)",
            (16, strike_v - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )


def draw_telemetry_hud(display, w, h, status, now, x_state, hit_pt, t_rem, t_abs):
    box_w, box_h = 370, 195
    x1, y1 = max(10, w - box_w - 15), 40
    x2, y2 = w - 15, y1 + box_h

    hud_overlay = display.copy()
    cv2.rectangle(hud_overlay, (x1, y1), (x2, y2), (15, 15, 15), -1)
    cv2.addWeighted(hud_overlay, 0.70, display, 0.30, 0, display)
    cv2.rectangle(display, (x1, y1), (x2, y2), (120, 120, 120), 1)

    lines = [f"Status:   {status} (t={now:.2f}s)"]
    if x_state is not None:
        vy_fps = x_state[4] / 0.3048
        lines.extend(
            [
                f"KF Pos:   ({x_state[0]:+.2f}, {x_state[1]:+.2f}) m",
                f"KF Vel Y: {x_state[4]:+.2f} m/s ({vy_fps:+.1f} ft/s)",
                f"KF Acc Y: {x_state[7]:+.2f} m/s^2",
            ]
        )
        if hit_pt is not None and t_rem is not None and t_abs is not None:
            lines.append(f"Strike X: {hit_pt[0]:+.3f} m")
            lines.append(f"Hit Time: in {t_rem:.2f}s (at t={t_abs:.2f}s)")
        else:
            lines.append("Strike:   PASSED / NONE")
    else:
        lines.append("Waiting for first balloon detection...")

    for idx, line in enumerate(lines):
        color = (
            (0, 255, 0) if "detected" in line and "not" not in line else (240, 240, 240)
        )
        cv2.putText(
            display,
            line,
            (x1 + 12, y1 + 26 + idx * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
        )

    cv2.putText(
        display,
        "Green O: Vision | Blue Dot: KF Est | Cyan: Path | Red X: Predicted Strike",
        (15, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )


# end of AI code


def main():
    # Select camera 0 is webcam
    source = "/home/wbrinkmann/ros2_ws/src/Balloon_Ninja/balloon_testing/Purple_Balloon_Falling_NoBlue.mov"
    camera = cv2.VideoCapture(source)
    # Error if video source cant be opened
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open video source: {source}")

    # Initialize Kalman Filter matrices, state, and history logs
    fps = camera.get(cv2.CAP_PROP_FPS)
    dt = 1.0 / fps if fps > 0 else 1.0 / 30.0
    w = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    F, Q, H, R = (
        get_F_3d(dt),
        get_Q_3d(dt, accel_var=2.0),
        get_H_3d(),
        get_R_3d(0.015**2, 0.03**2),
    )
    x = None
    P = np.diag([0.05, 0.05, 0.05, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    raw_log, filt_log = [], []

    out = cv2.VideoWriter(
        "kalman_output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 30.0,
        (w, h),
    )

    # Track what frame in
    frame_idx = 0

    # Reading frames and displaying detections
    try:
        while True:
            # Read next frame
            ok, frame = camera.read()
            if not ok:
                break
            now = frame_idx * dt  # Current elapsed video time

            # Draw on a copy so the original frame stays unchanged.
            display = frame.copy()

            # Add the overlay
            draw_metric_ruler_overlay(display, w, h, Y_STRIKE_M)

            # Create the detection list
            detection_list = detect_balloons(frame)

            if len(raw_log) == 0:  # Print diagnostics before first detection
                print(f"Frame shape: {frame.shape}, Detections: {detection_list}")

            # Draw a radius sized circle around each detection
            if detection_list:
                status = "balloon detected"
                for (u, v, radius), color in detection_list:
                    # Green outline around balloon
                    cv2.circle(
                        display, (round(u), round(v)), round(radius), (0, 255, 0), 2
                    )
                    # Red dot center
                    cv2.circle(display, (round(u), round(v)), 3, (0, 0, 255), -1)

            else:
                status = "balloon not detected"

            # # Draw a radius sized circle around each detection
            # if detection_list:
            #     status = "balloon not detected"
            #     for u, v, radius in detection_list:
            #         cv2.circle(
            #             display, (round(u), round(v)), round(radius), (0, 255, 0), 2
            #         )
            # else:
            #     status = "balloon not detected"

            # for detection in detection_list:
            #     u, v, radius = detection
            #     # Convert center to integer
            #     center = (round(u), round(v))
            #     # Draw a green outline around the ball
            #     cv2.circle(display, center, round(radius), (0, 255, 0), 2)
            #     # Create a detection status
            #     status = "ball detected"
            # else:
            #     status = "no ball detected"

            # AI: Run Kalman predict/update and draw blue estimate + red intercept crosshair
            if detection_list:
                (u, v, _), _ = max(detection_list, key=lambda d: d[0][2])
                z_meas = pixels_to_meters(u, v, w, h)
                if x is None:
                    x = np.array(
                        [z_meas[0], z_meas[1], z_meas[2], 0.0, 0.0, 0.0, 0.0, -4.0, 0.0]
                    )
                else:
                    x_pred, P_pred = predict(x, P, F, Q)
                    x, P = update(x_pred, P_pred, z_meas, H, R)
                raw_log.append(z_meas)
                filt_log.append(x[:3].copy())
            elif x is not None:
                x, P = predict(x, P, F, Q)
                raw_log.append([np.nan, np.nan, np.nan])
                filt_log.append(x[:3].copy())

            hit_pt, t_rem, t_abs = None, None, None  # Default values

            if x is not None:
                cv2.circle(
                    display,
                    meters_to_pixels(x[0], x[1], x[2], w, h),
                    8,
                    (255, 0, 0),
                    -1,
                )
                hit_pt, t_rem, t_abs, future_path = predict_intercept(
                    x, y_strike=Y_STRIKE_M, current_time=now
                )

                # Draw rolled-out future trajectory path as cyan dots - AI
                for pt in future_path[::3]:
                    fu, fv = meters_to_pixels(pt[0], pt[1], pt[2], w, h)
                    if 0 <= fu < w and 0 <= fv < h:
                        cv2.circle(display, (fu, fv), 2, (255, 255, 0), -1)

                if hit_pt is not None:
                    print(
                        f"Strike at ({hit_pt[0]:.2f}, {hit_pt[1]:.2f}) in {t_rem:.2f}s (t={t_abs:.2f}s)"
                    )
                    cv2.drawMarker(
                        display,
                        meters_to_pixels(hit_pt[0], hit_pt[1], hit_pt[2], w, h),
                        (0, 0, 255),
                        cv2.MARKER_CROSS,
                        20,
                        2,
                    )
                _, strike_v = meters_to_pixels(0, Y_STRIKE_M, FIXED_DEPTH_Z, w, h)
                # cv2.line(display, (0, strike_v), (w, strike_v), (0, 255, 0), 2)

            draw_telemetry_hud(display, w, h, status, now, x, hit_pt, t_rem, t_abs)

            # end of AI

            # Display status in top left
            # cv2.putText(
            #     display,
            #     status,
            #     (10, 30),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.7,
            #     (0, 255, 0),
            #     2,
            # )
            # Display the video
            # cv2.imshow("Video balloon detection", display)
            # # q: quit
            # key = cv2.waitKey(1) & 0xFF
            # if key == ord("q"):
            #     break

            out.write(display)

    finally:
        # Free camera and close
        camera.release()
        # cv2.destroyAllWindows()
        out.release()
        # height comparison plot
        if filt_log:
            raw_arr, filt_arr = np.array(raw_log), np.array(filt_log)
            plt.plot(raw_arr[:, 1], "r*", label="Detected Y (m)")
            plt.plot(filt_arr[:, 1], "b-", label="Kalman Filtered Y (m)")
            plt.axhline(Y_STRIKE_M, color="green", linestyle="--", label="Strike Plane")
            plt.legend()
            plt.savefig("kalman_plot.png")


if __name__ == "__main__":
    main()
