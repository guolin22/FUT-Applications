"""
Interactive carotid artery vessel-wall boundary detection and real-time diameter
waveform tracking from B-mode ultrasound image sequences.

Core workflow:
    1. Interactive indicator alignment (left-drag to translate, mouse wheel to rotate).
    2. Rotated rectangular ROI mean filtering along the indicator line.
    3. Dual-wall peak detection using scipy.signal.find_peaks (distance & prominence).
    4. Real-time diameter waveform plotting (PyQt5 + pyqtgraph) and MATLAB (.mat) export.

Controls (when the OpenCV window is focused):
    - Left mouse drag : Move indicator center
    - Mouse wheel     : Rotate indicator angle (+/- 1 deg)
    - Spacebar        : Save current waveform buffer to ./outputs/*.mat
    - Enter           : Export current frame intensity profile & detected peaks (.mat)
    - 'q' or Esc      : Quit

Note:
    Proprietary hardware streaming interfaces (S-Sharp Prodigy PSRT SDK) have been
    removed. Feed grayscale B-mode frames from any real-time stream or offline image
    sequence into `VesselDiameterTracker.process_frame()`.
"""

import glob
import math
import os
import time

import cv2
import numpy as np
import pyqtgraph as pg
from PyQt5 import QtWidgets
from scipy.io import savemat
from scipy.signal import find_peaks


def get_line_points(center, angle_deg, length):
    """Compute the two endpoints of a line segment given center, angle, and length."""
    rad = math.radians(angle_deg)
    dx = math.cos(rad) * length / 2.0
    dy = math.sin(rad) * length / 2.0
    pt1 = (int(center[0] - dx), int(center[1] - dy))
    pt2 = (int(center[0] + dx), int(center[1] + dy))
    return pt1, pt2


def draw_dashed_line(img, pt1, pt2, color, thickness=1, dash_length=5):
    """Draw a dashed line between pt1 and pt2 on an OpenCV image."""
    dist = math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
    dashes = max(1, int(dist // dash_length))
    for i in range(0, dashes, 2):
        start = (
            int(pt1[0] + (pt2[0] - pt1[0]) * i / dashes),
            int(pt1[1] + (pt2[1] - pt1[1]) * i / dashes),
        )
        end = (
            int(pt1[0] + (pt2[0] - pt1[0]) * (i + 1) / dashes),
            int(pt1[1] + (pt2[1] - pt1[1]) * (i + 1) / dashes),
        )
        cv2.line(img, start, end, color, thickness)


def get_full_line_points(center, angle_deg, img_shape):
    """Rasterize all pixel coordinates along a line spanning the entire image."""
    h, w = img_shape[:2]
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)
    big_len = max(h, w) * 2
    p1 = (center[0] - dx * big_len, center[1] - dy * big_len)
    p2 = (center[0] + dx * big_len, center[1] + dy * big_len)

    line_img = np.zeros((h, w), dtype=np.uint8)
    cv2.line(
        line_img,
        (int(p1[0]), int(p1[1])),
        (int(p2[0]), int(p2[1])),
        255,
        1,
    )
    ys, xs = np.where(line_img > 0)
    return list(zip(xs.tolist(), ys.tolist()))


class VesselDiameterTracker:
    """Interactive vessel-wall boundary detector and real-time waveform plotter."""

    def __init__(
        self,
        window_name="Carotid Artery Diameter Tracking",
        buffer_len=400,
        output_dir="./outputs",
        pixel_spacing_mm=None,
    ):
        self.window_name = window_name
        self.buffer_len = buffer_len
        self.output_dir = output_dir
        self.pixel_spacing_mm = pixel_spacing_mm  # Optional mm/pixel calibration factor

        # Indicator state
        self.center = None
        self.angle = 90  # Default vertical orientation (degrees)
        self.line_length = 50
        self.marker_len = 20
        self.step_size = 1
        self.dragging = False

        # Tracking state
        self.distance_px = 0.0
        self.start_time = time.time()
        self.data_time = np.zeros(self.buffer_len, dtype=np.float64)
        self.data_diameter = np.zeros(self.buffer_len, dtype=np.float64)
        self.save_debug_next = False

        # Initialize OpenCV interactive window and parameter trackbars
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(self.window_name, 100, 100)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        cv2.createTrackbar("Win Width", self.window_name, 51, 200, lambda _: None)
        cv2.createTrackbar("Win Height", self.window_name, 5, 100, lambda _: None)
        cv2.createTrackbar("Min Dist", self.window_name, 80, 200, lambda _: None)
        cv2.createTrackbar("Prominence", self.window_name, 15, 200, lambda _: None)

        # Initialize PyQt5 + pyqtgraph real-time waveform window
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.win = pg.GraphicsLayoutWidget(show=True, title="Real-time Vessel Diameter Waveform")
        self.win.resize(600, 400)
        self.win.setAntialiasing(True)

        self.plot = self.win.addPlot(title="Real-time Vessel Diameter Waveform")
        y_unit = "mm" if self.pixel_spacing_mm is not None else "pixels"
        self.plot.setLabel("left", "Vessel Diameter", units=y_unit)
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.showGrid(x=True, y=True)
        self.plot.setYRange(90, 120)
        self.curve = self.plot.plot(pen=pg.mkPen(color="r", width=2, cosmetic=True))

    def _mouse_callback(self, event, x, y, flags, param):
        if self.center is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if math.hypot(x - self.center[0], y - self.center[1]) < 10:
                self.dragging = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.dragging:
                self.center = (x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.angle = (self.angle + (1 if flags > 0 else -1)) % 360

    def _get_trackbar_params(self):
        win_width = max(1, cv2.getTrackbarPos("Win Width", self.window_name) | 1)
        win_height = max(1, cv2.getTrackbarPos("Win Height", self.window_name) | 1)
        min_dist = max(1, cv2.getTrackbarPos("Min Dist", self.window_name))
        prominence = max(1, cv2.getTrackbarPos("Prominence", self.window_name))
        return win_width, win_height, min_dist, prominence

    def save_waveform(self):
        """Save the current time-diameter waveform buffer to a MATLAB .mat file."""
        os.makedirs(self.output_dir, exist_ok=True)
        timestamp_str = time.strftime("waveform_%Y%m%d_%H%M%S", time.localtime())
        file_path = os.path.join(self.output_dir, f"{timestamp_str}.mat")
        savemat(
            file_path,
            {
                "time_s": self.data_time,
                "diameter": self.data_diameter,
            },
        )
        print(f"Waveform saved to: {file_path}")

    def process_frame(self, frame, timestamp=None):
        """
        Process a single B-mode ultrasound frame (2D grayscale or 3-channel BGR).

        Args:
            frame (np.ndarray): Input B-mode ultrasound image.
            timestamp (float, optional): Frame timestamp in seconds. Defaults to elapsed wall time.

        Returns:
            tuple: (diameter_value, should_continue)
        """
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            vis_img = frame.copy()
        else:
            gray = frame.astype(np.uint8)
            vis_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        if self.center is None:
            h, w = gray.shape[:2]
            self.center = (w // 2, h // 2)

        win_width, win_height, min_dist, prominence = self._get_trackbar_params()

        # Draw semi-transparent alignment indicator
        overlay = vis_img.copy()
        pt1, pt2 = get_line_points(self.center, self.angle, self.line_length)
        draw_dashed_line(overlay, pt1, pt2, (0, 0, 255), 2)

        rad_perp = math.radians(self.angle + 90)
        dxp = math.cos(rad_perp) * self.marker_len / 2.0
        dyp = math.sin(rad_perp) * self.marker_len / 2.0
        c1 = (int(self.center[0] - dxp), int(self.center[1] - dyp))
        c2 = (int(self.center[0] + dxp), int(self.center[1] + dyp))
        cv2.line(overlay, c1, c2, (0, 0, 255), 2)

        for pt in (pt1, pt2):
            p1m = (int(pt[0] - dxp), int(pt[1] - dyp))
            p2m = (int(pt[0] + dxp), int(pt[1] + dyp))
            cv2.line(overlay, p1m, p2m, (0, 0, 255), 2)

        vis_img = cv2.addWeighted(overlay, 0.5, vis_img, 0.5, 0)

        # Extract rotated rectangular ROI mean intensity profile along the indicator line
        line_points = get_full_line_points(self.center, self.angle, gray.shape)
        if len(line_points) > 0:
            sampled_points = line_points[:: self.step_size]
            gray_means = []

            roi_angle = self.angle - 90  # Align Win Width along vessel wall, Win Height along indicator
            for x, y in sampled_points:
                M = cv2.getRotationMatrix2D((float(x), float(y)), roi_angle, 1.0)
                M[0, 2] += (win_width / 2.0) - x
                M[1, 2] += (win_height / 2.0) - y
                roi = cv2.warpAffine(
                    gray,
                    M,
                    (win_width, win_height),
                    borderMode=cv2.BORDER_REPLICATE,
                )
                gray_means.append(float(np.mean(roi)))

            peaks, _ = find_peaks(gray_means, distance=min_dist, prominence=prominence)

            if self.save_debug_next:
                os.makedirs(self.output_dir, exist_ok=True)
                debug_path = os.path.join(self.output_dir, "peaks_gray_means.mat")
                savemat(debug_path, {"peaks": peaks, "gray_means": np.array(gray_means)})
                print(f"Debug intensity profile saved to: {debug_path}")
                self.save_debug_next = False

            center_idx = int(
                np.argmin([math.hypot(p[0] - self.center[0], p[1] - self.center[1]) for p in sampled_points])
            )

            if len(peaks) >= 2:
                left_peaks = peaks[peaks < center_idx]
                right_peaks = peaks[peaks > center_idx]

                if len(left_peaks) > 0 and len(right_peaks) > 0:
                    nearest_left = left_peaks[np.argmin(center_idx - left_peaks)]
                    nearest_right = right_peaks[np.argmin(right_peaks - center_idx)]

                    left_coord = sampled_points[nearest_left]
                    right_coord = sampled_points[nearest_right]

                    self.distance_px = math.dist(left_coord, right_coord)
                    diameter_val = (
                        self.distance_px * self.pixel_spacing_mm
                        if self.pixel_spacing_mm is not None
                        else self.distance_px
                    )
                    current_t = (time.time() - self.start_time) if timestamp is None else timestamp

                    self.data_time[:-1] = self.data_time[1:]
                    self.data_diameter[:-1] = self.data_diameter[1:]
                    self.data_time[-1] = current_t
                    self.data_diameter[-1] = diameter_val

                    # Visualize detected vessel walls and averaging windows
                    rect_overlay = vis_img.copy()
                    box_left = np.int32(
                        cv2.boxPoints(
                            ((float(left_coord[0]), float(left_coord[1])), (win_width, win_height), roi_angle))
                    )
                    box_right = np.int32(
                        cv2.boxPoints(
                            ((float(right_coord[0]), float(right_coord[1])), (win_width, win_height), roi_angle))
                    )
                    cv2.fillPoly(rect_overlay, [box_left, box_right], (0, 255, 0))
                    vis_img = cv2.addWeighted(rect_overlay, 0.4, vis_img, 0.6, 0)

                    cv2.circle(vis_img, left_coord, 4, (0, 255, 255), -1)
                    cv2.circle(vis_img, right_coord, 4, (0, 255, 255), -1)

            display_val = (
                self.distance_px * self.pixel_spacing_mm
                if self.pixel_spacing_mm is not None
                else self.distance_px
            )
            unit_str = "mm" if self.pixel_spacing_mm is not None else "px"
            cv2.putText(
                vis_img,
                f"Center: {self.center}, Angle: {self.angle} deg, Diameter: {display_val:.2f} {unit_str}",
                (10, vis_img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        # Update OpenCV and PyQtGraph displays
        cv2.imshow(self.window_name, vis_img)
        self.curve.setData(self.data_time, self.data_diameter)
        if self.data_time.max() > self.data_time.min():
            self.plot.setXRange(self.data_time.min(), self.data_time.max())
        self.app.processEvents()

        # Handle keyboard shortcuts
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            self.save_waveform()
        elif key in (13, 10):  # Enter key
            self.save_debug_next = True
        elif key in (27, ord("q")):  # Esc or 'q'
            return self.data_diameter[-1], False

        return self.data_diameter[-1], True

    def close(self):
        cv2.destroyAllWindows()
        self.win.close()


def run_offline_sequence(image_dir, fps=27.0, pixel_spacing_mm=None):
    """Example offline runner for a folder of sequential B-mode ultrasound images."""
    image_paths = sorted(
        glob.glob(os.path.join(image_dir, "*.png"))
        + glob.glob(os.path.join(image_dir, "*.jpg"))
        + glob.glob(os.path.join(image_dir, "*.bmp"))
        + glob.glob(os.path.join(image_dir, "*.tif"))
    )
    if not image_paths:
        print(f"No B-mode image files found in: {image_dir}")
        return

    tracker = VesselDiameterTracker(pixel_spacing_mm=pixel_spacing_mm)
    frame_interval = 1.0 / fps

    try:
        for idx, path in enumerate(image_paths):
            frame = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if frame is None:
                continue
            _, keep_running = tracker.process_frame(frame, timestamp=idx * frame_interval)
            if not keep_running:
                break
            time.sleep(frame_interval)
    finally:
        tracker.close()


if __name__ == "__main__":
    # Replace with a directory containing sequential grayscale B-mode ultrasound frames
    SAMPLE_IMAGE_DIR = "./data/carotid_frames"
    run_offline_sequence(SAMPLE_IMAGE_DIR, fps=27.0, pixel_spacing_mm=None)