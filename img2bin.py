import argparse
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


TARGET_W = 96
TARGET_H = 31
MAX_BUFFERS = 190

WINDOW_VIDEO = "Video"
WINDOW_WARP = "Warped + Bits"
WINDOW_CTRL = "Controls"

METHOD_NAMES = ["center", "darkest", "lightest", "mean", "median"]


@dataclass
class Settings:
    contrast_pct: int = 100
    brightness: int = 0
    blur_level: int = 0
    threshold: int = 128
    sample_scale: int = 3
    sample_method: int = 0
    flash_ms: int = 300
    unstable_band: int = 18


class App:
    def __init__(self, video_path: str, output_path: str):
        self.video_path = video_path
        self.output_path = output_path

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not self.fps or self.fps <= 0:
            self.fps = 30.0

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame0 = self.cap.read()
        if not ok:
            raise RuntimeError("Could not read first frame")

        self.current_frame: Optional[np.ndarray] = frame0
        self.frame_idx = 0
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.frame_h, self.frame_w = frame0.shape[:2]
        self.display_w = min(self.frame_w, 1400)
        self.display_h = min(self.frame_h, 900)

        self.playing = False
        self.settings = Settings()

        self.corners: List[Tuple[float, float]] = []
        self.corner_drag_idx: Optional[int] = None
        self.corner_pick_radius_px = 14
        self.M: Optional[np.ndarray] = None
        self.Minv: Optional[np.ndarray] = None

        self.view_zoom = 1.0
        self.view_pan_x = 0.0
        self.view_pan_y = 0.0
        self.right_dragging = False
        self.drag_last_x = 0
        self.drag_last_y = 0

        self.latest_samples: Optional[np.ndarray] = None
        self.latest_bits: Optional[np.ndarray] = None
        self.editor_bits: Optional[np.ndarray] = None

        self.pick_mode: Optional[str] = None  # "off" | "on" | None
        self.off_level: Optional[int] = None
        self.on_level: Optional[int] = None

        self.buffers: List[np.ndarray] = []
        self.flash_until = 0.0
        self.export_done = False

        self.ui_ready = False
        self.updating_frame_slider = False
        self.next_frame_wall_time = time.perf_counter()
        self.show_bits = True  # Toggle for showing bits on warped window
        
        self.hover_warp_x: Optional[int] = None
        self.hover_warp_y: Optional[int] = None

        self._setup_windows()

    def _setup_windows(self):
        cv2.namedWindow(WINDOW_VIDEO, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WINDOW_WARP, cv2.WINDOW_NORMAL)
        cv2.namedWindow(WINDOW_CTRL, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_VIDEO, self.display_w, self.display_h)

        cv2.setMouseCallback(WINDOW_VIDEO, self._on_mouse)
        cv2.setMouseCallback(WINDOW_WARP, self._on_warp_mouse)

        cv2.createTrackbar("Frame", WINDOW_CTRL, 0, max(self.total_frames - 1, 1), self._on_frame_trackbar)
        cv2.createTrackbar("Contrast %", WINDOW_CTRL, self.settings.contrast_pct, 400, self._on_change)
        cv2.createTrackbar("Brightness", WINDOW_CTRL, self.settings.brightness + 100, 200, self._on_change)
        cv2.createTrackbar("Blur", WINDOW_CTRL, self.settings.blur_level, 8, self._on_change)
        cv2.createTrackbar("Threshold", WINDOW_CTRL, self.settings.threshold, 255, self._on_change)
        cv2.createTrackbar("SampleScale", WINDOW_CTRL, self.settings.sample_scale, 8, self._on_change)
        cv2.createTrackbar("FlashMs", WINDOW_CTRL, self.settings.flash_ms, 1000, self._on_change)
        self.ui_ready = True

    def _on_change(self, _=None):
        if not self.ui_ready:
            return
        self._read_settings_from_ui()
        # Immediately recalculate bits for current frame with new settings
        if self.M is not None and self.current_frame is not None:
            gray = self._preprocess_gray(self.current_frame)
            bits, samples = self._detect_bits(gray)
            self.latest_bits = bits
            self.latest_samples = samples
            self.editor_bits = None

    def _on_frame_trackbar(self, pos):
        if self.updating_frame_slider:
            return
        if self.total_frames <= 0:
            return

        self.playing = False
        self.frame_idx = int(np.clip(pos, 0, self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
        ok, frame = self.cap.read()
        if ok:
            self.current_frame = frame
            self.frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            self.editor_bits = None

    def _read_settings_from_ui(self):
        self.settings.contrast_pct = max(1, cv2.getTrackbarPos("Contrast %", WINDOW_CTRL))
        self.settings.brightness = cv2.getTrackbarPos("Brightness", WINDOW_CTRL) - 100
        self.settings.blur_level = cv2.getTrackbarPos("Blur", WINDOW_CTRL)
        self.settings.threshold = cv2.getTrackbarPos("Threshold", WINDOW_CTRL)
        self.settings.sample_scale = max(1, cv2.getTrackbarPos("SampleScale", WINDOW_CTRL))
        self.settings.flash_ms = max(50, cv2.getTrackbarPos("FlashMs", WINDOW_CTRL))

    def _clamp_pan(self):
        view_w = self.display_w / self.view_zoom
        view_h = self.display_h / self.view_zoom
        max_x = max(0.0, self.frame_w - view_w)
        max_y = max(0.0, self.frame_h - view_h)
        self.view_pan_x = float(np.clip(self.view_pan_x, 0.0, max_x))
        self.view_pan_y = float(np.clip(self.view_pan_y, 0.0, max_y))

    def _screen_to_frame(self, x: int, y: int) -> Tuple[float, float]:
        fx = self.view_pan_x + (x / self.view_zoom)
        fy = self.view_pan_y + (y / self.view_zoom)
        return float(np.clip(fx, 0, self.frame_w - 1)), float(np.clip(fy, 0, self.frame_h - 1))

    def _frame_to_screen_points(self, pts: np.ndarray) -> np.ndarray:
        out = np.empty_like(pts, dtype=np.float32)
        out[:, 0] = (pts[:, 0] - self.view_pan_x) * self.view_zoom
        out[:, 1] = (pts[:, 1] - self.view_pan_y) * self.view_zoom
        return out

    def _zoom_at(self, x: int, y: int, direction: int):
        factor = 1.12 if direction > 0 else (1.0 / 1.12)
        new_zoom = float(np.clip(self.view_zoom * factor, 1.0, 20.0))
        if abs(new_zoom - self.view_zoom) < 1e-6:
            return

        fx_before, fy_before = self._screen_to_frame(x, y)
        self.view_zoom = new_zoom
        self.view_pan_x = fx_before - (x / self.view_zoom)
        self.view_pan_y = fy_before - (y / self.view_zoom)
        self._clamp_pan()

    def _on_mouse(self, event, x, y, flags, _param):
        if self.current_frame is None:
            return

        if event == cv2.EVENT_MOUSEWHEEL:
            self._zoom_at(x, y, 1 if flags > 0 else -1)
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            self.right_dragging = True
            self.drag_last_x = x
            self.drag_last_y = y
            return

        if event == cv2.EVENT_RBUTTONUP:
            self.right_dragging = False
            return

        if event == cv2.EVENT_MOUSEMOVE and self.right_dragging:
            dx = x - self.drag_last_x
            dy = y - self.drag_last_y
            self.drag_last_x = x
            self.drag_last_y = y
            self.view_pan_x -= dx / self.view_zoom
            self.view_pan_y -= dy / self.view_zoom
            self._clamp_pan()
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            fx, fy = self._screen_to_frame(x, y)

            if self.corners:
                corners_np = np.array(self.corners, dtype=np.float32)
                corners_scr = self._frame_to_screen_points(corners_np)
                d2 = np.sum((corners_scr - np.array([x, y], dtype=np.float32)) ** 2, axis=1)
                nearest = int(np.argmin(d2))
                if d2[nearest] <= self.corner_pick_radius_px ** 2:
                    self.corner_drag_idx = nearest
                    self.corners[nearest] = (fx, fy)
                    if len(self.corners) == 4:
                        self._compute_homography()
                    return

            if len(self.corners) < 4:
                self.corners.append((fx, fy))
                if len(self.corners) == 4:
                    self._compute_homography()

        if event == cv2.EVENT_MOUSEMOVE and self.corner_drag_idx is not None:
            fx, fy = self._screen_to_frame(x, y)
            self.corners[self.corner_drag_idx] = (fx, fy)
            if len(self.corners) == 4:
                self._compute_homography()
            return

        if event == cv2.EVENT_LBUTTONUP:
            self.corner_drag_idx = None
            return

        if event == cv2.EVENT_MBUTTONDOWN:
            if self.corners:
                self.corners.pop()
                self.corner_drag_idx = None
                self.M = None
                self.Minv = None

    def _on_warp_mouse(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover_warp_x = x
            self.hover_warp_y = y
            return
        
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.latest_samples is None or self.latest_bits is None:
            return

        cell = 10
        gx = int(np.clip(x // cell, 0, TARGET_W - 1))
        gy = int(np.clip(y // cell, 0, TARGET_H - 1))

        if self.pick_mode == "off":
            self.off_level = int(self.latest_samples[gy, gx])
            print(f"[INFO] OFF pixel sampled at ({gx},{gy}) = {self.off_level}")
            self.pick_mode = None
            self._auto_calibrate_from_on_off()
            return

        if self.pick_mode == "on":
            self.on_level = int(self.latest_samples[gy, gx])
            print(f"[INFO] ON pixel sampled at ({gx},{gy}) = {self.on_level}")
            self.pick_mode = None
            self._auto_calibrate_from_on_off()
            return

        if self.editor_bits is None:
            self.editor_bits = self.latest_bits.copy()

        self.editor_bits[gy, gx] = 0 if self.editor_bits[gy, gx] else 1
        print(f"[INFO] Toggled pixel ({gx},{gy}) -> {int(self.editor_bits[gy, gx])}")

    def _compute_homography(self):
        if len(self.corners) != 4:
            self.M = None
            self.Minv = None
            return

        src = self._order_points(np.array(self.corners, dtype=np.float32))
        dst = np.array([[0, 0], [TARGET_W - 1, 0], [TARGET_W - 1, TARGET_H - 1], [0, TARGET_H - 1]], dtype=np.float32)
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).reshape(-1)
        ordered = np.zeros((4, 2), dtype=np.float32)
        ordered[0] = pts[np.argmin(s)]
        ordered[2] = pts[np.argmax(s)]
        ordered[1] = pts[np.argmin(d)]
        ordered[3] = pts[np.argmax(d)]
        return ordered

    def _preprocess_gray(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.convertScaleAbs(gray, alpha=self.settings.contrast_pct / 100.0, beta=self.settings.brightness)
        if self.settings.blur_level > 0:
            k = 1 + 2 * self.settings.blur_level
            gray = cv2.GaussianBlur(gray, (k, k), 0)
        return gray

    def _sample_grid(self, warped_big: np.ndarray) -> np.ndarray:
        s = self.settings.sample_scale
        blocks = warped_big.reshape(TARGET_H, s, TARGET_W, s)
        method = METHOD_NAMES[self.settings.sample_method]

        if method == "center":
            samples = blocks[:, s // 2, :, s // 2]
        elif method == "darkest":
            samples = blocks.min(axis=(1, 3))
        elif method == "lightest":
            samples = blocks.max(axis=(1, 3))
        elif method == "mean":
            samples = blocks.mean(axis=(1, 3))
        else:
            samples = np.median(blocks, axis=(1, 3))

        return samples.astype(np.uint8)

    def _detect_bits(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.M is None:
            raise RuntimeError("Homography not ready")

        s = self.settings.sample_scale
        warped_big = cv2.warpPerspective(gray, self.M, (TARGET_W * s, TARGET_H * s), flags=cv2.INTER_LINEAR)
        samples = self._sample_grid(warped_big)
        bits = (samples < self.settings.threshold).astype(np.uint8)
        return bits, samples

    def _current_bits(self) -> Optional[np.ndarray]:
        return self.editor_bits if self.editor_bits is not None else self.latest_bits

    def _save_current_buffer(self):
        bits = self._current_bits()
        if bits is None:
            print("[INFO] Nothing to save yet.")
            return

        if len(self.buffers) >= MAX_BUFFERS:
            print("[INFO] Buffer limit reached.")
            return

        self.buffers.append(bits.copy())
        self.flash_until = time.perf_counter() + (self.settings.flash_ms / 1000.0)
        print(f"[INFO] Saved buffer {len(self.buffers)}/{MAX_BUFFERS}")

        if len(self.buffers) >= MAX_BUFFERS and not self.export_done:
            self._export_buffers()
            self.export_done = True

    def _auto_calibrate_from_on_off(self):
        if self.off_level is None or self.on_level is None:
            return

        lo = min(self.off_level, self.on_level)
        hi = max(self.off_level, self.on_level)
        if hi - lo < 4:
            print("[WARN] ON/OFF samples are too close; calibration skipped.")
            return

        self.settings.threshold = int((lo + hi) * 0.5)
        self.settings.unstable_band = int(max(4, 0.16 * (hi - lo)))
        cv2.setTrackbarPos("Threshold", WINDOW_CTRL, int(np.clip(self.settings.threshold, 0, 255)))
        print(
            f"[INFO] Auto-calibrated threshold={self.settings.threshold}, unstable_band={self.settings.unstable_band} "
            f"from OFF={self.off_level}, ON={self.on_level}"
        )

    def _export_buffers(self):
        if not self.buffers:
            print("[INFO] No buffers to export.")
            return

        packed_frames = [np.packbits(bits.reshape(-1), bitorder="big") for bits in self.buffers[:MAX_BUFFERS]]
        all_bytes = np.concatenate(packed_frames, axis=0)
        with open(self.output_path, "wb") as f:
            f.write(all_bytes.tobytes())
        print(f"[INFO] Exported {len(self.buffers[:MAX_BUFFERS])} buffers to {self.output_path} ({len(all_bytes)} bytes)")

    def _read_next_frame(self) -> bool:
        if self.current_frame is None:
            return False

        if not self.playing:
            return True

        now = time.perf_counter()
        if now < self.next_frame_wall_time:
            return True

        ok, frame = self.cap.read()
        if not ok:
            return False

        self.current_frame = frame
        self.frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self.editor_bits = None
        self.next_frame_wall_time += 1.0 / self.fps
        if self.next_frame_wall_time < now - 0.25:
            self.next_frame_wall_time = now + (1.0 / self.fps)
        return True

    def _render_video_view(self, frame: np.ndarray, bits: Optional[np.ndarray]) -> np.ndarray:
        vis = frame.copy()
        display_bits = self._current_bits()

        if self.show_bits and display_bits is not None and self.Minv is not None:
            color_small = np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8)
            color_small[display_bits == 1] = (20, 220, 20)
            color_small[display_bits == 0] = (240, 240, 240)
            overlay = cv2.warpPerspective(color_small, self.Minv, (self.frame_w, self.frame_h), flags=cv2.INTER_NEAREST)
            mask = cv2.warpPerspective(np.full((TARGET_H, TARGET_W), 255, dtype=np.uint8), self.Minv, (self.frame_w, self.frame_h), flags=cv2.INTER_NEAREST)
            m = mask > 0
            vis[m] = (0.62 * vis[m] + 0.38 * overlay[m]).astype(np.uint8)
        
        # Highlight hovered pixel in transparency mode
        if not self.show_bits and self.hover_warp_x is not None and self.hover_warp_y is not None and self.Minv is not None:
            cell = 10
            gx = int(np.clip(self.hover_warp_x // cell, 0, TARGET_W - 1))
            gy = int(np.clip(self.hover_warp_y // cell, 0, TARGET_H - 1))
            
            # Create a single pixel highlight
            highlight_small = np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8)
            highlight_small[gy, gx] = (0, 255, 255)  # Yellow highlight
            highlight_overlay = cv2.warpPerspective(highlight_small, self.Minv, (self.frame_w, self.frame_h), flags=cv2.INTER_NEAREST)
            # Create a single pixel highlight
            highlight_small = np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8)
            highlight_small[gy, gx] = (0, 255, 255)

            pixel_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
            pixel_mask[gy, gx] = 255

            highlight_overlay = cv2.warpPerspective(
                highlight_small,
                self.Minv,
                (self.frame_w, self.frame_h),
                flags=cv2.INTER_NEAREST
            )

            highlight_mask = cv2.warpPerspective(
                pixel_mask,
                self.Minv,
                (self.frame_w, self.frame_h),
                flags=cv2.INTER_NEAREST
            )

            hm = highlight_mask > 0
            vis[hm] = (0.3 * vis[hm] + 0.7 * highlight_overlay[hm]).astype(np.uint8)

        if self.corners:
            corners_np = np.array(self.corners, dtype=np.float32)
            corners_scr = self._frame_to_screen_points(corners_np)
            for i, p in enumerate(corners_scr):
                px, py = int(p[0]), int(p[1])
                cv2.circle(vis, (int(corners_np[i, 0]), int(corners_np[i, 1])), 4, (0, 255, 255), -1)
                if 0 <= px < self.display_w and 0 <= py < self.display_h:
                    cv2.putText(vis, str(i + 1), (int(corners_np[i, 0]) + 6, int(corners_np[i, 1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        view_w = self.display_w / self.view_zoom
        view_h = self.display_h / self.view_zoom
        x0 = int(np.floor(self.view_pan_x))
        y0 = int(np.floor(self.view_pan_y))
        x1 = int(np.ceil(min(self.frame_w, self.view_pan_x + view_w)))
        y1 = int(np.ceil(min(self.frame_h, self.view_pan_y + view_h)))
        crop = vis[y0:y1, x0:x1]
        screen = cv2.resize(crop, (self.display_w, self.display_h), interpolation=cv2.INTER_LINEAR) if crop.size else np.zeros((self.display_h, self.display_w, 3), dtype=np.uint8)

        if time.perf_counter() < self.flash_until:
            cv2.rectangle(screen, (0, 0), (self.display_w - 1, self.display_h - 1), (0, 255, 0), 8)

        mode_txt = "edit" if self.editor_bits is not None else "live"
        pick_txt = "off-sample" if self.pick_mode == "off" else ("on-sample" if self.pick_mode == "on" else "none")
        lines = [
            f"t={self.frame_idx / self.fps:.3f}s  frame={self.frame_idx}/{max(self.total_frames - 1, 0)}  zoom={self.view_zoom:.2f}x  {mode_txt}",
            f"method={METHOD_NAMES[self.settings.sample_method]}  threshold={self.settings.threshold}  buffers={len(self.buffers)}/{MAX_BUFFERS}  pick={pick_txt}",
            "LClick add/drag corner | Wheel zoom | Right-drag pan | MClick undo | Warp LClick toggle pixel",
            "Space/P play-pause | S save buffer | M method | O sample OFF | N sample ON | C clear | R reset | E export | Q quit",
        ]

        y = 22
        for line in lines:
            cv2.putText(screen, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(screen, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (10, 10, 10), 1, cv2.LINE_AA)
            y += 23

        return screen

    def _draw_warp(self, samples: Optional[np.ndarray], bits: Optional[np.ndarray]) -> np.ndarray:
        cell = 10
        h = TARGET_H * cell
        w = TARGET_W * cell

        if samples is None or bits is None:
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(blank, "Select 4 corners to start", (18, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 220, 255), 2)
            return blank

        display_bits = self._current_bits() if self._current_bits() is not None else bits
        gray_vis = cv2.resize(samples, (w, h), interpolation=cv2.INTER_NEAREST)
        gray_vis = cv2.cvtColor(gray_vis, cv2.COLOR_GRAY2BGR)

        if self.show_bits:
            color_overlay_small = np.zeros((TARGET_H, TARGET_W, 3), dtype=np.uint8)
            color_overlay_small[display_bits == 1] = (0, 190, 0)
            color_overlay_small[display_bits == 0] = (0, 0, 190)
            vis = cv2.addWeighted(gray_vis, 0.68, cv2.resize(color_overlay_small, (w, h), interpolation=cv2.INTER_NEAREST), 0.32, 0)
        else:
            vis = gray_vis

        for x in range(0, w, cell):
            cv2.line(vis, (x, 0), (x, h - 1), (35, 35, 35), 1)
        for y in range(0, h, cell):
            cv2.line(vis, (0, y), (w - 1, y), (35, 35, 35), 1)

        if self.pick_mode is not None:
            hint = "Click OFF pixel" if self.pick_mode == "off" else "Click ON pixel"
            cv2.putText(vis, hint, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)

        return vis

    def _reset_capture(self):
        self.buffers = []
        self.export_done = False
        self.flash_until = 0.0

    def _set_frame_dialog(self):
        """Prompt user to enter a frame number via console."""
        try:
            frame_input = input(f"Enter frame number (0-{max(self.total_frames - 1, 0)}): ").strip()
            frame_num = int(frame_input)
            if 0 <= frame_num < self.total_frames:
                self.frame_idx = frame_num
                self.playing = False
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
                ok, frame = self.cap.read()
                if ok:
                    self.current_frame = frame
                    self.frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    self.editor_bits = None
                self.updating_frame_slider = True
                cv2.setTrackbarPos("Frame", WINDOW_CTRL, int(np.clip(self.frame_idx, 0, max(self.total_frames - 1, 1))))
                self.updating_frame_slider = False
                print(f"[INFO] Frame set to: {self.frame_idx}/{max(self.total_frames - 1, 0)}")
            else:
                print(f"[WARN] Frame number out of range (0-{max(self.total_frames - 1, 0)})")
        except ValueError:
            print("[WARN] Invalid frame number entered")

    def run(self):
        print("[INFO] Controls:")
        print("  Left click: add corner")
        print("  Left drag near corner: move corner")
        print("  Mouse wheel: zoom")
        print("  Right drag: pan")
        print("  Middle click: undo last corner")
        print("  Space/P: play/pause")
        print("  S: save current buffer")
        print("  M: cycle method")
        print("  O: sample OFF pixel")
        print("  N: sample ON pixel")
        print("  C: clear corners")
        print("  R: reset saved buffers")
        print("  E: export now")
        print("  T: toggle transparency (show bits/warped video)")
        print("  , (comma): go back one frame")
        print("  . (period): go forward one frame")
        print("  F: set frame (enter frame number in console)")
        print("  Q or Esc: quit")

        self.next_frame_wall_time = time.perf_counter() + (1.0 / self.fps)

        while True:
            loop_start = time.perf_counter()
            self._read_settings_from_ui()

            ok = self._read_next_frame()
            if not ok:
                print("[INFO] End of video.")
                break

            bits = None
            samples = None
            if self.M is not None and self.current_frame is not None:
                gray = self._preprocess_gray(self.current_frame)
                bits, samples = self._detect_bits(gray)
                self.latest_bits = bits
                self.latest_samples = samples
                if not self.playing and self.editor_bits is None:
                    self.editor_bits = bits.copy()

            if self.playing and self.current_frame is not None:
                self.updating_frame_slider = True
                cv2.setTrackbarPos("Frame", WINDOW_CTRL, int(np.clip(self.frame_idx, 0, max(self.total_frames - 1, 1))))
                self.updating_frame_slider = False

            if self.current_frame is None:
                break

            video_vis = self._render_video_view(self.current_frame, bits)
            warp_vis = self._draw_warp(samples, bits)
            cv2.imshow(WINDOW_VIDEO, video_vis)
            cv2.imshow(WINDOW_WARP, warp_vis)

            elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
            key_wait = max(1, int((1000.0 / self.fps) - elapsed_ms)) if self.playing else 16
            key = cv2.waitKey(key_wait) & 0xFF

            if key in (ord("q"), 27):
                break
            if key in (ord(" "), ord("p"), ord("P")):
                self.playing = not self.playing
                self.next_frame_wall_time = time.perf_counter() + (1.0 / self.fps)
                if self.playing:
                    self.editor_bits = None
            elif key in (ord("s"), ord("S")):
                self._save_current_buffer()
            elif key in (ord("m"), ord("M")):
                self.settings.sample_method = (self.settings.sample_method + 1) % len(METHOD_NAMES)
                print(f"[INFO] Method -> {METHOD_NAMES[self.settings.sample_method]}")
            elif key in (ord("o"), ord("O")):
                self.pick_mode = "off"
                print("[INFO] Click an OFF pixel in the 'Warped + Bits' window.")
            elif key in (ord("n"), ord("N")):
                self.pick_mode = "on"
                print("[INFO] Click an ON pixel in the 'Warped + Bits' window.")
            elif key in (ord("c"), ord("C")):
                self.corners = []
                self.corner_drag_idx = None
                self.M = None
                self.Minv = None
                self.editor_bits = None
                self.latest_bits = None
                self.latest_samples = None
            elif key in (ord("r"), ord("R")):
                self._reset_capture()
                print("[INFO] Saved buffers reset.")
            elif key in (ord("e"), ord("E")):
                self._export_buffers()
            elif key in (ord("t"), ord("T")):
                self.show_bits = not self.show_bits
                status = "showing warped video" if not self.show_bits else "showing bits"
                print(f"[INFO] Transparency toggled - {status}")
            elif key == ord(","):
                if self.frame_idx > 0:
                    self.frame_idx -= 1
                    self.playing = False
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
                    ok, frame = self.cap.read()
                    if ok:
                        self.current_frame = frame
                        self.frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                        self.editor_bits = None
                    self.updating_frame_slider = True
                    cv2.setTrackbarPos("Frame", WINDOW_CTRL, int(np.clip(self.frame_idx, 0, max(self.total_frames - 1, 1))))
                    self.updating_frame_slider = False
                    print(f"[INFO] Frame: {self.frame_idx}/{max(self.total_frames - 1, 0)}")
            elif key == ord("."):
                if self.frame_idx < self.total_frames - 1:
                    self.frame_idx += 1
                    self.playing = False
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
                    ok, frame = self.cap.read()
                    if ok:
                        self.current_frame = frame
                        self.frame_idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                        self.editor_bits = None
                    self.updating_frame_slider = True
                    cv2.setTrackbarPos("Frame", WINDOW_CTRL, int(np.clip(self.frame_idx, 0, max(self.total_frames - 1, 1))))
                    self.updating_frame_slider = False
                    print(f"[INFO] Frame: {self.frame_idx}/{max(self.total_frames - 1, 0)}")
            elif key in (ord("f"), ord("F")):
                self._set_frame_dialog()

        self.cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Manual 96x31 buffer editor and exporter for video")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("-o", "--output", default="output_buffers.bin", help="Output .bin path")
    return parser.parse_args()


def main():
    args = parse_args()
    app = App(args.video, args.output)
    app.run()


if __name__ == "__main__":
    main()
