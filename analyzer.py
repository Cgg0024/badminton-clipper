import cv2
import numpy as np
from dataclasses import dataclass
from collections import deque
from config import ClipperConfig
from tracknet import TrackNetWrapper


@dataclass
class Rally:
    serve_time: float
    land_time: float


class BadmintonAnalyzer:
    def __init__(self, config: ClipperConfig):
        self.config = config
        self.tracker = TrackNetWrapper(
            model_path=config.tracknet_model_path,
            input_size=config.tracknet_input_size,
            device=config.device,
            predict_every=config.frame_skip,
        )

    def analyze(self) -> list[Rally]:
        cap = cv2.VideoCapture(self.config.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

        positions = [None] * total_frames
        frame_idx = 0
        error_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            try:
                center = self.tracker.predict(frame)
                positions[frame_idx] = center
            except Exception as e:
                error_count += 1
                if error_count <= 3:
                    print(f"  甯?{frame_idx} 鎺ㄧ悊鍑洪敊: {e}")
                if error_count > 10:
                    print(f"  澶閿欒 ({error_count}), 鍋滄鍒嗘瀽")
                    break

            frame_idx += 1
            if frame_idx % 300 == 0:
                pct = frame_idx / total_frames * 100
                print(f"  鍒嗘瀽杩涘害: {frame_idx}/{total_frames} ({pct:.1f}%)")

        cap.release()
        print(f"  瀹屾垚甯у垎鏋? 閿欒: {error_count}")

        positions = self._interpolate_gaps(positions)
        occluded_serves = self._detect_occluded_serves(positions, fps, width, height)
        positions = self._linear_fill(positions)
        velocities = self._compute_velocity(positions, fps)
        positions = self._unnormalize(positions, width, height)
        rallies = self._find_rallies(
            positions, velocities, fps, width, height,
            occluded_serves=occluded_serves,
        )
        return rallies

    def _detect_occluded_serves(
        self, positions: list[tuple | None], fps: float,
        width: int, height: int,
    ) -> list[float]:
        """Detect serves/returns that occur during tracking gaps (player occlusion).

        When TrackNet loses the shuttle for 3-8 consecutive frames in the near-court
        zone and the pre/post gap positions are close, this signals a hit during
        occlusion.  These events are invisible to velocity-based detection because
        linear interpolation across the gap produces artificially low speeds.
        """
        cfg = self.config
        serves = []
        total_gaps = 0
        pos_filtered = 0
        prox_filtered = 0
        accepted = 0
        i = 0
        n = len(positions)

        while i < n:
            if positions[i] is not None:
                i += 1
                continue

            # Found start of a None gap
            gap_start = i
            while i < n and positions[i] is None:
                i += 1
            gap_end = i - 1
            gap_len = gap_end - gap_start + 1

            # Not in occlusion gap range -- skip silently
            if gap_len < cfg.occlusion_gap_min or gap_len > cfg.occlusion_gap_max:
                continue

            total_gaps += 1

            pre_idx = gap_start - 1
            post_idx = gap_end + 1
            if pre_idx < 0 or post_idx >= n:
                continue

            pre_pos = positions[pre_idx]
            post_pos = positions[post_idx]
            if pre_pos is None or post_pos is None:
                continue

            # Position filter: serve must be in near-court zone (same as velocity-based)
            ny = pre_pos[1]  # normalized y
            nx = pre_pos[0]  # normalized x
            if ny < 0.15:
                pos_filtered += 1
                continue
            if nx < 0.05 or nx > 0.95:
                continue
            if ny > 0.95:
                continue

            # Key check: post-occlusion position is close to pre-occlusion.
            # The shuttle was hit and reversed direction but hasn't traveled far
            # by the time TrackNet reacquires it.
            dist = np.sqrt(
                (post_pos[0] - pre_pos[0]) ** 2
                + (post_pos[1] - pre_pos[1]) ** 2
            )
            if dist > cfg.occlusion_proximity:
                prox_filtered += 1
                continue

            midpoint_frame = (gap_start + gap_end) / 2.0
            t = midpoint_frame / fps - cfg.serve_before_sec
            serves.append(max(t, 0.0))
            accepted += 1
            print(f"  [occlusion] serve @ {t:.1f}s (gap {gap_start}-{gap_end}, dist={dist:.3f})")

        if total_gaps > 0:
            print(f"  [occlusion] gaps: {total_gaps}, pos-skip: {pos_filtered}, "
                  f"prox-skip: {prox_filtered}, accepted: {accepted}")
        return serves

    def _unnormalize(self, positions, width, height):
        result = []
        for p in positions:
            if p is None:
                result.append(None)
            else:
                result.append((p[0] * width, p[1] * height))
        return result

    def _interpolate_gaps(self, positions: list[tuple | None]) -> list[tuple | None]:
        max_gap = self.config.interpolation_max_gap
        result = positions[:]

        for i in range(len(result)):
            if result[i] is not None:
                continue
            start = i - 1
            while start >= 0 and result[start] is None:
                start -= 1
            end = i + 1
            while end < len(result) and result[end] is None:
                end += 1

            gap_len = end - start - 1
            if start < 0 or end >= len(result) or gap_len > max_gap:
                continue

            a = result[start]
            b = result[end]
            for j in range(1, gap_len + 1):
                t = j / (gap_len + 1)
                result[start + j] = (
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                )

        return result

    def _linear_fill(self, positions: list[tuple | None]) -> list[tuple | None]:
        result = positions[:]

        first_valid = None
        for i in range(len(result)):
            if result[i] is not None:
                first_valid = i
                break
        if first_valid is not None:
            for i in range(first_valid):
                result[i] = result[first_valid]

        last_valid = None
        for i in range(len(result) - 1, -1, -1):
            if result[i] is not None:
                last_valid = i
                break
        if last_valid is not None:
            for i in range(last_valid + 1, len(result)):
                result[i] = result[last_valid]

        left = 0
        while left < len(result):
            if result[left] is None:
                left += 1
                continue
            right = left + 1
            while right < len(result) and result[right] is None:
                right += 1
            if right < len(result):
                gap = right - left
                a, b = result[left], result[right]
                for j in range(1, gap):
                    t = j / gap
                    result[left + j] = (
                        a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t,
                    )
            left = right

        return result

    def _compute_velocity(
        self, positions: list[tuple | None], fps: float
    ) -> list[float | None]:
        vel = [None] * len(positions)
        for i in range(1, len(positions)):
            if positions[i] is None or positions[i - 1] is None:
                continue
            dx = positions[i][0] - positions[i - 1][0]
            dy = positions[i][1] - positions[i - 1][1]
            pixel_speed = np.sqrt(dx * dx + dy * dy) * fps
            vel[i] = pixel_speed
        return vel

    def _smooth_velocity(
        self, velocities: list[float | None]
    ) -> list[float | None]:
        w = self.config.velocity_window_frames
        result = [None] * len(velocities)

        for i in range(w, len(velocities) - w):
            window = [v for v in velocities[i - w : i + w + 1] if v is not None]
            if len(window) >= w:
                result[i] = sum(window) / len(window)
        return result

    def _find_rallies(
        self, positions, velocities, fps, width=1920, height=1080,
        occluded_serves: list[float] | None = None,
    ) -> list[Rally]:
        smoothed = self._smooth_velocity(velocities)
        v_serve = self.config.velocity_serve_threshold
        v_land = self.config.velocity_land_threshold
        window = self.config.velocity_window_frames

        # --- Velocity-based serve detection ---
        serves = []
        for i in range(window, len(smoothed) - 1):
            if smoothed[i] is None or smoothed[i + 1] is None:
                continue

            if smoothed[i] < v_land and smoothed[i + 1] >= v_serve:
                # Position filter: serve must be in near-side zone, not at edge
                p = positions[i + 1]
                if p is not None:
                    ny, nx = p[1] / height, p[0] / width
                    if ny < 0.15:
                        continue  # too far (far court)
                    if nx < 0.05 or nx > 0.95:
                        continue  # horizontal edge
                    if ny > 0.95:
                        continue  # bottom edge
                t = i / fps - self.config.serve_before_sec
                serves.append(max(t, 0.0))

        # --- Merge occluded serves ---
        if occluded_serves:
            # Deduplicate: drop occluded serves that overlap with velocity-detected ones
            # within a tolerance of 1 frame interval
            merge_tol = 1.0 / fps
            merged = list(serves)
            for ot in sorted(occluded_serves):
                if all(abs(ot - st) > merge_tol for st in serves):
                    merged.append(ot)
            serves = sorted(merged)

        # --- Land detection ---
        lands = []
        confirm = self.config.land_confirm_frames
        for i in range(window, len(smoothed) - confirm):
            if smoothed[i] is None:
                continue
            if smoothed[i] < v_land:
                continue

            all_low = True
            for j in range(1, confirm + 1):
                if i + j >= len(smoothed):
                    all_low = False
                    break
                vn = smoothed[i + j]
                if vn is None or vn >= v_land:
                    all_low = False
                    break

            if all_low:
                # Position filter: land should be in court, not at frame top
                p = positions[i]
                if p is not None:
                    ny, nx = p[1] / height, p[0] / width
                    if ny < 0.10:
                        continue  # at frame top = out of play
                    if nx < 0.02 or nx > 0.98:
                        continue  # at horizontal edge
                t = i / fps + self.config.land_after_sec
                lands.append(t)

        rallies = self._pair(serves, lands)
        return rallies

    def _pair(self, serves: list[float], lands: list[float]) -> list[Rally]:
        rallies = []
        si = 0
        li = 0
        min_sec = self.config.min_rally_duration
        max_sec = self.config.max_rally_duration

        while si < len(serves) and li < len(lands):
            st = serves[si]
            lt = lands[li]
            dur = lt - st

            if dur < min_sec:
                li += 1
                continue
            if dur > max_sec:
                si += 1
                continue

            rallies.append(Rally(serve_time=st, land_time=lt))
            # Advance both AND skip any serves that start before this land
            si += 1
            li += 1
            while si < len(serves) and serves[si] < lt:
                si += 1

        return rallies
