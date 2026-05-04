import cv2
import numpy as np
import os
import time
from collections import OrderedDict


class DashcamVehicleDetector:
    def __init__(
        self,
        resize_w=640,
        resize_h=360,
        frame_skip=2,
        min_area=400,
        max_area=25000,
    ):
        self.resize_w = resize_w
        self.resize_h = resize_h
        self.frame_skip = frame_skip
        self.min_area = min_area
        self.max_area = max_area

        # Feature detection for ego-motion estimation
        self.feature_params = dict(
            maxCorners=300,
            qualityLevel=0.01,
            minDistance=7,
            blockSize=7,
        )
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

        # Tracking state
        self.prev_gray = None
        self.prev_points = None
        self.tracks = OrderedDict()
        self.unique = set()
        self.next_id = 1
        self.frame_count = 0
        self.fps_data = []
        self.max_age = 20

        # Morphological kernels
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Background subtractor for validation
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=80, detectShadows=False
        )

    def _estimate_ego_motion(self, gray):
        if self.prev_gray is None or self.prev_points is None:
            self.prev_gray = gray.copy()
            pts = cv2.goodFeaturesToTrack(gray, **self.feature_params)
            if pts is not None:
                self.prev_points = pts.reshape(-1, 2)
            return None, None

        # Track features
        curr_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_points, None, **self.lk_params
        )

        if curr_points is None:
            self.prev_gray = gray.copy()
            pts = cv2.goodFeaturesToTrack(gray, **self.feature_params)
            if pts is not None:
                self.prev_points = pts.reshape(-1, 2)
            return None, None

        status = status.ravel()
        valid_prev = self.prev_points[status == 1]
        valid_curr = curr_points[status == 1]

        if len(valid_prev) < 10:
            self.prev_gray = gray.copy()
            pts = cv2.goodFeaturesToTrack(gray, **self.feature_params)
            if pts is not None:
                self.prev_points = pts.reshape(-1, 2)
            return None, None

        # Estimate affine transform (ego-motion)
        M, inliers = cv2.estimateAffinePartial2D(valid_prev, valid_curr, method=cv2.RANSAC)

        if M is None:
            self.prev_gray = gray.copy()
            pts = cv2.goodFeaturesToTrack(gray, **self.feature_params)
            if pts is not None:
                self.prev_points = pts.reshape(-1, 2)
            return None, None

        # Update previous points
        self.prev_gray = gray.copy()
        self.prev_points = curr_points[status == 1].reshape(-1, 2)

        # Re-detect features if too few
        if len(self.prev_points) < 50:
            pts = cv2.goodFeaturesToTrack(gray, **self.feature_params)
            if pts is not None:
                new_pts = pts.reshape(-1, 2)
                self.prev_points = np.vstack([self.prev_points, new_pts])

        return M, inliers

    def _detect_independent_motion(self, gray, M):
        # Warp previous frame to align with current (compensate ego-motion)
        aligned = cv2.warpAffine(self.prev_gray, M, (self.resize_w, self.resize_h))

        # Difference between aligned previous and current
        diff = cv2.absdiff(aligned, gray)
        _, mask = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)

        # Clean up
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close, iterations=3)
        mask = cv2.dilate(mask, self.k_dilate, iterations=2)

        return mask

    def _validate_with_bg_subtractor(self, mask, gray):
        bg_mask = self.bg_sub.apply(gray)
        _, bg_mask = cv2.threshold(bg_mask, 200, 255, cv2.THRESH_BINARY)
        bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, self.k_open, iterations=1)
        return cv2.bitwise_or(mask, bg_mask)

    def _extract_vehicles(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        road_y = int(self.resize_h * 0.2)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(h)

            if aspect < 0.5 or aspect > 3.5:
                continue

            if y + h < road_y:
                continue

            solidity = area / (w * h) if w * h > 0 else 0
            if solidity < 0.3:
                continue

            detections.append((x, y, x + w, y + h))

        return detections

    def _track_iou(self, detections):
        if not detections:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]['age'] += 1
            self._cleanup()
            return

        if not self.tracks:
            for det in detections:
                tid = self.next_id
                self.next_id += 1
                self.unique.add(tid)
                self.tracks[tid] = {'bbox': det, 'age': 0}
            return

        matched_t, matched_d = set(), set()

        for tid, track in self.tracks.items():
            if tid in matched_t:
                continue
            best_iou, best_idx = 0, -1
            for di, det in enumerate(detections):
                if di in matched_d:
                    continue
                iou = self._iou(track['bbox'], det)
                if iou > best_iou:
                    best_iou, best_idx = iou, di
            if best_iou > 0.25:
                self.tracks[tid]['bbox'] = detections[best_idx]
                self.tracks[tid]['age'] = 0
                matched_t.add(tid)
                matched_d.add(best_idx)

        for di, det in enumerate(detections):
            if di not in matched_d:
                tid = self.next_id
                self.next_id += 1
                self.unique.add(tid)
                self.tracks[tid] = {'bbox': det, 'age': 0}

        for tid in list(self.tracks.keys()):
            if tid not in matched_t:
                self.tracks[tid]['age'] += 1

        self._cleanup()

    def _cleanup(self):
        self.tracks = OrderedDict(
            (t, v) for t, v in self.tracks.items() if v['age'] < self.max_age
        )

    @staticmethod
    def _iou(a, b):
        xa = max(a[0], b[0])
        ya = max(a[1], b[1])
        xb = min(a[2], b[2])
        yb = min(a[3], b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        if inter == 0:
            return 0
        a_area = (a[2] - a[0]) * (a[3] - a[1])
        b_area = (b[2] - b[0]) * (b[3] - b[1])
        return inter / (a_area + b_area - inter)

    def process_video(self, video_path, show=True):
        if not os.path.exists(video_path):
            print(f"[ERROR] Video ne postoji: {video_path}")
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Ne mogu otvoriti: {video_path}")
            return None

        vfps = cap.get(cv2.CAP_PROP_FPS)
        ow, oh = int(cap.get(3)), int(cap.get(4))
        print(f"[INFO] {os.path.basename(video_path)} | {ow}x{oh} @ {vfps:.1f}")
        print(f"[INFO] Processing: {self.resize_w}x{self.resize_h}, skip={self.frame_skip}")
        print("-" * 50)

        out_path = os.path.splitext(video_path)[0] + '_optical.mp4'
        out = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (self.resize_w, self.resize_h)
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1

            if self.frame_count % self.frame_skip != 0:
                if show:
                    disp = frame.copy()
                    cv2.putText(disp, f"Vehicles: {len(self.unique)}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow("Dashcam Optical Flow", disp)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            t0 = time.time()

            resized = cv2.resize(frame, (self.resize_w, self.resize_h))
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)

            # Step 1: Estimate ego-motion
            M, inliers = self._estimate_ego_motion(gray)

            if M is not None:
                # Step 2: Detect independent motion (objects moving differently from camera)
                motion_mask = self._detect_independent_motion(gray, M)
                # Step 3: Validate with background subtractor
                motion_mask = self._validate_with_bg_subtractor(motion_mask, gray)
            else:
                # Fallback: just use background subtractor
                motion_mask = self.bg_sub.apply(gray)
                _, motion_mask = cv2.threshold(motion_mask, 200, 255, cv2.THRESH_BINARY)

            # Step 4: Extract vehicle candidates
            detections = self._extract_vehicles(motion_mask)

            # Step 5: Track vehicles
            self._track_iou(detections)

            # Visualization
            disp = resized.copy()
            for tid, tr in self.tracks.items():
                if tr['age'] > 10:
                    continue
                x1, y1, x2, y2 = tr['bbox']
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(disp, f"V-{tid}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.putText(disp, f"Vehicles: {len(self.unique)}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(disp, f"Frame: {self.frame_count}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            t1 = time.time()
            elapsed = (t1 - t0) * 1000
            cfps = 1000.0 / elapsed if elapsed > 0 else 0
            self.fps_data.append(cfps)
            afps = np.mean(self.fps_data[-30:])

            cv2.putText(disp, f"FPS: {cfps:.1f} (avg: {afps:.1f})", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            out.write(disp)

            if show:
                cv2.imshow("Dashcam Optical Flow", disp)
                mask_vis = cv2.cvtColor(motion_mask, cv2.COLOR_GRAY2BGR)
                cv2.imshow("Motion Mask", mask_vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if self.frame_count % 150 == 0:
                print(f"  Frame {self.frame_count} | FPS: {cfps:.1f} | "
                      f"Unique: {len(self.unique)} | Active: {len(self.tracks)}")

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        if self.fps_data:
            print("-" * 50)
            print(f"[RESULT] Total vehicles: {len(self.unique)}")
            print(f"[RESULT] FPS - Avg: {np.mean(self.fps_data):.1f}, "
                  f"Min: {np.min(self.fps_data):.1f}, Max: {np.max(self.fps_data):.1f}")
            print(f"[RESULT] Output: {out_path}")

        return {
            'unique': len(self.unique),
            'frames': self.frame_count,
            'fps_avg': np.mean(self.fps_data) if self.fps_data else 0,
        }

    def reset(self):
        self.prev_gray = None
        self.prev_points = None
        self.tracks = OrderedDict()
        self.unique = set()
        self.next_id = 1
        self.frame_count = 0
        self.fps_data = []
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=80, detectShadows=False
        )


def main():
    det = DashcamVehicleDetector(
        resize_w=640,
        resize_h=360,
        frame_skip=2,
        min_area=350,
        max_area=20000,
    )

    videos = ['DayDrive1.mp4', 'DayDrive2.mp4', 'NightDrive1.mp4']

    for v in videos:
        print(f"\n{'=' * 50}")
        print(f"=== {v} ===")
        print(f"{'=' * 50}")
        det.process_video(v, show=False)
        det.reset()


if __name__ == "__main__":
    main()
