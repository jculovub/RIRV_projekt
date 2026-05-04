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
        max_features=500,
        min_area=400,
        max_area=30000,
    ):
        self.resize_w = resize_w
        self.resize_h = resize_h
        self.frame_skip = frame_skip
        self.max_features = max_features

        self.orb = cv2.ORB_create(
            nfeatures=max_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            patchSize=31,
        )
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=50,
            detectShadows=False,
        )

        self.prev_frame_gray = None
        self.stabilized_prev = None
        self.homography_history = []

        self.min_area = min_area
        self.max_area = max_area

        self.tracked_vehicles = OrderedDict()
        self.total_unique_vehicles = set()
        self.next_id = 1
        self.frame_count = 0
        self.fps_data = []
        self.max_age = 25

        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        self.inlier_threshold = 10

    def _get_homography(self, gray1, gray2):
        kp1, des1 = self.orb.detectAndCompute(gray1, None)
        kp2, des2 = self.orb.detectAndCompute(gray2, None)

        if des1 is None or des2 is None or len(des1) < 8 or len(des2) < 8:
            return None, 0

        matches = self.bf_matcher.match(des1, des2)
        matches.sort(key=lambda x: x.distance)

        min_matches = 8
        num_good = min(int(len(matches) * 0.15), 50)
        good_matches = matches[:num_good]

        if len(good_matches) < min_matches:
            return None, len(good_matches)

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)

        inliers = int(np.sum(mask)) if mask is not None else 0

        if inliers < self.inlier_threshold:
            return None, inliers

        return H, inliers

    def _stabilize_frame(self, frame_gray):
        if self.stabilized_prev is None:
            self.stabilized_prev = frame_gray.copy()
            return frame_gray

        H, inliers = self._get_homography(self.stabilized_prev, frame_gray)

        if H is not None:
            self.homography_history.append(H)
            max_history = 50
            if len(self.homography_history) > max_history:
                self.homography_history = self.homography_history[-max_history:]

            H_avg = np.mean(self.homography_history[-10:], axis=0)

            stabilized = cv2.warpPerspective(
                frame_gray, H_avg, (self.resize_w, self.resize_h),
                borderMode=cv2.BORDER_REPLICATE,
            )
            self.stabilized_prev = frame_gray.copy()
            return stabilized

        self.stabilized_prev = frame_gray.copy()
        return frame_gray

    def _detect_moving_objects(self, stabilized_gray):
        fg_mask = self.bg_subtractor.apply(stabilized_gray)

        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel_open, iterations=2)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel_close, iterations=3)
        fg_mask = cv2.dilate(fg_mask, self.kernel_dilate, iterations=2)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        if self.prev_frame_gray is not None:
            frame_diff = cv2.absdiff(self.prev_frame_gray, stabilized_gray)
            _, diff_mask = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
            diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, self.kernel_open, iterations=1)
            diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, self.kernel_close, iterations=2)
            fg_mask = cv2.bitwise_and(fg_mask, cv2.dilate(diff_mask, self.kernel_dilate))

        self.prev_frame_gray = stabilized_gray.copy()

        return fg_mask

    def _detect_optical_flow_motion(self, stabilized_gray):
        if self.prev_frame_gray is None:
            return np.zeros((self.resize_h, self.resize_w), dtype=np.uint8)

        flow_mask = np.zeros((self.resize_h, self.resize_w), dtype=np.uint8)

        frame_diff = cv2.absdiff(self.prev_frame_gray, stabilized_gray)
        _, diff_thresh = cv2.threshold(frame_diff, 20, 255, cv2.THRESH_BINARY)
        diff_thresh = cv2.morphologyEx(diff_thresh, cv2.MORPH_CLOSE, self.kernel_close, iterations=2)

        contours, _ = cv2.findContours(diff_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area * 0.5:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            roi_flow = diff_thresh[y:y+h, x:x+w]
            motion_pixels = cv2.countNonZero(roi_flow)
            motion_ratio = motion_pixels / (w * h) if w * h > 0 else 0

            if motion_ratio > 0.1:
                cv2.rectangle(flow_mask, (x, y), (x + w, y + h), 255, -1)

        return flow_mask

    def _extract_vehicle_detections(self, fg_mask, flow_mask):
        combined_mask = cv2.bitwise_or(fg_mask, flow_mask)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, self.kernel_close, iterations=2)
        combined_mask = cv2.dilate(combined_mask, self.kernel_dilate, iterations=1)

        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        road_start_y = int(self.resize_h * 0.25)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)

            if aspect_ratio < 0.4 or aspect_ratio > 4.0:
                continue

            if y + h < road_start_y:
                continue

            solidity = area / (w * h) if w * h > 0 else 0
            if solidity < 0.3:
                continue

            detections.append((x, y, x + w, y + h))

        return detections

    def _track_by_iou(self, detections):
        if not detections:
            for tid in list(self.tracked_vehicles.keys()):
                self.tracked_vehicles[tid]['age'] += 1
            self._cleanup_tracks()
            return

        if not self.tracked_vehicles:
            for det in detections:
                tid = self.next_id
                self.next_id += 1
                self.total_unique_vehicles.add(tid)
                self.tracked_vehicles[tid] = {
                    'bbox': det,
                    'age': 0,
                }
            return

        matched_tracks = set()
        matched_dets = set()

        for tid, track in self.tracked_vehicles.items():
            if tid in matched_tracks:
                continue
            best_iou = 0
            best_det_idx = -1
            for det_idx, det in enumerate(detections):
                if det_idx in matched_dets:
                    continue
                iou = self._compute_iou(track['bbox'], det)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = det_idx
            if best_iou > 0.25:
                self.tracked_vehicles[tid]['bbox'] = detections[best_det_idx]
                self.tracked_vehicles[tid]['age'] = 0
                matched_tracks.add(tid)
                matched_dets.add(best_det_idx)

        for det_idx, det in enumerate(detections):
            if det_idx not in matched_dets:
                tid = self.next_id
                self.next_id += 1
                self.total_unique_vehicles.add(tid)
                self.tracked_vehicles[tid] = {
                    'bbox': det,
                    'age': 0,
                }

        for tid in list(self.tracked_vehicles.keys()):
            if tid not in matched_tracks:
                self.tracked_vehicles[tid]['age'] += 1

        self._cleanup_tracks()

    def _cleanup_tracks(self):
        self.tracked_vehicles = OrderedDict(
            (tid, t) for tid, t in self.tracked_vehicles.items()
            if t['age'] < self.max_age
        )

    @staticmethod
    def _compute_iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        inter_area = max(0, xB - xA) * max(0, yB - yA)
        if inter_area == 0:
            return 0
        boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return inter_area / float(boxA_area + boxB_area - inter_area)

    def process_video(self, video_path, show_video=True):
        if not os.path.exists(video_path):
            print(f"[ERROR] Video ne postoji: {video_path}")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Ne mogu otvoriti video: {video_path}")
            return

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Video: {os.path.basename(video_path)}")
        print(f"[INFO] Original: {orig_w}x{orig_h} @ {video_fps:.1f} FPS")
        print(f"[INFO] Obrada: {self.resize_w}x{self.resize_h}, skip={self.frame_skip}")
        print("-" * 50)

        out_name = os.path.splitext(video_path)[0] + '_dashcam_out.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_name, fourcc, 30.0, (self.resize_w, self.resize_h))

        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1

            if self.frame_count % self.frame_skip != 0:
                if show_video:
                    display = frame.copy()
                    cv2.putText(display, f"Vehicles: {len(self.total_unique_vehicles)}",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow("Dashcam Vehicle Detection", display)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            t_start = time.time()

            frame_resized = cv2.resize(frame, (self.resize_w, self.resize_h))
            frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
            frame_gray = cv2.GaussianBlur(frame_gray, (3, 3), 0)
            frame_gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(frame_gray)

            stabilized = self._stabilize_frame(frame_gray)

            fg_mask = self._detect_moving_objects(stabilized)
            flow_mask = self._detect_optical_flow_motion(stabilized)

            detections = self._extract_vehicle_detections(fg_mask, flow_mask)

            self._track_by_iou(detections)

            display = frame_resized.copy()

            for tid, track in self.tracked_vehicles.items():
                if track['age'] > 10:
                    continue
                x1, y1, x2, y2 = track['bbox']
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display, f"V-{tid}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.putText(display, f"Vehicles: {len(self.total_unique_vehicles)}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(display, f"Frame: {self.frame_count} | Active: {len(self.tracked_vehicles)}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            t_end = time.time()
            frame_time = (t_end - t_start) * 1000
            current_fps = 1000.0 / frame_time if frame_time > 0 else 0
            self.fps_data.append(current_fps)
            avg_fps = np.mean(self.fps_data[-30:])

            cv2.putText(display, f"FPS: {current_fps:.1f} (avg: {avg_fps:.1f})",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            out.write(display)

            if show_video:
                cv2.imshow("Dashcam Vehicle Detection", display)

                mask_display = np.zeros((self.resize_h, self.resize_w * 2, 3), dtype=np.uint8)
                fg_color = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
                flow_color = cv2.cvtColor(flow_mask, cv2.COLOR_GRAY2BGR)
                mask_display[:, :self.resize_w] = fg_color
                mask_display[:, self.resize_w:] = flow_color
                cv2.putText(mask_display, "Background Subtraction", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(mask_display, "Optical Flow Motion", (self.resize_w + 10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.imshow("Detection Masks", mask_display)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if self.frame_count % 100 == 0:
                print(f"  Frame {self.frame_count} | FPS: {current_fps:.1f} | "
                      f"Unique: {len(self.total_unique_vehicles)} | Active: {len(self.tracked_vehicles)}")

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        if self.fps_data:
            avg_fps_all = np.mean(self.fps_data)
            print("-" * 50)
            print(f"[REZULTAT] Ukupno vozila: {len(self.total_unique_vehicles)}")
            print(f"[REZULTAT] Frameova: {self.frame_count}")
            print(f"[REZULTAT] FPS - Avg: {avg_fps_all:.1f}, Min: {np.min(self.fps_data):.1f}, Max: {np.max(self.fps_data):.1f}")
            print(f"[REZULTAT] Output: {out_name}")

        return {
            'unique_vehicles': len(self.total_unique_vehicles),
            'frames': self.frame_count,
            'avg_fps': np.mean(self.fps_data) if self.fps_data else 0,
        }

    def reset(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=50, detectShadows=False,
        )
        self.prev_frame_gray = None
        self.stabilized_prev = None
        self.homography_history = []
        self.tracked_vehicles = OrderedDict()
        self.total_unique_vehicles = set()
        self.next_id = 1
        self.frame_count = 0
        self.fps_data = []


def main():
    detector = DashcamVehicleDetector(
        resize_w=640,
        resize_h=360,
        frame_skip=2,
        max_features=400,
        min_area=300,
        max_area=25000,
    )

    videos = ['DayDrive1.mp4', 'DayDrive2.mp4', 'NightDrive1.mp4']

    for video in videos:
        print(f"\n{'=' * 50}")
        print(f"Obrada: {video}")
        print(f"{'=' * 50}")
        detector.process_video(video, show_video=True)
        detector.reset()
        print(f"\n{'=' * 50}")


if __name__ == "__main__":
    main()
