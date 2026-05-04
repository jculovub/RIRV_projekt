import cv2
import numpy as np
import os
import time
from collections import OrderedDict


class ClassicalCarTracker:
    def __init__(self, min_area=800, max_area=50000, min_movement=5, frame_skip=1):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=100,
            detectShadows=True
        )
        self.kernels = {
            'open': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            'close': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            'dilate': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        }
        self.min_area = min_area
        self.max_area = max_area
        self.min_movement = min_movement
        self.frame_skip = frame_skip
        self.tracked_vehicles = OrderedDict()
        self.total_unique_vehicles = set()
        self.next_id = 1
        self.frame_count = 0
        self.prev_gray = None
        self.fps_data = []
        self.max_age = 30
        self.velocity_history = {}

    def track_id_by_iou(self, detections):
        if not self.tracked_vehicles:
            for det in detections:
                tid = self.next_id
                self.next_id += 1
                self.total_unique_vehicles.add(tid)
                self.tracked_vehicles[tid] = {
                    'bbox': det,
                    'age': 0,
                    'centroid': self._centroid(det),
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
                iou = self._iou(track['bbox'], det)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = det_idx
            if best_iou > 0.3:
                self.tracked_vehicles[tid]['bbox'] = detections[best_det_idx]
                self.tracked_vehicles[tid]['centroid'] = self._centroid(detections[best_det_idx])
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
                    'centroid': self._centroid(det),
                }

        for tid in list(self.tracked_vehicles.keys()):
            if tid not in matched_tracks:
                self.tracked_vehicles[tid]['age'] += 1

        self.tracked_vehicles = OrderedDict(
            (tid, t) for tid, t in self.tracked_vehicles.items() if t['age'] < self.max_age
        )

    def _centroid(self, bbox):
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def _iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea)

    def _detect_vehicles(self, frame, gray):
        fg_mask = self.bg_subtractor.apply(gray)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernels['open'], iterations=2)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernels['close'], iterations=3)
        fg_mask = cv2.dilate(fg_mask, self.kernels['dilate'], iterations=2)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        h_frame = gray.shape[0]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)
            if aspect_ratio < 0.5 or aspect_ratio > 3.0:
                continue
            if y + h > h_frame * 0.15:
                detections.append((x, y, x + w, y + h))

        return detections, fg_mask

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
        print(f"[INFO] Originalna rezolucija: {orig_w}x{orig_h}, FPS: {video_fps:.1f}")

        resize_w, resize_h = 640, 360

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_name = os.path.splitext(video_path)[0] + '_classical_out.mp4'
        out = cv2.VideoWriter(out_name, fourcc, 30.0, (resize_w, resize_h))

        print(f"[INFO] Rezolucija obrade: {resize_w}x{resize_h}")
        print(f"[INFO] Min površina konture: {self.min_area}")
        print("-" * 50)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1
            if self.frame_count % self.frame_skip != 0:
                if show_video:
                    cv2.imshow("Classical CV Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            t_start = time.time()

            frame_resized = cv2.resize(frame, (resize_w, resize_h))
            gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            gray = cv2.equalizeHist(gray)

            detections, fg_mask = self._detect_vehicles(frame_resized, gray)
            self.track_id_by_iou(detections)

            scale_x = orig_w / resize_w
            scale_y = orig_h / resize_h

            for tid, track in self.tracked_vehicles.items():
                if track['age'] >= 10:
                    continue
                x1, y1, x2, y2 = track['bbox']
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_resized, f"V-{tid}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.putText(frame_resized, f"Vehicles: {len(self.total_unique_vehicles)}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame_resized, f"Frame: {self.frame_count}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            t_end = time.time()
            frame_time = (t_end - t_start) * 1000
            current_fps = 1000.0 / frame_time if frame_time > 0 else 0
            self.fps_data.append(current_fps)
            avg_fps = np.mean(self.fps_data[-30:])

            cv2.putText(frame_resized, f"FPS: {current_fps:.1f} (avg: {avg_fps:.1f})",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            out.write(frame_resized)

            if show_video:
                cv2.imshow("Classical CV Detection", frame_resized)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if self.frame_count % 100 == 0:
                print(f"  Frame {self.frame_count} | FPS: {current_fps:.1f} | "
                      f"Unique vehicles: {len(self.total_unique_vehicles)} | "
                      f"Active: {len(self.tracked_vehicles)}")

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        if self.fps_data:
            avg_fps_all = np.mean(self.fps_data)
            min_fps = np.min(self.fps_data)
            max_fps = np.max(self.fps_data)
            print("-" * 50)
            print(f"[REZULTAT] Ukupno vozila: {len(self.total_unique_vehicles)}")
            print(f"[REZULTAT] Frameova obrađeno: {self.frame_count}")
            print(f"[REZULTAT] FPS - Avg: {avg_fps_all:.1f}, Min: {min_fps:.1f}, Max: {max_fps:.1f}")
            print(f"[REZULTAT] Output video: {out_name}")

        return {
            'unique_vehicles': len(self.total_unique_vehicles),
            'frames': self.frame_count,
            'avg_fps': np.mean(self.fps_data) if self.fps_data else 0,
        }


def main():
    tracker = ClassicalCarTracker(
        min_area=600,
        max_area=40000,
        frame_skip=1,
    )

    videos = ['DayDrive1.mp4', 'DayDrive2.mp4', 'NightDrive1.mp4']

    for video in videos:
        print(f"\n{'=' * 50}")
        print(f"Obrada: {video}")
        print(f"{'=' * 50}")
        tracker.process_video(video, show_video=True)
        tracker = ClassicalCarTracker(
            min_area=600,
            max_area=40000,
            frame_skip=1,
        )


if __name__ == "__main__":
    main()
