import cv2
import os
import time
import numpy as np
from ultralytics import YOLO
from pathlib import Path


class VehicleDetector:
    def __init__(self, model="yolov8n.pt", conf=0.40, iou=0.50, device=None):
        self.model = YOLO(model)
        self.conf = conf
        self.iou = iou
        self.tracker_type = "bytetrack"
        self.device = device or ("cuda" if self._has_gpu() else "cpu")

        if self.device == "cuda":
            self.model.to("cuda")

        self.vehicle_classes = {2: "car", 5: "bus", 7: "truck"}

        self.unique_ids = set()
        self.frame_count = 0
        self.fps_history = []

        self.colors = {
            "car": (0, 255, 0),
            "bus": (0, 165, 255),
            "truck": (255, 0, 0),
        }

        print(f"[OK] Model: {model} | Device: {self.device}")
        print(f"[OK] Tracker: ByteTrack | Conf: {conf} | IoU: {iou}")

    @staticmethod
    def _has_gpu():
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def process_video(self, video_path, skip_frames=1, save=True, show=True):
        if not os.path.exists(video_path):
            print(f"[ERROR] Nema fajla: {video_path}")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Ne mogu otvoriti: {video_path}")
            return

        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        proc_w, proc_h = 640, 360

        out_path = os.path.splitext(video_path)[0] + "_yolo_result.mp4"
        out = None
        if save:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(out_path, fourcc, 30.0, (proc_w, proc_h))

        print(f"[INFO] {os.path.basename(video_path)} | {orig_w}x{orig_h} @ {orig_fps:.1f}")
        print(f"[INFO] Process: {proc_w}x{proc_h}, skip={skip_frames}, frames={total}")
        print("-" * 50)

        skip_counter = 0
        t_prev = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1

            if skip_counter < skip_frames:
                skip_counter += 1
                if show:
                    cv2.putText(frame, f"Vehicles: {len(self.unique_ids)}", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow("Vehicle Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                continue
            skip_counter = 0

            t_start = time.time()

            resized = cv2.resize(frame, (proc_w, proc_h))

            results = self.model.track(
                resized,
                conf=self.conf,
                iou=self.iou,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )

            vehicles_in_frame = 0

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    if cls_id not in self.vehicle_classes:
                        continue

                    vehicles_in_frame += 1
                    label = self.vehicle_classes[cls_id]

                    track_id = None
                    if box.id is not None:
                        track_id = int(box.id[0].item())
                        self.unique_ids.add(track_id)

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf_val = box.conf[0].item()
                    color = self.colors[label]

                    cv2.rectangle(resized, (x1, y1), (x2, y2), color, 2)

                    if track_id is not None:
                        txt = f"{label.capitalize()} #{track_id} {conf_val:.2f}"
                    else:
                        txt = f"{label.capitalize()} {conf_val:.2f}"
                    cv2.putText(resized, txt, (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            t_end = time.time()
            elapsed = (t_end - t_start) * 1000
            cfps = 1000.0 / elapsed if elapsed > 0 else 0
            self.fps_history.append(cfps)
            if len(self.fps_history) > 30:
                self.fps_history.pop(0)
            afps = np.mean(self.fps_history)

            y = 25
            cv2.putText(resized, f"Vehicles: {len(self.unique_ids)}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            y += 28
            cv2.putText(resized, f"In frame: {vehicles_in_frame}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y += 28
            cv2.putText(resized, f"Frame: {self.frame_count}/{total}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 22
            cv2.putText(resized, f"FPS: {cfps:.1f} (avg: {afps:.1f})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            if out:
                out.write(resized)

            if show:
                cv2.imshow("Vehicle Detection", resized)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if self.frame_count % 200 == 0:
                print(f"  F{self.frame_count} | FPS:{cfps:.1f} | "
                      f"Unique:{len(self.unique_ids)} | Frame:{vehicles_in_frame}")

        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()

        if self.fps_history:
            print("-" * 50)
            print(f"[OK] Unique vehicles: {len(self.unique_ids)}")
            print(f"[OK] FPS - Avg: {np.mean(self.fps_history):.1f}, "
                  f"Min: {np.min(self.fps_history):.1f}, Max: {np.max(self.fps_history):.1f}")
            print(f"[OK] Output: {out_path}")

        return {
            "unique": len(self.unique_ids),
            "frames": self.frame_count,
            "avg_fps": np.mean(self.fps_history) if self.fps_history else 0,
        }

    def reset(self):
        self.unique_ids = set()
        self.frame_count = 0
        self.fps_history = []


def main():
    detector = VehicleDetector(
        model="yolov8n.pt",
        conf=0.40,
        iou=0.50,
    )

    videos = ["DayDrive1.mp4", "DayDrive2.mp4", "NightDrive1.mp4"]

    for v in videos:
        print(f"\n{'=' * 50}")
        print(f"=== {v} ===")
        print(f"{'=' * 50}")
        detector.process_video(v, skip_frames=1, save=True, show=True)
        detector.reset()
        print(f"\n{'=' * 50}")


if __name__ == "__main__":
    main()
