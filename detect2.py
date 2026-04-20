import cv2
import numpy as np
from ultralytics import YOLO
import os
from pathlib import Path


class CarDetector:
    def __init__(self, model_name='yolov8n.pt', confidence=0.4, skip_frames=2):
        print(f"[INFO] Učitavam model: {model_name}")
        self.model = YOLO(model_name)
        self.confidence = confidence
        self.skip_frames = skip_frames

        # GPU ako postoji
        try:
            import torch
            if torch.cuda.is_available():
                self.model.to(0)
                self.device = 0
                print("[INFO] GPU aktivan")
            else:
                self.model.to('cpu')
                self.device = 'cpu'
                print("[INFO] CPU mode")
        except:
            self.model.to('cpu')
            self.device = 'cpu'

        self.tracked_cars = {}
        self.total_cars = set()
        self.frame_count = 0

    def process_video(self, video_path, show_video=False):
        if not os.path.exists(video_path):
            print("Video ne postoji")
            return

        cap = cv2.VideoCapture(video_path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"[INFO] FPS: {fps}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1

            # ⏩ preskakanje frameova
            if self.frame_count % self.skip_frames != 0:
                continue

            # ⬇️ smanjenje rezolucije
            frame = cv2.resize(frame, (640, 360))

            # YOLO detekcija
            results = self.model.track(
                frame,
                conf=self.confidence,
                persist=True,
                verbose=False
            )

            if results and len(results) > 0:
                result = results[0]

                if result.boxes is not None:
                    for box in result.boxes:

                        cls_id = int(box.cls[0].item())

                        # 🚗 samo automobili (COCO = 2)
                        if cls_id != 2:
                            continue

                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        track_id = None
                        if box.id is not None:
                            track_id = int(box.id[0].item())
                            self.total_cars.add(track_id)

                        # crtanje (minimalno)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        if track_id:
                            cv2.putText(frame, f"Car {track_id}", (x1, y1 - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            if show_video:
                cv2.imshow("Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        cap.release()
        cv2.destroyAllWindows()

        print(f"\n[REZULTAT] Ukupno auta: {len(self.total_cars)}")


def main():
    detector = CarDetector(
        model_name='yolov8n.pt',  # 🔥 najbrži
        confidence=0.4,
        skip_frames=2             # 🔥 ključna optimizacija
    )

    video_path = "DayDrive1.mp4"

    detector.process_video(
        video_path,
        show_video=True   # stavi False za max brzinu
    )


if __name__ == "__main__":
    main()