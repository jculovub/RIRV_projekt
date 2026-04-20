import cv2
import os
import time
from ultralytics import YOLO
from pathlib import Path

class FastCarDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.45, iou=0.5, use_tensorrt=False):
        """
        Optimizirana inicijalizacija detektora automobila.
        
        Args:
            model_path: Putanja do modela (n=nano, s=small)
            conf: Prag pouzdanosti (0-1) - manji = točnije ali sporije
            iou: IoU threshold za NMS (0-1)
            use_tensorrt: Pokušaj koristiti TensorRT ako je dostupan
        """
        print("[INFO] Učitavanje modela...")
        
        # Ako trebamo TensorRT model, prije toga ćemo ga eksportirati
        if use_tensorrt:
            engine_path = model_path.replace('.pt', '.engine')
            if not os.path.exists(engine_path):
                print(f"[INFO] Kreiram TensorRT model: {engine_path}...")
                try:
                    pt_model = YOLO(model_path)
                    pt_model.export(format='engine', device=0)
                    print(f"[INFO] TensorRT model kreiran: {engine_path}")
                    model_path = engine_path
                except Exception as e:
                    print(f"[WARNING] Nije moguće kreirati TensorRT: {e}")
                    print(f"[INFO] Koristeći .pt model umjesto toga")
            else:
                print(f"[INFO] Korištenje postojećeg TensorRT modela: {engine_path}")
                model_path = engine_path
        
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.frame_count = 0
        self.total_cars = set()
        
        # FPS tracker
        self.fps = 0
        self.prev_time = time.time()
        self.fps_avg = 0
        self.fps_history = []
        
        print(f"[✓] Model učitan - Confidence: {conf}, IoU: {iou}\n")

    def process_video(self, video_path, skip_frames=0):
        """
        Optimizirana obrada video datoteke s tracking-om.
        
        Args:
            video_path: Putanja do videa
            skip_frames: Preskoči N frame-ova (0=obrada svih frames)
        """
        if not os.path.exists(video_path):
            print(f"[ERROR] Video ne postoji: {video_path}")
            return
        
        cap = cv2.VideoCapture(video_path)
        
        fps_orig = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"[INFO] Video: {width}x{height} @ {fps_orig:.1f}fps ({total_frames} frames)")
        print(f"[INFO] Skip frames: {skip_frames} (brzina boost: {skip_frames + 1}x)")
        print("[✓] Počinjem s detekcijom...\n")

        skip_counter = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1
            
            # Preskoči frame ako je potrebno
            if skip_counter < skip_frames:
                skip_counter += 1
                continue
            skip_counter = 0

            # Izračunaj FPS
            current_time = time.time()
            self.fps = 1 / (current_time - self.prev_time + 0.001)
            self.prev_time = current_time
            self.fps_history.append(self.fps)
            if len(self.fps_history) > 30:
                self.fps_history.pop(0)
            self.fps_avg = sum(self.fps_history) / len(self.fps_history)

            # Resize za brzinu (640x360 = ~2.3x brži)
            frame_display = cv2.resize(frame, (640, 360))

            # OPTIMIZACIJA: Koristi tracking umjesto predict za točnije brojanje
            results = self.model.track(
                frame_display,
                conf=self.conf,
                iou=self.iou,
                persist=True,
                verbose=False
            )

            if results and len(results):
                boxes = results[0].boxes

                if boxes is not None:
                    car_count = 0
                    for box in boxes:
                        cls_id = int(box.cls[0])

                        # samo automobili (cls_id=2)
                        if cls_id != 2:
                            continue

                        car_count += 1
                        
                        # Tracking ID za točno brojanje
                        if box.id is not None:
                            track_id = int(box.id[0].item())
                            self.total_cars.add(track_id)
                        
                        # Nacrtaj bounding box
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Prikaži tracking ID
                        if box.id is not None:
                            track_id = int(box.id[0].item())
                            cv2.putText(frame_display, f"ID:{track_id}", (x1, y1 - 5),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            # ============ STATISTIKA NA FRAME-U ============
            # FPS (žuto - gornji lijevo)
            fps_text = f"FPS: {self.fps:.1f} (avg: {self.fps_avg:.1f})"
            cv2.putText(frame_display, fps_text, (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Frame broj
            stats_text = f"Frame: {self.frame_count}/{total_frames}"
            cv2.putText(frame_display, stats_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Automobili u sadašnjem frame-u
            cars_text = f"U kadru: {car_count if 'car_count' in locals() else 0}"
            cv2.putText(frame_display, cars_text, (10, 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Ukupni jedinstveni automobili
            total_text = f"Ukupno: {len(self.total_cars)}"
            cv2.putText(frame_display, total_text, (10, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("FastCarDetector - YOLOv8 Optimized", frame_display)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[!] Zaustavljam korisnik...")
                break

            # Progres svaki 100. frame
            if self.frame_count % 100 == 0:
                progress = (self.frame_count / total_frames) * 100
                print(f"[{progress:5.1f}%] Frame {self.frame_count:5d}/{total_frames} | "
                      f"FPS: {self.fps_avg:6.1f} | Automobili: {len(self.total_cars):3d}")

        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n{'='*60}")
        print(f"✓ DETEKCIJA GOTOVA!")
        print(f"{'='*60}")
        print(f"Obrađeno frames: {self.frame_count}")
        print(f"Jedinstveni automobili: {len(self.total_cars)}")
        print(f"Prosječni FPS: {self.fps_avg:.1f}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    # Pronađi video u mapi
    video_files = list(Path(".").glob("*.mp4")) + list(Path(".").glob("*.avi"))
    
    if not video_files:
        print("[ERROR] Nema video datoteka u mapi!")
        exit(1)
    
    video_path = str(video_files[0])
    print(f"\n[INFO] Koristim video: {Path(video_path).name}\n")
    
    # OPTIMIZACIJSKI PARAMETRI:
    # - model: 'yolov8n.pt' = Nano (najbrži) 
    # - conf: 0.45 = balans između brzine i točnosti
    # - iou: 0.5 = smanjuje false positives
    # - skip_frames: 0-2 = preskoči frame-ove za dodatnu brzinu
  
    '''detector = FastCarDetector(
        model_path="yolov8s.pt",  # Nano - najbrži model
        conf=0.35,                 # Prag pouzdanosti (45% = balans)
        iou=0.6,                   # IoU threshold za NMS
        use_tensorrt=False         # Ne trebamo TensorRT na CPU
    )
    '''
    detector = FastCarDetector(
        model_path="yolov8n.pt",  # Nano - najbrži model
        conf=0.45,                 # Prag pouzdanosti (45% = balans)
        iou=0.5,                   # IoU threshold za NMS
        use_tensorrt=False         # Ne trebamo TensorRT na CPU
    )
    
    # Kreiraj detector i obrada videa
    # skip_frames=0 : obrada svih frame-ova (točnije ali sporije)
    # skip_frames=1 : preskoči svaki drugi frame (2x brže)
    # skip_frames=2 : preskoči 2 od 3 frame-a (3x brže)
    detector.process_video(video_path, skip_frames=0)